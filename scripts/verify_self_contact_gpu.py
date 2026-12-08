"""Compare ordered CUDA BVH contacts with the existing sphere-tree query."""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()

    from wp_vbd.gpu_ownership import claim_cuda
    from wp_vbd.newton_source import activate_newton_source
    ownership = claim_cuda('cuda:0', ROOT)
    activate_newton_source()
    import newton
    import newton.viewer
    import numpy as np
    import torch
    import warp as wp
    from wp_vbd.official import make_example
    from wp_vbd.self_contact_query import SelfContactQuery

    source = json.loads((args.recording / 'recording.json').read_text())
    if (source['demo'] != 'cloth.example_cloth_twist' or source['preview_asset'] is not None
            or source['status'] != 'MODEL_RECORDING_COMPLETE'):
        raise ValueError('Use an accepted, original-resolution Cloth Twist model recording')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cuda:0')
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    example, configuration, _ = make_example(
        'cloth.example_cloth_twist', reference=False, preserve_defaults=True,
        viewer=newton.viewer.ViewerNull(num_frames=1),
    )
    parameters = dict(device='cuda:0', motion_budget=source['self_motion_budget_m'],
                      max_rows=source['maximum_self_contact_rows'])
    queries = {
        method: SelfContactQuery(example.model, configuration[0][1], broad_phase=method, **parameters)
        for method in ('kdtree', 'gpu_bvh')
    }
    archive = np.load(args.recording / 'particle_position.npy', mmap_mode='r')
    frames = sorted({0, min(24, source['frames']), *range(60, source['frames'], 60), source['frames']})
    samples = torch.as_tensor(archive[frames].copy(), device='cuda:0', dtype=torch.float64)

    def snapshot(query, position):
        torch.cuda.synchronize()
        began = time.perf_counter()
        result = query.snapshot(position, finite_overlap_length=.06)
        torch.cuda.synchronize()
        return result, time.perf_counter() - began

    for query in queries.values():
        snapshot(query, samples[0])
    rows = []
    for i, (frame, position) in enumerate(zip(frames, samples)):
        for trial in range(2):
            order = tuple(queries) if (i+trial)%2 == 0 else tuple(reversed(queries))
            measured = {key: snapshot(queries[key], position) for key in order}
            baseline, old_time = measured['kdtree']
            candidate, new_time = measured['gpu_bvh']
            for old_pairs, new_pairs in zip(baseline.pairs, candidate.pairs):
                assert torch.equal(old_pairs, new_pairs), frame
            for old, new in zip(baseline.geometry, candidate.geometry):
                for key in ('reference', 'weights', 'distance', 'normal', 'separating_axis', 'separation_lower_bound'):
                    assert torch.equal(getattr(old, key), getattr(new, key)), (frame, key)
            rows.append(dict(frame=frame, trial=trial, pairs=list(map(len, candidate.pairs)),
                             kdtree_ms=old_time*1000, gpu_bvh_ms=new_time*1000))
        print(json.dumps(rows[-1]), flush=True)

    large_offset = samples[len(samples)//2] + samples.new_tensor([1e10, -1e10, 2e10])
    for kind in (9, 10):
        a, b = (q._query_pairs(large_offset, kind, q.max_rows) for q in queries.values())
        assert torch.equal(a, b), kind
    for query in queries.values():
        try:
            query._query_pairs(samples[0], 10, 0)
        except ValueError as error:
            assert 'capacity exceeded' in str(error)
        else:
            raise AssertionError('Edge candidate capacity overflow was accepted')

    bounded = SelfContactQuery(example.model, configuration[0][1], broad_phase='gpu_bvh',
                               device='cuda:0', motion_budget=.006,
                               max_rows=parameters['max_rows'], guard_local_features=True)
    guard_rows_removed = 0
    for position in samples:
        for kind in (9, 10):
            family = 0 if kind == 9 else 1
            target_count = len(bounded.triangles if kind == 9 else bounded.edges)
            bounded.gpu_broad_phase.guard_only_motion_radius = False
            before = bounded._query_pairs(position, kind, bounded.max_rows, filter_keys=bounded.guard_filter_keys)
            bounded.gpu_broad_phase.guard_only_motion_radius = True
            after = bounded._query_pairs(position, kind, bounded.max_rows, filter_keys=bounded.guard_filter_keys)
            old_key = before[:, 0] * target_count + before[:, 1]
            new_key = after[:, 0] * target_count + after[:, 1]
            removed = ~torch.isin(old_key, new_key)
            assert torch.equal(old_key[~removed], new_key)
            assert torch.isin(old_key[removed], bounded.filter_keys[family]).all()
            points = position[bounded._owners(kind, before[removed])]
            first, second = points[:, :3 if kind == 9 else 2], points[:, 3 if kind == 9 else 2:]
            gap = torch.maximum(first.amin(1) - second.amax(1), second.amin(1) - first.amax(1)).clamp_min(0.)
            assert (gap.norm(dim=-1) > max(2. * bounded.motion_budget, bounded.margin + bounded.gap)).all()
            guard_rows_removed += int(removed.sum())
    assert guard_rows_removed > 0

    builder = newton.ModelBuilder()
    for height in (0., .025):
        builder.add_cloth_grid(pos=(0., 0., height), rot=wp.quat_identity(), vel=(0., 0., 0.),
                               dim_x=8, dim_y=8, cell_x=.03, cell_y=.03, mass=.01,
                               tri_ke=50., tri_ka=50., tri_kd=5., edge_ke=10., edge_kd=10.)
    layers = builder.finalize(device='cuda:0')
    positions = wp.to_torch(layers.particle_q).double()
    responsive = torch.arange(layers.particle_count, device='cuda:0') % 3 == 0
    layer_configuration = {**configuration[0][1], 'particle_self_contact_margin': .035,
                           'particle_self_contact_gap': .02}
    layers_queries = [
        SelfContactQuery(layers, layer_configuration, broad_phase=method,
                         responsive_particles=responsive, **parameters)
        for method in queries
    ]
    for kind in (9, 10):
        a, b = (q._query_pairs(positions, kind, q.max_rows) for q in layers_queries)
        assert len(a) and torch.equal(a, b), kind
    dense = SelfContactQuery(layers, layer_configuration, broad_phase='gpu_bvh', device='cuda:0',
                             motion_budget=.005, max_rows=1, responsive_particles=torch.zeros_like(responsive))
    assert not len(dense._query_pairs(torch.zeros_like(positions), 10, 1))
    assert dense.gpu_broad_phase.fallbacks == 1

    assert ownership is not None
    report = {
        'status': 'PASS', 'recording': str(args.recording), 'tested_frames': frames,
        'ordered_pairs_and_contact_geometry_bitwise_equal': True,
        'large_coordinate_translation_preserves_pairs': True,
        'candidate_capacity_overflow_rejected': True,
        'swept_radius_guard_only_rows_removed': guard_rows_removed,
        'guard_only_radius_preserved_all_force_and_reachable_rows': True,
        'coupled_layers_responsive_filter_bitwise_equal': True,
        'dense_prefilter_fallback_preserves_accepted_capacity': True,
        'gpu_bvh_fallbacks': queries['gpu_bvh'].gpu_broad_phase.fallbacks,
        'median_kdtree_ms': statistics.median(row['kdtree_ms'] for row in rows),
        'median_gpu_bvh_ms': statistics.median(row['gpu_bvh_ms'] for row in rows), 'rows': rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
