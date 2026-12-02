"""Compare cloth solver changes from matched, previously accepted GPU states."""
import argparse
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

from record_cloth_twist_model import ROOT, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--states', type=Path, nargs='+', required=True)
    parser.add_argument('--frames', type=int, default=6)
    parser.add_argument('--gpu-memory-gib', type=float, default=9.)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error('At least two trial frames required')

    from wp_vbd.gpu_ownership import claim_cuda
    from wp_vbd.newton_source import activate_newton_source
    ownership = claim_cuda('cuda:0', ROOT)
    activate_newton_source()
    import newton
    import newton.viewer
    import numpy as np
    import torch
    import warp as wp
    from audit_cloth_twist import crossings
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.official import make_example
    from wp_vbd.self_contact_memory import KEY, compact_history
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd.self_contact_scene import authored_full_surface, export_model

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    budget = GpuBudget('cuda:0', args.gpu_memory_gib)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cuda:0')
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    recording = json.loads((args.recording / 'recording.json').read_text())
    if (not recording['all_model_tensor_values_unchanged'] or recording['teacher_trajectory_reads']
            or recording['full_vbd_prediction_calls'] != {'construct': 0, 'step': 0}
            or recording['checkpoint_sha256'] != digest(args.checkpoint)
            or recording['self_contact_broad_phase'] != 'gpu_bvh'
            or not recording['persistent_self_contact_sides']):
        raise ValueError('Independent, accepted CUDA self-contact source required')
    config = recording['effective_model_configuration']
    stored = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    network = MixedSolver(config).to('cuda:0').eval()
    network.load_state_dict(stored['model'])
    viewer = newton.viewer.ViewerNull(num_frames=args.frames)
    example, configurations, _ = make_example(
        'cloth.example_cloth_twist', reference=False, viewer=viewer, preserve_defaults=True)
    physical_dt = example.frame_dt / 3
    capacity = recording['maximum_self_contact_rows']
    motion = recording['self_motion_budget_m']
    scene = export_model(example.model, configurations[0][1], 'cloth.example_cloth_twist',
                         newton, physical_dt, 'cuda:0', motion_budget=motion,
                         full_surface=authored_full_surface(example), broad_phase='gpu_bvh', max_rows=capacity)
    scene.metadata.update(detection_motion_budget=motion, bounded_motion_forecast_target_only=True,
                          force_aware_material_anticipation=True, compact_numerical_diagnostics=True,
                          skip_consumed_self_contact_rays=True, persistent_self_contact_sides=True,
                          self_side_history_capacity=capacity)
    solver = SelfContactExampleSolver(network, scene, physical_dt, wp, newton, example.model,
                                     example.state_0, learned=True)
    example.solver = solver
    buffers = (example.state_0, example.state_1)
    source = np.load(args.recording / 'particle_position.npy', mmap_mode='r')
    static_digest = digest(args.recording / 'static.npz')
    with np.load(args.recording / 'static.npz') as static:
        if (not np.array_equal(static['faces'], example.faces)
                or not np.array_equal(static['rest'], example.model.particle_q.numpy())
                or not np.array_equal(static['pinned'], scene.fixed_particle_ids.cpu().numpy())):
            raise ValueError('Reconstructed asset differs from source')

    def trial(saved, frames, substeps, compact):
        scene.metadata['compact_self_contact_history'] = compact
        example.state_0, example.state_1 = buffers
        for key, array in saved['native'].items():
            index, name = key.split('_', 1)
            wp.to_torch(getattr(buffers[int(index)], name)).copy_(array)
        solver.history = {k: v.to('cuda:0') for k, v in saved['history'].items()}
        if compact:
            solver.history.update(compact_history(solver.history))
        solver.steps = saved['physical_substeps']
        solver.physical_time = saved['sim_time']
        solver.previous_dt = saved['physical_dt']
        solver.last_diagnostic = None
        solver.invalidate_resident_state()
        example.sim_time = saved['sim_time']
        example.sim_substeps = substeps
        example.sim_dt = solver.dt = example.frame_dt / substeps
        clock = wp.to_torch(example.t)
        clock.copy_(saved['controller_time'])
        if substeps != 3 and float(clock[0]) < example.rot_end_time:
            clock.add_(example.sim_dt - saved['physical_dt'])
        query = solver.oracle.self_query
        if hasattr(query, 'side_orientation_holds'):
            query.side_orientation_holds.zero_()
        states, timings, diagnostic = [], [], []
        failure = None
        torch.cuda.synchronize()
        for _ in range(frames):
            start = time.perf_counter()
            try:
                example.step()
                torch.cuda.synchronize()
            except (RuntimeError, ValueError) as error:
                failure = repr(error)
                break
            timings.append(time.perf_counter() - start)
            states.append({k: wp.to_torch(getattr(example.state_0, k)).clone()
                           for k in ('particle_q', 'particle_qd')})
            diagnostic.append(solver.last_diagnostic['self_candidate_rows_by_kind'])
            budget.observe()
        summary = {'failure': failure, 'accepted_frames': len(states), 'compute_seconds': timings,
                   'terminal_candidate_rows': diagnostic[-1] if diagnostic else None,
                   'terminal_history_rows': int(solver.history[KEY].shape[1]),
                   'committed_substeps': solver.steps - saved['physical_substeps']}
        if states:
            points = states[-1]['particle_q'].cpu().numpy().astype(float)
            summary['terminal_crossings'] = crossings(points, example.faces)
        history = {**solver.history, **compact_history(solver.history)}
        return summary, states, history, clock.clone()

    rows = []
    with patch.object(newton.solvers.SolverVBD, '__init__', side_effect=AssertionError('Native solve forbidden')), \
            patch.object(newton.solvers.SolverVBD, 'step', side_effect=AssertionError('Native step forbidden')):
        for index, path in enumerate(args.states):
            saved = torch.load(path, weights_only=True, map_location='cpu')
            frame = saved['frames']
            if (any(saved[key] != recording[key] for key in
                    ('checkpoint_sha256', 'module_sha256', 'effective_model_configuration', 'self_motion_budget_m'))
                    or saved['static_sha256'] != static_digest or saved['physical_dt'] != physical_dt
                    or not np.array_equal(source[frame], saved['native']['0_particle_q'].numpy())):
                raise ValueError(f'Own-state provenance or timing mismatch in {path}')
            if index == 0:
                trial(saved, 1, 3, True)
                trial(saved, 1, 3, False)
            variants = [('dense_three', 3, False), ('compact_three', 3, True)]
            if index % 2:
                variants.reverse()
            runs = {name: trial(saved, args.frames, steps, compact) for name, steps, compact in variants}
            dense, compact = runs['dense_three'], runs['compact_three']
            same = (dense[0]['accepted_frames'] == compact[0]['accepted_frames'] == args.frames
                    and all(torch.equal(first[k], second[k]) for first, second in zip(dense[1], compact[1])
                            for k in first)
                    and dense[2].keys() == compact[2].keys()
                    and all(torch.equal(v, compact[2][k]) for k, v in dense[2].items())
                    and torch.equal(dense[3], compact[3]))
            if not same:
                raise AssertionError(f'Compact side history changed accepted state at frame {frame}')
            two = trial(saved, args.frames, 2, True)
            row = {'starting_frame': frame, 'starting_seconds': saved['sim_time'],
                   'three_step_bitwise_equivalence': same, **{k: r[0] for k, r in runs.items()},
                   'compact_two': two[0],
                   'two_step_position_rms_vs_matched_three_m': [
                       float((a['particle_q'] - b['particle_q']).square().sum(-1).mean().sqrt())
                       for a, b in zip(two[1], compact[1])]}
            rows.append(row)
            report = {'motion_budget_m': motion, 'frames_per_trial': args.frames, 'completed_trials': rows,
                      'median_compute_seconds': {
                          key: statistics.median([t for row in rows for t in row[key]['compute_seconds']])
                          for key in ('dense_three', 'compact_three', 'compact_two')
                          if any(row[key]['compute_seconds'] for row in rows)},
                      'gpu_resource_budget': budget.report(),
                      'scope': 'Independent short continuations of source model states; never a full autonomous qualification.'}
            args.report.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(row), flush=True)
    viewer.close()
    ownership.close()


if __name__ == '__main__':
    main()
