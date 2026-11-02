"""Compare complete sphere-tree and chunked snapshots and actual inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--device',default='cpu')
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    import numpy as np
    import scipy
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.self_contact_query import SelfContactQuery
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, external_inputs
    from wp_vbd.mixed_contact_data import apply_pin_input
    from wp_vbd.general_joint_data import set_controls
    torch.set_num_threads(1)
    torch.manual_seed(62)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    examples = [make_example(name, reference=False, preserve_defaults=True)
                for name in ('cloth.example_cloth_bending', 'cloth.example_cloth_hanging')]
    builder = newton.ModelBuilder()
    for position in ((0., 0., .6), (.03, .02, .63)):
        builder.add_cloth_grid(pos=position, rot=wp.quat_identity(), vel=(0., 0., 0.), dim_x=2, dim_y=2,
                               cell_x=.1, cell_y=.1, mass=.01, tri_ke=50., tri_ka=50., tri_kd=5., edge_ke=10., edge_kd=10.)
    layers = builder.finalize(device=args.device)
    c = examples[0][1][0][1]
    fixtures = [('two_layers', layers, {**c, 'particle_self_contact_margin': .05, 'particle_self_contact_gap': .05})]
    fixtures += [(example.__class__.__module__, example.model, configs[0][1]) for example, configs, _ in examples]
    path = ROOT/'.local/cloth_self_contact_v60/bending_authored.npz'
    scene, states = load_reference(path, wp, newton,args.device)
    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD forbidden during spatial query verification')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    results = []
    for name, asset, configuration in fixtures:
        slow = SelfContactQuery(asset, configuration, motion_budget=.01,device=args.device)
        fast = SelfContactQuery(asset, configuration, motion_budget=.01, broad_phase='kdtree',device=args.device)
        initial = torch.from_numpy(asset.particle_q.numpy().astype(float)).to(args.device)
        cases = [('initial', initial), ('small_deformation', initial+torch.randn_like(initial)*1e-4)]
        if asset.particle_count < 100:
            cases.append(('large_common_translation', initial+initial.new_tensor([1e6, -1e6, 2e6])))
        for phase, position in cases:
            if args.device.startswith('cuda'):torch.cuda.synchronize()
            begin = time.perf_counter()
            a = slow.snapshot(position)
            if args.device.startswith('cuda'):torch.cuda.synchronize()
            slow_time = time.perf_counter()-begin
            begin = time.perf_counter()
            b = fast.snapshot(position)
            if args.device.startswith('cuda'):torch.cuda.synchronize()
            fast_time = time.perf_counter()-begin
            for x, y in zip(a.pairs, b.pairs):
                assert torch.equal(x, y), (name, phase, 'candidate ordering changed')
            for key in ('normal', 'margin', 'kind'):
                assert torch.equal(getattr(a.contacts, key), getattr(b.contacts, key)), key
            for key in ('owners', 'weights'):
                assert torch.equal(getattr(a.contacts.ports, key), getattr(b.contacts.ports, key)), key
            for x, y in zip(a.geometry, b.geometry):
                for key in ('distance', 'normal', 'separating_axis', 'separation_lower_bound'):
                    assert torch.equal(getattr(x, key), getattr(y, key)), key
            candidate = position+position.new_tensor([.0001, 0., 0.])
            assert torch.equal(a.path_feasible(candidate), b.path_feasible(candidate))
            results.append({'asset': name, 'particles': asset.particle_count, 'phase': phase,
                            'candidate_VF_EE': list(map(len, a.pairs)),
                            'chunked_seconds': slow_time, 'sphere_tree_seconds': fast_time,
                            'all_ordered_geometry_and_ports_bitexact': True})
    try:
        SelfContactQuery(layers, fixtures[0][2], motion_budget=.01, broad_phase='kdtree', max_rows=1,device=args.device).snapshot(
            torch.from_numpy(layers.particle_q.numpy().astype(float)).to(args.device))
    except ValueError:
        pass
    else:
        raise AssertionError('Spatial prefilter silently exceeded candidate capacity')
    checkpoint = ROOT/'checkpoints/shared_particle_self_v60/shared_strict.pt'
    stored = torch.load(checkpoint, weights_only=True, map_location=args.device)
    model = MixedSolver(stored['config']['model']).to(args.device).eval()
    model.load_state_dict(stored['model'])
    index = 950
    set_controls(scene, states, index)
    current = apply_pin_input(scene, select(states, slice(index, index+1)), states, index)
    source = scene.geometry_oracle.source_model
    outputs = []
    candidate_reference=None
    for method in ('chunked', 'chunked', 'kdtree'):
        scene.metadata['self_contact_broad_phase'] = method
        oracle = SelfContactCollisionOracle(source, scene, wp, newton)
        scene.geometry_oracle = oracle
        scene.candidates = oracle.query(current)
        scene.candidate_kind = scene.candidates.relation_kind
        c=scene.candidates
        candidate_values=[c.owners,c.material,c.damping,c.mu,c.normal,c.physical_margin,
                          c.soft.ports.owners,c.soft.ports.weights,c.soft.ports.local_points]
        if candidate_reference is None:candidate_reference=[value.clone() for value in candidate_values]
        else:assert all(torch.equal(a,b) for a,b in zip(candidate_reference,candidate_values))
        with torch.no_grad():
            output, diagnostic = model(scene, current, scene.metadata['dt'], **external_inputs(states, slice(index, index+1)))
        assert bool(diagnostic['accepted'].all())
        outputs.append(output)
    errors={key:[float((getattr(outputs[0],key)-getattr(value,key)).abs().max()) for value in outputs[1:]] for key in ('x','q','v','omega')}
    print('baseline repeat and spatial prediction errors',json.dumps(errors),flush=True)
    for key in ('x', 'q', 'v', 'omega'):
        assert all(torch.equal(getattr(outputs[0], key), getattr(value,key)) for value in outputs[1:]),key
    assert all(all(torch.equal(value,other.history[key]) for key,value in outputs[0].history.items()) for other in outputs[1:])
    result = {'status': 'PASS', 'device': args.device, 'scipy_version': scipy.__version__, 'cases': results,
              'actual_shared29_prediction_state_velocity_and_history_bitexact': True,
              'deterministic_same_path_repeat_and_spatial_prediction_max_errors':errors,
              'loaded_prediction_demo': scene.metadata['official_demo'], 'loaded_prediction_index': index,
              'capacity_overflow_rejected': True, 'no_neural_weight_changes': True,
              'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'implementation_sha256': {name: hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest()
                                        for name in ('self_contact_spatial.py', 'self_contact_query.py')},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Exact ordered F64 AABB candidate/port/path results on tested assets, including original 2145-particle cloth, deformation and large common translations. Tree encloses full boxes, not only primitives. One actual shared prediction agrees bitexact. Query timings are concurrent-host observations, not isolated full-step speed or realtime certification.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
