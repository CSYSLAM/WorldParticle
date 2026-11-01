"""Inspect the full authored 100-world URDF boundary without a VBD solver."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape', type=Path, default=ROOT / '.local/official_substeps_v1/basic.example_basic_urdf')
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/packed_world_v32/boundary_inventory.json')
    args = parser.parse_args()
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.general_joint_scene import export_model
    from wp_vbd.reference_tape import read_tape
    torch.set_num_threads(1); wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    target = args.report
    if target.exists(): raise FileExistsError(target)
    tape = args.tape
    manifest = json.loads((tape / 'manifest.json').read_text())
    assert manifest['status'] == 'PHYSICAL_SUBSTEP_TRACE_READY' and manifest['source_sha'] == '25298aea1691e060c86f95e8d2b773c898c006d3'
    example, solvers, _ = make_example('basic.example_basic_urdf', reference=False, preserve_defaults=True)
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in boundary inspection')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    asset = example.model; static_path = tape / manifest['static']['path']
    assert hashlib.sha256(static_path.read_bytes()).hexdigest() == manifest['static']['sha256']
    verified = []
    with np.load(static_path, allow_pickle=False) as static:
        for field in ('body_world', 'gravity', 'body_flags', 'body_mass', 'body_inv_mass', 'body_inertia', 'body_inv_inertia', 'body_com', 'joint_type', 'joint_parent', 'joint_child', 'joint_X_p', 'joint_X_c', 'joint_axis', 'joint_armature', 'joint_friction', 'shape_world'):
            assert np.array_equal(getattr(asset, field).numpy(), static['solver0__model__' + field]), field
            verified.append(field)
    worlds = asset.body_world.numpy(); gravity = asset.gravity.numpy()
    assert asset.body_count == 1300 and example.world_count == 100 and gravity.shape == (101, 3)
    assert np.array_equal(np.unique(worlds), np.arange(100))
    qd_starts = asset.joint_qd_start.numpy(); types = asset.joint_type.numpy()
    free_dofs = np.concatenate([np.arange(qd_starts[j], qd_starts[j + 1]) for j in np.where(types == int(newton.JointType.FREE))[0]])
    last = None; free_effort = 0.; calls = 0
    for values, timing in read_tape(tape):
        assert timing['dt'] == example.sim_dt
        assert np.isfinite(values['output__body_q']).all() and np.isfinite(values['output__body_qd']).all()
        free_effort = max(free_effort, float(np.abs(values['control__joint_f'][free_dofs]).max()))
        last = values; calls += 1
    assert calls == manifest['physical_vbd_calls'] and free_effort == 0
    example.state_0.body_q.assign(last['output__body_q']); example.state_0.body_qd.assign(last['output__body_qd'])
    source_check = 'PASS'; source_error = None
    try: example.test_final()
    except Exception as error: source_check = 'FAIL'; source_error = str(error)
    roots = np.arange(example.world_count) * (asset.body_count // example.world_count)
    heights = last['output__body_q'][roots, 2]
    velocity_max = float(np.abs(last['output__body_qd']).max())
    try: export_model(asset, solvers[0][1], 'basic.example_basic_urdf', newton, example.sim_dt, 'cpu')
    except ValueError as error: rejection = str(error)
    else: raise AssertionError('The current single-world adapter must reject packed gravity')
    assert rejection == 'Packed multi-world state is not implemented'
    result = {'status': 'PACKED_WORLD_BOUNDARY_CONFIRMED', 'demo': 'basic.example_basic_urdf', 'source_manifest_sha256': hashlib.sha256((tape / 'manifest.json').read_bytes()).hexdigest(), 'default_world_count': example.world_count, 'body_count': asset.body_count, 'body_counts_per_world': np.bincount(worlds).tolist(), 'gravity_table_shape': list(gravity.shape), 'gravity_unique_vectors': np.unique(gravity, axis=0).tolist(), 'body_world_range': [int(worlds.min()), int(worlds.max())], 'global_ground_shape_world': -1, 'source_reference_substeps': calls, 'source_physical_seconds': calls * example.sim_dt, 'source_native_final_check_replayed': source_check, 'source_native_final_check_error': source_error, 'source_final_root_height_range_m': [float(heights.min()), float(heights.max())], 'source_final_maximum_absolute_velocity_component': velocity_max, 'source_maximum_free_joint_effort': free_effort, 'verified_static_fields': verified, 'current_adapter_rejection': rejection, 'required_next_contract': 'Gather gravity per body_world including the global -1 slot; preserve native collision-world filtering and reject runtime ownership mutation. Validate all 100 authored worlds, never substitute a single-world run for that acceptance.', 'new_training_admissions': 0, 'full_vbd_constructor_calls': 0, 'full_vbd_step_calls': 0, 'reference_reads_in_this_offline_inspection': 1, 'scope': 'Offline boundary/source inspection only. No URDF model prediction or training is claimed; current 19/51 coverage is unchanged.'}
    target.parent.mkdir(parents=True, exist_ok=True); target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'source_physical_seconds', 'source_native_final_check_replayed', 'source_final_root_height_range_m', 'source_final_maximum_absolute_velocity_component', 'current_adapter_rejection')}, indent=2))


if __name__ == '__main__':
    main()
