"""Check loaded gripper geometry throughout the final recorded hold, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-report', type=Path, required=True); parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
    from wp_vbd.soft_surface_ports import native_state
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    report = json.loads(args.native_report.read_text())
    assert report['status'] == 'INFERENCE_EXECUTED' and report['original_test_final'] == 'PASS'
    assert report['full_vbd_prediction_calls'] == report['teacher_trajectory_reads'] == 0
    assert all(value is None for value in report['applied_parameters'].values()), 'Rebuild explicit material overrides before reviewing other configurations'
    example, solvers, _ = make_example(report['demo'], reference=False, preserve_defaults=True)
    def forbidden(*unused, **kwargs): raise AssertionError('Geometry-only offline hold review')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    scene = export_model(example.model, solvers[0][1], report['demo'], newton, example.sim_dt, 'cpu')
    oracle = SurfaceJointCollisionOracle(example.model, scene, wp, newton)
    with np.load(args.native_report.with_suffix('.npz'), allow_pickle=False) as archive:
        steps = archive['physical_substep']; particles = archive['particle_position']; pose = archive['body_pose']
    assert steps[-1] == report['physical_substeps'] == 7200
    n = example.model.particle_count
    weight = float(example.model.particle_mass.numpy().sum()*abs(float(example.model.gravity.numpy()[0, 2])))
    selected = np.unique(np.rint(np.linspace(max(0, len(steps)-1-round(1./example.sim_dt)), len(steps)-1, 11)).astype(int))
    results = []
    for index in selected:
        example.state_0.particle_q.assign(particles[index]); example.state_0.body_q.assign(pose[index])
        state, _, _ = native_state(example.model, example.state_0, wp)
        candidates = oracle.query(state); soft = candidates.soft
        depth = soft.geometry(state, scene.body_com)[-1][0]
        gripper = (soft.ports.owners[:, 0] >= n) & (soft.ports.owners[:, 0] < n+example.model.body_count)
        load = candidates.soft_material.stiffness*depth.clamp_min(0)*gripper
        loaded = load > 0
        vertical_tangent = (1-soft.normal[:, 2].square()).clamp_min(0).sqrt()
        capacity = float((load*(soft.normal[:, 2].abs()+candidates.soft_material.friction*vertical_tangent)).sum())
        results.append({'physical_substep':int(steps[index]), 'physical_seconds':float(steps[index]*example.sim_dt),
                        'loaded_gripper_rows':int(loaded.sum()),
                        'loaded_feature_rows':{str(size):int((loaded & (soft.feature_size == size)).sum()) for size in (1, 2, 3)},
                        'normal_load_sum_N':float(load.sum()), 'vertical_contact_capacity_upper_bound_N':capacity,
                        'capacity_over_mesh_weight':capacity/max(weight, 1e-30)})
    checks = {'loaded_gripper_contact_at_all_eleven_hold_snapshots':all(row['loaded_gripper_rows'] > 0 for row in results),
              'contact_capacity_exceeds_weight_at_all_snapshots':all(row['vertical_contact_capacity_upper_bound_N'] >= weight for row in results)}
    result = {'status':'RECORDED_HOLD_GEOMETRY_PASS' if all(checks.values()) else 'RECORDED_HOLD_GEOMETRY_REVIEW_REQUIRED',
              'demo':report['demo'], 'checkpoint_sha256':report['checkpoint_sha256'], 'checks':checks,
              'mesh_particle_count':n, 'mesh_weight_N':weight, 'results':results,
              'offline_geometry_queries':oracle.queries, 'offline_reference_reads':0,
              'full_vbd_prediction_calls':0, 'new_optimizer_updates':0, 'new_training_admissions':0,
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'native_report_sha256':hashlib.sha256(args.native_report.read_bytes()).hexdigest(),
              'scope':'Independent geometry/material reconstruction at eleven points in the last second. Confirms actual positive normal gripper loads and sufficient friction capacity, not exact reconstructed tangent forces, complete force balance or continuous contact at every unobserved time.'}
    args.report.parent.mkdir(parents=True, exist_ok=True); args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
