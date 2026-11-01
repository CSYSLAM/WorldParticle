"""Replay a real lift failure with and without the metric's acceptance edges.

The old recording contains native FP32 positions only. Velocities are
reconstructed explicitly; this is a regression countercase, not an exact
restart of the original autonomous trajectory.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_contact_scene import export_model
    from wp_vbd.mixed_contact_runtime import MixedContactExampleSolver
    from wp_vbd import math3d as so3, mixed_contact_system as physics
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init(); wp.set_device(args.device)
    if args.device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    checkpoint = ROOT/'checkpoints/shared_contact_transport_v35/architecture_probe.pt'
    recording = ROOT/'reports/contact_anticipation_v35/native_mixed_300.npz'
    stored = torch.load(checkpoint, weights_only=True, map_location=args.device)
    network = MixedSolver(copy.deepcopy(stored['config']['model'])).to(args.device).eval()
    network.load_state_dict(stored['model'])
    example, configurations, _ = make_example('vbd.example_vbd_soft_rigid_contact', reference=False, preserve_defaults=True)
    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD forbidden in partition regression')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    with np.load(recording, allow_pickle=False) as trace:
        particle = trace['particle_position'][-2:].copy()
        body = trace['body_pose'][-2:].copy()
        step = int(trace['physical_substep'][-1])
    assert step == 625
    dt = example.sim_dt
    particle_velocity = (particle[-1]-particle[-2])/dt
    body_velocity = np.zeros((len(body[-1]), 6), np.float32)
    body_velocity[:, :3] = (body[-1, :, :3]-body[-2, :, :3])/dt
    q = torch.from_numpy(body[..., 3:].astype(np.float64))
    body_velocity[:, 3:] = (so3.log(so3.multiply(q[-1], so3.conjugate(q[-2])))/dt).numpy()
    original = physics.acceptance_groups
    results = []
    try:
        for preserve_metric_edges in (False, True):
            cuts = []
            def grouping(scene, candidates, depth, travel, *, labels=False, metric_active=None):
                result = original(scene, candidates, depth, travel, labels=True,
                                  metric_active=metric_active if preserve_metric_edges else None)
                if metric_active is not None:
                    split = result[candidates.owners[:, 0]] != result[candidates.owners[:, 1]]
                    mobile_pair = scene.movable[candidates.owners].all(-1)
                    cuts.append(int((split & metric_active[0] & mobile_pair).sum()))
                if labels:
                    return result
                return [torch.where(result == key)[0] for key in torch.unique(result).tolist()
                        if bool(scene.movable[result == key].any())]
            physics.acceptance_groups = grouping
            scene = export_model(example.model, configurations[0][1], 'vbd.example_vbd_soft_rigid_contact', newton, dt, args.device)
            solver = MixedContactExampleSolver(network, scene, dt, wp, newton, example.model)
            example.solver = solver
            for state in (example.state_0, example.state_1):
                state.particle_q.assign(particle[-1]); state.particle_qd.assign(particle_velocity)
                state.body_q.assign(body[-1]); state.body_qd.assign(body_velocity)
            solver.history = {'pin_x_prev': torch.as_tensor(particle[-1][scene.fixed_particle_ids.cpu().numpy()], device=args.device, dtype=torch.float64)[None].clone(),
                              'pin_initialized': torch.ones(1, device=args.device, dtype=torch.bool)}
            solver.steps = step
            example.frame = step//example.sim_substeps; example.sim_time = step*dt
            error = None
            try:
                example.step()
            except (ValueError, RuntimeError) as failure:
                error = str(failure)
            passed = error is None
            assert passed == preserve_metric_edges, (preserve_metric_edges, error)
            assert cuts and (max(cuts) == 0 if preserve_metric_edges else max(cuts) > 0)
            results.append({'preserve_metric_acceptance_edges': preserve_metric_edges,
                            'accepted_complete_frame': passed, 'accepted_substeps': solver.steps-step,
                            'maximum_split_metric_rows': max(cuts), 'failure': error})
    finally:
        physics.acceptance_groups = original
    result = {'status': 'PASS', 'device': args.device, 'cases': results,
              'fixture_origin': 'Native autonomous failure at substep 625; velocities reconstructed from FP32 positions. Both variants receive identical finite reconstructed state and authored next-frame pin commands.',
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'recording_sha256': hashlib.sha256(recording.read_bytes()).hexdigest(),
              'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'full_vbd_prediction_calls': 0, 'teacher_trajectory_reads': 0,
              'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'A real full-asset countercase for cutting inverse-metric couplings during selection. This is not an exact trajectory restart or complete autonomous mixed acceptance.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: result[key] for key in ('status', 'device', 'cases')}, indent=2))


if __name__ == '__main__':
    main()
