"""Screen autonomous cloth candidates from a committed, already held state."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=180)
    p.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    a = p.parse_args()
    if a.steps < 1 or a.output.exists():
        p.error('Use a positive step count and a new report path')

    source = json.loads((a.prefix / 'run.json').read_text())
    audit = json.loads((a.reference / 'continuation_audit.json').read_text())
    if (source['mode'] != 'shared_network_inference' or source['status'] != 'COMPLETE'
            or source['adaptive_retries'] or any(source['forbidden_solver_calls'].values())
            or source['teacher_trajectory_reads']):
        raise ValueError('A completed autonomous prefix is required')
    if audit['status'] != 'PASS' or audit['phase'] != 'held':
        raise ValueError('An audited held reference matching the committed endpoint is required')

    os.environ.setdefault('WP_VBD_NEWTON_ROOT', str(ROOT / '.local/newton_pinned_25298'))
    os.environ['WP_VBD_STATE_RESIDENCY'] = 'native'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from wp_vbd.gpu_ownership import claim_cuda
    from wp_vbd.newton_source import activate_newton_source, newton_revision

    ownership = claim_cuda(a.device, ROOT)
    activate_newton_source()
    if newton_revision() != source['newton_source']['revision']:
        raise ValueError('Use the Newton revision recorded by the prefix')
    import numpy as np
    import torch
    import warp as wp
    import newton
    from audit_cloth_twist import crossings
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow, IntrinsicClothShape
    from wp_vbd.cloth_drape_metrics import drape_metrics
    from wp_vbd.inference_policy import configure
    from wp_vbd.mixed_solver import MixedSolver

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.set_device(a.device)
    if a.device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    weights = torch.load(a.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    network = MixedSolver(configure(dict(weights['model_config']), 'assembly')).to(a.device).eval()
    network.load_state_dict(weights['model'], strict=True)
    if not source['terminal_velocity_enabled']:
        network.terminal_velocity = None

    def forbid(*args, **kwargs):
        raise AssertionError('Held screening cannot call a native dynamics solver')

    for solver in (newton.solvers.SolverVBD, newton.solvers.SolverFeatherstone):
        solver.__init__ = solver.step = forbid

    saved = torch.load(a.prefix / 'final_runtime_state.pt', map_location='cpu', weights_only=True)
    episode = ClothReferenceWindow(
        a.reference, network, wp, newton, a.device,
        persistent_self_sides=source['persistent_self_contact_sides'],
        local_self_contact_guard=source['local_self_contact_guard'],
    )
    time_start = float(saved['physical_time'])
    if (abs(time_start - episode.run['source_start_time_s']) > 1e-9
            or source['physical_parameters'] != episode.run['physical_parameters']
            or a.steps >= len(episode.arrays['physical_time'])):
        raise ValueError('Held rollout must match the prefix time, material and available controls')
    with np.load(a.prefix / 'trajectory.npz') as prefix:
        for key in ('particle_position', 'particle_velocity', 'body_pose', 'body_velocity', 'motor_target'):
            if not np.array_equal(prefix[key][-1], episode.arrays[key][0]):
                raise ValueError('Mismatched held initial ' + key)
        if not np.array_equal(prefix['particle_material_rest'], episode.arrays['particle_material_rest']):
            raise ValueError('Mismatched material rest')

    from wp_vbd.temporal_dynamics import KEYS
    if not KEYS <= saved['history'].keys():
        raise ValueError('The committed temporal history is missing')
    episode.run['solver_configuration'] = source['solver_configuration']
    episode.initial_history = saved['history']
    initial = episode.reset(0)
    state_roundoff = {}
    for name, expected in saved['state'].items():
        error = float((expected - getattr(initial, name).cpu()).abs().max())
        if error > 1e-10:
            raise ValueError(f'Held runtime state differs in {name} by {error:.3g}')
        state_roundoff[name] = error
    episode.runtime.physical_time = time_start
    episode.runtime.previous_dt = source['physical_dt']
    shape = IntrinsicClothShape(episode)
    faces = episode.arrays['faces']
    rest = episode.authored_initial_particles
    corner = episode.e.corner_id
    samples = []
    failure = None
    with torch.no_grad():
        for step in range(1, a.steps + 1):
            state, _ = episode.inference_step()
            points = state.x[0, :len(rest)].cpu().numpy()
            stretch, area = shape.values(state)
            metrics = drape_metrics(rest, points, faces, corner)
            metrics.update(time_s=episode.runtime.physical_time,
                tool_gap_m=float(episode.corner_tool_distance(state)[0]),
                crossing_depth_m=crossings(points, faces)[1],
                maximum_stretch=float(stretch.max()), minimum_area_ratio=float(area.min()))
            samples.append(metrics)
            if step % 30 == 0:
                print(step, json.dumps(metrics), flush=True)
            if (metrics['crossing_depth_m'] > .002 or metrics['tool_gap_m'] > .05
                    or metrics['maximum_stretch'] > 1.6 or metrics['minimum_area_ratio'] < .25):
                failure = dict(step=step, **metrics)
                break

    episode.assert_reference_unchanged()
    report = dict(checkpoint=str(a.checkpoint), prefix=str(a.prefix), reference=str(a.reference),
        passed=failure is None, first_geometry_failure=failure,
        frames_checked=len(samples), physical_seconds=float(samples[-1]['time_s'] - time_start),
        maximum_crossing_depth_m=max(row['crossing_depth_m'] for row in samples),
        maximum_tool_gap_m=max(row['tool_gap_m'] for row in samples),
        maximum_stretch=max(row['maximum_stretch'] for row in samples),
        minimum_area_ratio=min(row['minimum_area_ratio'] for row in samples),
        final_panel=samples[-1], native_dynamics_calls=0, samples=samples,
        runtime_initial_state_maximum_roundoff=state_roundoff,
        scope='Warm screening with the committed native buffers and history, fresh runtime caches, and authored controls. Full initial-asset inference still requires its own audit.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
