"""Reject a candidate's failed autonomous acquisition before full rendering.

Uses the deployment stepper already checked against the real demo. Native
states are read for the initial state and offline metrics, never feedback.
Passing this necessary prefix check does not certify the full task.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
os.environ['WP_VBD_NEWTON_ROOT'] = str(ROOT/'.local/newton_pinned_25298')
os.environ['WP_VBD_STATE_RESIDENCY'] = 'native'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def triangle_quality(position, faces, rest_cholesky, rest_area):
    """Same intrinsic stretch/area definitions as the saved-state gate."""
    import torch
    triangles = position[faces]
    edges = triangles[:, 1:]-triangles[:, :1]
    whitened = torch.linalg.solve_triangular(rest_cholesky, edges, upper=False)
    stretch = torch.linalg.eigvalsh(whitened@whitened.transpose(-1, -2)).clamp_min(0).sqrt()
    area = torch.linalg.cross(edges[:, 0], edges[:, 1]).norm(dim=-1)/rest_area
    return stretch.amax(), area.amin()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'reference', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--steps', type=int, default=360)
    p.add_argument('--require-shape', action='store_true',
                   help='Also stop on the fixed gate\'s1.6stretch/.25area limits')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    if a.steps < 180:
        p.error('Cover at least one second of acquisition')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda(a.device, ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import hashlib
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init(); wp.set_device(a.device)
    if a.device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbid(*args, **kwargs):
        raise AssertionError('No native dynamics in prefix validation')
    for cls in (newton.solvers.SolverVBD, newton.solvers.SolverFeatherstone):
        cls.__init__ = forbid
        cls.step = forbid
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(configure(saved['model_config'], 'assembly')).to(a.device).eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)
    env = ClothReferenceWindow(a.reference, model, wp, newton, a.device)
    if a.steps >= len(env.arrays['physical_time']):
        raise ValueError('Prefix exceeds authored controls')
    calls = [0]
    hook = model.protected_response.hierarchy.register_forward_hook(lambda *args: calls.__setitem__(0, calls[0]+1))
    rows = []; tracking_failed = False; shape_failed = False
    maximum_stretch = 1.; minimum_area = 1.
    try:
        env.reset(0)
        if a.require_shape:
            faces = torch.as_tensor(env.e.model.tri_indices.numpy(), device=a.device, dtype=torch.long)
            reference = torch.as_tensor(env.e.material_rest, device=a.device, dtype=torch.float64)[faces]
            edges = reference[:, 1:]-reference[:, :1]
            rest_cholesky = torch.linalg.cholesky(edges@edges.transpose(-1, -2))
            rest_area = torch.linalg.cross(edges[:, 0], edges[:, 1]).norm(dim=-1)
        with torch.no_grad():
            for i in range(a.steps):
                state, _ = env.inference_step()
                target = env.target(env.index)
                own = float(env.corner_tool_distance(state)[0])
                native = float(env.corner_tool_distance(target)[0])
                lift = float(target.x[0, env.e.corner_id, 2]-env.scene.rest_x[env.e.corner_id, 2])
                eligible = native <= .05 and lift >= .05
                tracking_failed = tracking_failed or eligible and own > .05
                row = dict(interval=i+1, time_s=(i+1)/180, distance_m=own,
                    native_distance_m=native, native_lift_m=lift, eligible=eligible)
                if a.require_shape:
                    stretch, area = triangle_quality(state.x[0, :env.e.model.particle_count],
                        faces, rest_cholesky, rest_area)
                    maximum_stretch = max(maximum_stretch, float(stretch))
                    minimum_area = min(minimum_area, float(area))
                    shape_failed = maximum_stretch > 1.6 or minimum_area < .25
                    row.update(maximum_principal_stretch=float(stretch), minimum_triangle_area_ratio=float(area))
                rows.append(row)
                if (i+1) % 30 == 0 or tracking_failed or shape_failed:
                    print(json.dumps(dict(**row, actual_substeps=env.runtime.steps,
                        encoder_calls=calls[0])), flush=True)
                if tracking_failed or shape_failed:
                    break
        env.assert_reference_unchanged()
    finally:
        hook.remove()
    eligible = [row['distance_m'] for row in rows if row['eligible']]
    tracking = bool(eligible) and not tracking_failed and len(rows) == a.steps
    budget = env.runtime.steps == len(rows) and calls[0] == env.runtime.steps
    with a.checkpoint.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    status = ('PREFIX_PASS_PENDING_FULL_TASK' if budget else 'FAIL_NOMINAL_BUDGET') if tracking else 'FAIL_TRACKING'
    if shape_failed:
        status = 'FAIL_SHAPE'
    report = dict(status=status,
        checkpoint_sha256=sha, requested_intervals=a.steps, completed_intervals=len(rows),
        actual_substeps=env.runtime.steps, encoder_calls=calls[0], nominal_budget_respected=budget,
        eligible_intervals=len(eligible), maximum_eligible_tool_distance_m=max(eligible) if eligible else None,
        shape_guard_enabled=a.require_shape,
        maximum_principal_stretch=maximum_stretch if a.require_shape else None,
        minimum_triangle_area_ratio=minimum_area if a.require_shape else None,
        native_solver_calls=0, optimizer_updates=0, scope=__doc__, samples=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'samples'}, indent=2))
    return 0 if tracking and budget and not shape_failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
