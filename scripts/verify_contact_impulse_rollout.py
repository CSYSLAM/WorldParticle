"""Close-loop rigid pilot on held-out VBD assets, with no solver in student steps."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from collect_contact_impulses import rigid_fixture, state_from_native, valid_rigid_witnesses
from wp_vbd.contact_impulse import ContactImpulse, impulse_rows, local_seed, owner_impulse, velocity_increment
from wp_vbd.data import State
from wp_vbd import math3d as so3
from wp_vbd.mixed_physics import predictor
from wp_vbd.rigid_collision import RigidContacts


def publish(wp, state, scene, native):
    position, velocity = wp.to_torch(native.body_q), wp.to_torch(native.body_qd)
    q = state.q[0, :scene.world]
    position[:, :3].copy_(state.x[0, :scene.world] - so3.rotate(q, scene.body_com[:scene.world]))
    position[:, 3:].copy_(q)
    velocity[:, :3].copy_(state.v[0, :scene.world])
    velocity[:, 3:].copy_(state.omega[0, :scene.world])


def repair_pose(scene, state, candidates, dt):
    """Two parallel positional corrections on the already offered witnesses."""
    for _ in range(2):
        rows = impulse_rows(scene, state, candidates, dt)
        overlap = (rows.depth - candidates.physical_margin - .002).clamp(0., .018)
        mobile = scene.movable[rows.owners] & (rows.weights != 0)
        active = (overlap > 0.)[..., None] & mobile
        count = overlap.new_zeros(len(state.x), scene.n).index_add(
            1, rows.owners.flatten(), active.flatten(1).to(overlap))
        degree = (count[:, rows.owners] * mobile).amax(-1).clamp_min(1.)
        local = torch.cat(((overlap / degree)[..., None], overlap.new_zeros((*overlap.shape, 2))), -1)
        shift, turn = velocity_increment(scene, state, rows, local)
        q = so3.normalize(so3.multiply(so3.exp(turn), state.q))
        state = State(state.x + shift, q, state.v, state.omega)
    return state


def rollout(wp, newton, steps, label, head=None, device='cpu', *, repair=False):
    reference = label == 'vbd'
    model, scene, solver, collision, native, _, dt = rigid_fixture(
        'test', wp, newton, 24, reference=reference, witness_padding=.025 if repair and not reference else 0.)
    contacts, control, other = collision.contacts(), model.control(), model.state()
    state = state_from_native(model, native, scene, wp)
    positions, speeds = [state.x[0, :scene.world]], [state.v[0, :scene.world]]
    initial_overlap, deepest, net_linear_error, net_angular_error = 0., 0., 0., 0.
    omitted = 0
    begin = time.perf_counter()
    for _ in range(steps):
        collision.collide(native, contacts)
        owned, count = valid_rigid_witnesses(contacts, wp)
        omitted += count
        candidates = RigidContacts.snapshot(model, owned, wp)
        depth = candidates.geometry(scene, state)[-1] - candidates.physical_margin
        if depth.numel():
            deepest = max(deepest, float(depth.max()))
            if len(positions) == 1:
                initial_overlap = deepest
        if label == 'vbd':
            native.clear_forces()
            solver.step(native, other, control, contacts, dt)
            native, other = other, native
            state = state_from_native(model, native, scene, wp)
        else:
            zero = torch.zeros_like(state.v)
            x, q = predictor(scene, state, dt, zero, zero)
            rows = impulse_rows(scene, state, candidates, dt)
            local = local_seed(rows.features, rows.mu) if head is None else head(rows.features, rows.mu)
            relative_normal_speed = rows.features[..., 1].sinh() * .1
            coming = rows.depth - dt * relative_normal_speed >= 0.
            local = local * coming[..., None]
            dp, dl = owner_impulse(scene, state, rows, local)
            net_linear_error = max(net_linear_error, float(dp.sum(dim=1).norm(dim=-1).max()))
            global_dl = dl + torch.linalg.cross(state.x, dp)
            net_angular_error = max(net_angular_error, float(global_dl.sum(dim=1).norm(dim=-1).max()))
            dv, dw = velocity_increment(scene, state, rows, local)
            q = so3.normalize(so3.multiply(so3.exp(dt * dw), q))
            x = x + dt * dv
            state = State(x, q, (x - state.x) / dt, so3.log(so3.multiply(q, so3.conjugate(state.q))) / dt)
            if repair and len(candidates.owners):
                state = repair_pose(scene, state, candidates, dt)
            if not all(bool(torch.isfinite(value).all()) for value in (state.x, state.v, state.q, state.omega)):
                raise FloatingPointError(f'{label} produced nonfinite state at step {len(positions)}')
            publish(wp, state, scene, native)
        positions.append(state.x[0, :scene.world])
        speeds.append(state.v[0, :scene.world])
    return torch.stack(positions), torch.stack(speeds), {
        'device': device, 'steps': steps, 'dt_s': dt, 'scenes': 24,
        'initial_physical_overlap_m': initial_overlap, 'maximum_physical_overlap_m': deepest,
        'invalid_witnesses_omitted': omitted,
        'maximum_net_internal_linear_impulse_error_kg_m_s': net_linear_error,
        'maximum_net_internal_angular_impulse_error_kg_m2_s': net_angular_error,
        'positional_repair': bool(repair and not reference),
        'seconds': time.perf_counter() - begin, 'native_steps': steps if label == 'vbd' else 0}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=140)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--repair', action='store_true')
    args = parser.parse_args()
    from wp_vbd.newton_source import activate_newton_source
    from wp_vbd.gpu_ownership import claim_cuda
    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import newton
    import warp as wp

    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    torch.set_num_threads(1)
    head = ContactImpulse().to(args.device).eval()
    stored = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if stored.get('schema') != 'shared_contact_impulse_v2':
        raise ValueError('Invalid shared contact impulse weights')
    head.load_state_dict(stored['model'])
    expected, expected_velocity, reference = rollout(wp, newton, args.steps, 'vbd', device=args.device)
    report = {'reference': reference}
    for key, module in (('local_seed', None), ('learned', head)):
        actual, velocity, diagnostic = rollout(wp, newton, args.steps, key, module, args.device, repair=args.repair)
        normal_error = (actual[..., 2] - expected[..., 2]).abs()
        diagnostic.update(position_rmse_m=float((actual - expected).square().sum(-1).mean().sqrt()),
                          vertical_position_mae_m=float(normal_error.mean()),
                          speed_rmse_mps=float((velocity - expected_velocity).square().sum(-1).mean().sqrt()),
                          terminal_median_height_error_m=float(normal_error[-1].median()))
        report[key] = diagnostic
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
