"""Learn tangential mobility from analytic labels on disjoint native VBD rollouts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from wp_vbd.newton_source import activate_newton_source

activate_newton_source()
import newton
import torch
import warp as wp

from collect_contact_impulses import rigid_fixture, state_from_native, valid_rigid_witnesses
from wp_vbd import math3d as so3
from wp_vbd.rigid_collision import RigidContacts, supports
from wp_vbd.rigid_tangent_readout import RigidTangentReadout, tangent_inputs


@torch.no_grad()
def observe(split, groups, steps):
    model, scene, solver, pipeline, start, _, dt = rigid_fixture(split, wp, newton, groups)
    output, control, contacts = model.state(), model.control(), pipeline.contacts()
    samples = []
    for _ in range(steps):
        start.clear_forces()
        pipeline.collide(start, contacts)
        state = state_from_native(model, start, scene, wp)
        owned, _ = valid_rigid_witnesses(contacts, wp)
        packet = RigidContacts.snapshot(model, owned, wp)
        owners = packet.owners
        if len(owners):
            lever = packet.points + packet.offsets - scene.body_com[owners]
            inverse_mass = torch.where(scene.movable[owners], scene.mass[owners].clamp_min(1e-30).reciprocal(), 0.)
            normal = packet.normal[None, :, None].expand(-1, -1, 2, -1)
            local_normal = so3.rotate(so3.conjugate(state.q[:, owners]), normal)
            inputs, mass, trace = tangent_inputs(scene.inverse_inertia[owners], inverse_mass, lever, local_normal)
            _, rho = supports(scene, state, packet, dt)
            expected = (rho * dt**2).clamp_min(1e-30).reciprocal()
            keep = (rho > 0) & (trace > 1e-12)
            sample = torch.cat((inputs.double(), mass.expand_as(trace)[..., None], trace[..., None], expected[..., None]), -1)
            samples.append(sample[keep].float())
        solver.step(start, output, control, contacts, dt)
        start, output = output, start
    if not samples:
        raise ValueError(f'No native contact rows observed in {split}')
    return torch.cat(samples)


def relative_error(data, head):
    inputs, mass, trace, expected = data[:, :7], data[:, 7], data[:, 8], data[:, 9]
    ratio = inputs[:, 0] if head is None else head(inputs)
    return (mass + trace * ratio - expected) / expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--groups', type=int, nargs=3, default=(40, 16, 24))
    parser.add_argument('--native-steps', type=int, default=165)
    parser.add_argument('--updates', type=int, default=800)
    args = parser.parse_args()
    if min(*args.groups, args.native_steps, args.updates) < 1:
        parser.error('Positive group, step and update counts required')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(3212)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    splits = {}
    for name, groups in zip(('train', 'validation', 'test'), args.groups, strict=True):
        splits[name] = observe(name, groups, args.native_steps)
        print(f'{name}: {len(splits[name])} rows from {groups} independent native scenes', flush=True)
    train, validation, test = splits.values()
    head = RigidTangentReadout()
    opt = torch.optim.AdamW(head.parameters(), lr=.003)
    best = float('inf')
    history = []
    for update in range(1, args.updates + 1):
        batch = train[torch.randint(len(train), (512,))]
        loss = relative_error(batch, head).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if update % 50 == 0 or update == args.updates:
            with torch.no_grad():
                score = float(relative_error(validation, head).square().mean().sqrt())
                history.append(dict(update=update, validation_relative_rmse=score))
            if score < best:
                best = score
                selected = {key: value.detach().clone() for key, value in head.state_dict().items()}
    head.load_state_dict(selected)
    result = {'scope': 'Analytic effective-mass labels on native VBD contact witnesses. No held official asset was used for fitting.',
              'rows': {key: len(value) for key, value in splits.items()},
              'native_groups': dict(zip(splits, args.groups, strict=True)),
              'native_steps_per_group': args.native_steps, 'parameters': sum(p.numel() for p in head.parameters()),
              'history': history}
    with torch.no_grad():
        for name, model in (('isotropic_prior', None), ('learned', head)):
            error = relative_error(test, model).abs()
            result[name] = dict(relative_rmse=float(error.square().mean().sqrt()),
                                median_relative_error=float(error.median()), p95_relative_error=float(error.quantile(.95)))
    (args.output / 'training.json').write_text(json.dumps(result, indent=2) + '\n')
    torch.save({'schema': 'rigid_tangent_readout_v1', 'model': selected}, args.output/'tangent.pt')
    print(json.dumps({k: v for k, v in result.items() if k != 'history'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
