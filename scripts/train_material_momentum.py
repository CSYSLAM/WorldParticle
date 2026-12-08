"""Train on own-state 120 Hz bulk trajectories derived from native VBD."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from wp_vbd.material_momentum_readout import DT, MaterialMomentumReadout, mean, setup

HORIZON = 8
FOLDERS = (
    'franka_recovery_600hz_descend', 'franka_recovery_600hz_pinch', 'franka_recovery_600hz_lift',
    'franka_recovery_600hz_hold', 'franka_contact_lift_recovery_600hz', 'franka_transition_native_nominal',
    'franka_transition_native_soft', 'franka_transition_native_firm',
)


def read(path, *, box_type, collision_flag, with_relative_rate=False, sample_dt=DT):
    with np.load(path, allow_pickle=False) as file:
        metadata = json.loads(str(file['metadata']))
        if metadata.get('reference_final_check') != 'PASS':
            raise ValueError(f'Unqualified native trajectory {path}')
        h = float(metadata['dt'])
        stride = round(sample_dt / h)
        if abs(h - 1/600) > 1e-10 or stride < 1 or abs(stride*h-sample_dt) > 1e-10:
            raise ValueError('Model intervals must contain whole 600 Hz VBD steps')
        source = metadata['source_run']['physical_parameters']
        values = {key: torch.from_numpy(file[key]) for key in file if key.startswith('source__') and
                  not key.startswith('source__shape_source')}
        for key in ('mass', 'body_com', 'movable', 'gravity', 'joint__owners', 'mimic__pairs'):
            values[key] = torch.from_numpy(file[key])
        values['condition'] = torch.log1p(torch.tensor([
            source['tet_material'][0] / 1000, source['tet_material'][1] / 1000, source['soft_contact_mu']]))
        geometry = setup(values, box_type=box_type, collision_flag=collision_flag)
        n = len(geometry['mass'])
        jaws = geometry.pop('jaws')
        arrays = {key: torch.from_numpy(file[key]).float() for key in ('x', 'v', 'q')}
        vertices = arrays['x'][:, :n]
        center = mean(vertices, geometry)
        velocity = mean(arrays['v'][:, :n], geometry)
        frames = {
            'relative_shape': vertices - center[:, None], 'center': center, 'velocity': velocity,
            'jaw_x': arrays['x'][:, jaws], 'jaw_q': arrays['q'][:, jaws], 'jaw_v': arrays['v'][:, jaws],
        }
        if with_relative_rate:
            frames['relative_rate'] = arrays['v'][:, :n] - velocity[:, None]
    record = metadata.get('native_recovery', {})
    name = record.get('source_model_trajectory_sha256') or metadata.get('source_trajectory_sha256')
    if not name:
        raise ValueError(f'Expected source-trajectory identity for {path}')
    return geometry, frames, name, stride


def dataset(root, test, *, box_type, collision_flag, with_relative_rate=False, extra_sources=None,
            sample_dt=DT, intervals=HORIZON, native_contacts=None):
    sources = {'train': [], 'validation': [], 'test': [test]}
    for directory in FOLDERS:
        for label, selection in (('train', 'training'), ('validation', 'development')):
            sources[label].extend(sorted((root / directory).glob(f'*_{selection}_*.npz')))
    for label, paths in (extra_sources or {}).items():
        sources[label].extend(paths)
    population, records = {}, {}
    hashes = set()
    for split, paths in sources.items():
        windows, used, ignored, split_hashes = [], [], [], set()
        for path in paths:
            geometry, frames, digest, stride = read(path, box_type=box_type, collision_flag=collision_flag,
                                                    with_relative_rate=with_relative_rate, sample_dt=sample_dt)
            if digest in hashes:
                ignored.append(str(path))
                continue
            count = len(frames['center']) - intervals * stride
            if count <= 0:
                continue
            starts = torch.arange(0, count, 4)
            if not len(starts):
                continue
            indices = starts[:, None] + stride * torch.arange(intervals + 1)[None]
            selected = {key: value[indices] for key, value in frames.items()}
            if native_contacts is not None:
                selected.update(native_contacts(path, indices))
            windows.append({**selected, **{key: value.expand(len(starts), *value.shape)
                                           for key, value in geometry.items()}})
            used.append({'path': str(path), 'source_trajectory': digest, 'windows': len(starts)})
            split_hashes.add(digest)
        hashes |= split_hashes
        if not windows:
            raise ValueError(f'No independent {split} trajectories')
        population[split] = {key: torch.cat([window[key] for window in windows]) for key in windows[0]}
        records[split] = {'sources': used, 'excluded_shared_source': ignored,
                          'windows': len(population[split]['center']), 'independent_source_trajectories': len(split_hashes)}
    return population, records


def rollout(model, batch, *, anchored=False):
    center, velocity = batch['center'][:, 0], batch['velocity'][:, 0]
    position, rates, momentum = [], [], []
    for i in range(HORIZON):
        # The material COM and speed are the head's own output. Only the
        # internal deformation and the current jaw carrier are replayed.
        material = batch['relative_shape'][:, i] + center[:, None]
        previous_velocity = velocity
        center, velocity = model(center, velocity, material, batch['jaw_x'][:, i],
                                 batch['jaw_q'][:, i], batch['jaw_v'][:, i], batch, DT)
        position.append(center)
        rates.append(velocity)
        impulse = batch['mass'].sum(-1, keepdim=True) * (velocity - previous_velocity - DT * batch['gravity'])
        momentum.append(impulse)
        if anchored:
            center, velocity = batch['center'][:, i + 1], batch['velocity'][:, i + 1]
    return tuple(torch.stack(value, dim=1) for value in (position, rates, momentum))


def errors(predicted, batch, dt=DT):
    center, velocity, impulse = predicted
    target_velocity = batch['velocity']
    expected = batch['mass'].sum(-1, keepdim=True)[:, None] * (target_velocity.diff(dim=1) - dt * batch['gravity'][:, None])
    weight = 1. + 1.5 * (target_velocity[:, 1:, 2] > .02)
    pos = F.smooth_l1_loss(center / .0015, batch['center'][:, 1:] / .0015, reduction='none').mean(-1)
    rate = F.smooth_l1_loss(velocity / .06, target_velocity[:, 1:] / .06, reduction='none').mean(-1)
    impulse_loss = F.smooth_l1_loss(impulse / .004, expected / .004, reduction='none').mean(-1)
    return ((pos + .5 * rate + .25 * impulse_loss) * weight).mean()


@torch.no_grad()
def score(model, data):
    prediction = rollout(model, data)
    center, velocity, _ = prediction
    return {
        'loss': float(errors(prediction, data)),
        'final_center_mae_mm': float((center[:, -1] - data['center'][:, -1]).norm(dim=-1).mean() * 1000),
        'final_rate_mae_mps': float((velocity[:, -1] - data['velocity'][:, -1]).norm(dim=-1).mean()),
        'final_vertical_motion_mae_mm': float((center[:, -1, 2] - data['center'][:, -1, 2]).abs().mean() * 1000),
        'teacher_forced_loss': float(errors(rollout(model, data, anchored=True), data)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'outputs/panel_flow_next')
    parser.add_argument('--test', type=Path, default=ROOT / '.local/franka_v310/franka_grasp_causal_h600.npz')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--updates', type=int, default=500)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('A positive optimizer budget is required')
    from wp_vbd.gpu_ownership import claim_cuda
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import newton

    torch.set_num_threads(2)
    torch.manual_seed(2409)
    native, provenance = dataset(args.data_root, args.test, box_type=int(newton.GeoType.BOX),
                                 collision_flag=int(newton.ShapeFlags.COLLIDE_PARTICLES))
    data = {key: {k: value.to(args.device) for k, value in part.items()} for key, part in native.items()}
    head = MaterialMomentumReadout().to(args.device)
    training, validation, test = (data[key] for key in ('train', 'validation', 'test'))
    cold = {key: score(head, view) for key, view in (('validation', validation), ('test', test))}
    args.output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0015)
    best_loss, selected = float('inf'), None
    best_update = 0
    for step in range(1, args.updates + 1):
        sampling = torch.randint(len(training['center']), (56,), device=args.device)
        batch = {key: value[sampling] for key, value in training.items()}
        objective = errors(rollout(head, batch), batch)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0 or step == args.updates:
            result = score(head, validation)
            if result['loss'] < best_loss:
                best_loss = result['loss']
                best_update = step
                selected = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            print(f'update={step} training={float(objective.detach()):.6f} validation={result["loss"]:.6f}', flush=True)
    head.load_state_dict(selected)
    checkpoint = args.output / 'momentum.pt'
    torch.save({'schema': 'material_momentum_120hz_v1', 'model': selected, 'dt': DT}, checkpoint)
    report = {'phase': 'native_600hz_to_120hz', 'updates': args.updates, 'best_update': best_update,
              'parameters': sum(p.numel() for p in head.parameters()),
              'rollout_intervals': HORIZON, 'native_steps_per_interval': 5, 'source_data': provenance,
              'cold': cold, 'validation': score(head, validation), 'test': score(head, test),
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'scope': 'Own-state material center and velocity, with recorded incoming jaw and relative shape at each interval.'}
    (args.output / 'training.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ('cold', 'validation', 'test')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
