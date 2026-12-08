"""Train closed-loop local deformation on the same 120 Hz VBD material intervals."""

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

from train_material_momentum import HORIZON, dataset
from wp_vbd.material_momentum_readout import DT, MaterialMomentumReadout, local_frame, surface_gaps
from wp_vbd.material_strain_readout import MaterialStrainReadout, build_topology, gradient


def rollout(head, bulk, batch, topology):
    center, speed = batch['center'][:, 0], batch['velocity'][:, 0]
    shape, rate = batch['relative_shape'][:, 0], batch['relative_rate'][:, 0]
    x, v, drift = [], [], []
    for step in range(HORIZON):
        jaws = tuple(batch[key][:, step] for key in ('jaw_x', 'jaw_q', 'jaw_v'))
        position = shape + center[:, None]
        contact = local_frame(jaws[0]), *surface_gaps(position, *jaws[:2], batch)
        next_center, next_speed = bulk(center, speed, position, *jaws, batch, DT, contact=contact)
        shape, rate = head(shape, rate, center, *jaws, batch, topology, contact=contact)
        center, speed = next_center, next_speed
        x.append(shape)
        v.append(rate)
        drift.append(center)
    return tuple(torch.stack(value, dim=1) for value in (x, v, drift))


def loss(prediction, batch, topology, *, volume_defect_slack=.12, peak_stretch_weight=0.):
    shape, rate, center = prediction
    target_shape, target_rate = (batch[key][:, 1:] for key in ('relative_shape', 'relative_rate'))
    args = (topology['tetrahedra'], topology['tet_inverse'])
    jacobian = gradient(shape, *args)
    expected = gradient(target_shape, *args)
    volume = torch.linalg.det(jacobian)
    reference_volume = torch.linalg.det(expected)
    strain = jacobian.transpose(-1, -2) @ jacobian
    reference_strain = expected.transpose(-1, -2) @ expected
    position_error = F.smooth_l1_loss((shape - target_shape) / .0012, torch.zeros_like(shape))
    rate_error = F.smooth_l1_loss((rate - target_rate) / .07, torch.zeros_like(rate))
    strain_error = F.smooth_l1_loss(strain / .2, reference_strain / .2)
    volume_error = F.smooth_l1_loss(volume / .12, reference_volume / .12, reduction='none')
    defect = ((reference_volume - volume - volume_defect_slack).clamp_min(0.) / .12).square()
    worst = defect.topk(max(1, defect.shape[-1] // 12), dim=-1).values.mean()
    collapse = (.48 - volume).clamp_min(0.).square().mean() * 20.
    bulk = F.smooth_l1_loss(center / .003, batch['center'][:, 1:] / .003)
    total = position_error + .35 * rate_error + .25 * strain_error + .25 * volume_error.mean() + .12 * worst + collapse + .15 * bulk
    if peak_stretch_weight:
        stretch = torch.linalg.eigvalsh(strain)[..., -1].clamp_min(1e-12).sqrt()
        target_stretch = torch.linalg.eigvalsh(reference_strain)[..., -1].clamp_min(1e-12).sqrt()
        excess = ((stretch - target_stretch - .01).clamp_min(0.) / .10).square()
        peak = excess.topk(max(1, excess.shape[-1] // 12), dim=-1).values.mean()
        total = total + peak_stretch_weight * peak
    return total


@torch.no_grad()
def score(head, bulk, data, topology):
    scores = []
    for i in range(0, len(data['center']), 48):
        part = {key: value[i:i+48] for key, value in data.items()}
        x, v, c = rollout(head, bulk, part, topology)
        predicted = gradient(x, topology['tetrahedra'], topology['tet_inverse'])
        native = gradient(part['relative_shape'][:, 1:], topology['tetrahedra'], topology['tet_inverse'])
        j, target_j = torch.linalg.det(predicted), torch.linalg.det(native)
        scores.append((len(x), {
            'loss': float(loss((x, v, c), part, topology)),
            'terminal_local_vertex_mae_mm': float((x[:, -1] - part['relative_shape'][:, -1]).norm(dim=-1).mean() * 1000),
            'terminal_local_speed_mae_mps': float((v[:, -1] - part['relative_rate'][:, -1]).norm(dim=-1).mean()),
            'volume_ratio_mae': float((j - target_j).abs().mean()),
            'volume_ratio_minimum': float(j.min()),
            'fraction_of_elements_below_half_volume': float((j < .5).float().mean()),
            'terminal_center_mae_mm': float((c[:, -1] - part['center'][:, -1]).norm(dim=-1).mean() * 1000),
        }))
    total = sum(n for n, _ in scores)
    return {key: (min(values[key] for _, values in scores) if key == 'volume_ratio_minimum'
                  else sum(n * values[key] for n, values in scores) / total) for key in scores[0][1]}


def read_topology(path, device):
    with np.load(path, allow_pickle=False) as source:
        tets = torch.from_numpy(source['tets']).to(device).long()
        inverse = torch.from_numpy(source['tet_Dm']).to(device)
        rest = torch.from_numpy(source['source__particle_q']).to(device)
        mass = torch.from_numpy(source['source__particle_mass']).float().to(device)
    return build_topology(rest, tets, inverse, {'mass': mass, 'weights': mass / mass.sum()})


def validate_topology(provenance, topology):
    expected_tets = topology['tetrahedra'].cpu().numpy()
    expected_inverse = topology['tet_inverse'].cpu().numpy()
    for split in provenance.values():
        for source in split['sources']:
            with np.load(source['path'], allow_pickle=False) as stored:
                if (not np.array_equal(stored['tets'], expected_tets)
                        or not np.array_equal(stored['tet_Dm'].astype(np.float32), expected_inverse)):
                    raise ValueError('Training clips must share the exact material topology and inverse rest gradients')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bulk', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'outputs/panel_flow_next')
    parser.add_argument('--test', type=Path, default=ROOT / '.local/franka_v310/franka_grasp_causal_h600.npz')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--updates', type=int, default=400)
    parser.add_argument('--initialize', type=Path, help='Train from an existing compatible strain readout')
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('A positive optimizer budget is required')
    from wp_vbd.gpu_ownership import claim_cuda
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import newton

    torch.set_num_threads(2)
    torch.manual_seed(2811)
    root = args.data_root / 'franka_local_strain_recovery'
    additional = {'train': [], 'validation': []}
    if (root / 'collection.json').exists():
        report = json.loads((root / 'collection.json').read_text())
        # Individual continuations have immutable source seals. Use this
        # completed subset even while the collection is writing more clips.
        for row in report['scenes']:
            path = Path(row['path']).resolve()
            if path.parent != root.resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f'Native recovery data changed after qualification: {path}')
            label = {'training': 'train', 'development': 'validation'}[row['split']]
            additional[label].append(path)
    files, provenance = dataset(args.data_root, args.test, box_type=int(newton.GeoType.BOX),
                                collision_flag=int(newton.ShapeFlags.COLLIDE_PARTICLES),
                                extra_sources=additional, with_relative_rate=True)
    topology = read_topology(args.test, args.device)
    validate_topology(provenance, topology)
    data = {key: {k: value.to(args.device) for k, value in part.items()} for key, part in files.items()}
    training, validation, test = (data[key] for key in ('train', 'validation', 'test'))
    store = torch.load(args.bulk, map_location='cpu', weights_only=True)
    if store['schema'] != 'material_momentum_120hz_v1':
        raise ValueError('Use the 120 Hz bulk momentum checkpoint')
    bulk = MaterialMomentumReadout(carrier_correction=store.get('carrier_correction', False)).to(args.device).eval()
    bulk.load_state_dict(store['model'])
    bulk.requires_grad_(False)
    head = MaterialStrainReadout().to(args.device)
    bulk_sha = hashlib.sha256(args.bulk.read_bytes()).hexdigest()
    if args.initialize:
        initial = torch.load(args.initialize, map_location='cpu', weights_only=True)
        if initial.get('schema') != 'material_strain_120hz_v1' or initial.get('bulk_sha256') != bulk_sha:
            raise ValueError('Initialization requires strain weights with the same bulk readout')
        head.load_state_dict(initial['model'])
    cold = {name: score(head, bulk, view, topology) for name, view in (('validation', validation), ('test', test))}
    args.output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.00025 if args.initialize else .001)
    best = cold['validation']['loss']
    selected = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    best_step = 0
    for step in range(1, args.updates + 1):
        ids = torch.randint(len(training['center']), (28,), device=args.device)
        batch = {key: value[ids] for key, value in training.items()}
        objective = loss(rollout(head, bulk, batch, topology), batch, topology)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 25 == 0 or step == args.updates:
            result = score(head, bulk, validation, topology)
            if result['loss'] < best:
                best = result['loss']
                best_step = step
                selected = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            print(f'update={step} training={float(objective.detach()):.6f} validation={result["loss"]:.6f}', flush=True)
    head.load_state_dict(selected)
    checkpoint = args.output / 'strain.pt'
    torch.save({'schema': 'material_strain_120hz_v1', 'model': selected, 'dt': DT,
                'bulk_sha256': bulk_sha}, checkpoint)
    report = {'parameters': sum(p.numel() for p in head.parameters()), 'updates': args.updates,
              'best_update': best_step, 'rollout_intervals': HORIZON, 'native_steps_per_interval': 5,
              'sources': provenance, 'cold': cold, 'test': score(head, bulk, test, topology),
              'initial_checkpoint': str(args.initialize) if args.initialize else None,
              'validation': score(head, bulk, validation, topology), 'bulk_sha256': bulk_sha,
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'scope': 'Own-state material vertices, velocity and bulk, conditioned on recorded incoming robot states only.'}
    (args.output / 'training.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ('cold', 'validation', 'test')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
