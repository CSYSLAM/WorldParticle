"""Fit one reciprocal impulse head on grouped rigid and soft VBD contact rows."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from wp_vbd.contact_impulse import ContactImpulse, local_seed

ROLES = ('ground_rigid', 'rigid_rigid', 'finger_soft', 'table_soft')
SPLITS = ('train', 'validation', 'test')


def read(paths, use_momentum=False):
    keys = ('features', 'mu', 'target', 'world_scale', 'vertical', 'role', 'group', 'step')
    combined = {split: [] for split in SPLITS}
    for path in paths:
        with np.load(path, allow_pickle=False) as source:
            for split in SPLITS:
                if f'{split}_features' not in source:
                    continue
                data = {key: torch.from_numpy(source[f'{split}_{key}']) for key in keys}
                data = {key: value.float() if value.is_floating_point() else value for key, value in data.items()}
                data['momentum_load'] = torch.zeros_like(data['mu'])
                data['row_weight'] = torch.ones_like(data['mu'])
                soft = data['role'] >= 2
                if use_momentum and bool(soft.any()):
                    raw = lambda name: source[f'{split}_material_{name}']
                    step_size = raw('dt')
                    clip = raw('clip')
                    impulse = raw('delta_p')
                    observable = source[f'{split}_observable_material_impulse']
                    offsets = np.r_[0, np.bincount(clip).cumsum()]
                    material_groups = data['group'][soft].numpy()
                    row = offsets[material_groups] + data['step'][soft].numpy()
                    if not np.array_equal(clip[row], material_groups):
                        raise ValueError('Momentum labels must describe the same native material interval')
                    data['momentum_load'][soft] = torch.from_numpy((impulse[row, 2] / step_size[row]).astype(np.float32))
                    discrepancy = np.linalg.norm(impulse - observable, axis=-1) / step_size
                    data['row_weight'][soft] = torch.from_numpy((1. / (1. + discrepancy[row] / .7)).astype(np.float32))
                if combined[split]:
                    data['group'] += max(int(part['group'].max()) for part in combined[split]) + 1
                combined[split].append(data)
    if any(not parts for parts in combined.values()):
        raise ValueError('Training, validation and test populations are all required')
    return {split: {key: torch.cat([data[key] for data in parts]) for key in parts[0]}
            for split, parts in combined.items()}


def row_loss(prediction, reference):
    def lift(x):
        return torch.asinh(x / .025)
    error = F.smooth_l1_loss(lift(prediction), lift(reference), reduction='none')
    return (error[:, 0] + error[:, 1:].mean(-1)) * torch.where(reference[:, 0] > 1e-7, 1.5, 1.)


def vertical_weights(data):
    return data['vertical'] * (data['world_scale'] * 120. / data['features'][:, 10])[:, None]


def combined_load(values, data):
    groups, inverse = torch.unique(torch.stack((data['group'], data['step'], data['role']), -1),
                                   dim=0, return_inverse=True)
    # dt * final force is the training label. Dividing by the same dt
    # makes the load-transfer diagnostic directly interpretable in N.
    force = (values * vertical_weights(data)).sum(-1)
    return groups[:, -1], force.new_zeros(len(groups)).index_add(0, inverse, force)


def load_groups(data, use_momentum=False):
    selected = torch.where(data['role'] >= 2)[0]
    keys = ('group', 'step') if use_momentum else ('group', 'step', 'role')
    spec = torch.stack([data[key][selected] for key in keys], -1)
    _, labels = spec.unique(dim=0, return_inverse=True)
    order = labels.argsort()
    counts = labels.bincount().tolist()
    return list(selected[order].split(counts))


def load_loss(head, data, groups, indices, use_momentum=False):
    chosen = [groups[i] for i in indices]
    rows = torch.cat(chosen)
    data = {key: value[rows] for key, value in data.items()}
    predicted = head(data['features'], data['mu'])
    force = vertical_weights(data)
    length = torch.as_tensor([len(membership) for membership in chosen], device=rows.device)
    group = torch.arange(len(chosen), device=rows.device).repeat_interleave(length, output_size=len(rows))
    actual = predicted.new_zeros(len(chosen)).index_add(0, group, (predicted * force).sum(-1))
    if use_momentum:
        reference = data['momentum_load'][length.cumsum(0) - length]
    else:
        reference = actual.new_zeros(actual.shape).index_add(0, group, (data['target'] * force).sum(-1))
    scale = .75 + .35 * reference.abs()
    return F.smooth_l1_loss((actual - reference) / scale, torch.zeros_like(actual))


@torch.no_grad()
def momentum_metrics(data, prediction):
    use = data['role'] >= 2
    key = torch.stack((data['group'][use], data['step'][use]), -1)
    grouping, group = torch.unique(key, dim=0, return_inverse=True)
    values = (prediction[use] * vertical_weights(data)[use]).sum(-1)
    expected = data['momentum_load'][use]
    total = values.new_zeros(len(grouping)).index_add(0, group, values)
    known = values.new_zeros(len(grouping)).index_add(0, group, expected) / group.bincount().clamp_min(1)
    return {'native_intervals': len(grouping), 'vertical_net_force_mae_n': float((total - known).abs().mean()),
            'vertical_net_force_bias_n': float((total - known).mean())}


@torch.no_grad()
def evaluate(data, prediction):
    reference = data['target']
    role = data['role']
    roles, true_load = combined_load(reference, data)
    _, predicted_load = combined_load(prediction, data)
    result = {}
    error = prediction - reference
    for label, name in enumerate(ROLES):
        included = role == label
        if not bool(included.any()):
            continue
        active = included & (reference[:, 0] > 1e-7)
        load_rows = roles == label
        result[name] = {
            'rows': int(included.sum()), 'active_rows': int(active.sum()),
            'loss': float(row_loss(prediction[included], reference[included]).mean()),
            'normal_delta_v_mae_mps_loaded': float(error[active, 0].abs().mean()) if bool(active.any()) else None,
            'tangent_delta_v_mae_mps_loaded': float(error[active, 1:].norm(dim=-1).mean()) if bool(active.any()) else None,
            'aggregate_vertical_load_mae_n': float((predicted_load - true_load)[load_rows].abs().mean()),
            'aggregate_vertical_load_mean_native_n': float(true_load[load_rows].mean()),
            'aggregate_vertical_load_mean_predicted_n': float(predicted_load[load_rows].mean()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=1600)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--momentum-supervision', action='store_true',
                        help='Supervise the total force on soft material from its measured momentum change')
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('At least one training update is required')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda(args.device, ROOT)
    torch.set_num_threads(1)
    torch.manual_seed(73)
    data = {split: {key: value.to(args.device) for key, value in batch.items()}
            for split, batch in read(args.data, args.momentum_supervision).items()}
    training, valid, test = (data[split] for split in SPLITS)
    training_groups, valid_groups = (load_groups(batch, args.momentum_supervision) for batch in (training, valid))
    if not training_groups or not valid_groups:
        raise ValueError('Training and validation require complete material-support frames')
    # Fixed, evenly spaced validation frames are independent of optimizer
    # minibatches and contain all candidate rows for the selected role.
    validation_indices = np.linspace(0, len(valid_groups) - 1, min(72, len(valid_groups)), dtype=int)
    buckets = [torch.where(training['role'] == i)[0] for i in range(len(ROLES))]
    buckets = [bucket for bucket in buckets if len(bucket)]
    valid_buckets = [valid['role'] == i for i in range(len(ROLES)) if bool((valid['role'] == i).any())]
    if not buckets or not valid_buckets:
        raise ValueError('Training and validation require active contact families')
    head = ContactImpulse().to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=.00025)
    args.output.mkdir(parents=True, exist_ok=True)
    best, finest, history = float('inf'), None, []
    for step in range(1, args.updates + 1):
        sample = torch.cat([bucket[torch.randint(len(bucket), (128,), device=bucket.device)] for bucket in buckets])
        prediction = head(training['features'][sample], training['mu'][sample])
        indices = torch.randint(len(training_groups), (12,)).tolist()
        error = row_loss(prediction, training['target'][sample])
        objective = (error * training['row_weight'][sample]).mean()
        objective = objective + .35 * load_loss(head, training, training_groups, indices, args.momentum_supervision)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 3., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 50 == 0 or step == args.updates:
            with torch.no_grad():
                errors = row_loss(head(valid['features'], valid['mu']), valid['target']) * valid['row_weight']
                score = float(torch.stack([errors[selection].mean() for selection in valid_buckets]).mean()
                              + .35 * load_loss(head, valid, valid_groups, validation_indices, args.momentum_supervision))
            history.append({'update': step, 'training_sample_loss': float(objective.detach()), 'validation_loss': score})
            if score < best:
                best = score
                finest = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            if step % 200 == 0 or step == args.updates:
                print(f'update={step} validation_loss={score:.6f}', flush=True)
    head.load_state_dict(finest)
    with torch.no_grad():
        prediction = head(test['features'], test['mu'])
        prior = local_seed(test['features'], test['mu'])
        result = {'updates': args.updates, 'parameters': sum(p.numel() for p in head.parameters()), 'history': history,
                  'validation_best': best, 'data': [str(path) for path in args.data],
                  'test': evaluate(test, prediction),
                  'test_analytic_seed': evaluate(test, prior),
                  'test_zero': evaluate(test, torch.zeros_like(test['target'])),
                  'scope': 'Force observable evaluated at the last VBD iterate times dt. Metrics compare contact responses from a given incoming state.'}
        if args.momentum_supervision:
            result['test_material_momentum'] = momentum_metrics(test, prediction)
            result['test_material_momentum_analytic_seed'] = momentum_metrics(test, prior)
            result['test_material_momentum_zero'] = momentum_metrics(test, torch.zeros_like(prediction))
    torch.save({'schema': 'shared_contact_impulse_v2', 'model': finest}, args.output / 'impulse.pt')
    (args.output / 'training.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['test'], indent=2), flush=True)


if __name__ == '__main__':
    main()
