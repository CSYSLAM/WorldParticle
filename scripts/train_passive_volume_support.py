"""Fit a passive volume contact response from sealed native VBD trajectories."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn.functional import smooth_l1_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wp_vbd.data import State
from wp_vbd.newton_source import activate_newton_source
from wp_vbd.passive_volume_support import PassiveVolumeSupport, support_chart

DT = 1 / 120
HORIZON = 8


@torch.no_grad()
def windows(path, wp, newton):
    from wp_vbd.surface_joint_data import load_piper_tape

    proof = json.loads(path.read_text())
    report = json.loads((Path(proof['recording']) / 'run.json').read_text())
    if abs(report['physical_dt'] - DT) > 1e-12:
        raise ValueError('Native support labels require 120 Hz endpoints')
    scene, states = load_piper_tape(path, wp, newton)
    model = scene.geometry_oracle.source_model
    n = model.particle_count
    mass = scene.mass[:n].float()
    material = report['physical_parameters']
    inputs = dict(weight=mass / mass.sum(), radius=wp.to_torch(model.particle_radius).float(),
                  gravity=scene.gravity.reshape(3).float(), condition=torch.log1p(torch.tensor([
                      material['material_mu'] / 1000., material['material_lambda'] / 1000., material['friction']])))
    charts = [None] * len(states['x'])
    for i in range(len(charts)):
        start = State(*(states[key][i:i + 1] for key in ('x', 'q', 'v', 'omega')))
        charts[i] = support_chart(scene, start, scene.geometry_oracle.query(start))
    valid = [i for i in range(0, len(charts) - HORIZON, 3) if all(
        chart is not None for chart in charts[i:i + HORIZON])]
    if not valid:
        raise ValueError(f'No uninterrupted clear-jaw support windows in {path}')
    indices = torch.tensor(valid)[:, None] + torch.arange(HORIZON + 1)[None]
    fields = dict(x=states['x'][indices, :n].float(), v=states['v'][indices, :n].float(),
                  **{key: value.expand(len(valid), *value.shape) for key, value in inputs.items()})
    for j, key in enumerate(('plane', 'normal', 'surface_rate')):
        fields[key] = torch.stack([torch.stack([chart[j] for chart in charts[i:i + HORIZON]])
                                   for i in valid]).float()
    return fields


def rollout(head, batch):
    x, v = batch['x'][:, 0], batch['v'][:, 0]
    positions, speeds, impulse = [], [], []
    weight = batch['weight'][..., None]
    for i in range(HORIZON):
        previous = v
        x, v = head(x, v, *(batch[key] for key in ('weight', 'radius', 'gravity', 'condition')),
                    *(batch[key][:, i] for key in ('plane', 'normal', 'surface_rate')), DT)
        impulse.append(((v - previous) * weight).sum(1) - DT * batch['gravity'])
        positions.append(x)
        speeds.append(v)
    return tuple(torch.stack(value, 1) for value in (positions, speeds, impulse))


def metrics(prediction, batch):
    x, v, impulse = prediction
    target_x, target_v = batch['x'][:, 1:], batch['v'][:, 1:]
    weight = batch['weight'][:, None, :, None]
    position_error = x - target_x
    center_error = (position_error * weight).sum(2)
    shape_error = position_error - center_error[:, :, None]
    target_impulse = (batch['v'].diff(dim=1) * weight).sum(2) - DT * batch['gravity'][:, None]
    loss = (smooth_l1_loss(center_error / .0008, torch.zeros_like(center_error)) +
            smooth_l1_loss(shape_error / .0006, torch.zeros_like(shape_error)) +
            .35 * smooth_l1_loss(v / .04, target_v / .04) +
            .4 * smooth_l1_loss(impulse / .04, target_impulse / .04))
    return loss, dict(center_mae_mm=1000 * center_error[:, -1].norm(dim=-1).mean(),
                      deformation_mae_mm=1000 * shape_error[:, -1].norm(dim=-1).mean(),
                      specific_impulse_mae_m_s=(impulse-target_impulse).norm(dim=-1).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=100)
    args = parser.parse_args()
    if args.updates < 1 or args.train.resolve() == args.validation.resolve():
        parser.error('Use positive updates and separate trajectory proofs')
    activate_newton_source()
    import newton
    import warp as wp

    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    torch.set_num_threads(2)
    torch.manual_seed(61202)
    train, validation = (windows(path, wp, newton) for path in (args.train, args.validation))
    head = PassiveVolumeSupport()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    args.output.mkdir(parents=True, exist_ok=False)
    best = float('inf')
    record = []
    for step in range(args.updates + 1):
        if step:
            ids = torch.randint(len(train['x']), (16,))
            batch = {key: value[ids] for key, value in train.items()}
            loss, _ = metrics(rollout(head, batch), batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        if step % 20 and step != args.updates:
            continue
        with torch.no_grad():
            dev, values = metrics(rollout(head, validation), validation)
        row = dict(step=step, loss=float(dev), **{k: float(v) for k, v in values.items()})
        record.append(row)
        print(json.dumps(row), flush=True)
        if float(dev) < best:
            best, selected = float(dev), step
            torch.save(dict(schema='passive_volume_support_v1', model=head.state_dict(), step=step),
                       args.output / 'support.pt')
    result = dict(status='COMPLETE', selected_update=selected, validation=record,
                  train_windows=len(train['x']), validation_windows=len(validation['x']),
                  train=str(args.train.resolve()), validation_source=str(args.validation.resolve()),
                  scope='Clear-jaw passive support only. Momentum differences represent net specific contact impulse.')
    (args.output / 'training.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
