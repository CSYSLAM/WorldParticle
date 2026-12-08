"""Train the coupled load-bearing stack response on native VBD windows."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn.functional import smooth_l1_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from train_passive_volume_support import DT, HORIZON
from wp_vbd import math3d as so3
from wp_vbd.coupled_stack_support import CoupledStackSupport, stack_chart
from wp_vbd.data import State
from wp_vbd.newton_source import activate_newton_source
from wp_vbd.passive_volume_support import support_chart


@torch.no_grad()
def windows(path, wp, newton):
    from wp_vbd.surface_joint_data import load_piper_tape

    proof = json.loads(path.read_text())
    report = json.loads((Path(proof['recording']) / 'run.json').read_text())
    if abs(report['physical_dt'] - DT) > 1e-12:
        raise ValueError('The VBD tape must contain 120 Hz endpoints')
    scene, states = load_piper_tape(path, wp, newton, allow_supported_recovery=True)
    model = scene.geometry_oracle.source_model
    n = model.particle_count
    material = report['physical_parameters']
    charts = []
    for i in range(len(states['x'])):
        start = State(*(states[key][i:i + 1] for key in ('x', 'q', 'v', 'omega')))
        chart = None
        if float(start.v[:, :n].norm(dim=-1).amax()) <= .12:
            contacts = scene.geometry_oracle.query(start)
            top = support_chart(scene, start, contacts)
            if top is not None:
                chart = stack_chart(scene, start, contacts, top)
        charts.append(chart)
    ids = [i for i in range(0, len(charts) - HORIZON, 3) if charts[i] is not None and all(
        chart is not None and chart.top[3] == charts[i].top[3] for chart in charts[i:i + HORIZON])]
    if not ids:
        raise ValueError(f'No continuous grounded stack found in {path}')
    row = torch.tensor(ids)
    times = row[:, None] + torch.arange(HORIZON + 1)
    owners = torch.stack([charts[i].top[3] for i in ids])
    fraction = scene.mass[:n].sum() / (scene.mass[:n].sum() + scene.mass[owners])
    fields = dict(x=states['x'][times, :n], v=states['v'][times, :n], body=states['x'][times, owners[:, None]],
                  q=states['q'][times, owners[:, None]], body_v=states['v'][times, owners[:, None]],
                  omega=states['omega'][times, owners[:, None]], soft_fraction=fraction)
    for j, key in enumerate(('ground', 'normal', 'foot', 'cap', 'cap_normal'), 1):
        fields[key] = torch.stack([charts[i][j] for i in ids])
    mass = scene.mass[:n].float()
    inputs = dict(weight=mass / mass.sum(), radius=wp.to_torch(model.particle_radius), gravity=scene.gravity.reshape(3),
                  material=torch.log1p(torch.tensor([material['material_mu'] / 1000., material['material_lambda'] / 1000.,
                                                     material['friction']])))
    rest = scene.rest_x[:n].float()
    inputs['rest'] = rest - (rest * inputs['weight'][:, None]).sum(0)
    fields.update({key: value.expand(len(ids), *value.shape) for key, value in inputs.items()})
    return {key: value.float() for key, value in fields.items()}


def evaluate(head, batch, *, footprint_weight=0.):
    keys = ('x', 'v', 'body', 'q', 'body_v', 'omega')
    current = tuple(batch[k][:, 0] for k in keys)
    fields = ('weight', 'radius', 'gravity', 'material', 'soft_fraction', 'ground', 'normal', 'foot', 'cap', 'cap_normal')
    predicted = []
    for _ in range(HORIZON):
        output = head(*current, *(batch[key] for key in fields), DT, rest=batch['rest'])
        predicted.append(output)
        current = output[:6]
    x, v, body, q, body_v, omega, impulse = (torch.stack(values, 1) for values in zip(*predicted))
    target = {key: batch[key][:, 1:] for key in keys}
    weight = batch['weight'][:, None, :, None]
    soft_rate = (batch['v'] * weight).sum(2)
    gravity_step = DT * batch['gravity'][:, None]
    soft_fraction = batch['soft_fraction'][:, None, None]
    inner = soft_fraction * (soft_rate.diff(dim=1) - gravity_step)
    outer = inner + (1. - soft_fraction) * (batch['body_v'].diff(dim=1) - gravity_step)
    normal = batch['normal'][:, None, None]
    reference = torch.stack((inner, outer), 2)
    impulse_error = ((reference - impulse) * normal).sum(-1)
    vector = so3.log(so3.multiply(q, so3.conjugate(target['q'])))
    loss = (smooth_l1_loss(x / .001, target['x'] / .001) + smooth_l1_loss(body / .001, target['body'] / .001) +
            .2 * smooth_l1_loss(v / .03, target['v'] / .03) + .2 * smooth_l1_loss(body_v / .03, target['body_v'] / .03) +
            .1 * smooth_l1_loss(vector / .02, torch.zeros_like(vector)) + .1 * smooth_l1_loss(omega / .15, target['omega'] / .15) +
            .2 * smooth_l1_loss(impulse_error / .01, torch.zeros_like(impulse_error)))
    center_error = ((x[:, -1] - target['x'][:, -1]) * weight[:, 0]).sum(1)
    terms = dict(soft_center_mae_mm=1000 * center_error.norm(dim=-1).mean(),
                 rigid_center_mae_mm=1000 * (body[:, -1] - target['body'][:, -1]).norm(dim=-1).mean(),
                 normal_specific_impulse_mae_m_s=impulse_error.abs().mean())
    if footprint_weight:
        local = so3.rotate(so3.conjugate(q)[:, :, None], x - body[:, :, None])
        native_local = so3.rotate(so3.conjugate(target['q'])[:, :, None],
                                  target['x'] - target['body'][:, :, None])
        footprint = local[..., :2].abs().amax(dim=(-1, -2))
        native_footprint = native_local[..., :2].abs().amax(dim=(-1, -2))
        loss = loss + footprint_weight * smooth_l1_loss(footprint / .001, native_footprint / .001)
        terms['footprint_radius_mae_mm'] = 1000 * (footprint - native_footprint).abs().mean()
    return loss, terms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--held', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--shape-relaxation', action='store_true',
                        help='Learn rest-shape recovery from the supported material endpoints')
    parser.add_argument('--shape-only-footprint-weight', type=float, default=0.,
                        help='Fit only the shape branch using a native footprint-radius objective')
    parser.add_argument('--initial', type=Path, help='Warm-start from a compatible learned stack checkpoint')
    args = parser.parse_args()
    if args.updates < 1 or len({p.resolve() for p in (args.train, args.validation, args.held)}) != 3:
        parser.error('Use positive updates and three separate trajectory proofs')
    footprint_weight = args.shape_only_footprint_weight
    if not 0. <= footprint_weight <= 10. or (footprint_weight and not (args.shape_relaxation and args.initial)):
        parser.error('Footprint fitting requires an initial shape-enabled model and a weight in [0, 10]')
    activate_newton_source()
    import newton
    import warp as wp

    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    torch.set_num_threads(2)
    torch.manual_seed(61203)
    train, dev, held = (windows(path, wp, newton) for path in (args.train, args.validation, args.held))
    model = CoupledStackSupport(shape_relaxation=args.shape_relaxation)
    if args.initial:
        saved = torch.load(args.initial, map_location='cpu', weights_only=True)
        if saved.get('schema') != CoupledStackSupport.schema:
            parser.error('Use a compatible initial stack checkpoint')
        missing, unexpected = model.load_state_dict(saved['model'], strict=False)
        expected = {key for key in model.state_dict() if key.startswith('shape_recovery.')}
        if unexpected or (missing and set(missing) != expected):
            parser.error('Only the new shape recovery branch can be initialized')
    if footprint_weight:
        if missing:
            parser.error('The initial checkpoint needs a trained shape-recovery branch')
        model.response.requires_grad_(False)
    trained = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(trained, lr=.001)
    args.output.mkdir(parents=True, exist_ok=False)
    best, record = float('inf'), []

    @torch.no_grad()
    def score(batch):
        loss, terms = evaluate(model, batch, footprint_weight=footprint_weight)
        return dict(loss=float(loss), **{key: float(value) for key, value in terms.items()})

    held_initial = score(held)
    for step in range(args.updates + 1):
        if step:
            indices = torch.randint(len(train['x']), (16,))
            examples = {key: value[indices] for key, value in train.items()}
            loss, _ = evaluate(model, examples, footprint_weight=footprint_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, 1., error_if_nonfinite=True)
            optimizer.step()
        if step % 20 and step != args.updates:
            continue
        row = dict(step=step, **score(dev))
        record.append(row)
        print(json.dumps(row), flush=True)
        if row['loss'] < best:
            best, selected = row['loss'], step
            torch.save(dict(schema=CoupledStackSupport.schema, model=model.state_dict(), step=step,
                            shape_relaxation=args.shape_relaxation),
                       args.output / 'support.pt')
    model.load_state_dict(torch.load(args.output / 'support.pt', weights_only=True)['model'])
    if footprint_weight and any(not torch.equal(value, saved['model'][f'response.{name}'])
                                for name, value in model.response.state_dict().items()):
        raise AssertionError('Shape fitting changed the contact response')
    result = dict(status='COMPLETE', selected_update=selected, validation=record, held_initial=held_initial,
                  held=score(held), windows=[len(data['x']) for data in (train, dev, held)],
                  shape_relaxation=args.shape_relaxation, initial=str(args.initial.resolve()) if args.initial else None,
                  shape_only_footprint_weight=footprint_weight,
                  trajectory_proofs=[str(path.resolve()) for path in (args.train, args.validation, args.held)],
                  scope='Own-state eight-step stack rollouts with an incoming frozen contact chart per window.')
    (args.output / 'training.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
