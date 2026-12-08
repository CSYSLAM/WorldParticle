"""Fit local shell and rigid-payload support from qualified native trajectories."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from wp_vbd.data import State
from wp_vbd.shell_payload_support import ShellPayloadSupport, witness_features
from wp_vbd.shell_payload_transport import ShellPayloadStrainTransport


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load(report, radius, first_time, *, coupled=False, payload_transport=False, strain_conditioned=False):
    quality = json.loads(report.read_text())
    recording = Path(quality['recording'])
    run_path, tape_path = recording / 'run.json', recording / 'trajectory.npz'
    run = json.loads(run_path.read_text())
    if (quality['status'] != 'PASS' or run['status'] != 'COMPLETE'
            or run['mode'] not in ('offline_vbd_reference', 'continuous_pure_vbd_continuation')
            or not quality['native_dynamics_calls'] or quality['teacher_reads']
            or quality['run_sha256'] != digest(run_path) or quality['trajectory_sha256'] != digest(tape_path)):
        raise ValueError(f'Independent replay and current quality audit required for {recording}')

    with np.load(tape_path, allow_pickle=False) as tape:
        params = run['physical_parameters']
        owner = params['payload_body_id']
        time = tape['physical_time'] + run.get('source_start_time_s', 0.)
        points = torch.from_numpy(tape['particle_position']).double()
        speed = torch.from_numpy(tape['particle_velocity']).double()
        material_rest = torch.from_numpy(tape['particle_rest']).double() if strain_conditioned else None
        faces = torch.from_numpy(tape['faces']).long()
        pose = torch.from_numpy(tape['body_pose'][:, owner]).double()
        twist = torch.from_numpy(tape['body_velocity'][:, owner]).double()
    n = points.shape[1]
    identity = points.new_tensor([0., 0., 0., 1.])
    up = points.new_tensor([0., 0., 1.])
    half = points.new_tensor(params['payload_size_m']) / 2.
    state = State(torch.cat((points, pose[:, None, :3]), 1),
                  torch.cat((identity.expand(len(points), n, -1), pose[:, None, 3:]), 1),
                  torch.cat((speed, twist[:, None, :3]), 1),
                  torch.cat((torch.zeros_like(speed), twist[:, None, 3:]), 1))
    scene = SimpleNamespace(triangles=faces, pinned_shell_box=(n, torch.zeros_like(up), identity, half, up),
                            pinned_shell_box_allowance=radius / 2., rest_x=material_rest)

    values = []
    for rate in (60, 120):
        ends = np.searchsorted(time, time + 1. / rate - 1e-8)
        starts = np.flatnonzero((time >= first_time) & (ends < len(time)))
        starts = starts[np.abs(time[ends[starts]] - time[starts] - 1. / rate) < 1e-7]
        for start in torch.from_numpy(starts).split(32):
            end = torch.from_numpy(ends)[start]
            def features(indices, *, with_patch=False):
                sample = State(*(getattr(state, key)[indices] for key in ('x', 'q', 'v', 'omega')))
                return witness_features(scene, sample, 1. / rate, with_patch=with_patch,
                                        with_strain=strain_conditioned)
            source, b = features(start, with_patch=coupled), features(end)
            if coupled:
                a, weight = source
            else:
                a = source
            valid = a[-1] & b[-1]
            current = a[:2] + a[3:7]
            target = (b[3], b[4], b[5], b[1])
            if coupled:
                transport = rate * (weight * ((state.x[end] - state.x[start]) @ up)).sum(-1)
                target = (*target, transport)
            if payload_transport:
                transport = rate * ((state.x[end, n] - state.x[start, n]) @ up)
                target = (*target, transport)
            if bool(valid.any()):
                values.append(tuple(t[valid] for t in (*current, *target)))
    if not values:
        raise ValueError(f'No supported native spans in {recording}')
    joined = tuple(torch.cat(rows) for rows in zip(*values, strict=True))
    if not all(bool(torch.isfinite(column).all()) for column in joined):
        raise ValueError(f'Nonfinite native observation in {recording}')
    return joined, dict(recording=str(recording), audit=str(report.resolve()), audit_sha256=digest(report),
                        recording_sha256=quality['trajectory_sha256'], examples=len(joined[0]),
                        revision=run['newton_source']['revision'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-audit', action='append', required=True, type=Path)
    parser.add_argument('--development-audit', action='append', required=True, type=Path)
    parser.add_argument('--radius-m', required=True, type=float)
    parser.add_argument('--first-time-s', required=True, type=float)
    parser.add_argument('--epochs', default=30, type=int)
    parser.add_argument('--balance-training-tapes', action='store_true',
                        help='Visit each native tape equally often per epoch')
    parser.add_argument('--initial-checkpoint', type=Path,
                        help='Start from a previously fitted support readout')
    parser.add_argument('--predict-shell-transport', action='store_true',
                        help='Learn the patch-normal displacement rate in addition to payload motion')
    parser.add_argument('--predict-payload-transport', action='store_true',
                        help='Learn independent vertical payload displacement from native support motion')
    parser.add_argument('--condition-on-shell-strain', action='store_true',
                        help='Include local membrane stretch and area at the actual support witnesses')
    parser.add_argument('--patch-transport-only', action='store_true',
                        help='Refit the coupled patch rate while freezing the existing payload motion')
    parser.add_argument('--quiet-support-weight', type=float, default=0.,
                        help='Weight signed vertical-rate errors on already slow support witnesses')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if (not np.isfinite((args.radius_m, args.first_time_s)).all() or args.radius_m <= 0.
            or args.first_time_s < 0. or args.epochs < 1):
        parser.error('Use a positive radius and epochs and a nonnegative start time')
    if args.patch_transport_only and (not args.initial_checkpoint or not args.predict_shell_transport
                                      or args.predict_payload_transport):
        parser.error('Patch-only fitting requires initialized coupled patch weights without an independent payload transport head')
    if args.condition_on_shell_strain and (
            not args.predict_shell_transport or args.patch_transport_only):
        parser.error('Strain features require coupled shell transport with all support outputs trainable')
    if (not np.isfinite(args.quiet_support_weight) or args.quiet_support_weight < 0.
            or (args.quiet_support_weight and not args.predict_payload_transport)):
        parser.error('A finite nonnegative quiet-support weight requires independent payload transport')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(8031)
    if args.predict_payload_transport and args.condition_on_shell_strain:
        model = ShellPayloadStrainTransport()
    else:
        model = ShellPayloadSupport(coupled=args.predict_shell_transport,
                                    payload_transport=args.predict_payload_transport,
                                    strain_conditioned=args.condition_on_shell_strain)

    def prepare(reports):
        rows, facts = zip(*(load(path, args.radius_m, args.first_time_s, coupled=model.coupled,
                                payload_transport=model.payload_transport,
                                strain_conditioned=model.strain_conditioned)
                            for path in reports), strict=True)
        return tuple(torch.cat(column) for column in zip(*rows, strict=True)), facts

    train, train_sources = prepare(args.training_audit)
    development, development_sources = prepare(args.development_audit)
    sources = (*train_sources, *development_sources)
    if (len({s['recording_sha256'] for s in sources}) != len(sources)
            or len({s['revision'] for s in sources}) != 1):
        raise ValueError('Unique native tapes from one Newton revision are required')

    schema = model.coupled_schema if model.coupled else model.schema
    if model.payload_transport:
        schema = model.transport_schema
    if model.strain_conditioned:
        schema = model.strain_schema
    if isinstance(model, ShellPayloadStrainTransport):
        schema = model.schema
    if args.initial_checkpoint:
        initial = torch.load(args.initial_checkpoint, weights_only=True, map_location='cpu')
        source_type = ShellPayloadStrainTransport if initial['schema'] == ShellPayloadStrainTransport.schema else ShellPayloadSupport
        previous = source_type.from_checkpoint(initial)
        if args.patch_transport_only and initial['schema'] != model.coupled_schema:
            raise ValueError('Patch-only fitting requires an existing coupled patch readout')
        if (model.response[-1].out_features > previous.response[-1].out_features
                or model.response[0].in_features > previous.response[0].in_features):
            with torch.no_grad():
                for layer, fitted in zip(model.response, previous.response, strict=True):
                    if isinstance(layer, torch.nn.Linear):
                        width, height = fitted.in_features, fitted.out_features
                        if layer.in_features < width or layer.out_features < height:
                            raise ValueError('An expanded support head cannot drop fitted inputs or outputs')
                        layer.weight.zero_()
                        layer.bias.zero_()
                        layer.weight[:height, :width].copy_(fitted.weight)
                        layer.bias[:height].copy_(fitted.bias)
        else:
            model.load_state_dict(previous.state_dict(), strict=True)
    if args.patch_transport_only:
        model.requires_grad_(False)
        output = model.response[-1].requires_grad_(True)
        mask = torch.arange(output.out_features) == 5
        output.weight.register_hook(lambda gradient: gradient * mask[:, None])
        output.bias.register_hook(lambda gradient: gradient * mask)
        optimizer = torch.optim.Adam(output.parameters(), lr=.002)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    scales = (.08, .08, 2., args.radius_m)
    if model.coupled:
        scales = (*scales, .055)
    if model.payload_transport:
        scales = (*scales, .028)

    def quiet_support(values):
        feature = values[0]
        relative_rate = feature[:, 2:5].norm(dim=-1)
        patch_rate = feature[:, 6].abs()
        return (1. - torch.maximum(relative_rate, patch_rate) / .30).clamp(0., 1.)

    def loss(values):
        prediction = model(*values[:6], args.radius_m)
        if args.patch_transport_only:
            residual = (prediction[-1] - values[-1]) / scales[-1]
            return F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.1)
        target = values[6:]
        regular = torch.stack([F.smooth_l1_loss((a - b) / scale, torch.zeros_like(a), beta=.1)
                               for a, b, scale in zip(prediction, target, scales, strict=True)]).mean()
        if not args.quiet_support_weight:
            return regular
        weights = quiet_support(values)
        # Keep the dynamic contact fit and give slow signed transport its
        # own smaller physical error scale.
        errors_by_output = tuple(a - b for a, b in zip(prediction, target, strict=True))
        _, normal, _, _, patch_transport, payload_transport = errors_by_output
        vertical = torch.stack((normal, patch_transport, payload_transport)) / .012
        errors = F.smooth_l1_loss(vertical, torch.zeros_like(vertical), beta=.5, reduction='none')
        return regular + args.quiet_support_weight * (errors * weights).mean()

    best = float('inf')
    records = []
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            if args.balance_training_tapes:
                count = (len(train[0]) + len(train_sources) - 1) // len(train_sources)
                offset = 0
                blocks = []
                for source in train_sources:
                    size = source['examples']
                    blocks.append(offset + torch.randint(size, (count,)))
                    offset += size
                index = torch.cat(blocks)
                index = index[torch.randperm(len(index))]
            else:
                index = torch.randperm(len(train[0]))
            for indices in index.split(96):
                optimizer.zero_grad(set_to_none=True)
                error = loss(tuple(column[indices] for column in train))
                error.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            error = float(loss(development))
            record = dict(epoch=epoch, development_loss=error)
            if args.quiet_support_weight:
                weight = quiet_support(development)
                error_m_s = model(*development[:6], args.radius_m)[-1] - development[-1]
                quiet_rms = ((weight * error_m_s.square()).sum() / weight.sum().clamp_min(1.)).sqrt()
                record['quiet_payload_transport_development_rms_m_s'] = float(quiet_rms)
        records.append(record)
        if error < best:
            best = error
            torch.save(dict(schema=schema, epoch=epoch, model=model.state_dict()),
                       args.output / 'best.pt')
        print(json.dumps(records[-1]), flush=True)

    result = dict(status='COMPLETED', radius_m=args.radius_m, first_time_s=args.first_time_s,
                  training_sources=train_sources, development_sources=development_sources,
                  balance_training_tapes=args.balance_training_tapes,
                  predicts_shell_transport=model.coupled,
                  predicts_payload_transport=model.payload_transport,
                  strain_conditioned=model.strain_conditioned,
                  patch_transport_only=args.patch_transport_only,
                  quiet_support_weight=args.quiet_support_weight,
                  initial_checkpoint_sha256=digest(args.initial_checkpoint) if args.initial_checkpoint else None,
                  best_checkpoint_sha256=digest(args.output / 'best.pt'), development=records)
    (args.output / 'training.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
