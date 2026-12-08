"""Distill a free-cloth velocity field from audited VBD trajectories."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wp_vbd.panel_flow import PanelFlow, describe
from checkpoint_storage import atomic_save


def observations(path, rest, faces, material_rest, horizon):
    run = json.loads((path / 'run.json').read_text())
    mode = run['mode']
    if mode == 'continuous_pure_vbd_teacher':
        audit_file = 'task_audit.json'
    elif mode == 'continuous_pure_vbd_continuation':
        audit_file = 'continuation_audit.json'
    else:
        raise ValueError(f'{path} must contain pure VBD observations')
    audit = json.loads((path / audit_file).read_text())
    if run['status'] != 'COMPLETE' or audit['status'] != 'PASS':
        raise ValueError(f'{path} requires a passing independent audit')
    with np.load(path / 'trajectory.npz') as tape:
        if (not np.array_equal(tape['faces'], faces)
                or not np.array_equal(tape['particle_material_rest'], material_rest)):
            raise ValueError(f'{path} uses a different material mesh')
        position = torch.from_numpy(tape['particle_position']).float()
        velocity = torch.from_numpy(tape['particle_velocity']).float()
        time = tape['physical_time'] + run.get('source_start_time_s', 0.)
    if not np.allclose(np.diff(time), 1 / 180, rtol=0, atol=1e-9):
        raise ValueError(f'{path} has a different observation clock')
    rows = torch.as_tensor(np.flatnonzero(time[:-horizon] >= 1.98)[::3])
    if not len(rows):
        raise ValueError(f'{path} lacks suspended training states')
    corner = run['corner_id']
    x = position[rows]
    grasp = x[:, corner:corner + 1]
    v = velocity[rows]
    features, frame = describe(rest, x, v, rest[:, corner:corner + 1], grasp,
                               v[:, corner:corner + 1], rest.new_tensor([0., 0., 1.]))
    future = position[rows + horizon]
    duration = horizon / 180
    motion = ((future - x) - (future[:, corner:corner + 1] - grasp)) / duration
    offset = (x.mean(1) - grasp[:, 0]).double()
    bulk_velocity = (v.mean(1) - v[:, corner]).double()
    frequency_squared = 9.81 / offset.norm(dim=-1, keepdim=True).clamp_min(.03)
    bulk_basis = torch.stack((-frequency_squared * offset[:, :2], -bulk_velocity[:, :2]), -1)
    bulk_target = motion.mean(1)[:, :2].double() - bulk_velocity[:, :2]
    return features.flatten(0, 1), (motion @ frame).flatten(0, 1), (
        .5 * duration * bulk_basis.reshape(-1, 2), bulk_target.flatten())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--asset-recording', required=True, type=Path)
    p.add_argument('--training-reference', required=True, type=Path, action='append')
    p.add_argument('--validation-reference', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--horizon', type=int, default=18)
    p.add_argument('--updates', type=int, default=500)
    p.add_argument('--fraction', type=float, default=.45)
    p.add_argument('--fit-bulk-motion', action='store_true',
                   help='Identify horizontal restoring and damping coefficients from VBD')
    p.add_argument('--edge-motion-weight', type=float, default=0.,
                   help='Supervise relative motion across material edges as well as vertex motion')
    p.add_argument('--warm-start', action='store_true',
                   help='Initialize and validate against the parent checkpoint\'s panel flow')
    a = p.parse_args()
    paths = [ref.resolve() for ref in [*a.training_reference, a.validation_reference]]
    if (a.output.exists() or len(set(paths)) != len(paths)
            or not 1 <= a.horizon <= 90 or a.updates < 1 or not 0 < a.fraction <= 1
            or not 0 <= a.edge_motion_weight <= 5):
        p.error('Use distinct references, valid training settings and a new output file')

    torch.set_num_threads(4)
    torch.manual_seed(94831)
    with np.load(a.asset_recording / 'trajectory.npz') as tape:
        rest = torch.from_numpy(tape['particle_rest']).float()[None]
        faces, material_rest = tape['faces'], tape['particle_material_rest']
    samples = [observations(path, rest, faces, material_rest, a.horizon) for path in paths]
    train_x, train_y = (torch.cat(values) for values in zip(*(sample[:2] for sample in samples[:-1])))
    val_x, val_y = samples[-1][:2]
    node_count = rest.shape[1]
    if a.edge_motion_weight:
        edges = torch.as_tensor(np.unique(np.sort(np.concatenate(
            (faces[:, :2], faces[:, 1:], faces[:, [2, 0]])), axis=1), axis=0))
        edge_start, edge_end = edges.T
    checkpoint = torch.load(a.checkpoint, map_location='cpu', mmap=True, weights_only=True)
    flow = PanelFlow()
    if a.warm_start:
        prefix = 'direct_response.panel_flow.'
        flow.load_state_dict({name.removeprefix(prefix): value for name, value in checkpoint['model'].items()
                              if name.startswith(prefix)}, strict=True)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=.00035 if a.warm_start else .002)
    baseline = float(val_y.square().mean().sqrt())

    @torch.no_grad()
    def validation_error():
        residual = flow(val_x) - val_y
        point = float(residual.square().mean().sqrt())
        if not a.edge_motion_weight:
            return point, 0.
        residual = residual.reshape(-1, node_count, 3)
        edge = float((residual[:, edge_start] - residual[:, edge_end]).square().mean().sqrt())
        return point, edge

    initial = validation_error() if a.warm_start else None
    best, best_errors, selected, parameters = float('inf'), None, 0, None
    if initial is not None:
        best_errors = initial
        best = initial[0] + a.edge_motion_weight * initial[1]
        parameters = {key: value.clone() for key, value in flow.state_dict().items()}
    for update in range(1, a.updates + 1):
        if a.edge_motion_weight:
            frame_ids = torch.randint(len(train_x) // node_count, (8,))
            ids = frame_ids[:, None] * node_count + torch.arange(node_count)
        else:
            ids = torch.randint(len(train_x), (1536,))
        prediction = flow(train_x[ids])
        target = train_y[ids]
        loss = torch.nn.functional.smooth_l1_loss(prediction, target, beta=.05)
        if a.edge_motion_weight:
            error = prediction - target
            edge_error = error[:, edge_start] - error[:, edge_end]
            loss = loss + a.edge_motion_weight * torch.nn.functional.smooth_l1_loss(
                edge_error, torch.zeros_like(edge_error), beta=.025)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update % 50 == 0 or update == a.updates:
            errors = validation_error()
            score = errors[0] + a.edge_motion_weight * errors[1] if a.warm_start else errors[0]
            print(update, float(loss.detach()), *errors, flush=True)
            if score < best:
                best, best_errors, selected = score, errors, update
                parameters = {key: value.clone() for key, value in flow.state_dict().items()}
    if best_errors is None or not best_errors[0] < baseline:
        raise ValueError('The trained field did not improve on zero relative motion')

    checkpoint['model_config']['direct_surface_panel_flow_fraction'] = a.fraction
    if a.fit_bulk_motion:
        from scipy.optimize import nnls
        basis, target = (torch.cat(values).numpy() for values in zip(*(sample[2] for sample in samples[:-1])))
        coefficients = nnls(basis, target)[0]
        checkpoint['model_config']['direct_surface_panel_flow_bulk_motion'] = [
            a.horizon / 180, *coefficients.tolist()]
        print('VBD horizontal restoring and damping', coefficients.tolist(), flush=True)
    checkpoint['model'].update({f'direct_response.panel_flow.{key}': value for key, value in parameters.items()})
    checkpoint['panel_flow_training'] = dict(
        parent=str(a.checkpoint.resolve()), training_references=list(map(str, paths[:-1])),
        validation_reference=str(paths[-1]), horizon_seconds=a.horizon / 180, updates=a.updates,
        edge_motion_weight=a.edge_motion_weight,
        warm_start=a.warm_start, selected_update=selected, initial_validation_rms_m_s=initial,
        train_state_nodes=len(train_x), validation_state_nodes=len(val_x),
        best_validation_rms_m_s=best_errors[0], best_edge_motion_validation_rms_m_s=best_errors[1],
        zero_velocity_validation_rms_m_s=baseline,
    )
    from wp_vbd.mixed_solver import MixedSolver
    MixedSolver(checkpoint['model_config']).load_state_dict(checkpoint['model'], strict=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(checkpoint, a.output)


if __name__ == '__main__':
    main()
