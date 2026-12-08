"""Fine-tune one material response across audited native robot grasp windows."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from train_material_momentum import HORIZON, dataset, errors
from train_material_strain import loss as strain_loss, read_topology, validate_topology
from wp_vbd.data import State
from wp_vbd.material_momentum_readout import (
    DT, READOUT_RATES, MaterialMomentumReadout, candidate_gaps, floor_gaps, local_frame, mean,
    setup_runtime, surface_gaps,
)
from wp_vbd.newton_source import activate_newton_source


def mesh_windows(scene, states, geometry, stride, intervals):
    """Save causal contact planes once, before the optimizer loop."""
    samples, directions = [], []
    with torch.no_grad():
        for i in range(len(states['x'])):
            start = State(*(states[key][i:i + 1] for key in ('x', 'q', 'v', 'omega')))
            contacts = scene.geometry_oracle.query(start)
            gap, normal = candidate_gaps(scene, start, contacts.soft, geometry, with_normals=True)
            samples.append(gap[0])
            directions.append(normal[0])
    n = len(geometry['mass'])
    jaws = geometry['jaws']
    positions, velocities = states['x'][:, :n].float(), states['v'][:, :n].float()
    center, speed = mean(positions, geometry), mean(velocities, geometry)
    fields = dict(center=center, velocity=speed, relative_shape=positions - center[:, None],
                  relative_rate=velocities - speed[:, None], jaw_x=states['x'][:, jaws].float(),
                  jaw_q=states['q'][:, jaws].float(), jaw_v=states['v'][:, jaws].float(),
                  reference_points=positions, mesh_gap=torch.stack(samples), mesh_normal=torch.stack(directions))
    # Hold out whole 0.4 s intervals with space between the scored windows.
    interval = 48
    starts = torch.arange(0, len(center) - intervals * stride, 3)
    starts = starts[starts % interval + intervals * stride < interval]
    training = (starts // interval) % 4 != 2
    result = {}
    for name, mask in (('train', training), ('validation', ~training)):
        indices = starts[mask, None] + stride * torch.arange(intervals + 1)[None]
        result[name] = {key: value[indices] for key, value in fields.items()}
        result[name].update({key: value.expand(len(indices), *value.shape)
                             for key, value in geometry.items() if key != 'jaws'})
    return result


@torch.no_grad()
def franka_native_contacts(path, indices, wp, newton, momentum, strain):
    """Query actual Franka surface features at the selected native endpoints."""
    from wp_vbd.franka_reference_data import load_reference
    from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle

    scene, states = load_reference(path, wp, newton)
    model = scene.geometry_oracle.source_model
    scene.metadata['detection_motion_budget'] = .012
    scene.geometry_oracle = SurfaceJointCollisionOracle(model, scene, wp, newton)
    setup_runtime(scene, model, wp, newton, momentum, strain, native_contacts=True)
    geometry = scene.material_momentum_geometry
    distinct, back = indices.unique(return_inverse=True)
    gaps, normals = [], []
    for i in distinct.tolist():
        state = State(*(states[key][i:i + 1] for key in ('x', 'q', 'v', 'omega')))
        contacts = scene.geometry_oracle.query(state)
        gap, normal = candidate_gaps(scene, state, contacts.soft, geometry, with_normals=True)
        gaps.append(gap[0])
        normals.append(normal[0])
    return {'reference_points': states['x'][indices, :len(geometry['mass'])].float(),
            'mesh_gap': torch.stack(gaps)[back], 'mesh_normal': torch.stack(normals)[back]}


def contact_gaps(points, jaws, batch, index):
    if 'mesh_gap' in batch:
        offset = points - batch['reference_points'][:, index]
        gap = batch['mesh_gap'][:, index] + (batch['mesh_normal'][:, index] * offset[:, None]).sum(-1)
        return gap, floor_gaps(points, batch)
    return surface_gaps(points, *jaws[:2], batch)


def rollout(bulk, strain, batch, topology, dt):
    center, speed = batch['center'][:, 0], batch['velocity'][:, 0]
    shape, rate = batch['relative_shape'][:, 0], batch['relative_rate'][:, 0]
    position, velocity, momentum, local_shape, local_rate = [], [], [], [], []
    for i in range(batch['center'].shape[1] - 1):
        jaws = tuple(batch[key][:, i] for key in ('jaw_x', 'jaw_q', 'jaw_v'))
        points = shape + center[:, None]
        gap, floor = contact_gaps(points, jaws, batch, i)
        contact = local_frame(jaws[0]), gap, floor
        next_center, next_speed = bulk(center, speed, points, *jaws, batch, dt, bilateral=True, contact=contact)
        shape, rate = strain(shape, rate, center, *jaws, batch, topology, contact=contact, dt=dt)
        impulse = batch['mass'].sum(-1, keepdim=True) * (next_speed - speed - dt * batch['gravity'])
        center, speed = next_center, next_speed
        position.append(center)
        velocity.append(speed)
        momentum.append(impulse)
        local_shape.append(shape)
        local_rate.append(rate)
    return tuple(torch.stack(field, 1) for field in (position, velocity, momentum, local_shape, local_rate))


def excess_overlap(center, shape, batch):
    """Measure newly introduced jaw and floor overlap against native endpoints."""
    penalties=[]
    for i in range(1, center.shape[1]+1):
        jaws = tuple(batch[key][:, i] for key in ('jaw_x', 'jaw_q'))
        reference = batch['relative_shape'][:, i] + batch['center'][:, i, None]
        points = shape[:, i-1] + center[:, i-1, None]
        reference_gaps = contact_gaps(reference, jaws, batch, i)
        predicted_gaps = contact_gaps(points, jaws, batch, i)
        for target, predicted in zip(reference_gaps, predicted_gaps):
            excess = (target.clamp_max(-.0002)-predicted).clamp_min(0.).flatten(1) / .001
            penalties.append(.5*(excess.mean(-1)+excess.amax(-1)).mean())
    return torch.stack(penalties).mean()


def contact_fit(center, shape, batch):
    """Match signed clearance at native near-contact vertices on both jaws."""
    losses = []
    for i in range(1, center.shape[1]+1):
        jaws = tuple(batch[key][:, i] for key in ('jaw_x', 'jaw_q'))
        reference = batch['relative_shape'][:, i] + batch['center'][:, i, None]
        points = shape[:, i-1] + center[:, i-1, None]
        target, _ = contact_gaps(reference, jaws, batch, i)
        prediction, _ = contact_gaps(points, jaws, batch, i)
        close = target <= .00075
        error = torch.nn.functional.smooth_l1_loss(
            prediction / .0005, target / .0005, reduction='none')
        # Average each jaw independently so a broad patch on one finger
        # cannot drown out the opposing contact establishing the grasp.
        per_jaw = (error * close).sum(-1) / close.sum(-1).clamp_min(1)
        losses.append(per_jaw.mean())
    return torch.stack(losses).mean()


def held_slip(center, velocity, batch):
    """Supervise tangential transport during native airborne bilateral grasps."""
    losses = []
    for i in range(1, center.shape[1] + 1):
        jaw_x, jaw_q = (batch[key][:, i] for key in ('jaw_x', 'jaw_q'))
        reference_center = batch['center'][:, i]
        reference_points = batch['relative_shape'][:, i] + reference_center[:, None]
        gap, floor = contact_gaps(reference_points, (jaw_x, jaw_q), batch, i)
        held = (gap.amin(-1) < .0025).all(-1) & (floor.amin(-1) > .005)
        axis = local_frame(jaw_x)[..., 0]

        def tangent_error(value):
            return value - (value * axis).sum(-1, keepdim=True) * axis

        displacement = tangent_error(center[:, i-1] - reference_center) / .0005
        speed = tangent_error(velocity[:, i-1] - batch['velocity'][:, i]) / .025
        position_error = torch.nn.functional.smooth_l1_loss(
            displacement, torch.zeros_like(displacement), reduction='none').sum(-1)
        velocity_error = torch.nn.functional.smooth_l1_loss(
            speed, torch.zeros_like(speed), reduction='none').sum(-1)
        losses.append((position_error + .5 * velocity_error) * held)
    return torch.stack(losses).mean()


def objective(prediction, batch, topology, dt, overlap_weight=0., contact_fit_weight=0., slip_weight=0.,
              *, volume_defect_slack=.12, peak_stretch_weight=0.):
    center, velocity, momentum, shape, rate = prediction
    motion = errors((center, velocity, momentum), batch, dt)
    deformation = strain_loss((shape, rate, center), batch, topology, volume_defect_slack=volume_defect_slack,
                              peak_stretch_weight=peak_stretch_weight)
    loss = motion + .75 * deformation
    if overlap_weight:
        loss = loss + overlap_weight * excess_overlap(center, shape, batch)
    if contact_fit_weight:
        loss = loss + contact_fit_weight * contact_fit(center, shape, batch)
    if slip_weight:
        loss = loss + slip_weight * held_slip(center, velocity, batch)
    return loss


def subset(batch, indices):
    return {key: value[indices] for key, value in batch.items()}


@torch.no_grad()
def score(bulk, strain, batch, topology, dt, overlap_weight, contact_fit_weight, slip_weight, *,
          volume_defect_slack=.12, peak_stretch_weight=0.):
    loss, transport, shape, overlap, fit, slip = 0., 0., 0., 0., 0., 0.
    for ids in torch.arange(len(batch['center'])).split(20):
        part = subset(batch, ids)
        prediction = rollout(bulk, strain, part, topology, dt)
        loss += float(objective(prediction, part, topology, dt, volume_defect_slack=volume_defect_slack,
                                peak_stretch_weight=peak_stretch_weight)) * len(ids)
        if overlap_weight:
            overlap += float(excess_overlap(prediction[0], prediction[3], part)) * len(ids)
        if contact_fit_weight:
            fit += float(contact_fit(prediction[0], prediction[3], part)) * len(ids)
        if slip_weight:
            slip += float(held_slip(prediction[0], prediction[1], part)) * len(ids)
        transport += float((prediction[0][:, -1] - part['center'][:, -1]).norm(dim=-1).sum())
        shape += float((prediction[3][:, -1] - part['relative_shape'][:, -1]).norm(dim=-1).mean(-1).sum())
    n = len(batch['center'])
    return dict(loss=loss / n,
                endpoint_center_error_mm=1000 * transport / n,
                endpoint_deformation_error_mm=1000 * shape / n,
                aggregate_excess_overlap_mm=overlap/n if overlap_weight else None,
                near_contact_fit_loss=fit/n if contact_fit_weight else None,
                held_slip_loss=slip/n if slip_weight else None, windows=n)


def save(model, path, **metadata):
    torch.save(dict(model=model.state_dict(), **metadata), path)


def recovery_sources(path):
    manifest = json.loads(path.read_text())
    if manifest.get('status')!='COMPLETE' or manifest.get('schema')!='franka_native_recovery_v1':
        raise ValueError('A complete Franka native recovery collection is required')
    sources = {'train': [], 'validation': []}
    for row in manifest['scenes']:
        clip = Path(row['path'])
        proof = json.loads(clip.with_suffix('.qualification.json').read_text())
        with clip.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if (proof.get('status')!='QUALIFIED_FRANKA_PHYSICAL_SUBSTEP_DATA'
                or not proof.get('training_admitted') or row['sha256']!=digest
                or proof.get('output_sha256')!=digest):
            raise ValueError(f'Recovery reference qualification changed: {clip}')
        split = {'training': 'train', 'development': 'validation'}[row['split']]
        sources[split].append(clip)
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--piper-proof', type=Path, required=True)
    parser.add_argument('--piper-recovery-proof', type=Path, action='append', default=[],
                        help='Include qualified native continuations from Piper’s accepted states')
    parser.add_argument('--w1-dual-proof', type=Path, action='append', default=[],
                        help='Also train on qualified native W1 dual-grasp tapes')
    parser.add_argument('--momentum', type=Path, required=True)
    parser.add_argument('--strain', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--franka-root', type=Path, default=ROOT / 'outputs/panel_flow_next')
    parser.add_argument('--franka-holdout', type=Path, default=ROOT / '.local/franka_v310/franka_grasp_causal_h600.npz')
    parser.add_argument('--franka-recovery', type=Path,
                        help='Also train on qualified native continuations from independent model states')
    parser.add_argument('--franka-native-contacts', action='store_true',
                        help='Use queried native Franka contact witnesses in the material course')
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--momentum-learning-rate', type=float, default=.0008)
    parser.add_argument('--strain-learning-rate', type=float, default=.00018)
    frozen_readout = parser.add_mutually_exclusive_group()
    frozen_readout.add_argument('--freeze-momentum', action='store_true',
                                help='Fit deformation with the loaded momentum readout held fixed')
    frozen_readout.add_argument('--freeze-strain', action='store_true',
                                help='Fit momentum with the loaded deformation readout held fixed')
    parser.add_argument('--normalize-training-domains', action='store_true',
                        help='Scale each training domain by its initial training-only objective')
    parser.add_argument('--rate', type=int, choices=READOUT_RATES, default=120,
                        help='Train at one or two model intervals per 60 FPS frame')
    parser.add_argument('--overlap-weight', type=float, default=0.,
                        help='Penalize extra learned jaw and floor penetration relative to native endpoints')
    parser.add_argument('--contact-fit-weight', type=float, default=0.,
                        help='Match signed clearance to native near-contact vertices on each jaw')
    parser.add_argument('--held-slip-weight', type=float, default=0.,
                        help='Match material tangent transport during lifted native grasps')
    parser.add_argument('--material-volume-defect-slack', type=float, default=.12,
                        help='Tetrahedral volume-ratio deficit allowed relative to native motion before tail loss')
    parser.add_argument('--peak-stretch-weight', type=float, default=0.,
                        help='Penalize material elements whose principal stretch exceeds the native reference')
    parser.add_argument('--carrier-correction', action='store_true',
                        help='Learn how much of the bilateral tangential budget follows the actual fingers')
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('A positive update budget is required')
    if any(not math.isfinite(value) or value < 0
           for value in (args.overlap_weight, args.contact_fit_weight, args.held_slip_weight, args.peak_stretch_weight)):
        parser.error('Contact and stretch loss weights must be finite and nonnegative')
    if not 0. <= args.material_volume_defect_slack <= .12:
        parser.error('Use a finite volume-ratio defect slack in [0, 0.12]')
    if any(not math.isfinite(value) or value <= 0.
           for value in (args.momentum_learning_rate, args.strain_learning_rate)):
        parser.error('Learning rates must be finite and positive')
    args.output.mkdir(parents=True, exist_ok=False)
    dt = 1/args.rate
    stride = round(dt/DT)
    intervals = HORIZON//stride
    activate_newton_source()
    import newton
    import warp as wp
    from wp_vbd.surface_joint_data import load_piper_tape, load_w1_dual_tape
    from wp_vbd.material_strain_readout import build_topology
    from wp_vbd.piper_soft_place_scene import DURATION

    torch.set_num_threads(2)
    torch.manual_seed(61201)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    proof = json.loads(args.piper_proof.read_text())
    native = json.loads((Path(proof['recording']) / 'run.json').read_text())
    if (native['source_start_frame'] != 0 or abs(native['physical_dt'] - DT) > 1e-12
            or abs(native['physical_seconds'] - DURATION) > 1e-10):
        parser.error('Use a complete 120 Hz native Piper tape')
    scene, states = load_piper_tape(args.piper_proof, wp, newton)
    model = scene.geometry_oracle.source_model
    setup_runtime(scene, model, wp, newton, args.momentum, args.strain, native_contacts=True)
    bulk, strain = scene.material_momentum_readout, scene.material_strain_readout
    if args.carrier_correction and bulk.relative is None:
        carrier = MaterialMomentumReadout(carrier_correction=True)
        carrier.response.load_state_dict(bulk.response.state_dict(), strict=True)
        bulk = carrier
    geometry = scene.material_momentum_geometry
    piper = mesh_windows(scene, states, geometry, stride, intervals)
    piper_topology = build_topology(scene.rest_x[:model.particle_count], scene.tets, scene.tet_Dm, geometry)
    for recovery_proof in args.piper_recovery_proof:
        qualified = json.loads(recovery_proof.read_text())
        run = json.loads((Path(qualified['recording']) / 'run.json').read_text())
        if (qualified['schema'] != 'piper_native_vbd_recovery_v1' or run['source_start_frame'] <= 0
                or abs(run['physical_dt'] - DT) > 1e-12
                or abs(run['physical_seconds'] + run['source_start_time_s'] - DURATION) > 1e-10):
            parser.error('A qualified Piper continuation must use the same 120 Hz observation grid and cover placement')
        recovery_scene, recovery_states = load_piper_tape(recovery_proof, wp, newton)
        recovery_model = recovery_scene.geometry_oracle.source_model
        n = model.particle_count
        if (recovery_model.particle_count != n or not torch.equal(scene.tets, recovery_scene.tets)
                or not torch.equal(scene.tet_Dm, recovery_scene.tet_Dm)
                or not torch.equal(scene.rest_x[:n], recovery_scene.rest_x[:n])):
            raise ValueError('Piper continuations must preserve the material rest mesh')
        setup_runtime(recovery_scene, recovery_model, wp, newton, args.momentum, args.strain, native_contacts=True)
        windows = mesh_windows(recovery_scene, recovery_states, recovery_scene.material_momentum_geometry,
                               stride, intervals)
        piper = {split: {name: torch.cat((field, windows[split][name]))
                         for name, field in fields.items()} for split, fields in piper.items()}
    recovery = recovery_sources(args.franka_recovery) if args.franka_recovery else None
    native_contacts = None
    if args.franka_native_contacts:
        from functools import partial
        native_contacts = partial(franka_native_contacts, wp=wp, newton=newton,
                                  momentum=args.momentum, strain=args.strain)
    franka, sources = dataset(args.franka_root, args.franka_holdout, box_type=int(newton.GeoType.BOX),
                              collision_flag=int(newton.ShapeFlags.COLLIDE_PARTICLES), with_relative_rate=True,
                              extra_sources=recovery, sample_dt=dt, intervals=intervals, native_contacts=native_contacts)
    franka_topology = read_topology(args.franka_holdout, 'cpu')
    validate_topology(sources, franka_topology)
    datasets = {'franka': (franka, franka_topology), 'piper': (piper, piper_topology)}
    for index, path in enumerate(args.w1_dual_proof):
        proof = json.loads(path.read_text())
        run = json.loads((Path(proof['recording']) / 'run.json').read_text())
        if abs(run['physical_dt'] - DT) > 1e-12:
            parser.error('Use a 120 Hz W1 dual-grasp tape')
        scene, states = load_w1_dual_tape(path, wp, newton)
        model = scene.geometry_oracle.source_model
        labels = {label.rsplit('/', 1)[-1]: index for index, label in enumerate(model.joint_label)}
        child = model.joint_child.numpy()
        owners = [model.particle_count + int(child[labels[f'RIGHT_FINGER{i}_JOINT']]) for i in (1, 2)]
        setup_runtime(scene, model, wp, newton, args.momentum, args.strain, native_contacts=True, jaw_owners=owners)
        geometry = scene.material_momentum_geometry
        topology = build_topology(scene.rest_x[:model.particle_count], scene.tets, scene.tet_Dm, geometry)
        name = 'w1_dual' if index == 0 else f'w1_dual_{index + 1}'
        datasets[name] = (mesh_windows(scene, states, geometry, stride, intervals), topology)
    recovery_indices = None
    if recovery:
        recovery_paths = set(recovery['train'])
        indices = []
        offset = 0
        for row in sources['train']['sources']:
            end = offset + row['windows']
            if Path(row['path']) in recovery_paths:
                indices.extend(range(offset, end))
            offset = end
        if not indices:
            raise ValueError('No independently qualified recovery windows entered training')
        recovery_indices = torch.tensor(indices)
    groups = []
    if args.freeze_momentum:
        bulk.eval().requires_grad_(False)
    else:
        groups.append(dict(params=list(bulk.parameters()), lr=args.momentum_learning_rate))
    if args.freeze_strain:
        strain.eval().requires_grad_(False)
    else:
        groups.append(dict(params=list(strain.parameters()), lr=args.strain_learning_rate))
    parameters = [parameter for group in groups for parameter in group['params']]
    optimizer = torch.optim.AdamW(groups)
    training_scales = dict.fromkeys(datasets, 1.)
    if args.normalize_training_domains:
        with torch.no_grad():
            for name, (data, topology) in datasets.items():
                training = data['train']
                count = len(training['center'])
                indices = torch.linspace(0, count - 1, min(count, 24), dtype=torch.float64).round().long()
                batch = subset(training, indices)
                value = objective(rollout(bulk, strain, batch, topology, dt), batch, topology, dt,
                                  args.overlap_weight, args.contact_fit_weight, args.held_slip_weight,
                                  volume_defect_slack=args.material_volume_defect_slack,
                                  peak_stretch_weight=args.peak_stretch_weight)
                if not bool(torch.isfinite(value)):
                    raise ValueError(f'Invalid initial training objective for {name}')
                training_scales[name] = max(float(value), 1e-6)
    records = []
    best = float('inf')
    for step in range(args.updates + 1):
        if step:
            losses = []
            for name, (data, topology) in datasets.items():
                count = len(data['train']['center'])
                if name=='franka' and recovery_indices is not None:
                    recovery_batch = recovery_indices[torch.randint(len(recovery_indices), (6,))]
                    ids = torch.cat((torch.randint(count, (6,)), recovery_batch))
                else:
                    ids = torch.randint(count, (12,))
                batch = subset(data['train'], ids)
                loss = objective(rollout(bulk, strain, batch, topology, dt), batch, topology, dt,
                                 args.overlap_weight, args.contact_fit_weight, args.held_slip_weight,
                                 volume_defect_slack=args.material_volume_defect_slack,
                                 peak_stretch_weight=args.peak_stretch_weight)
                losses.append(loss / training_scales[name] if args.normalize_training_domains else loss)
            optimizer.zero_grad(set_to_none=True)
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
        if step % 20 and step != args.updates:
            continue
        row = {name: score(bulk, strain, data['validation'], topology, dt, args.overlap_weight,
                           args.contact_fit_weight, args.held_slip_weight,
                           volume_defect_slack=args.material_volume_defect_slack,
                           peak_stretch_weight=args.peak_stretch_weight)
               for name, (data, topology) in datasets.items()}
        print(json.dumps(dict(step=step, **row)), flush=True)
        records.append(dict(step=step, **row))
        if step == 0:
            baseline = {name: values['loss'] for name, values in row.items()}
        joint_score = sum(values['loss'] / max(baseline[name], 1e-12) for name, values in row.items())
        if joint_score < best:
            best = joint_score
            selected_update = step
            momentum = args.output / 'momentum.pt'
            save(bulk, momentum, schema=f'material_momentum_{args.rate}hz_v1', step=step, dt=dt,
                 carrier_correction=bulk.relative is not None, franka_native_contacts=args.franka_native_contacts)
            save(strain, args.output / 'strain.pt', schema=f'material_strain_{args.rate}hz_v1', step=step, dt=dt,
                 bulk_sha256=hashlib.sha256(momentum.read_bytes()).hexdigest())
    result = dict(status='COMPLETE', selected_update=selected_update, validation=records, franka_sources=sources,
                  piper_proof=str(args.piper_proof.resolve()), carrier_correction=bulk.relative is not None,
                  piper_recovery_proofs=[str(path.resolve()) for path in args.piper_recovery_proof],
                  w1_dual_proof=str(args.w1_dual_proof[0].resolve()) if args.w1_dual_proof else None,
                  w1_dual_proofs=[str(path.resolve()) for path in args.w1_dual_proof],
                  franka_native_contacts=args.franka_native_contacts,
                  overlap_weight=args.overlap_weight,
                  contact_fit_weight=args.contact_fit_weight,
                  held_slip_weight=args.held_slip_weight,
                  material_volume_defect_slack=args.material_volume_defect_slack,
                  peak_stretch_weight=args.peak_stretch_weight,
                  freeze_momentum=args.freeze_momentum,
                  freeze_strain=args.freeze_strain,
                  momentum_learning_rate=args.momentum_learning_rate,
                  strain_learning_rate=args.strain_learning_rate,
                  training_domain_scales=training_scales,
                  model_dt=dt, rollout_intervals=intervals,
                  franka_recovery_manifest=str(args.franka_recovery.resolve()) if recovery else None,
                  franka_recovery_windows=len(recovery_indices) if recovery_indices is not None else 0,
                  piper_training_windows=len(piper['train']['center']),
                  piper_validation_windows=len(piper['validation']['center']),
                  scope='Causal motion rollout on multiple assets with reserved validation intervals in each Piper and W1 tape.')
    (args.output / 'training.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
