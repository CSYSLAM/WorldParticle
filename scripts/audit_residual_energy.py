"""Measure passive rollout energy on independently sampled native references."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch

from train_residual_optimizer import digest, write_json
from wp_vbd import math3d
from wp_vbd.augmentation_data import advance, load_reference
from wp_vbd.full_demo_course import device_window
from wp_vbd.gpu_ownership import claim_cuda
from wp_vbd.mixed_experiment import select
from wp_vbd.mixed_physics import incremental_objective
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.multirate_window import inputs_for_span
from wp_vbd.newton_source import activate_newton_source, newton_revision


def reference_independence(manifest, records, contract):
    """Check identifiers and native tapes against both checkpoint splits."""
    selected = set().union(*contract['selected'].values())
    sources = {}
    verified_manifests = set()
    for filename, expected in contract['manifests'].items():
        path = Path(filename)
        if not path.is_file():
            continue
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected:
            continue
        verified_manifests.add(path.resolve())
        for row in json.loads(contents)['scenes']:
            name = row['dataset_id']
            if name in selected:
                tape = Path(row['path'])
                if fingerprint := row.get('sha256') or (digest(tape) if tape.is_file() else None):
                    sources[name] = fingerprint
    known_tapes = set(sources.values())
    shared_ids = sorted({row['dataset_id'] for row in records} & selected)
    shared_tapes = sorted(row['dataset_id'] for row in records if row['sha256'] in known_tapes)
    verified = len(verified_manifests) == len(contract['manifests']) and sources.keys() == selected
    return dict(independent=verified and not shared_ids and not shared_tapes and manifest.resolve() not in verified_manifests,
                verified_selection_manifests=len(verified_manifests), expected_selection_manifests=len(contract['manifests']),
                verified_selected_trajectories=len(sources), expected_selected_trajectories=len(selected),
                shared_dataset_ids=shared_ids, shared_native_tapes=shared_tapes)


def components(scene, state):
    mass = scene.mass.double() * scene.movable
    linear = (mass * state.v.double().square().sum(-1)).sum(-1) / 2
    local_spin = math3d.rotate(math3d.conjugate(state.q.double()), state.omega.double())
    angular = (local_spin * (scene.inertia.double() @ local_spin[..., None]).squeeze(-1)
               * scene.dof[None, :, 3:]).sum((1, 2)) / 2
    elevation = state.x.double() - scene.rest_x.double()
    gravity = -(elevation * scene.gravity.double() * mass[None, :, None]).sum((1, 2))
    elastic_scene = scene.elastic_scene
    material = incremental_objective(elastic_scene, state, state, state.x, state.q, 1.,
                                     state.x.new_empty(len(state.x), 0)).sum(-1)
    contacts = scene.geometry_oracle.query(state)
    rigid = contacts.rigid
    depth = (rigid.geometry(scene, state)[-1] - rigid.physical_margin).clamp_min(0)
    normal = (rigid.material * depth.square()).sum(-1) / 2
    soft = contacts.soft
    depth = (soft.geometry(state, scene.body_com, jacobian=False)[-1] - soft.shape_margin).clamp_min(0)
    normal = normal + (contacts.soft_material.stiffness * depth.square()).sum(-1) / 2
    return torch.stack((linear + angular, gravity, material, normal), -1)[0].double()


def summary(observations, baseline):
    values = torch.stack(observations)
    offset = baseline[0, 2]
    total = (values[:, 0] + values[:, 1] + (values[:, 2] - offset) + values[:, 3])
    scale = baseline[:, 0].amax().clamp_min(1e-9)
    change = total.diff()
    peak = int(total.argmax())
    return dict(samples=len(values), initial_j=float(total[0]), final_j=float(total[-1]),
                largest_energy_gain_j=float((total - total[0]).amax()), peak_kinetic_j=float(values[:, 0].amax()),
                peak_contact_compression_j=float(values[:, 3].amax()),
                largest_single_step_energy_gain_j=float(change.clamp_min(0).amax()) if change.numel() else 0.,
                peak_total_state_index=peak,
                energy_change_at_peak_j=(values[peak] - values[0]).tolist(),
                largest_energy_gain_over_native_peak_kinetic=float((total - total[0]).amax() / scale))


@torch.no_grad()
def audit(model, record, wp, newton, device, steps, substeps=1, *, learned=True, continue_passive=False,
          recorded_motion=None):
    scene, states = load_reference(record['path'], wp, newton, device, state_device='cpu')
    dt = record['reference_dt']
    if len(scene.joint_spec.owners) or len(scene.fixed_particle_ids) or scene.metadata.get('prescribed_pose_history'):
        raise ValueError('This audit requires passive free objects with static collision shapes')
    reference_count = min(steps, len(states['x']) - 1)
    if any(bool(torch.count_nonzero(value)) for key, value in states.items()
           if key in ('input_force', 'input_torque') and value.numel()):
        raise ValueError('This audit requires no external work besides gravity')
    if continue_passive and any(key.startswith('input_') and key not in ('input_force', 'input_torque')
                                and value.numel() for key, value in states.items()):
        raise ValueError('Continuing past the reference requires a scene without controls or events')
    count = steps if continue_passive else reference_count
    data = device_window(states, 0, reference_count, device)
    passive_actions = inputs_for_span(data, 0, 1) if count > reference_count else None
    initial = select(data, slice(0, 1))
    current = initial
    if recorded_motion is not None:
        rigid = scene.movable & scene.body
        recorded_motion.append((initial.x[0, scene.movable].cpu(), initial.q[0, rigid].cpu()))
    native = [components(scene, select(data, slice(i, i + 1))) for i in range(reference_count + 1)]
    measured = [native[0]]
    substep_energy = [native[0]]
    maximum_trial_energy_increase = 0.
    minimum_gap = None
    failure = None
    failure_checks = None
    rms_positions, rms_velocities = [], []
    for i in range(count):
        actions = inputs_for_span(data, i, 1, durations=[dt]) if i < reference_count else passive_actions
        for substep in range(substeps):
            current, report = advance(model, scene, current, actions, dt / substeps, wp, learned=learned)
            if not bool(report['accepted'].all()):
                failure = i
                failure_checks = {key: report[key].tolist() if isinstance(report[key], torch.Tensor) else report[key]
                                  for key in ('predictor_motion_valid', 'predictor_physics_domain_valid',
                                              'final_motion_domain_valid', 'final_physics_domain_valid',
                                              'contact_motion_domain_valid', 'preconditioned_residual_max',
                                              'implicit_merit_before_after', 'min_alpha')
                                  if key in report}
                failure_checks['substep'] = substep
                break
            energy = report['implicit_merit_before_after']
            maximum_trial_energy_increase = max(maximum_trial_energy_increase, float((energy[..., 1] - energy[..., 0]).amax()))
            gap = report['minimum_contact_normal_physical_separation']
            if gap is not None:
                minimum_gap = float(gap) if minimum_gap is None else min(minimum_gap, float(gap))
            substep_energy.append(components(scene, current))
            if recorded_motion is not None:
                recorded_motion.append((current.x[0, scene.movable].cpu(), current.q[0, rigid].cpu()))
        if failure is not None:
            break
        measured.append(substep_energy[-1])
        if i < reference_count:
            target = select(data, slice(i + 1, i + 2))
            rms_positions.append((current.x[:, scene.movable] - target.x[:, scene.movable]).square().sum(-1).mean().sqrt())
            rms_velocities.append((current.v[:, scene.movable] - target.v[:, scene.movable]).square().sum(-1).mean().sqrt())
    reference = torch.stack(native)
    matching_motion = dict(
        peak_position_rms_m=float(torch.stack(rms_positions).amax()) if rms_positions else None,
        final_position_rms_m=float(rms_positions[-1]) if rms_positions else None,
        peak_velocity_rms_m_s=float(torch.stack(rms_velocities).amax()) if rms_velocities else None)
    return dict(dataset=record['dataset_id'], family=record['family'], requested_steps=count,
                requested_cli_steps=steps, native_reference_steps=reference_count,
                completed_steps_beyond_reference=max(0, len(measured) - 1 - reference_count),
                completed_steps=len(measured) - 1, rejected_step=failure, failure_checks=failure_checks,
                observation_dt_s=dt, solver_substeps_per_observation=substeps,
                matching_native_motion=matching_motion,
                native=summary(native, reference),
                matching_native=summary(native[:len(measured)], reference), learned=summary(measured, reference),
                learned_accepted_substeps=summary(substep_energy, reference),
                lowest_sampled_gap_m=minimum_gap, maximum_trial_energy_increase=maximum_trial_energy_increase)


def compare_network_motion(learned, analytical):
    count = min(len(learned), len(analytical))
    positions = torch.stack([row[0] for row in learned[:count]])
    other_positions = torch.stack([row[0] for row in analytical[:count]])
    delta = positions - other_positions
    position_rms = delta.square().sum(-1).mean(-1).sqrt()
    travel = (positions - positions[:1]).square().sum(-1).mean(-1).sqrt()
    step_motion = positions.diff(dim=0).square().sum()
    difference = delta.diff(dim=0).square().sum()
    angular_peak = None
    if learned[0][1].numel():
        rotation = torch.stack([row[1] for row in learned[:count]])
        other_rotation = torch.stack([row[1] for row in analytical[:count]])
        angular = math3d.log(math3d.multiply(rotation, math3d.conjugate(other_rotation))).norm(dim=-1)
        angular_peak = float(angular.square().mean(-1).sqrt().amax().rad2deg())
    return dict(common_accepted_substeps=count - 1, peak_model_analytic_position_rms_m=float(position_rms.amax()),
                terminal_model_analytic_position_rms_m=float(position_rms[-1]),
                peak_learned_displacement_from_initial_rms_m=float(travel.amax()),
                relative_rms_between_substep_position_increments=(float((difference / step_motion).sqrt())
                                                                 if step_motion > 0 else None),
                peak_model_analytic_rigid_orientation_rms_deg=angular_peak)


def proposal_comparison(totals):
    calls, baseline, learned, correction, baseline_work, learned_work = map(float, totals)
    return dict(
        calls=int(calls),
        correction_over_analytic_update_rms=(math.sqrt(correction / baseline) if baseline > 0. else None),
        correction_over_learned_update_rms=(math.sqrt(correction / learned) if learned > 0. else None),
        analytic_linearized_descent_j=baseline_work,
        learned_linearized_descent_j=learned_work,
        learned_minus_analytic_linearized_descent_j=learned_work - baseline_work,
        scope='Same residual and physical metric at each learned iterate, before joint corrections and ray acceptance.',
    )


def gradient_probe(model, record, wp, newton, device, index, *, freeze_witnesses=False,
                   position_epsilon=1e-6):
    scene, states = load_reference(record['path'], wp, newton, device, state_device='cpu')
    dt = record['reference_dt']
    data = device_window(states, index, 2, device)
    initial = select(data, slice(0, 1))
    position = initial.x.detach().requires_grad_()
    direction = torch.arange(position.numel(), device=device, dtype=position.dtype).sin().reshape_as(position)
    direction = direction * scene.movable[None, :, None]
    direction = direction / direction.norm()
    bias = model.residual_optimizer.node_gain[-1].bias
    original_bias = bias.detach().clone()
    oracle = scene.geometry_oracle
    query = oracle.query
    snapshots = []

    def forward(x, replay=False):
        current = type(initial)(x, initial.q, initial.v, initial.omega, initial.history)
        path = []
        for i in range(2):
            actions = inputs_for_span(data, i, 1, durations=[dt])
            beginning = current
            if replay and freeze_witnesses:
                snapshot = snapshots[i]
                oracle.query = lambda state: snapshot
            try:
                current, diagnostic = advance(model, scene, current, actions, dt, wp)
            finally:
                oracle.query = query
            if not replay and freeze_witnesses:
                snapshots.append(scene.candidates)
            snapshot = scene.candidates
            if (temperature := model.config.get('residual_plane_witness_temperature_m')) is not None:
                from wp_vbd.rigid_witness_gradient import regularize_infinite_plane_features
                with torch.no_grad():
                    snapshot = regularize_infinite_plane_features(scene, beginning, snapshot, temperature)
            row_keys = (snapshot.rigid.shapes, snapshot.rigid.point_ids,
                        snapshot.soft.shape, snapshot.soft.corners, snapshot.soft.rigid_primitive)
            fingerprint = hashlib.sha256()
            for key in row_keys:
                fingerprint.update(str(tuple(key.shape)).encode())
                fingerprint.update(key.detach().cpu().contiguous().numpy().tobytes())
            path.append(dict(accepted=bool(diagnostic['accepted'].all()),
                             selected_rays=diagnostic['implicit_line_search_ray'].detach().tolist(),
                             contact_rows_sha256=fingerprint.hexdigest(),
                             soft_weights=snapshot.soft.ports.weights.detach(),
                             soft_witnesses=snapshot.soft.ports.local_points[:, 0].detach()))
        return (current.x * direction).sum(), path

    value, base = forward(position)
    gradient_x, gradient_bias = torch.autograd.grad(value, (position, bias))
    epsilon_x, epsilon_bias = position_epsilon, 1e-3
    with torch.no_grad():
        plus_x, path_plus_x = forward(position + epsilon_x * direction, replay=True)
        minus_x, path_minus_x = forward(position - epsilon_x * direction, replay=True)
        try:
            bias.copy_(original_bias + epsilon_bias)
            plus_bias, path_plus_bias = forward(position, replay=True)
            bias.copy_(original_bias - epsilon_bias)
            minus_bias, path_minus_bias = forward(position, replay=True)
        finally:
            bias.copy_(original_bias)

    def same_path(plus, minus):
        return all(original['accepted'] == positive['accepted'] == negative['accepted']
                   and original['selected_rays'] == positive['selected_rays'] == negative['selected_rays']
                   for original, positive, negative in zip(base, plus, minus, strict=True))

    def comparison(gradient, plus, minus, epsilon, path_plus, path_minus):
        actual = float(gradient)
        finite_difference = float((plus - minus) / (2 * epsilon))
        same_rows = True
        maximum_weights = maximum_witness = 0.
        for original, positive, negative in zip(base, path_plus, path_minus, strict=True):
            aligned = original['contact_rows_sha256'] == positive['contact_rows_sha256'] == negative['contact_rows_sha256']
            same_rows &= aligned
            if aligned and original['soft_weights'].numel():
                for altered in (positive, negative):
                    weights = (altered['soft_weights'] - original['soft_weights']).abs().amax()
                    witness = (altered['soft_witnesses'] - original['soft_witnesses']).norm(dim=-1).amax()
                    maximum_weights = max(maximum_weights, float(weights))
                    maximum_witness = max(maximum_witness, float(witness))
        return dict(autograd=actual, centered_difference=finite_difference, perturbation=epsilon,
                    absolute_error=abs(actual - finite_difference), unchanged_selected_path=same_path(path_plus, path_minus),
                    unchanged_contact_row_identities=same_rows, maximum_matched_soft_weight_change=maximum_weights,
                    maximum_matched_soft_rigid_witness_change_m=maximum_witness)

    return dict(dataset=record['dataset_id'], start_index=index, rollout_steps=2, fixed_collision_witnesses=freeze_witnesses,
                position=comparison((gradient_x * direction).sum(), plus_x, minus_x, epsilon_x, path_plus_x, path_minus_x),
                network_bias=comparison(gradient_bias[0], plus_bias, minus_bias, epsilon_bias, path_plus_bias, path_minus_bias),
                unchanged_selected_path=same_path(path_plus_x, path_minus_x) and same_path(path_plus_bias, path_minus_bias),
                accepted=all(entry['accepted'] for entry in base))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--dataset', action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--substeps', type=int, default=1, help='Subdivide each observation interval of a passive audit')
    parser.add_argument('--residual-iterations', type=int,
                        help='Override the correction budget for a matched learned and analytical comparison')
    parser.add_argument('--continue-passive', action='store_true',
                        help='Honor the full step count beyond the reference in scenes without exogenous actions')
    parser.add_argument('--disable-learning', action='store_true', help='Ablate the learned proposal while retaining numerical and contact settings')
    parser.add_argument('--compare-network', action='store_true', help='Compare actual learned and analytical motions at every accepted substep')
    parser.add_argument('--gradient-index', type=int, help='Also compare a two-step gradient with finite differences')
    parser.add_argument('--gradient-position-epsilon', type=float, default=1e-6,
                        help='Position perturbation in meters for the two-step gradient comparison')
    parser.add_argument('--fixed-witness-gradient', action='store_true', help='Reuse the base collision snapshots in the finite differences')
    args = parser.parse_args()
    if args.steps < 1 or args.substeps < 1:
        parser.error('Positive step and subdivision counts are required')
    if args.residual_iterations is not None and args.residual_iterations < 1:
        parser.error('A positive residual iteration count is required')
    if args.disable_learning and args.gradient_index is not None:
        parser.error('A network gradient probe requires learned proposals')
    if args.disable_learning and args.compare_network:
        parser.error('A network contribution comparison runs both proposal modes')
    if not math.isfinite(args.gradient_position_epsilon) or args.gradient_position_epsilon <= 0.:
        parser.error('Use a positive finite position perturbation')
    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import newton
    import warp as wp

    torch.set_num_threads(2)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    if args.device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(args.device)))
    source = json.loads(args.manifest.read_text())
    if source['newton_sha'] != newton_revision():
        raise ValueError('Newton source changed')
    weights = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    config = dict(weights['model_config'])
    if args.residual_iterations is not None:
        config['unroll'] = args.residual_iterations
    model = MixedSolver(config).to(args.device).eval()
    model.load_state_dict(weights['model'], strict=True)
    candidates = {record['dataset_id']: record for record in source['scenes']}
    records = [candidates[name] for name in args.dataset]
    independence = reference_independence(args.manifest, records, weights['contract'])
    results = []
    gradients = []
    for record in records:
        name = record['dataset_id']
        if (record['split'] != 'development' or name in weights['contract']['selected']['training']
                or digest(record['path']) != record['sha256']
                or record['family'] not in ('rigid', 'soft', 'cloth', 'rigid_soft')):
            raise ValueError(f'An untouched qualified passive development asset is required: {name}')
        motion = [] if args.compare_network else None
        record_proposals = motion is not None and model.residual_optimizer is not None
        proposal_hook = None
        if record_proposals:
            proposal_totals = torch.zeros(6, dtype=torch.float64, device=args.device)

            def observe_proposal(_module, inputs, update):
                scene, residual, analytical = inputs[:3]
                units = update.new_tensor([scene.length] * 3 + [1.] * 3)
                correction = (update - analytical) / units
                proposal_totals.add_(torch.stack((update.new_ones(()), (analytical / units).square().sum(),
                    (update / units).square().sum(), correction.square().sum(),
                    -(residual * analytical).sum(), -(residual * update).sum())))

            proposal_hook = model.residual_optimizer.register_forward_hook(observe_proposal)
        try:
            measured = audit(model, record, wp, newton, args.device, args.steps, args.substeps,
                             learned=not args.disable_learning, continue_passive=args.continue_passive,
                             recorded_motion=motion)
        finally:
            if proposal_hook is not None:
                proposal_hook.remove()
        if record_proposals:
            measured['network_proposal_difference'] = proposal_comparison(proposal_totals.cpu())
        if motion is not None:
            analytical_motion = []
            measured['analytical_counterfactual'] = audit(model, record, wp, newton, args.device, args.steps,
                                                           args.substeps, learned=False,
                                                           continue_passive=args.continue_passive,
                                                           recorded_motion=analytical_motion)
            measured['network_motion_difference'] = compare_network_motion(motion, analytical_motion)
        results.append(measured)
        if args.gradient_index is not None:
            gradients.append(gradient_probe(model, record, wp, newton, args.device, args.gradient_index,
                                            freeze_witnesses=args.fixed_witness_gradient,
                                            position_epsilon=args.gradient_position_epsilon))
        print(json.dumps(results[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(checkpoint_sha256=digest(args.checkpoint), device=args.device, cases=results,
        residual_iterations=config.get('unroll'),
        learned_proposals_enabled=not args.disable_learning, continued_passive=args.continue_passive,
        all_requested_steps_completed=all(row['completed_steps'] == row['requested_steps'] for row in results),
        independent_of_model_selection=independence['independent'], reference_independence=independence,
        gradient_probes=gradients,
        energy_terms=['translational and rotational kinetic', 'gravity', 'continuum strain and bending',
                      'physical-margin normal compression for sampled rigid and soft contact rows']))


if __name__ == '__main__':
    main()
