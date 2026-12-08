"""Compare rollout gradients with finite differences on a stored native window."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from train_residual_optimizer import ROOT, digest, objective, windows, write_json
from wp_vbd.full_demo_course import device_window
from wp_vbd.gpu_ownership import claim_cuda
from wp_vbd.mixed_experiment import select
from wp_vbd.mixed_solver import MixedSolver
from wp_vbd.multirate_window import inputs_for_span
from wp_vbd.newton_source import activate_newton_source, newton_revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('training', 'development'), default='development')
    parser.add_argument('--start-index', type=int, required=True)
    parser.add_argument('--epsilon', action='append', type=float, default=[])
    parser.add_argument('--finite-difference-forward-mode', choices=('inference', 'training'), default='inference',
                        help='Select the forward arithmetic for perturbations with or without autograd enabled')
    parser.add_argument('--history-response-bias', type=int, choices=(0, 1),
                        help='Probe the previous residual (0) or accepted displacement (1) readout bias')
    parser.add_argument('--trace-solver-branches', action='store_true',
                        help='Compare contact, joint-limit and material stabilization active sets')
    parser.add_argument('--coupled-joint-constraints', action='store_true')
    parser.add_argument('--complete-joint-tree', action='store_true')
    parser.add_argument('--surface-friction-history', action='store_true',
                        help='Carry the accepted surface tangent force between rollout steps')
    parser.add_argument('--fixed-friction-potential', action='store_true',
                        help='Keep accepted friction fixed within each implicit residual solve')
    parser.add_argument('--live-bending-metric', action='store_true')
    parser.add_argument('--live-surface-port-jacobian', action='store_true')
    parser.add_argument('--live-surface-row-metric', action='store_true')
    parser.add_argument('--live-self-row-metric', action='store_true')
    parser.add_argument('--differentiable-metric-ray', action='store_true',
                        help='Scale each proposal by the differentiable local curvature estimate before backtracking')
    parser.add_argument('--component-metric-ray', action='store_true',
                        help='Enable the per-component contact curvature scale for a paired audit')
    parser.add_argument('--live-metric-ray', action='store_true',
                        help='Differentiate the existing per-component curvature scale in its interior branch')
    parser.add_argument('--surface-plane-witness-gradients', action='store_true')
    parser.add_argument('--surface-box-witness-gradients', action='store_true')
    parser.add_argument('--surface-normal-transition-m', type=float,
                        help='Smoothly bring the elastic and damping solve curvature in over this depth')
    parser.add_argument('--smooth-surface-message-activation', action='store_true',
                        help='Use the smooth contact curvature to weight new surface messages')
    parser.add_argument('--regularized-box-witness-temperature', type=float,
                        help='Use an entropy-regularized material witness on a shared flat face, in metres')
    parser.add_argument('--freeze-external-witnesses', action='store_true',
                        help='Reuse reference rigid/material witnesses in the finite differences while refreshing self-contact')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.complete_joint_tree and not args.coupled_joint_constraints:
        parser.error('The complete tree requires the coupled joint-constraint solve')
    if args.freeze_external_witnesses and (args.surface_plane_witness_gradients or args.surface_box_witness_gradients):
        parser.error('A frozen external-witness comparison requires frozen witnesses in the backward pass')
    if args.surface_normal_transition_m is not None and (
            not math.isfinite(args.surface_normal_transition_m) or args.surface_normal_transition_m <= 0.):
        parser.error('The surface normal transition width must be positive and finite')
    if args.regularized_box_witness_temperature is not None:
        if not math.isfinite(args.regularized_box_witness_temperature) or args.regularized_box_witness_temperature <= 0.:
            parser.error('Positive finite box witness temperature required')
        if args.freeze_external_witnesses:
            parser.error('Regularized box faces require a fresh witness query during finite differences')

    activate_newton_source()
    ownership = claim_cuda(args.device, ROOT)
    import newton
    import warp as wp
    from wp_vbd.multirate_data import advance, load_reference

    source = json.loads(args.manifest.read_text())
    if source['newton_sha'] != newton_revision():
        raise ValueError('Use the original pinned Newton source')
    matches = [row for row in source['scenes'] if row['dataset_id'] == args.dataset]
    if len(matches) != 1:
        raise ValueError('Select a unique qualified source')
    row = matches[0]
    if 'multirate' not in row and row.get('split') != args.split:
        raise ValueError('The source trajectory must belong to the selected split')
    if row.get('qualification', {}).get('status', 'PASS') != 'PASS':
        raise ValueError('Source qualification failed')
    if row['sha256'] != digest(row['path']):
        raise ValueError('The qualified source changed')
    torch.set_num_threads(2)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    if args.device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(args.device)))
    scene, states = load_reference(row, wp, newton, args.device)
    if args.surface_friction_history:
        if scene.metadata.get('contract') not in ('elastic_surface_joint_contact_v38',
                                                  'elastic_surface_joint_self_contact_v58'):
            parser.error('Surface friction history requires a surface-joint reference')
        scene.metadata.update(surface_tangent_memory=True, surface_tangent_history_capacity=8192)
    if args.trace_solver_branches:
        scene.metadata['trace_residual_branches'] = True
    sequence = next((window for window in windows(row, args.split, len(states['x']), 0)
                     if window[0]['index'] == args.start_index), None)
    if sequence is None:
        raise ValueError('That start is outside the selected qualified split')

    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    config = dict(checkpoint['model_config'])
    if args.fixed_friction_potential:
        if not config.get('residual_optimizer'):
            parser.error('A fixed friction potential requires a residual optimizer checkpoint')
        config['residual_fixed_friction_potential'] = True
    if args.live_bending_metric:
        if not config.get('residual_material_metric_gradient'):
            parser.error('Live bending requires a checkpoint that differentiates the material metric')
        config['residual_live_bending_metric'] = True
    if args.live_surface_port_jacobian:
        config['residual_live_surface_port_jacobian'] = True
    if args.live_surface_row_metric:
        config['residual_live_surface_row_metric'] = True
    if args.live_self_row_metric:
        config['residual_live_self_row_metric'] = True
    if args.differentiable_metric_ray:
        config['residual_differentiable_metric_ray'] = True
    if args.component_metric_ray:
        if not config.get('residual_optimizer'):
            parser.error('The paired component metric ray requires a residual optimizer checkpoint')
        config['contact_metric_ray_step'] = True
    if args.live_metric_ray:
        if not config.get('residual_optimizer') or not config.get('contact_metric_ray_step'):
            parser.error('A live metric ray requires a residual checkpoint using the contact curvature scale')
        config['residual_live_metric_ray'] = True
    if args.surface_plane_witness_gradients:
        config['residual_surface_plane_gradients'] = True
    if args.surface_box_witness_gradients:
        config['residual_surface_box_gradients'] = True
    if args.surface_normal_transition_m is not None:
        if not config.get('residual_surface_contact_phase_damping'):
            parser.error('A surface normal transition requires a checkpoint using contact-phase damping')
        config['residual_surface_normal_transition_m'] = args.surface_normal_transition_m
    if args.smooth_surface_message_activation:
        if not config.get('residual_surface_normal_transition_m'):
            parser.error('Smooth surface messages require a normal contact transition')
        config['residual_smooth_surface_message_activation'] = True
    if args.regularized_box_witness_temperature is not None:
        config['residual_box_witness_temperature_m'] = args.regularized_box_witness_temperature
    if args.freeze_external_witnesses:
        config['residual_primitive_gradients'] = False
        config['residual_surface_plane_gradients'] = False
        config['residual_surface_box_gradients'] = False
    if args.coupled_joint_constraints:
        if not scene.metadata.get('joint_tree_coarse_modes'):
            raise ValueError('The qualified window has no coupled joint-tree modes')
        config['residual_constraint_coarse'] = True
        config['residual_constraint_complete_tree'] = args.complete_joint_tree
    model = MixedSolver(config).to(args.device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    model.requires_grad_(False)
    if args.history_response_bias is None:
        bias = model.residual_optimizer.node_gain[-1].bias
        coordinate = 0
        direction = 'shared node gain final bias'
    else:
        if model.residual_optimizer.history_gain is None:
            parser.error('The checkpoint has no vector history readout')
        bias = model.residual_optimizer.history_gain.bias
        coordinate = args.history_response_bias
        direction = ('previous residual bias', 'accepted displacement bias')[coordinate]
    bias.requires_grad_()
    original = bias.detach().clone()
    tet_compression_weight = checkpoint.get('contract', {}).get('tet_compression_weight', 0.)
    shell_shape_weight = checkpoint.get('contract', {}).get('shell_shape_weight', 0.)
    start = args.start_index
    length = sequence[-1]['index'] + sequence[-1]['stride'] - start
    tape = device_window(states, start, length, args.device)

    external_witnesses = []
    live_witness_rows = []
    regularized_witness_rows = []
    metric_ray_scales = []
    tet_stages = []
    surface_history = []
    oracle = scene.geometry_oracle
    query = oracle.query

    def rollout(*, replay=False):
        current = select(tape, slice(0, 1))
        losses, paths, surface_charts, branch_charts = [], [], [], []
        for stage, entry in enumerate(sequence):
            local = entry['index'] - start
            inputs = inputs_for_span(tape, local, entry['stride'], durations=entry['native'])
            end = local + entry['stride']
            if args.freeze_external_witnesses and replay:
                from wp_vbd.self_surface_collision import SelfSurfaceContacts
                reference = external_witnesses[stage]

                def fixed_external(state):
                    actual = query(state)
                    if isinstance(actual, SelfSurfaceContacts):
                        native = oracle.source_model
                        return SelfSurfaceContacts(reference.base, actual.self_snapshot,
                            stiffness=native.soft_contact_ke, damping=native.soft_contact_kd, friction=native.soft_contact_mu)
                    return reference

                oracle.query = fixed_external
            try:
                current, report = advance(model, row, scene, current, inputs, entry['dt'], wp)
            finally:
                if args.freeze_external_witnesses and replay:
                    oracle.query = query
            if not replay:
                live_witness_rows.append(report.get('live_surface_witness_rows'))
                regularized_witness_rows.append(report.get('regularized_box_witness_rows'))
                if args.surface_friction_history:
                    tangent = current.history['surface_contact_tangent']
                    surface_history.append(dict(force_norm_n=float(tangent.detach().norm()),
                                                differentiable=tangent.requires_grad))
                if 'implicit_metric_ray_scale' in report:
                    metric_ray_scales.append(report['implicit_metric_ray_scale'].tolist())
                if len(getattr(scene, 'tets', ())):
                    from wp_vbd.mixed_physics import tet_distortion
                    from wp_vbd.multirate_objective import RolloutObjective

                    gradient = RolloutObjective.deformation_gradient(current.x.detach(), scene.tets, scene.tet_Dm)
                    volume = torch.linalg.det(gradient)
                    shape_change = tet_distortion(gradient, volume)
                    tet_stages.append(dict(index=entry['index'], minimum_volume_ratio=float(volume.amin()),
                        maximum_distortion=float(shape_change.amax()),
                        elements_below_volume_barrier=int((volume < model.residual_tet_volume_barrier).sum()),
                        elements_above_distortion_activation=(int((shape_change > model.residual_tet_distortion_activation).sum())
                                                             if model.residual_tet_distortion_activation else 0)))
            losses.append(objective(scene, current, select(tape, slice(end, end + 1)), entry['dt'],
                                    tet_compression_weight=tet_compression_weight, shell_shape_weight=shell_shape_weight))
            witnesses = hashlib.sha256()
            candidates = scene.candidates
            surface_charts.append(getattr(candidates, 'soft', None))
            if args.freeze_external_witnesses and not replay:
                external_witnesses.append(candidates)
            for group in (candidates, getattr(candidates, 'rigid', None), getattr(candidates, 'soft', None),
                          getattr(candidates, 'self_contacts', None)):
                for name in ('owners', 'shapes', 'shape', 'corners', 'kind'):
                    value = getattr(group, name, None)
                    if isinstance(value, torch.Tensor):
                        witnesses.update(str(value.shape).encode())
                        witnesses.update(value.detach().cpu().contiguous().numpy().tobytes())
            paths.append(dict(accepted=bool(report['accepted'].all()), contacts=report['contacts'],
                              rays=report['implicit_line_search_ray'].tolist(), witness_ids_sha256=witnesses.hexdigest()))
            branch_charts.append([{name: hashlib.sha256(value.cpu().contiguous().numpy().tobytes()).hexdigest()
                                   for name, value in iteration.items()}
                                  for iteration in report.get('residual_branches', [])])
            if args.coupled_joint_constraints:
                paths[-1]['final_joint_columns'] = [row['joint_ids'] for row in scene.articulation_coarse_diagnostic['selected']]
        return losses, paths, surface_charts, branch_charts

    def changed_branches(reference, trial):
        return [dict(stage=stage, iteration=iteration, names=sorted(name for name in a.keys() | b.keys()
                    if a.get(name) != b.get(name)))
                for stage, (aa, bb) in enumerate(zip(reference, trial, strict=True))
                for iteration, (a, b) in enumerate(zip(aa, bb, strict=True)) if a != b]

    def surface_chart_change(original, candidate):
        if original is None or candidate is None:
            return None
        if not (torch.equal(original.shape, candidate.shape) and torch.equal(original.corners, candidate.corners)):
            return dict(same_witness_rows=False)
        return dict(same_witness_rows=True, rows=len(original.shape),
                    maximum_barycentric_change=float((original.ports.weights - candidate.ports.weights).abs().max())
                    if len(original.shape) else 0.,
                    maximum_local_point_change_m=float((original.ports.local_points - candidate.ports.local_points).norm(dim=-1).max())
                    if len(original.shape) else 0.,
                    maximum_normal_change=float((original.normal - candidate.normal).norm(dim=-1).max())
                    if len(original.shape) else 0.)

    values, paths, charts, branches = rollout()
    checks = []
    for index, value in enumerate(values):
        gradient = torch.autograd.grad(value, bias, retain_graph=index < len(values) - 1)[0]
        checks.append(dict(index=sequence[index]['index'], loss=float(value.detach()),
                           autograd=float(gradient[coordinate]), path=paths[index], differences=[]))

    def perturbed_rollout():
        with torch.set_grad_enabled(args.finite_difference_forward_mode == 'training'):
            values, paths, charts, branches = rollout(replay=True)
        return [value.detach() for value in values], paths, charts, branches

    with torch.no_grad():
        if args.finite_difference_forward_mode == 'training':
            center, center_paths, center_branches = [value.detach() for value in values], paths, branches
        else:
            center, center_paths, _, center_branches = perturbed_rollout()
        for index, check in enumerate(checks):
            check['finite_difference_center_loss'] = float(center[index])
            check['forward_mode_loss_difference'] = float(center[index] - values[index].detach())
            check['forward_mode_same_path'] = paths[:index + 1] == center_paths[:index + 1]
        try:
            for epsilon in args.epsilon or (1e-5, 1e-4, 1e-3):
                if not 0 < epsilon < 1:
                    raise ValueError('Use a positive sub-unit bias perturbation')
                bias[coordinate].copy_(original[coordinate] + epsilon)
                upper_step = float(bias[coordinate].double() - original[coordinate].double())
                if upper_step <= 0:
                    raise ValueError('Perturbation is below the stored bias precision')
                plus, plus_paths, plus_charts, plus_branches = perturbed_rollout()
                bias[coordinate].copy_(original[coordinate] - epsilon)
                lower_step = float(original[coordinate].double() - bias[coordinate].double())
                if lower_step <= 0:
                    raise ValueError('Perturbation is below the stored bias precision')
                minus, minus_paths, minus_charts, minus_branches = perturbed_rollout()
                for index, check in enumerate(checks):
                    backward = float((center[index] - minus[index]) / lower_step)
                    forward = float((plus[index] - center[index]) / upper_step)
                    slope = (upper_step * backward + lower_step * forward) / (upper_step + lower_step)
                    end = index + 1
                    same_path = center_paths[:end] == plus_paths[:end] == minus_paths[:end]
                    plus_changes = changed_branches(center_branches[:end], plus_branches[:end])
                    minus_changes = changed_branches(center_branches[:end], minus_branches[:end])
                    check['differences'].append(dict(epsilon=epsilon, centered_difference=slope,
                        applied_upper_step=upper_step, applied_lower_step=lower_step,
                        backward_difference=backward, forward_difference=forward,
                        absolute_error=abs(slope - check['autograd']), same_acceptance_rays_and_witness_ids=same_path,
                        same_solver_branches=(not plus_changes and not minus_changes) if args.trace_solver_branches else None,
                        plus_path=plus_paths[index], minus_path=minus_paths[index],
                        plus_changed_solver_branches=plus_changes, minus_changed_solver_branches=minus_changes,
                        plus_soft_witness_change=surface_chart_change(charts[index], plus_charts[index]),
                        minus_soft_witness_change=surface_chart_change(charts[index], minus_charts[index])))
        finally:
            bias.copy_(original)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(dataset=args.dataset, split=args.split, start_index=start,
        manifest_sha256=digest(args.manifest), trajectory_sha256=row['sha256'],
        checkpoint_sha256=digest(args.checkpoint), coupled_joint_constraints=args.coupled_joint_constraints,
        complete_joint_tree=args.complete_joint_tree, live_bending_metric=config.get('residual_live_bending_metric', False),
        live_surface_port_jacobian=config.get('residual_live_surface_port_jacobian', False),
        live_surface_row_metric=config.get('residual_live_surface_row_metric', False),
        live_self_row_metric=config.get('residual_live_self_row_metric', False),
        differentiable_metric_ray=config.get('residual_differentiable_metric_ray', False), metric_ray_scales=metric_ray_scales,
        component_metric_ray=config.get('contact_metric_ray_step', False),
        live_metric_ray=config.get('residual_live_metric_ray', False),
        surface_plane_witness_gradients=config.get('residual_surface_plane_gradients', False),
        surface_box_witness_gradients=config.get('residual_surface_box_gradients', False),
        frozen_external_witnesses=args.freeze_external_witnesses,
        surface_normal_transition_m=config.get('residual_surface_normal_transition_m', 0.),
        smooth_surface_message_activation=config.get('residual_smooth_surface_message_activation', False),
        regularized_box_witness_temperature_m=config.get('residual_box_witness_temperature_m'),
        regularized_box_witness_rows=regularized_witness_rows,
        finite_difference_forward_mode=args.finite_difference_forward_mode,
        rigid_damping_transition_m=config.get('residual_rigid_damping_transition_m', 0.),
        shell_shape_weight=shell_shape_weight,
        fixed_friction_potential=config.get('residual_fixed_friction_potential', False),
        accepted_surface_friction_history=surface_history,
        direction=direction, tet_compression_weight=tet_compression_weight,
        tet_volume_barrier_activation=model.residual_tet_volume_barrier,
        tet_distortion_activation=model.residual_tet_distortion_activation, tet_stages=tet_stages,
        live_surface_witness_rows=live_witness_rows, stages=checks))


if __name__ == '__main__':
    main()
