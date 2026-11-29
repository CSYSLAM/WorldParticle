"""Audit shared local/free residual gains on every held-out cached query.

No optimizer or scene-specific profile selection. These same-input checks
are diagnostics; full autonomous tasks remain necessary for any candidate.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'manifest', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--profile', action='append', default=[],
                   help='Global local/free logit scales, e.g. 1,0 or 1,0.1')
    p.add_argument('--parameter-parent', type=Path,
                   help='Instead interpolate every local/free parameter delta from this parent;0,0 exactly restores it')
    p.add_argument('--include-chart-gate', action='store_true',
                   help='Include the existing chart gate in one uniform all-readout parameter interpolation')
    p.add_argument('--include-surface-position', action='store_true',
                   help='Also include the existing post-encoding surface position readout in the same uniform interpolation')
    p.add_argument('--include-surface-velocity', action='store_true',
                   help='Also include the existing post-encoding surface endpoint-velocity readout')
    p.add_argument('--include-material-output', action='store_true',
                   help='Include both material impulse/defect channels of the existing output head')
    p.add_argument('--include-coupled-free-adapter',action='store_true',
                   help='Include the nonlinear explicit-material adapter parameters')
    p.add_argument('--all-surface-parameters',action='store_true',
                   help='Uniformly interpolate the whole post-encoding material/contact/body graph and legacy surface position/velocity readouts')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    profiles = [tuple(map(float, value.split(','))) for value in a.profile]
    if any(len(value) != 2 or any(not 0 <= s <= 1 for s in value) for value in profiles):
        p.error('Each profile requires two finite scales in [0,1]')
    profiles = list(dict.fromkeys([(0., 0.), (1., 1.), *profiles]))
    if (a.include_chart_gate or a.include_surface_position or a.include_surface_velocity or a.include_material_output or a.include_coupled_free_adapter or a.all_surface_parameters) and (a.parameter_parent is None or any(x != y for x,y in profiles)):
        p.error('Chart/position interpolation requires a parent and the same global scale for all readouts')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda(a.device, ROOT)
    sys.modules['newton'] = None
    sys.modules['warp'] = None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.cached_dynamics import pack_graphs, loss as raw_loss, cpu
    from train_surface_consolidation import Files, digest
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.output.mkdir(parents=True, exist_ok=False)
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(saved['model_config']).to(a.device).eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)
    manifest = json.loads(a.manifest.read_text())
    frozen = torch.load(manifest['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    if digest(manifest['checkpoint']) != manifest['checkpoint_sha256']:
        raise ValueError('Frozen encoding source changed')
    for name, value in frozen['model'].items():
        allowed = name.startswith('direct_response.surface_additive.') or (
            (a.include_surface_position or a.all_surface_parameters) and name.startswith('direct_response.surface_position.')) or (
            (a.include_surface_velocity or a.all_surface_parameters) and name.startswith('direct_response.surface_velocity.'))
        if not allowed and not torch.equal(value, saved['model'][name]):
            raise ValueError('Frozen latent upstream changed: '+name)
    def forbid(*args, **kwargs):
        raise AssertionError('Gain auditing must not call the encoder')
    model.protected_response.hierarchy.forward = forbid
    branch = model.direct_response.surface_additive
    if branch.contact_material_output is None or branch.coupled_free_output is None:
        raise ValueError('Both initialized material coupling outputs are required')
    heads = (branch.contact_material_output[-1], branch.coupled_free_output)
    originals = [{n: v.detach().clone() for n, v in h.state_dict().items()} for h in heads]
    parameter_originals = parameter_parent = parent_model = None
    prefixes = ('direct_response.surface_additive.contact_material_output.',
                'direct_response.surface_additive.coupled_free_output.')
    if a.include_chart_gate:
        prefixes = (*prefixes, 'direct_response.surface_additive.chart_gate.')
    if a.include_surface_position:
        prefixes = (*prefixes, 'direct_response.surface_position.')
    if a.include_surface_velocity:
        prefixes = (*prefixes, 'direct_response.surface_velocity.')
    if a.include_material_output:
        prefixes = (*prefixes, 'direct_response.surface_additive.output.')
    if a.include_coupled_free_adapter:
        prefixes = (*prefixes, 'direct_response.surface_additive.coupled_free_adapter.')
    if a.all_surface_parameters:
        prefixes=('direct_response.surface_additive.','direct_response.surface_position.','direct_response.surface_velocity.')
    if a.parameter_parent:
        parent = torch.load(a.parameter_parent, map_location='cpu', weights_only=True, mmap=True)
        for name, value in saved['model'].items():
            if not name.startswith(prefixes) and not torch.equal(value, parent['model'][name]):
                raise ValueError('A parameter interpolation cannot change another branch: '+name)
        parameter_originals = {name: value.detach().clone() for name, value in model.named_parameters()
                               if name.startswith(prefixes)}
        parameter_parent = {name: parent['model'][name].to(a.device) for name in parameter_originals}
        parent_model = MixedSolver(parent['model_config']).to(a.device).eval().requires_grad_(False)
        parent_model.load_state_dict(parent['model'], strict=True)
        parent_model.protected_response.hierarchy.forward = forbid
        if a.all_surface_parameters:
            # Compare the same losses on both endpoints. These settings
            # affect supervision only, never accepted inference states.
            for key in ('direct_surface_dynamics_weight','direct_surface_increment_weight',
                        'direct_surface_relative_membrane_rate','direct_surface_self_contact_weight',
                        'direct_surface_additive_normal_targets','direct_surface_body_supervision_weight'):
                if key in model.config:parent_model.config[key]=model.config[key]
    files = Files(); queries = []
    counts = collections.Counter()
    for source in manifest['sources']:
        encoded = files.get(source['encoded_path'], source['encoded_sha256'])
        for record in encoded['records']:
            if record['split'] == 'development':
                queries.append((source, record)); counts[source['group']] += 1
    if set(counts) != {'bag', 'grasp', 'twist', 'replay'}:
        raise ValueError('All four held-out groups are required')
    baseline = None; references = {}
    report = dict(status='RUNNING', checkpoint_sha256=digest(a.checkpoint),
        parameter_parent=None if a.parameter_parent is None else str(a.parameter_parent),
        parameter_parent_sha256=None if a.parameter_parent is None else digest(a.parameter_parent),
        includes_chart_gate=a.include_chart_gate,
        includes_surface_position=a.include_surface_position,
        includes_surface_velocity=a.include_surface_velocity,
        includes_material_output=a.include_material_output,
        includes_coupled_free_adapter=a.include_coupled_free_adapter,
        all_surface_parameters=a.all_surface_parameters,
        preservation_scope='Whole cloth/body response' if a.all_surface_parameters else 'Cloth translation',
        manifest_sha256=digest(a.manifest), split='development', queries=dict(counts),
        profiles=[], encoder_calls=0, native_solver_calls=0, optimizer_updates=0,
        scope=__doc__)
    def write():
        (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    with torch.no_grad():
        for local_gain, free_gain in profiles:
            # The actual parent can have a different conditioning policy.
            # Never evaluate it under the child's new runtime flags.
            evaluated_model = parent_model if parent_model is not None and local_gain == free_gain == 0 else model
            if parameter_originals is None:
                for head, original, scale in zip(heads, originals, (local_gain, free_gain)):
                    for name, parameter in head.named_parameters():
                        parameter.copy_(original[name]*scale)
            else:
                for name, parameter in model.named_parameters():
                    if name in parameter_originals:
                        scale = local_gain if name.startswith(prefixes[0]) else free_gain
                        # Preserve the exact end points as well as the
                        # declared all-parameter interpolation in between.
                        if scale == 0:
                            parameter.copy_(parameter_parent[name])
                        elif scale == 1:
                            parameter.copy_(parameter_originals[name])
                        else:
                            parameter.copy_(parameter_parent[name]+scale*(parameter_originals[name]-parameter_parent[name]))
            losses = collections.defaultdict(list); anchors = []
            for index, (source, record) in enumerate(queries):
                data = files.get(source['path'], source['sha256'])
                z = record['final_latent'].to(a.device)
                group = source['group']
                if source['mode'] == 'contact':
                    sample = data['samples'][record['locator']['sample_index']]
                    value, _, audit = supervised_loss(evaluated_model, sample, a.device, final_latent=z, return_fields=group == 'bag')
                    if group == 'bag':
                        from train_surface_consolidation import preservation_fields,detached_fields,preservation_error
                        frame = sample['frame']; kinds = frame['scene']['values']
                        ids = torch.where((kinds['kind'] == 1) & kinds['movable'])[0].to(a.device)
                        fields = (preservation_fields(sample,audit['filtered_fields'],coupled=True)
                                  if a.all_surface_parameters else audit['filtered_fields'][:, ids, :, :3])
                        if baseline is None:
                            references[index] = detached_fields(fields)
                        anchors.append(float(preservation_error(fields,references[index],frame['dt'])))
                else:
                    frame = data['frames'][record['locator']['frame_index']]
                    value, _ = raw_loss(evaluated_model, pack_graphs([frame], a.device), final_latent=z,
                        self_clearance_weight=1. if group == 'twist' else 0.,
                        surface_dynamics_weight=.5 if group == 'twist' else .25)
                losses[group].append(float(value))
            means = {group: sum(values)/len(values) for group, values in losses.items()}
            if baseline is None:
                baseline = means
            ratios = {group: value/max(baseline[group], 1e-12) for group, value in means.items()}
            anchor = sum(anchors)/len(anchors)
            passed = all(ratio <= (1.02 if a.all_surface_parameters and group in ('twist','grasp') else 1.05)
                         for group,ratio in ratios.items()) and anchor <= .25
            name = f'local{local_gain:g}_free{free_gain:g}'
            row = dict(profile=name, local_gain=local_gain, free_gain=free_gain,
                parameter_delta_interpolation=a.parameter_parent is not None,
                native=means, ratios=ratios, bag_anchor=anchor, cached_guard_passed=passed)
            report['profiles'].append(row); write()
            if local_gain or free_gain:
                # Record only profiles that pass the same cache protections.
                # A saved file remains explicitly unqualified for deployment.
                if passed:
                    torch.save(dict(model=cpu(model.state_dict()), model_config=model.config,
                        step=saved.get('step'),
                        qualified=False, source_checkpoint=str(a.checkpoint),
                        parameter_parent=None if a.parameter_parent is None else str(a.parameter_parent),
                        matching_optimizer_included=False,
                        residual_gain_calibration=row), a.output/(name+'.pt'))
            print(json.dumps(row), flush=True)
    report['status'] = 'DIAGNOSTIC_COMPLETE'
    write()


if __name__ == '__main__':
    main()
