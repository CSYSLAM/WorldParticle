"""Compare independent VBD labels at identical starts, controls and macro dt.

Geometric endpoint validity, iterative convergence at fixed dt, and the
fine-step flow comparison are reported separately. Optional exports require
the whole coupled state to pass; no model, solver or optimizer runs here.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def same_input(left, right, name='input'):
    import torch
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.dtype != right.dtype or not torch.equal(left, right):
            raise ValueError('Different physical input: '+name)
    elif isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise ValueError('Different input keys: '+name)
        for key in left:
            same_input(left[key], right[key], name+'.'+str(key))
    elif isinstance(left, (tuple, list)):
        if type(left) != type(right) or len(left) != len(right):
            raise ValueError('Different input sequence: '+name)
        for index, (a, b) in enumerate(zip(left, right)):
            same_input(a, b, name+'.'+str(index))
    elif left != right:
        raise ValueError('Different physical input: '+name)


def query_key(sample):
    frame = sample['frame']
    return (json.dumps(sample['key'], sort_keys=True),
            float(frame['provenance']['time_start']).hex(), float(frame['dt']).hex())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--absolute-speed-tolerance', type=float, default=.001)
    p.add_argument('--relative-tolerance', type=float, default=.05)
    p.add_argument('--expected-queries',type=int,help='Fail if any requested input disappears after Native endpoint filtering')
    p.add_argument('--export-verified-labels', type=Path,
                   help='Export only compared queries from the highest setting after its last convergence pair passes')
    p.add_argument('--export-refinement', type=int,
                   help='Select the independently checked macro-step or refined-flow teacher for export')
    a = p.parse_args()
    if bool(a.export_verified_labels) != (a.export_refinement is not None):
        p.error('Verified export requires an explicit refinement and destination')
    if a.export_verified_labels and a.export_verified_labels.exists():
        raise FileExistsError(a.export_verified_labels)
    if a.absolute_speed_tolerance <= 0 or not 0 < a.relative_tolerance < 1:
        p.error('Positive absolute and fractional relative tolerances required')
    sys.modules['newton'] = sys.modules['warp'] = None
    import torch
    from wp_vbd.cached_dynamics import scene_from_record, state
    from wp_vbd.contact_correction_cache import restore
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    torch.set_num_threads(1)
    sources = []
    for path in a.labels:
        data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if data['schema'] != 'own_input_native_endpoint_v43':
            raise ValueError('Independent same-own-start VBD labels required')
        samples = {query_key(s): s for s in data['samples']}
        if len(samples) != len(data['samples']):
            raise ValueError('Duplicate query keys: '+str(path))
        sources.append(dict(path=path, data=data, samples=samples))
    if len(sources) < 2:
        raise ValueError('At least two label settings required')
    common = sorted(set.intersection(*(set(s['samples']) for s in sources)))
    if not common:
        raise ValueError('No identical query keys')
    if a.expected_queries is not None and len(common)!=a.expected_queries:
        raise ValueError('Missing requested queries; never certify only the surviving subset')
    first = sources[0]
    settings = set()
    for source in sources:
        data = source['data']
        setting = (data['reference_refinement'], data['native_iterations'])
        if setting in settings:
            raise ValueError('Duplicate refinement/iteration setting')
        settings.add(setting)
        source['setting'] = setting
        for field in ('parent_checkpoint_sha256', 'run', 'reference_pose_contract', 'reference_numerical_adaptation'):
            same_input(first['data'][field], data[field], field)
        for key in common:
            baseline = first['samples'][key]
            sample = source['samples'][key]
            for field in ('dt', 'start', 'seed', 'scene'):
                same_input(baseline['frame'][field], sample['frame'][field], field)
            same_input(baseline['native_joint_target'], sample['native_joint_target'], 'control')
            if not sample['frame']['provenance']['endpoint_audit']['valid']:
                raise ValueError('Geometrically invalid endpoint')
    regions = []
    for key in common:
        sample = first['samples'][key]
        frame = sample['frame']
        scene, _ = scene_from_record(frame['scene'])
        ids = torch.where((scene.kind == 1) & scene.movable)[0]
        contact, _, _ = restore(scene, sample['contact_packet'])
        _, outer = SurfaceDynamicsDecoder.contact_neighborhood(
            scene, state(frame['seed'], 'cpu'), contact, ids, 2,
            outer_ring=True, minimum_depth=-.004)
        if outer.shape[0] != 1 or not bool((~outer).any()):
            raise ValueError('An individual query with a free cloth region is required')
        regions.append((ids, ~outer[0], scene.mass[ids], scene, outer[0]))

    def local(value, selected, mass):
        v = value[:, selected]
        weights = mass[selected]/mass[selected].sum()
        return v-(v*weights[None, :, None]).sum(1, keepdim=True)

    def vectors(source):
        result = {'velocity': [], 'motion': [], 'quadrature': [], 'position': []}
        names=('material_velocity','material_motion','contact_velocity','contact_motion',
               'body_velocity','body_motion','body_angular_surface_speed','body_rotation_surface_rate')
        result.update({name:[] for name in names})
        from wp_vbd import math3d as so3
        for key, (ids, selected, mass, scene, outer) in zip(common, regions):
            f = source['samples'][key]['frame']
            x = f['target']['x'][:, ids]
            v = f['target']['v'][:, ids]
            motion = (x-f['start']['x'][:, ids])/f['dt']
            for name, value in (('velocity', v), ('motion', motion),
                                ('quadrature', motion-v), ('position', x)):
                result[name].append(local(value, selected, mass))
            result['material_velocity'].append(v)
            result['material_motion'].append(motion)
            result['contact_velocity'].append(v[:,outer])
            result['contact_motion'].append(motion[:,outer])
            bodies=torch.where(scene.body&scene.movable)[0]
            radius=scene.body_radius[bodies].clamp_min(.005)[None,:,None]
            result['body_velocity'].append(f['target']['v'][:,bodies])
            result['body_motion'].append((f['target']['x'][:,bodies]-f['start']['x'][:,bodies])/f['dt'])
            result['body_angular_surface_speed'].append(f['target']['omega'][:,bodies]*radius)
            delta=so3.multiply(f['target']['q'][:,bodies],so3.conjugate(f['start']['q'][:,bodies]))
            result['body_rotation_surface_rate'].append(so3.log(delta)*radius/f['dt'])
        return result

    def rms(values):
        flat=torch.cat([v.reshape(-1) for v in values])
        return float(flat.square().mean().sqrt()) if flat.numel() else 0.

    for source in sources:
        source['vectors'] = vectors(source)
    rows = []
    for source in sources:
        r, i = source['setting']
        rows.append(dict(path=str(source['path'].resolve()), refinement=r, iterations=i,
            sha256=hashlib.file_digest(source['path'].open('rb'),'sha256').hexdigest(),
            geometrically_valid=True, queries=len(common),
            **{k+'_rms': rms(v) for k, v in source['vectors'].items()}))
    comparisons = []
    for refinement in sorted({s['setting'][0] for s in sources}):
        group = sorted((s for s in sources if s['setting'][0] == refinement), key=lambda s:s['setting'][1])
        for before, after in zip(group, group[1:]):
            errors = {k: [b-c for b, c in zip(before['vectors'][k], after['vectors'][k])]
                      for k in ('velocity', 'motion', 'position')}
            query_checks=[{} for _ in common]
            checked=('velocity','motion','material_velocity','material_motion','contact_velocity','contact_motion',
                     'body_velocity','body_motion','body_angular_surface_speed','body_rotation_surface_rate')
            for name in checked:
                for index,(own,reference) in enumerate(zip(before['vectors'][name],after['vectors'][name])):
                    error=rms([own-reference]);limit=a.absolute_speed_tolerance+a.relative_tolerance*rms([reference])
                    query_checks[index][name]=dict(rmse=error,tolerance=limit,ratio=error/limit)
            ratios=[value['ratio'] for check in query_checks for value in check.values()]
            comparisons.append(dict(refinement=refinement,
                iterations_before=before['setting'][1], iterations_after=after['setting'][1],
                velocity_rmse=rms(errors['velocity']), motion_rate_rmse=rms(errors['motion']),
                position_rmse=rms(errors['position']), maximum_query_tolerance_ratio=max(ratios),
                query_checks=query_checks,
                within_declared_tolerance=max(ratios) <= 1))
    latest = [max((s for s in sources if s['setting'][0] == r), key=lambda s:s['setting'][1])
              for r in sorted({s['setting'][0] for s in sources})]
    distance_to_highest = []
    for reference in latest:
        for source in sources:
            if source['setting'][0] != reference['setting'][0] or source is reference:
                continue
            distance_to_highest.append(dict(refinement=source['setting'][0],
                iterations=source['setting'][1], highest_iterations=reference['setting'][1],
                **{k+'_rmse': rms([b-c for b, c in zip(source['vectors'][k], reference['vectors'][k])])
                   for k in ('velocity', 'motion', 'position')}))
    cross_step = []
    for coarse, fine in zip(latest, latest[1:]):
        cross_step.append(dict(coarse_refinement=coarse['setting'][0], fine_refinement=fine['setting'][0],
            coarse_iterations=coarse['setting'][1], fine_iterations=fine['setting'][1],
            **{k+'_rmse': rms([b-c for b, c in zip(coarse['vectors'][k], fine['vectors'][k])])
               for k in ('velocity', 'motion', 'position')}))
    result = dict(status='DIAGNOSTIC_COMPLETE', diagnostic_only=True, queries=len(common),
        convergence_scope='whole_coupled_state_v2',
        query_keys=common, region='Outside actual contact neighborhood plus three topology rings',
        minimum_candidate_depth_m=-.004,
        rigid_translation_removed='Mass-weighted mean removed separately in this free region',
        input_identity='Exact starts, A1 seeds, scene tensors, controls, macro dt and Native policy',
        tolerance=dict(absolute_speed_m_s=a.absolute_speed_tolerance, relative=a.relative_tolerance,
                       rule='Every query: free deformation, full material, contact-zone and movable-body rates each <= absolute + relative * reference RMS; angular rates scaled by body radius'),
        rows=rows, fixed_dt_convergence=comparisons, distance_to_highest=distance_to_highest,
        cross_step_comparisons=cross_step,
        native_calls=0, encoder_calls=0, optimizer_updates=0,
        scope='Geometric validity does not establish convergence. This small probe certifies no model or task.',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    if a.export_verified_labels:
        source = next((s for s in latest if s['setting'][0] == a.export_refinement), None)
        if source is None:
            raise ValueError('Export resolution was not compared')
        if source['data'].get('training_prohibited',False):
            raise ValueError('Evaluation-only inputs must never be promoted into training labels')
        pair = next((r for r in comparisons if r['refinement'] == a.export_refinement
                     and r['iterations_after'] == source['setting'][1]), None)
        if pair is None or not pair['within_declared_tolerance']:
            raise ValueError('Highest teacher has no passing independent convergence companion')
        verified = copy.deepcopy({k:v for k,v in source['data'].items() if k != 'samples'})
        verified['samples'] = [copy.deepcopy(source['samples'][key]) for key in common]
        verified.update(diagnostic_only=False, valid_for_training=True,
            label_role='same_step_endpoint' if a.export_refinement == 1 else 'refined_flow',
            convergence_check=dict(report=str(a.output.resolve()),
                convergence_scope='whole_coupled_state_v2',
                report_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),
                source_path=str(source['path'].resolve()),
                source_sha256=next(r['sha256'] for r in rows if r['path']==str(source['path'].resolve())),
                compared_query_count=len(common), refinement=a.export_refinement,
                iterations=source['setting'][1], maximum_query_tolerance_ratio=pair['maximum_query_tolerance_ratio'],
                scope='Only the exported exact queries; not a solver-wide convergence guarantee'),
            endpoint_audits=[s['frame']['provenance']['endpoint_audit'] for s in verified['samples']])
        for sample in verified['samples']:
            sample['frame']['provenance']['label_role'] = verified['label_role']
        a.export_verified_labels.parent.mkdir(parents=True, exist_ok=True)
        temporary = a.export_verified_labels.with_suffix('.pt.tmp')
        torch.save(verified, temporary)
        temporary.replace(a.export_verified_labels)
        a.export_verified_labels.with_suffix('.json').write_text(json.dumps(
            {k:v for k,v in verified.items() if k != 'samples'}, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
