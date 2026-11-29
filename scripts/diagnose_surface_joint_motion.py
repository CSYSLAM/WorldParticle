"""Measure endpoint velocity and quadrature errors on training materials only.

No optimizer, encoder or native solver calls. Teacher states are used for
offline measurements, never to certify autonomous task performance.
"""
import argparse
import collections
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'manifest', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--sources', nargs='+', help='Explicit audited training sources; default is the six continuous materials')
    p.add_argument('--contact-regions', action='store_true', help='Also separate the actual protected, transition and free material regions')
    a = p.parse_args()
    sys.modules['newton'] = None
    sys.modules['warp'] = None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from train_surface_consolidation import Files, digest
    torch.set_num_threads(1)
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'], strict=True)

    def forbid(*args, **kwargs):
        raise AssertionError('No encoder in cached motion diagnostics')

    model.protected_response.hierarchy.forward = forbid
    manifest = json.loads(a.manifest.read_text())
    if manifest['status'] != 'COMPLETE':
        raise ValueError('Complete audited manifest required')
    files = Files()
    frozen = files.get(manifest['checkpoint'], manifest['checkpoint_sha256'])
    for name, value in frozen['model'].items():
        if not name.startswith(('direct_response.surface_additive.', 'direct_response.surface_position.',
                                'direct_response.surface_velocity.')) and not torch.equal(value, saved['model'][name]):
            raise ValueError('Cached latent upstream differs: '+name)
    sources = set(a.sources or [f'grasp_{i:02d}' for i in range(6)])
    observed_sources = set()
    groups = collections.defaultdict(lambda: collections.defaultdict(float))
    samples = 0
    with torch.no_grad():
        for source in manifest['sources']:
            if source['source_id'] not in sources:
                continue
            if source['group'] != 'grasp' or source['mode'] != 'contact':
                raise ValueError('Audited grasp contact data required')
            data = files.get(source['path'], source['sha256'])
            encoded = files.get(source['encoded_path'], source['encoded_sha256'])
            for record in encoded['records']:
                if record['split'] != 'training':
                    raise ValueError('Held-out sources cannot be used for training diagnostics')
                sample = data['samples'][record['locator']['sample_index']]
                frame = sample['frame']
                if frame['provenance']['label_kind'] not in (
                        'PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT', 'PURE_NATIVE_VBD_SAME_OWN_START'):
                    raise ValueError('Independent pure VBD endpoint required')
                observed_sources.add(source['source_id'])
                _, _, audit = supervised_loss(model, sample, 'cpu', final_latent=record['final_latent'],
                                               return_proposal=True)
                scene = audit['scene']
                ids = torch.where((scene.kind == 1) & scene.movable)[0]
                h = frame['dt']
                start, seed = frame['start'], frame['seed']
                target, own = audit['target'], audit['proposal']
                v_seed = sample['contact_packet']['seed_velocity'][:, ids, :3]
                native_q = (target.x[:, ids]-start['x'][:, ids])/h-target.v[:, ids]
                phase = 'early' if frame['provenance']['time_start'] < .2 else (
                    'lift' if frame['provenance']['time_start'] < 2. else 'hold')
                regions = {'': torch.ones(len(ids), dtype=torch.bool)}
                if a.contact_regions:
                    from wp_vbd.contact_correction_cache import restore
                    from wp_vbd.cached_dynamics import state as unpack_state
                    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
                    contact, _, _ = restore(scene, sample['contact_packet'])
                    protected, outer = SurfaceDynamicsDecoder.contact_neighborhood(
                        scene, unpack_state(seed, 'cpu'), contact, ids, 2, outer_ring=True)
                    if len(protected) != 1:
                        raise ValueError('Regional measurements require individual cached queries')
                    regions.update(protected=protected[0], transition=outer[0]&~protected[0], free=~outer[0])
                for region, selected in regions.items():
                    if not bool(selected.any()):
                        continue
                    mass = scene.mass[ids[selected]]
                    mass = mass/mass.sum()
                    def local(v):
                        v = v[:, selected]
                        return v-(v*mass[None, :, None]).sum(1, keepdim=True)
                    target_v = local(target.v[:, ids])
                    for tag, position, velocity in (
                        ('a1', seed['x'][:, ids], v_seed),
                        ('network', own.x[:, ids], own.v[:, ids])):
                        v = local(velocity)
                        q = (position-start['x'][:, ids])/h-velocity
                        row = groups['/'.join(filter(None, (phase, region, tag)))]
                        row['n'] += v.numel()
                        row['velocity_error2'] += float((v-target_v).square().sum())
                        row['velocity_energy'] += float(v.square().sum())
                        row['target_energy'] += float(target_v.square().sum())
                        row['correlation'] += float((v*target_v).sum())
                        row['quadrature_error2'] += float(local(q-native_q).square().sum())
                        row['target_quadrature2'] += float(local(native_q).square().sum())
                samples += 1
    if observed_sources != sources or not samples:
        raise ValueError('Every requested source must contain real training queries')
    if a.sources is None:
        assert samples == 168
    rows = {}
    for name, values in groups.items():
        n = values['n']
        rows[name] = dict(deformation_velocity_rmse=(values['velocity_error2']/n)**.5,
            node_samples=int(n/3),
            deformation_speed_rms=(values['velocity_energy']/n)**.5,
            target_deformation_speed_rms=(values['target_energy']/n)**.5,
            velocity_cosine=values['correlation']/max((values['velocity_energy']*values['target_energy'])**.5, 1e-30),
            endpoint_quadrature_rate_rmse=(values['quadrature_error2']/n)**.5,
            target_quadrature_rate_rms=(values['target_quadrature2']/n)**.5)
    report = dict(status='DIAGNOSTIC_COMPLETE', checkpoint_sha256=digest(a.checkpoint),
        samples=samples, split='training', held_out_used=False, measurements=rows,
        sources=sorted(observed_sources),
        contact_regions=a.contact_regions, script_sha256=digest(__file__),
        encoder_calls=0, optimizer_updates=0, native_calls=0, scope=__doc__)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
