"""Check physical-call trace integrity without granting training admission."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

from wp_vbd.reference_tape import TRACE_FEATURE_SET, read_tape


def validate(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['status'] != 'PHYSICAL_SUBSTEP_TRACE_READY':
        raise ValueError('Incomplete or failed trace cannot pass integrity checks')
    if manifest.get('trace_feature_set') not in (TRACE_FEATURE_SET,4):
        raise ValueError('Trace predates mutable-model/control completeness; retained for diagnosis, recapture required')
    static_path = directory / manifest['static']['path']
    if hashlib.sha256(static_path.read_bytes()).hexdigest() != manifest['static']['sha256']:
        raise ValueError('Static asset definition changed')
    with np.load(static_path, allow_pickle=False) as archive:
        dahl = {}
        for solver in manifest['solvers']:
            prefix = f'solver{solver["slot"]}__definition__'
            eps, tau = prefix + 'joint_dahl_eps_max', prefix + 'joint_dahl_tau'
            dahl[solver['slot']] = eps in archive and bool(np.any((archive[eps] > 0) & (archive[tau] > 0)))
    counts = {row['slot']: 0 for row in manifest['solvers']}
    frame_ids = set()
    forces = {'particle_f': 0., 'body_f': 0.}
    minimum_dt, maximum_dt = float('inf'), 0.
    field_count = set()
    calls = 0
    external_records=0;notifications=0;restarts=0;maximum_soft_contacts=0
    for fields, metadata in read_tape(directory):
        assert metadata['sequence'] == calls
        slot = metadata['solver_slot']
        solver = manifest['solvers'][slot]
        if manifest['trace_feature_set']==4:
            expected=[]
            if solver['particle_count']:expected.extend(('particle_mass','particle_inv_mass'))
            if solver['body_count']:expected.extend(('body_mass','body_inv_mass','body_com','body_inertia','body_inv_inertia'))
            for owner in ('model_input','model_output'):
                for name in expected:
                    if owner+'__'+name not in fields:raise ValueError('Missing per-call external inertial property: '+owner+'__'+name)
                    if not np.isfinite(fields[owner+'__'+name]).all():raise ValueError('Nonfinite external inertial property')
            if 'coupling_notifications_since_last_call' not in metadata:raise ValueError('Missing coupling event history')
            events=metadata['coupling_notifications_since_last_call'];notifications+=len(events)
            for event in events:
                if type(event['iteration_restart']) is not bool or not np.isfinite(event['entry_dt']) or event['entry_dt']<0:
                    raise ValueError('Invalid coupling notification')
                restarts+=int(event['iteration_restart'])
            external_records+=1
        assert solver['slot'] == slot and metadata['dt'] > 0
        minimum_dt = min(minimum_dt, metadata['dt'])
        maximum_dt = max(maximum_dt, metadata['dt'])
        counts[slot] += 1
        frame_ids.add(metadata['frame'])
        for owner in ('input', 'output'):
            core = ('particle_q', 'particle_qd') if solver['particle_count'] else ()
            core += ('body_q', 'body_qd') if solver['body_count'] else ()
            for key in core:
                array = fields[owner + '__' + key]
                assert np.isfinite(array).all(), (owner, key, calls)
                if key == 'body_q':
                    assert np.max(np.abs(np.linalg.norm(array[:, 3:], axis=-1) - 1)) < 2e-4
        for key in forces:
            array = fields.get('input__' + key)
            if array is not None and array.size:
                assert np.isfinite(array).all(), (key, calls)
                forces[key] = max(forces[key], float(np.abs(array).max()))
        if dahl[slot] and not solver['configuration']['integrate_with_external_rigid_solver']:
            for owner in ('aux_before', 'aux_after'):
                for key in ('joint_sigma_prev', 'joint_kappa_prev', 'joint_dkappa_prev'):
                    assert owner + '__' + key in fields
        if solver['configuration']['particle_enable_self_contact']:
            for owner in ('self_contact_before', 'self_contact_after'):
                for key in ('vertex_colliding_triangles_count', 'edge_colliding_edges_count'):
                    assert owner + '__' + key in fields
        field_count.add(len(fields))
        count=fields.get('contacts_before__soft_contact_count')
        if count is not None and count.size:maximum_soft_contacts=max(maximum_soft_contacts,int(count.reshape(-1)[0]))
        calls += 1
    assert calls == manifest['physical_vbd_calls'] and all(counts.values())
    assert frame_ids == set(range(manifest['frames_completed']))
    return {'id': manifest['id'], 'status': 'TRACE_INTEGRITY_PASS', 'frames': manifest['frames_completed'], 'vbd_calls': calls, 'calls_by_solver_slot': counts, 'dt_range': [minimum_dt, maximum_dt], 'maximum_external_wrench_component': forces, 'fields_per_record_range': [min(field_count), max(field_count)], 'compressed_bytes': manifest['compressed_bytes'], 'training_admission': False,
        'external_inertial_snapshot_records':external_records,'coupling_notifications':notifications,'coupling_restart_notifications':restarts,'maximum_soft_contacts':maximum_soft_contacts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / '.local/official_substeps_v1')
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/official_substeps/integrity.json')
    args = parser.parse_args()
    rows = []
    for path in sorted(args.directory.glob('*/manifest.json')):
        if args.only and path.parent.name not in args.only:
            continue
        try:
            row = validate(path.parent)
        except Exception as error:
            row = {'id': path.parent.name, 'status': 'TRACE_INTEGRITY_FAILED', 'error': repr(error), 'training_admission': False}
        rows.append(row)
        print(row['id'], row['status'], flush=True)
    report = {'processed': len(rows), 'integrity_pass': sum(row['status'] == 'TRACE_INTEGRITY_PASS' for row in rows), 'results': rows, 'training_admission': False, 'scope': 'Hashes, finite physical state, time indices, per-slot ownership and required observed fields. No complete restart, operator admission or new-model rollout claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    return int(not rows or any(row['status'] != 'TRACE_INTEGRITY_PASS' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
