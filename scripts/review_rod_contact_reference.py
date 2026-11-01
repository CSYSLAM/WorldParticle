"""Inspect complete authored rod/contact references before operator admission."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.reference_tape import read_tape
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    identifiers = ('cable.example_cable_initial_rest_pose', 'cable.example_cable_twist')
    examples = {name: make_example(name, reference=False, preserve_defaults=True) for name in identifiers}
    def forbidden(*unused, **kwargs): raise AssertionError('No VBD dynamics during offline reference review')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    def multiply(a, b):
        return np.concatenate((a[..., 3:]*b[..., :3]+b[..., 3:]*a[..., :3]+np.cross(a[..., :3], b[..., :3]),
                               a[..., 3:]*b[..., 3:]-(a[..., :3]*b[..., :3]).sum(-1, keepdims=True)), -1)
    def tangent(q):
        x, y, z, w = np.moveaxis(q, -1, 0)
        return np.stack((2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)), -1)
    results = []
    for identifier in identifiers:
        directory = args.references/identifier; manifest_path = directory/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        assert manifest['status'] == 'PHYSICAL_SUBSTEP_TRACE_READY' and manifest['id'] == identifier
        assert manifest['source_sha'] == '25298aea1691e060c86f95e8d2b773c898c006d3'
        assert manifest['vbd_instances'] == 1 and manifest['frames_completed'] == 360
        example, solvers, _ = examples[identifier]; model = example.model
        assert solvers[0][1] == manifest['solvers'][0]['configuration']
        static_path = directory/manifest['static']['path']
        assert hashlib.sha256(static_path.read_bytes()).hexdigest() == manifest['static']['sha256']
        with np.load(static_path, allow_pickle=False) as archive:
            fields = {key.removeprefix('solver0__model__'): archive[key].copy()
                      for key in archive.files if key.startswith('solver0__model__')}
        for name in ('body_mass', 'body_inv_mass', 'body_inertia', 'body_com', 'body_flags',
                     'joint_type', 'joint_parent', 'joint_child', 'joint_X_p', 'joint_X_c',
                     'shape_body', 'shape_type', 'shape_scale', 'shape_material_ke', 'shape_material_mu'):
            assert np.array_equal(getattr(model, name).numpy(), fields[name]), name
        dynamic = (fields['body_inv_mass'] > 0) & (fields['body_flags'] == int(newton.BodyFlags.DYNAMIC))
        prescribed = np.flatnonzero(~dynamic)
        rods = np.flatnonzero(fields['joint_type'] == int(newton.JointType.ROD))
        parent = fields['joint_parent'][rods]; child = fields['joint_child'][rods]
        assert (parent >= 0).all() and (child >= 0).all()
        previous = None; initial = None; calls = 0; external_changes = 0
        contact_occurrences = 0; max_contacts = 0; reuse = 0; minimum_cosine = 1.
        maximum_origin_norm = 0.; material_changes = set(); control_changes = 0; previous_control = None
        for data, timing in read_tape(directory):
            assert timing['sequence'] == calls and timing['solver_slot'] == 0 and timing['dt'] == example.sim_dt
            assert not timing['observables_requested']
            incoming = data['input__body_q']; outgoing = data['output__body_q']; velocity = data['output__body_qd']
            assert np.isfinite(incoming).all() and np.isfinite(outgoing).all() and np.isfinite(velocity).all()
            if previous is not None:
                assert np.array_equal(previous[0][dynamic], incoming[dynamic])
                assert np.array_equal(previous[1][dynamic], data['input__body_qd'][dynamic])
                external_changes += int(not np.array_equal(previous[0][prescribed], incoming[prescribed]))
            else: initial = incoming.copy()
            count = int(data['contacts_before__rigid_contact_count'][0])
            contact_occurrences += count; max_contacts = max(max_contacts, count)
            reuse += int(not bool(data['aux_before___update_rigid_history']))
            q = outgoing[:, 3:].astype(np.float64); q /= np.linalg.norm(q, axis=-1, keepdims=True)
            a = multiply(q[parent], fields['joint_X_p'][rods, 3:])
            b = multiply(q[child], fields['joint_X_c'][rods, 3:])
            minimum_cosine = min(minimum_cosine, float((tangent(a)*tangent(b)).sum(-1).min()))
            maximum_origin_norm = max(maximum_origin_norm, float(np.linalg.norm(outgoing[:, :3], axis=-1).max()))
            for key, value in data.items():
                if not key.startswith('model_input__'): continue
                name = key.removeprefix('model_input__')
                if name in fields and not np.array_equal(value, fields[name]): material_changes.add(name)
            control = data['control__joint_target_q']
            if previous_control is not None: control_changes += int(not np.array_equal(control, previous_control))
            previous_control = control.copy(); previous = (outgoing, velocity); calls += 1
        assert calls == manifest['physical_vbd_calls'] == 360*example.sim_substeps
        model.state()  # Allocate no reference solver; final source test uses the recorded state.
        example.state_0.body_q.assign(previous[0]); example.state_0.body_qd.assign(previous[1])
        example.sim_time = calls*example.sim_dt
        try: example.test_final(); final = 'PASS'
        except Exception as error: final = 'FAIL: '+repr(error)
        result = {'demo': identifier, 'source_final_check': final, 'physical_substeps': calls,
                  'physical_seconds': calls*example.sim_dt, 'body_count': model.body_count,
                  'rod_relation_count': len(rods), 'dynamic_body_count': int(dynamic.sum()),
                  'prescribed_body_ids': prescribed.tolist(), 'prescribed_pose_changed_substeps': external_changes,
                  'control_target_changed_substeps': control_changes, 'mutable_model_fields_different_from_static': sorted(material_changes),
                  'source_cached_collision_history_substeps': reuse,
                  'source_contact_candidate_occurrences_not_loads': contact_occurrences,
                  'maximum_source_contact_candidates': max_contacts,
                  'minimum_adjacent_material_tangent_cosine': minimum_cosine,
                  'inside_existing_rod_row_domain_cos_gt_minus_0p9': minimum_cosine > -.9,
                  'maximum_body_origin_norm_m': maximum_origin_norm,
                  'final_body_origin_displacement_rms_m': float(np.sqrt(np.square(previous[0][:, :3]-initial[:, :3]).sum(-1).mean())),
                  'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  'static_sha256': manifest['static']['sha256'], 'chunk_hashes_verified': True,
                  'original_source_iterations': manifest['solvers'][0]['configuration']['iterations']}
        results.append(result); print(json.dumps(result, indent=2), flush=True)
    report = {'status': 'REFERENCE_TASK_REVIEW_PASS' if all(row['source_final_check'] == 'PASS' for row in results) else 'REFERENCE_TASK_REVIEW_REQUIRED',
              'results': results, 'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'full_vbd_prediction_calls': 0, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Offline authored source tasks and integration hazards only. Cached collision history and prescribed pose changes are retained as requirements. Candidate records are not actual loads. No new model operator, training admission, native inference or realtime claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    if report['status'] != 'REFERENCE_TASK_REVIEW_PASS': raise SystemExit(1)


if __name__ == '__main__': main()
