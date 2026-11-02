"""Measure complete authored rod pose/command motion and material domain."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def rotate(q, v):
    return v+2*np.cross(q[..., :3], np.cross(q[..., :3], v)+q[..., 3:]*v)


def multiply(a, b):
    return np.concatenate((a[..., 3:]*b[..., :3]+b[..., 3:]*a[..., :3]+np.cross(a[..., :3], b[..., :3]),
                           a[..., 3:]*b[..., 3:]-(a[..., :3]*b[..., :3]).sum(-1, keepdims=True)), -1)


def normalized(value):
    value = value.astype(np.float64)
    return value/np.linalg.norm(value, axis=-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    from wp_vbd.reference_tape import read_tape
    manifest = json.loads((args.tape/'manifest.json').read_text())
    assert manifest['status'] == 'PHYSICAL_SUBSTEP_TRACE_READY' and manifest['authored_final_check'] == 'PASS'
    assert manifest['vbd_instances'] == 1
    static = args.tape/manifest['static']['path']
    assert hashlib.sha256(static.read_bytes()).hexdigest() == manifest['static']['sha256']
    with np.load(static, allow_pickle=False) as archive:
        data = {key.removeprefix('solver0__model__'): archive[key] for key in archive.files if key.startswith('solver0__model__')}
    mobile = data['body_inv_mass'] > 0
    radius = np.zeros(len(mobile))
    for body, transform, bound, margin in zip(data['shape_body'], data['shape_transform'], data['shape_collision_radius'], data['shape_margin']):
        if body >= 0:
            radius[body] = max(radius[body], np.linalg.norm(transform[:3]-data['body_com'][body])+bound+margin)
    # This pinned public enum value is recorded explicitly in the static rod
    # definition. Avoid importing/initializing Warp or any solver for a tape audit.
    from wp_vbd.training_scope import load_scope
    scope = load_scope(ROOT)
    assert manifest['source_sha'] == scope['newton_sha']
    import sys as _sys
    _sys.path.insert(0, '/home/oem/code/engine/newton')
    import newton
    rods = np.flatnonzero(data['joint_type'] == int(newton.JointType.ROD))
    pairs = np.stack((data['joint_parent'][rods], data['joint_child'][rods]), -1)
    anchor_p, anchor_c = data['joint_X_p'][rods, 3:].astype(np.float64), data['joint_X_c'][rods, 3:].astype(np.float64)
    previous = None
    maximum_motion = maximum_command = 0.
    minimum_cosine = 1.
    maximum_motion_at = maximum_command_at = minimum_cosine_at = None
    calls = 0
    for fields, timing in read_tape(args.tape):
        assert timing['sequence'] == calls and timing['solver_slot'] == 0
        incoming, output = fields['input__body_q'], fields['output__body_q']
        assert np.isfinite(incoming).all() and np.isfinite(output).all()
        def com(pose):
            return pose[:, :3].astype(np.float64)+rotate(normalized(pose[:, 3:]), data['body_com'])
        def travel(a, b):
            qa, qb = normalized(a[:, 3:]), normalized(b[:, 3:])
            conjugate = qa.copy()
            conjugate[:, :3] *= -1
            delta = multiply(qb, conjugate)
            angle = 2*np.arctan2(np.linalg.norm(delta[:, :3], axis=-1), np.abs(delta[:, 3]))
            return np.linalg.norm(com(b)-com(a), axis=-1)+radius*angle
        movement = travel(incoming, output)
        if movement.max() > maximum_motion:
            maximum_motion, maximum_motion_at = float(movement.max()), {'step': calls, 'body': int(movement.argmax())}
        if previous is not None:
            assert np.array_equal(previous[mobile], incoming[mobile]), 'Unexpected edits of dynamic rod poses between calls'
            commands = travel(previous, incoming)
            if commands.max() > maximum_command:
                maximum_command, maximum_command_at = float(commands.max()), {'step': calls, 'body': int(commands.argmax())}
        for phase, pose in [('input', incoming), ('output', output)]:
            q = normalized(pose[:, 3:])
            qa, qb = multiply(q[pairs[:, 0]], anchor_p), multiply(q[pairs[:, 1]], anchor_c)
            tangent_p = rotate(qa, np.array([0., 0., 1.]))
            tangent_c = rotate(qb, np.array([0., 0., 1.]))
            cosine = (tangent_p*tangent_c).sum(-1)
            if cosine.min() < minimum_cosine:
                minimum_cosine = float(cosine.min())
                minimum_cosine_at = {'step': calls, 'phase': phase, 'source_joint': int(rods[cosine.argmin()])}
        previous = output
        calls += 1
    assert calls == manifest['physical_vbd_calls']
    result = {'status': 'COMPLETE_ROD_SOURCE_POSE_DOMAIN_AUDITED', 'demo': manifest['id'], 'physical_calls': calls,
              'frames': manifest['frames_completed'], 'original_final_check': manifest['authored_final_check'],
              'maximum_native_pose_surface_motion_bound_m': maximum_motion, 'maximum_motion_at': maximum_motion_at,
              'maximum_external_prescribed_surface_command_bound_m': maximum_command, 'maximum_command_at': maximum_command_at,
              'dynamic_pose_continuity_bitexact': True, 'minimum_neighbor_material_tangent_cosine': minimum_cosine,
              'minimum_cosine_at': minimum_cosine_at, 'all_endpoints_in_existing_rod_material_domain': minimum_cosine > -.9,
              'manifest_sha256': hashlib.sha256((args.tape/'manifest.json').read_bytes()).hexdigest(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'scope': 'Complete original teacher endpoint/command pose audit. Surface travel uses translation plus bounding-radius times shortest rotation; it does not certify interpolated shape CCD, contact history, source convergence or new-model accuracy.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
