"""Qualify one shared checkpoint against all three complete surface tasks.

This reads saved autonomous results and runs the existing independent audits.
It never changes model defaults, reruns dynamics, trains or promotes a model.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def initial_digest(path):
    import numpy as np
    with np.load(path / 'trajectory.npz') as tape:
        value = hashlib.sha256()
        for key in ('particle_position', 'body_pose', 'faces', 'particle_material_rest'):
            if key not in tape:
                continue
            array = tape[key] if key in ('faces', 'particle_material_rest') else tape[key][0]
            value.update(key.encode())
            value.update(str(array.dtype).encode())
            value.update(str(array.shape).encode())
            value.update(array.tobytes())
        return value.hexdigest()


def twist_similarity(audit, limits):
    """Compare fixed geometry/time curves, catching a static or stiff substitute."""
    import numpy as np
    errors = []
    values = {}
    def upper(name, value, maximum):
        values[name] = dict(value=value, maximum=maximum)
        if not math.isfinite(value) or value > maximum:
            errors.append(name + ' exceeds frozen regression margin')
    try:
        upper('shape_rms_m', float(audit['full_trajectory_shape_rms_m']), limits['maximum_shape_rms_m'])
        phases = audit['phase_shape_rms']
        if [r['seconds'] for r in phases] != [r['seconds'] for r in limits['phase_shape_rms']]:
            errors.append('Different twist phase boundaries')
        else:
            for index, (row, rule) in enumerate(zip(phases, limits['phase_shape_rms'])):
                upper('phase_' + str(index) + '_shape_rms_m', float(row['shape_rms_m']), rule['maximum_shape_rms_m'])
        model, reference = audit['model_motion_and_folds'], audit['reference_motion_and_folds']
        upper('speed_m_s', float(model['maximum_display_interval_particle_speed_m_s']), limits['maximum_speed_m_s'])
        upper('acceleration_p99_m_s2', float(model['p99_display_interval_particle_acceleration_m_s2']), limits['maximum_acceleration_p99_m_s2'])
        for key, maximum in limits['maximum_fold_curve_mae_rad'].items():
            a, b = np.asarray(model[key]), np.asarray(reference[key])
            if a.shape != (limits['curve_samples'],) or b.shape != a.shape:
                errors.append('Different saved fold sampling: ' + key)
            else:
                upper(key + '_mae', float(np.abs(a - b).mean()), maximum)
    except (KeyError, TypeError, ValueError) as error:
        errors.append('Missing or malformed similarity evidence: ' + repr(error))
    return dict(status='PASS' if not errors else 'FAIL', errors=errors, values=values)


def preflight(name, folder, rule, checkpoint_sha, newton_sha):
    filename = 'recording.json' if name == 'twist' else 'run.json'
    run = json.loads((folder / filename).read_text())
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)
    check(run.get('checkpoint_sha256') == checkpoint_sha, 'Checkpoint mismatch: all tasks must use the same supplied weights')
    check(run.get('newton_source', {}).get('revision') == newton_sha, 'Pinned Newton revision mismatch')
    check(run.get('device', '').startswith('cuda'), 'Full GPU inference recording required')
    check(run.get('teacher_trajectory_reads') == 0, 'Inference must not read teacher trajectories')
    check(math.isclose(run.get('physical_seconds', -1.), rule['seconds'], rel_tol=0., abs_tol=1e-7), 'Incomplete physical timeline')
    if name == 'twist':
        check(run.get('status') == 'MODEL_RECORDING_COMPLETE', 'Incomplete original twist')
        check(run.get('frames') == rule['frames'] and run.get('requested_frames') == rule['frames'], 'Full original twist frame count required')
        calls = run.get('neural_response', {}).get('calls')
        check(run.get('physical_substeps_per_frame') == rule['substeps'], 'Original twist substep budget changed')
        check(run.get('new_optimizer_updates') == 0, 'Weights must not train during inference')
        native_calls = run.get('full_vbd_prediction_calls')
        check(isinstance(native_calls, dict) and not any(native_calls.values()), 'No VBD inference fallback allowed')
        check(run.get('all_model_tensor_values_unchanged') is True, 'Original twist weights changed during inference')
    else:
        check(run.get('status') == 'COMPLETE', 'Incomplete robot task')
        check(run.get('frames_completed') == rule['frames'] and run.get('frames_requested') == rule['frames'], 'Full robot frame count required')
        check(run.get('full_authored_timeline_recorded') is True, 'Authored timeline not covered')
        check(run.get('mode') == 'shared_network_inference', 'Autonomous neural inference required')
        check(not any(run.get('forbidden_solver_calls', {'missing': 1}).values()), 'Native dynamics forbidden during inference')
        check(run.get('substeps') == rule['substeps'], 'Robot substep budget changed')
        check(run.get('new_optimizer_updates', run.get('optimizer_updates')) == 0, 'Weights must not train during inference')
        calls = run.get('nn_backbone_calls')
        check(initial_digest(folder) == rule['initial_sha256'], 'Initial asset geometry/material rest changed')
        for key, expected in rule['expected'].items():
            check(run.get(key) == expected, 'Fixed physical/control configuration changed: ' + key)
    steps = run.get('physical_substeps')
    minimum = rule['frames'] * rule['substeps']
    maximum = rule.get('maximum_physical_substeps', minimum)
    check(isinstance(steps, int) and minimum <= steps <= maximum, 'Actual physical steps exceed the frozen numerical budget')
    check(calls == steps, 'Expected one network call per physical substep')
    return dict(status='PASS' if not errors else 'FAIL', errors=errors,
                metadata_sha256=digest(folder / filename), checkpoint_sha256=run.get('checkpoint_sha256'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--twist-recording', type=Path, required=True)
    p.add_argument('--cloth-recording', type=Path, required=True)
    p.add_argument('--bag-recording', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/surface_regression_gate.json')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(a.config.read_text())
    checkpoint_sha = digest(a.checkpoint)
    folders = {name: getattr(a, name + '_recording').resolve() for name in ('twist', 'cloth', 'bag')}
    report = dict(status='RUNNING', checkpoint=str(a.checkpoint.resolve()),
                  checkpoint_sha256=checkpoint_sha, config_sha256=digest(a.config), cases={},
                  scope=config['scope'])
    def save():
        temporary = a.output / 'report.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(a.output / 'report.json')
    save()
    for name, folder in folders.items():
        try:
            report['cases'][name] = preflight(name, folder, config['cases'][name], checkpoint_sha, config['newton_sha'])
        except Exception as error:
            report['cases'][name] = dict(status='FAIL', errors=[repr(error)])
    if any(row['status'] != 'PASS' for row in report['cases'].values()):
        report['status'] = 'FAIL_RECORDING_CONTRACT'
        save()
        print(report['status'], flush=True)
        return 1
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', WP_VBD_NEWTON_ROOT=str(ROOT / config['newton_root']))
    for name in ('twist', 'cloth'):
        reference = ROOT / config[name + '_reference']
        checked = reference / 'trajectory.npz' if reference.is_dir() else reference
        if digest(checked) != config[name + '_reference_sha256']:
            report.update(status='FAIL_REFERENCE_CHANGED', error=name + ' frozen reference identity differs')
            save()
            return 1
    commands = {
        'twist': ['scripts/audit_official_cloth_twist.py', '--reference', str(ROOT / config['twist_reference'])],
        'cloth': ['scripts/audit_franka_cloth_corner.py', '--reference', str(ROOT / config['cloth_reference'])],
        'bag': ['scripts/verify_w1_bag_recording.py'],
    }
    for name, command in commands.items():
        result_path = a.output.resolve() / (name + '.json')
        command = [sys.executable, *command, '--recording', str(folders[name]), '--report', str(result_path)]
        with (a.output / (name + '.log')).open('w') as log:
            code = subprocess.call(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        report['cases'][name].update(audit_exit_code=code, audit=result,
                                    status='PASS' if code == 0 and result.get('status') == 'PASS' else 'FAIL')
        if name == 'twist' and result:
            similarity = twist_similarity(result, config['cases']['twist']['similarity_limits'])
            report['cases'][name]['similarity'] = similarity
            if similarity['status'] != 'PASS':
                report['cases'][name]['status'] = 'FAIL'
        save()
        print(name, report['cases'][name]['status'], flush=True)
    report['checkpoint_unchanged'] = digest(a.checkpoint) == checkpoint_sha
    passed = report['checkpoint_unchanged'] and all(row['status'] == 'PASS' for row in report['cases'].values())
    report['status'] = 'NUMERICAL_PASS_REQUIRES_VIDEO_REVIEW' if passed else 'FAIL_TASK_REGRESSION'
    save()
    print(report['status'], flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
