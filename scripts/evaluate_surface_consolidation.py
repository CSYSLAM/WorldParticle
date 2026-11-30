"""Replay robot surface tasks with one immutable candidate before long twist.

These are full autonomous rollouts, not cached-loss certificates. This
runner never promotes a default checkpoint or changes authored physics.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', choices=('cloth', 'w1'), default=['cloth', 'w1'])
    parser.add_argument('--cloth-reference', type=Path,
                        default=ROOT/'outputs/cloth_v46/course/native/grasp_06')
    parser.add_argument('--cloth-appearance-reference',type=Path,
                        help='Optional additional pure VBD appearance envelope; only tightens the matched physical reference')
    parser.add_argument('--cloth-drape-fidelity', action='store_true',
                        help='Enable the tighter matched-VBD cloth appearance gate')
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error('Cases must be distinct')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output/'model.pt'
    shutil.copy2(args.checkpoint, checkpoint)
    sha = digest(checkpoint)
    recipe = json.loads(args.recipe.read_text())
    recipe.update(checkpoint=str(checkpoint), checkpoint_sha256=sha,
                  validation_status='SURFACE_CONSOLIDATION_CANDIDATE_NOT_PROMOTED')
    recipe_path = args.output/'recipe.json'
    recipe_path.write_text(json.dumps(recipe, indent=2)+'\n')
    env = dict(os.environ, WP_VBD_NEWTON_ROOT=str((ROOT/recipe['newton_root']).resolve()),
               WP_VBD_STATE_RESIDENCY='native')
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES='', PYGLET_HEADLESS='1', EGL_PLATFORM='surfaceless')
    report = dict(status='RUNNING', checkpoint=str(checkpoint), checkpoint_sha256=sha, cases=[])

    def save():
        target=args.output/'evaluation.json'
        temporary=target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(target)

    def call(command, log_path, environment):
        with log_path.open('w') as log:
            return subprocess.call([sys.executable, *command], cwd=ROOT, env=environment,
                                   stdout=log, stderr=subprocess.STDOUT)

    def offline(name, index):
        recording = args.output/'recordings'/name
        audit_path = args.output/(name+'_audit.json')
        audit = (['scripts/audit_franka_cloth_corner.py', '--reference', str(args.cloth_reference)]
                 if name == 'cloth' else ['scripts/verify_w1_bag_recording.py'])
        if name=='cloth' and args.cloth_appearance_reference:
            audit+=['--appearance-reference',str(args.cloth_appearance_reference)]
        if name=='cloth' and args.cloth_drape_fidelity:
            audit.append('--drape-fidelity')
        code = call([*audit, '--recording', str(recording), '--report', str(audit_path)],
                    args.output/(name+'_audit.log'), cpu_env)
        result = dict(audit_exit_code=code,
                      audit=json.loads(audit_path.read_text()) if audit_path.exists() else {})
        if args.render:
            video = args.output/'videos'/f'{index:02d}_{name}.mp4'
            result['render_exit_code'] = call([recipe['scenes'][name]['renderer'], '--recording',
                str(recording), '--output', str(video)], args.output/(name+'_render.log'), cpu_env)
            result['video'] = str(video)
        result['status'] = 'PASS' if code == 0 and result['audit'].get('status') == 'PASS' else 'FAIL'
        return result

    save()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = []
        for index, name in enumerate(args.cases, 1):
            if digest(checkpoint) != sha:
                raise ValueError('Candidate changed between autonomous tasks')
            row = dict(name=name, status='INFERENCE_RUNNING')
            report['cases'].append(row)
            save()
            print('START', name, flush=True)
            command = ['-u', 'scripts/run_robot_validation.py', '--scene', name, '--recipe',
                str(recipe_path), '--device', 'cuda:0', '--output', str(args.output/'recordings'/name)]
            if name == 'cloth':
                command += ['--execution-policy', 'assembly']
            row['inference_exit_code'] = call(command, args.output/(name+'.log'), env)
            if row['inference_exit_code']:
                row['status'] = 'FAILED_INFERENCE'
            else:
                row['status'] = 'OFFLINE_CHECKING'
                pending.append((row, pool.submit(offline, name, index)))
            save()
        for row, future in pending:
            row.update(future.result())
            save()
    report['checkpoint_unchanged'] = digest(checkpoint) == sha
    passed = report['checkpoint_unchanged'] and all(row['status'] == 'PASS' for row in report['cases'])
    report['status'] = ('ROBOT_TASKS_PASS_PENDING_ORIGINAL_TWIST' if set(args.cases)=={'cloth','w1'}
                        else 'REQUESTED_ROBOT_TASKS_PASS_PENDING_REMAINING_SURFACE_GATES') if passed else 'NEEDS_REFINEMENT'
    save()
    print(report['status'], flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
