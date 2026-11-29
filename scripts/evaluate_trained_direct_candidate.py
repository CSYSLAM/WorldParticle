"""Freeze a completed direct-response phase and audit full GPU robot tasks.

The normal selection follows the fixed-development selection rule. When
that rule retains the initial control, a positive update requires a diagnostic
flag; the report and recipe retain that distinction.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
AUDITS = {
    'cloth': 'audit_franka_cloth_corner.py',
    'w1': 'verify_w1_bag_recording.py',
    'piper': 'audit_piper_soft_place.py',
}


def choose_checkpoint(training, report, diagnose_best_trained):
    update = report.get('selected_update', 0)
    diagnostic = update == 0
    if diagnostic:
        if not diagnose_best_trained:
            raise ValueError('Selection retained the initial control. Use --diagnose-best-trained only for an explicitly unaccepted diagnostic.')
        initial = next(row for row in report['validation']
                       if row['suite'] == 'fixed_10_development' and row['update'] == 0)
        expected = sorted(window['dataset'] for window in initial['windows'])
        candidates = []
        for row in report['validation']:
            windows = row.get('windows', [])
            if row['suite'] != 'fixed_10_development' or row['update'] <= 0 or not windows:
                continue
            if not all('loss' in w and math.isfinite(w['loss']) for w in windows):
                continue
            if sorted(window['dataset'] for window in windows) != expected:
                continue
            if not (training / f"step_{row['update']:06d}.pt").is_file():
                continue
            candidates.append((sum(w['loss'] for w in windows) / len(windows), row['update']))
        if not candidates:
            raise ValueError('No finite positive trained checkpoint available')
        _, update = min(candidates)
    checkpoint = training / f'step_{update:06d}.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint, update, diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--base-recipe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', choices=tuple(AUDITS), default=['cloth', 'w1', 'piper'])
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--diagnose-best-trained', action='store_true')
    parser.add_argument('--final-update', action='store_true', help='Explicitly inspect the last completed trained update, even when development selects another checkpoint')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    training = args.training.resolve()
    while True:
        if args.wait and not (training / 'training.json').exists():
            time.sleep(10)
            continue
        report = json.loads((training / 'training.json').read_text())
        if report['status'] != 'RUNNING':
            break
        if not args.wait:
            raise ValueError('Training is running; use --wait or wait for completion')
        time.sleep(10)
    if report['status'] != 'COMPLETED':
        raise ValueError('Training did not complete: ' + report['status'])
    if args.final_update:
        update=report['completed_updates']
        if update<=0:raise ValueError('A positive completed update is required')
        checkpoint=training/f'step_{update:06d}.pt'
        if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
        diagnostic=update!=report.get('selected_update')
    else:
        checkpoint, update, diagnostic = choose_checkpoint(training, report, args.diagnose_best_trained)
    output = args.output.resolve()
    digest = hashlib.file_digest(checkpoint.open('rb'), 'sha256').hexdigest()
    policy = ('Best positive trained update; none met the development selection threshold; diagnostic and unaccepted'
              if diagnostic else 'Best fixed-development trained update; pending full task and visual review')
    if args.final_update:policy=f"Explicit final completed update {update}; fixed-development selection is {report.get('selected_update')}; pending full task acceptance"
    recipe = json.loads(args.base_recipe.read_text())
    recipe.update(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                  architecture=report['architecture'],
                  validation_status='FROZEN_TRAINED_DIAGNOSTIC' if diagnostic else 'FROZEN_TRAINED_PENDING_FULL_TASKS',
                  selection_policy=policy)
    recipe_path = output.parent / (output.name + '_recipe.json')
    command = [sys.executable, str(ROOT / 'scripts/run_robot_demo_suite.py'),
               '--recipe', str(recipe_path), '--cases', *args.cases,
               '--execution-policy', 'fused_graph', '--output', str(output), '--parallel-render']
    selection = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                     update=update, diagnostic_only=diagnostic, selection_policy=policy)
    if args.dry_run:
        print(json.dumps(dict(selection=selection, command=command), indent=2))
        return
    if output.exists():
        raise FileExistsError('Preserve previous evidence; choose a new output: ' + str(output))
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    if recipe_path.exists():
        raise FileExistsError(recipe_path)
    recipe_path.write_text(json.dumps(recipe, indent=2) + '\n')
    env = dict(os.environ, WP_VBD_NEWTON_ROOT=str(ROOT / recipe['newton_root']))
    env.setdefault('TORCHINDUCTOR_CACHE_DIR', str(ROOT / '.local/p0/torchinductor'))
    env.setdefault('PYTHONUNBUFFERED', '1')
    code = subprocess.call(command, cwd=ROOT, env=env)
    if code:
        raise SystemExit(code)
    env.update(CUDA_VISIBLE_DEVICES='')
    review = dict(status='RUNNING', cases={}, **selection)
    for name in args.cases:
        target = output / 'audits' / (name + '.json')
        target.parent.mkdir(exist_ok=True)
        with target.with_suffix('.log').open('w') as log:
            code = subprocess.call([sys.executable, str(ROOT / 'scripts' / AUDITS[name]),
                                    '--recording', str(output / 'recordings' / name),
                                    '--report', str(target)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if not target.exists():
            raise RuntimeError('Saved-state audit failed to execute: ' + name)
        audit = json.loads(target.read_text())
        # Some audits return 1 on a valid FAIL report; keep the failure and
        # continue the remaining tasks rather than losing their evidence.
        if audit.get('status') not in ('PASS', 'FAIL') or (code and not (code == 1 and audit['status'] == 'FAIL')):
            raise RuntimeError('Saved-state audit did not complete normally: ' + name)
        review['cases'][name] = audit
        (output / 'review.json').write_text(json.dumps(review, indent=2) + '\n')
        print(name, review['cases'][name]['status'], flush=True)
    review['status'] = ('AUTOMATED_TASKS_PASS_REQUIRES_VISUAL_REVIEW'
                        if all(row['status'] == 'PASS' for row in review['cases'].values())
                        else 'COMPLETE_WITH_FAILURES')
    (output / 'review.json').write_text(json.dumps(review, indent=2) + '\n')
    print(review['status'], flush=True)


if __name__ == '__main__':
    main()
