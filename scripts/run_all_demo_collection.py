"""Supervise serial all-demo capture, retry, integrity and factual coverage."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/all_demo_collection.json')
    parser.add_argument('--after-pid', type=int, help='Wait for an already running serial collector before starting')
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/official_substeps/collection_job.json')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = args.report
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'RUNNING', 'pid': os.getpid(), 'config': config, 'started_unix': time.time(), 'stages': [], 'training_started_by_this_job': False}
    begin = time.monotonic()
    current = None
    def persist():
        report['seconds'] = time.monotonic() - begin
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(output)
    def budget():
        if time.monotonic() - begin > config['maximum_pipeline_seconds']:
            raise RuntimeError('Explicit collection wall-time budget reached')
        path = ROOT / config['output']
        size = 0
        if path.exists():
            for item in path.rglob('*'):
                try:
                    if item.is_file():
                        size += item.stat().st_size
                except FileNotFoundError:
                    # The child may atomically archive an older attempt while
                    # this independent disk-budget scan visits its old path.
                    continue
        report['output_bytes'] = size
        if size > config['maximum_output_gib'] * 1024**3:
            raise RuntimeError('Explicit collection disk budget reached')
    persist()
    try:
        source = subprocess.check_output(['git', '-C', '/home/oem/code/engine/newton', 'rev-parse', 'HEAD'], text=True).strip()
        if source != config['newton_sha']:
            raise ValueError('Pinned Newton source changed')
        if args.after_pid:
            report['status'] = 'WAITING_FOR_EXISTING_COLLECTOR'
            report['after_pid'] = args.after_pid
            persist()
            while True:
                try:
                    os.kill(args.after_pid, 0)
                except ProcessLookupError:
                    break
                budget()
                persist()
                time.sleep(5)
        report['status'] = 'RUNNING'
        commands = [
            ('capture_and_retry', [sys.executable, '-B', str(ROOT / 'scripts/collect_official_substeps.py'), '--frames', str(config['frames_per_demo']), '--timeout', str(config['worker_timeout_seconds']), '--max-gb', str(config['maximum_output_gib']), '--output', str(ROOT / config['output']), '--reports', str(ROOT / config['reports']), '--retry-failed']),
            ('integrity', [sys.executable, '-B', str(ROOT / 'scripts/validate_substep_tapes.py'), '--directory', str(ROOT / config['output'])]),
            ('coverage', [sys.executable, '-B', str(ROOT / 'scripts/audit_training_coverage.py')]),
        ]
        for stage, command in commands:
            budget()
            row = {'stage': stage, 'command': command, 'status': 'RUNNING'}
            report['stages'].append(row)
            persist()
            with (output.parent / (stage + '.log')).open('w') as log:
                current = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                row['pid'] = current.pid
                while current.poll() is None:
                    budget()
                    persist()
                    time.sleep(5)
                row.update(status='PASS' if current.returncode == 0 else 'FAIL', returncode=current.returncode)
                current = None
            persist()
        summary = json.loads((ROOT / config['reports'] / 'summary.json').read_text())
        integrity = json.loads((output.parent / 'integrity.json').read_text())
        complete = summary['candidate_count'] == summary['ready'] == integrity['integrity_pass'] == 51
        report['status'] = 'DATA_PREPARATION_CHECKED' if complete else 'DATA_PREPARATION_PARTIAL'
        report['all_trained'] = False
    except Exception as error:
        if current is not None and current.poll() is None:
            os.killpg(current.pid, signal.SIGTERM)
            current.wait(timeout=10)
        report.update(status='STOPPED_WITH_RETAINED_DATA', error=str(error), all_trained=False)
    persist()
    return 0 if report['status'] == 'DATA_PREPARATION_CHECKED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
