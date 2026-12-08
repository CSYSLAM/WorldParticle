"""Continue a local training course through validation plateau and demo review."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from train_residual_optimizer import ROOT, digest, write_json


def is_training(lock_path):
    if not lock_path.is_file():
        return False
    with lock_path.open('r') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def replay_source_paths(job_path, demo_options):
    from run_residual_optimizer_demos import BASELINE

    paths = {path for folder in ('src/wp_vbd', 'scripts', 'configs') for path in (ROOT / folder).rglob('*')
             if path.is_file() and path.suffix in ('.py', '.json', '.js', '.sh')}
    paths.update(path for name in ('LICENSE', 'requirements-vbd-assets.txt') if (path := ROOT / name).is_file())
    robot_assets = ROOT / '.local/replay_robot_assets'
    paths.update(path for path in robot_assets.rglob('*') if path.is_file())
    paths.add(job_path.resolve())
    for flag in ('--recipe', '--active-grasp-holdouts-manifest', '--baseline-manifest'):
        if flag in demo_options:
            paths.add((ROOT / demo_options[demo_options.index(flag) + 1]).resolve())
    if '--baseline-manifest' not in demo_options and BASELINE.is_file():
        paths.add(BASELINE.resolve())
    return sorted(paths)


def replay_archive_name(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else f'replay_inputs/{path.name}'


def snapshot_replay_sources(paths, destination):
    if destination.is_file():
        with ZipFile(destination) as archive:
            return json.loads(archive.read('source_checksums.json'))
    checksums = {}
    temporary = destination.with_suffix('.tmp')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for path in paths:
            name = replay_archive_name(path)
            if name in checksums:
                raise ValueError(f'Duplicate replay input {name}')
            source = path.read_bytes()
            archive.writestr(name, source)
            checksums[name] = hashlib.sha256(source).hexdigest()
        archive.writestr('source_checksums.json', json.dumps(checksums, indent=2) + '\n')
    temporary.replace(destination)
    return checksums


def replay_checksums(checkout, expected):
    return {name: digest(checkout / name) for name in expected if (checkout / name).is_file()}


def prepare_replay_checkout(archive_path, checkout, checksums):
    """Run archived code with the pinned repository assets and GPU ownership."""
    if not checkout.exists():
        def link_assets(original, target):
            if not original.exists():
                return
            if not target.exists():
                target.symlink_to(original, target_is_directory=original.is_dir())
            elif target.is_dir() and not target.is_symlink():
                for child in original.iterdir():
                    if child not in (checkout, temporary_path):
                        link_assets(child, target / child.name)

        with TemporaryDirectory(dir=checkout.parent) as temporary:
            temporary_path = Path(temporary)
            staged = temporary_path / checkout.name
            staged.mkdir()
            with ZipFile(archive_path) as archive:
                for name in checksums:
                    relative = Path(name)
                    if relative.is_absolute() or '..' in relative.parts:
                        raise ValueError(f'Invalid replay source path {name}')
                    target = staged / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(name))
            if replay_checksums(staged, checksums) != checksums:
                raise ValueError('Replay source archive does not match its recorded hashes')
            for name in ('.git', '.local', 'assets', 'checkpoints', 'data', 'model_releases', 'models', 'outputs'):
                link_assets(ROOT / name, staged / name)
            staged.replace(checkout)
    if replay_checksums(checkout, checksums) != checksums:
        raise ValueError('The frozen replay checkout changed after it was prepared')


def frozen_demo_options(options, checkout):
    command = list(options)
    for flag in ('--recipe', '--active-grasp-holdouts-manifest', '--baseline-manifest'):
        if flag in command:
            index = command.index(flag) + 1
            original = (ROOT / command[index]).resolve()
            command[index] = str(checkout / replay_archive_name(original))
    return command


def freeze_replay_weights(checkpoint, destination, expected):
    if not destination.is_file():
        temporary = destination.with_suffix('.tmp')
        shutil.copyfile(checkpoint, temporary)
        if digest(temporary) != expected:
            temporary.unlink()
            raise ValueError('Could not copy the verified shared weights')
        temporary.replace(destination)
    if digest(destination) != expected:
        raise ValueError('The replay weights differ from the converged checkpoint')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--resume-training', action='store_true',
                        help='Retry a failed training stage once from its committed checkpoint')
    parser.add_argument('--development-plateau', type=float, default=.01)
    parser.add_argument('--patience', type=int, default=3)
    args = parser.parse_args()
    if not 0. < args.development_plateau < 1. or args.patience < 2:
        parser.error('Choose a fractional improvement threshold and at least two epochs of patience')
    folder = args.job.resolve().parent
    job = json.loads(args.job.read_text())
    command = list(job['command'])
    training = Path(command[command.index('--output') + 1])
    environment = dict(os.environ, **job['env'])
    state = folder / 'course_status.json'
    status = dict(status='WAITING_FOR_TRAINING', pid=os.getpid(), training_report=str(training / 'training.json'))

    def update(phase, **details):
        status.update(status=phase, **details)
        write_json(state, status)

    def stopped():
        return (folder / 'STOP').is_file() or (training / 'STOP').is_file()

    def run(command, name, *, working_directory=None, environment_overrides=None):
        child_environment = dict(environment, **(environment_overrides or {}))
        with (folder / f'{name}.log').open('a') as log:
            return subprocess.call(command, cwd=working_directory or job['cwd'], env=child_environment,
                                   stdout=log, stderr=subprocess.STDOUT)

    def continue_training(command):
        log_path = folder / 'continued_training.log'
        while not stopped():
            if status['status'] == 'WAITING_FOR_CUDA_TO_RESUME':
                update('CONTINUING_TRAINING')
            before = log_path.stat().st_size if log_path.is_file() else 0
            code = run(command, 'continued_training')
            if code == 0:
                return 0
            with log_path.open('rb') as output:
                output.seek(max(before, log_path.stat().st_size - 4096))
                last_lines = output.read().decode(errors='replace')
            gpu_busy = ('Another WorldParticle CUDA job owns the device' in last_lines
                        or ('WorldParticle CUDA process ' in last_lines and ' is running; use CPU or wait' in last_lines))
            if not gpu_busy:
                return code
            update('WAITING_FOR_CUDA_TO_RESUME')
            time.sleep(15)
        return 0

    def resume_after_storage_limit(report):
        required = re.search(r'Checkpoint needs (\d+) bytes', report.get('cause', ''))
        recovery_reserve = job.get('checkpoint_recovery_reserve_mib')
        if required is None or recovery_reserve is None or not (training / 'resume.pt').is_file():
            return False
        if '--checkpoint-reserve-mib' not in command:
            command.extend(('--checkpoint-reserve-mib', str(recovery_reserve)))
        reserve = int(command[command.index('--checkpoint-reserve-mib') + 1])
        minimum = int(required[1]) + reserve * 1024**2
        while not stopped():
            available = shutil.disk_usage(training).free
            if available >= minimum:
                break
            update('WAITING_FOR_CHECKPOINT_SPACE', available_bytes=available, required_bytes=minimum)
            time.sleep(20)
        if stopped():
            return False
        if '--resume' not in command:
            command.append('--resume')
        update('RESUMING_WITH_CHECKPOINT_RESERVE', reserve_mib=reserve)
        training_report = training / 'training.json'
        previous_write = training_report.stat().st_mtime_ns
        if continue_training(command) == 0:
            return True
        return (training_report.stat().st_mtime_ns != previous_write and
                'Checkpoint needs ' in json.loads(training_report.read_text()).get('cause', ''))

    recovered_gpu_cursors = set()

    def resume_after_device_memory(report):
        failure = report.get('cause', '')
        if (not ('OutOfMemoryError' in failure or re.search(r"Failed to allocate \d+ bytes on device 'cuda:\d+'", failure))
                or not (training / 'resume.pt').is_file()):
            return False
        cursor = json.dumps(report.get('cursor', report['epochs']), sort_keys=True)
        if cursor in recovered_gpu_cursors:
            return False
        recovered_gpu_cursors.add(cursor)
        if '--resume' not in command:
            command.append('--resume')
        update('RESUMING_AFTER_DEVICE_MEMORY', committed_cursor=report.get('cursor'), reason=failure)
        continue_training(command)
        return True

    with (folder / 'course.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        update('WAITING_FOR_TRAINING')
        while is_training(training / 'training.lock'):
            if stopped():
                update('STOPPED')
                return
            time.sleep(10)
        retry_failed = args.resume_training
        while not stopped():
            report = json.loads((training / 'training.json').read_text())
            if report['status'] != 'COMPLETED':
                # A machine shutdown leaves the last successfully written
                # report running. The released lock permits an exact resume.
                interrupted = report['status'] in ('RUNNING', 'STOPPED_AT_TRAJECTORY_BOUNDARY')
                requested_retry = retry_failed and report['status'] == 'FAILED'
                if (interrupted or requested_retry) and (training / 'resume.pt').is_file():
                    retry_failed = False
                    if '--resume' not in command:
                        command.append('--resume')
                    update('RESUMING_INTERRUPTED_TRAINING', committed_cursor=report['cursor'])
                    if continue_training(command) == 0:
                        continue
                    report = json.loads((training / 'training.json').read_text())
                if resume_after_storage_limit(report):
                    continue
                if resume_after_device_memory(report):
                    continue
                if stopped():
                    update('STOPPED')
                    return
                report = json.loads((training / 'training.json').read_text())
                update('TRAINING_REQUIRES_RECOVERY', reason=report.get('cause', report['status']))
                return
            epochs = report['epochs']
            previous = min((row['score'] for row in epochs[:-args.patience]), default=None)
            best = min(row['score'] for row in epochs)
            if previous is not None and best[0] == previous[0] and best[1] >= previous[1] * (1 - args.development_plateau):
                break
            next_epoch_count = len(epochs) + args.patience
            command[command.index('--epochs') + 1] = str(next_epoch_count)
            if '--resume' not in command:
                command.append('--resume')
            update('CONTINUING_TRAINING', completed_epochs=len(epochs), requested_epochs=next_epoch_count)
            if continue_training(command):
                report = json.loads((training / 'training.json').read_text())
                if 'Checkpoint needs ' in report.get('cause', '') or resume_after_device_memory(report):
                    continue
                update('TRAINING_REQUIRES_RECOVERY')
                return
        if stopped():
            update('STOPPED')
            return
        checkpoint = training / 'best.pt'
        checkpoint_sha256 = digest(checkpoint)
        demos = folder / 'demo_review'
        update('AUDITING_ENERGY', completed_epochs=len(epochs), selected_score=best,
               checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha256,
               convergence=dict(patience=args.patience, relative_loss_improvement_limit=args.development_plateau,
                                previous_best_score=previous, current_best_score=best))
        energy = folder / 'passive_energy.json'
        energy_command = [
            sys.executable, '-u', str(ROOT / 'scripts/audit_residual_energy.py'), '--checkpoint', str(checkpoint),
            '--manifest', str(ROOT / '.local/analytic_predictor_20261119/augmentation_330/collection.json'),
            '--dataset', 'aug_rigid_032', '--dataset', 'aug_soft_032', '--dataset', 'aug_cloth_032',
            '--output', str(energy)]
        if stopped():
            update('STOPPED')
            return
        audit_code = run(energy_command, 'passive_energy')
        held_out = job.get('held_out_manifest')
        if held_out is not None and not stopped():
            manifest = json.loads((folder / held_out).read_text())
            if manifest['status'] != 'COMPLETE' or not manifest.get('held_out_variants'):
                update('HELD_OUT_COLLECTION_REQUIRES_RECOVERY')
                return
            arguments = [sys.executable, '-u', str(ROOT / 'scripts/audit_residual_energy.py'),
                         '--checkpoint', str(checkpoint), '--manifest', str(folder / held_out)]
            for row in manifest['scenes']:
                arguments.extend(('--dataset', row['dataset_id']))
            update('AUDITING_HELD_OUT_GENERALIZATION', held_out_cases=len(manifest['scenes']))
            status['held_out_reports'] = []
            for substeps in (1, 2):
                name = f'held_out_generalization_substeps_{substeps}'
                report = folder / f'{name}.json'
                compare_network = ['--compare-network'] if substeps == 2 else []
                code = run([*arguments, *compare_network, '--substeps', str(substeps), '--output', str(report)], name)
                measured = json.loads(report.read_text()) if code == 0 and report.is_file() else {}
                cases = measured.get('cases', []) if measured.get('checkpoint_sha256') == checkpoint_sha256 else []
                completed = [case for case in cases if case['completed_steps'] == case['requested_steps']]
                status['held_out_reports'].append(dict(substeps=substeps, exit_code=code,
                    report=str(report) if cases else None, completed_cases=len(completed),
                    expected_cases=len(manifest['scenes']),
                    maximum_mechanical_energy_gain_j=max((case['learned_accepted_substeps']['largest_energy_gain_j']
                                                          for case in cases), default=None),
                    maximum_trial_merit_increase=max((case['maximum_trial_energy_increase']
                                                      for case in cases), default=None),
                    network_motion_comparisons=sum('network_motion_difference' in case for case in cases)))
                if stopped():
                    update('STOPPED')
                    return
        update('RECORDING_DEMOS', passive_audit_exit_code=audit_code,
               passive_energy_report=str(energy) if energy.is_file() else None)
        if stopped():
            update('STOPPED')
            return
        demo_options = json.loads(args.job.read_text()).get('demo_options', [])
        replay_sources = demos / 'source.zip'
        source_bundle = replay_sources if replay_sources.is_file() else folder / 'demo_replay_sources.zip'
        source_paths = replay_source_paths(args.job, demo_options)
        sources = snapshot_replay_sources(source_paths, source_bundle)
        checkout = folder / 'demo_replay_checkout'
        # Preserve review resumption for recordings started with the live scripts.
        frozen = checkout.is_dir() or not (demos / 'manifest.json').is_file()
        if frozen:
            prepare_replay_checkout(source_bundle, checkout, sources)
            archived_job = checkout / replay_archive_name(args.job.resolve())
            runtime_options = frozen_demo_options(json.loads(archived_job.read_text()).get('demo_options', []), checkout)
        else:
            checkout = ROOT
            runtime_options = demo_options
        replay_weights = demos / 'checkpoint.pt'
        if frozen:
            demos.mkdir(exist_ok=True)
            freeze_replay_weights(checkpoint, replay_weights, checkpoint_sha256)

        def source_hashes():
            if frozen:
                return replay_checksums(checkout, sources)
            return {replay_archive_name(path): digest(path) for path in source_paths if path.is_file()}

        start_sources = source_hashes()
        demo_command = [sys.executable, '-u', str(checkout / 'scripts/run_residual_optimizer_demos.py'),
                        '--checkpoint', str(replay_weights if frozen else checkpoint), '--output', str(demos), *runtime_options]
        if demos.is_dir():
            demo_command.append('--resume')
        if run(demo_command, 'demo_review', working_directory=checkout,
               environment_overrides=job.get('demo_env')):
            update('DEMO_EXECUTION_REQUIRES_RECOVERY')
            return
        manifest = json.loads((demos / 'manifest.json').read_text())
        if manifest['checkpoint_sha256'] != checkpoint_sha256 or digest(checkpoint) != checkpoint_sha256:
            raise RuntimeError('Demo recording and converged checkpoint fingerprints differ')
        freeze_replay_weights(checkpoint, replay_weights, checkpoint_sha256)
        if source_bundle != replay_sources:
            source_bundle.replace(replay_sources)
        replay_manifest = demos / 'replay_artifacts.json'
        current_sources = source_hashes()
        sources_match = start_sources == sources == current_sources
        write_json(replay_manifest, dict(weights=replay_weights.name, checkpoint_sha256=checkpoint_sha256,
            sources=replay_sources.name, sources_sha256=digest(replay_sources),
            sources_unchanged_during_recording=sources_match, ran_from_archived_sources=frozen, recording_manifest='manifest.json',
            case_report='README.md', training_report=str(training / 'training.json'),
            held_out_reports=status.get('held_out_reports', [])))
        update('DEMO_REVIEW_AVAILABLE', demo_manifest=str(demos / 'manifest.json'), demo_report=str(demos / 'README.md'),
               replay_artifacts=str(replay_manifest), sources_unchanged_during_recording=sources_match,
               recorded_cases=manifest['recorded_cases'], video_count=manifest['video_count'],
               quality_passed_cases=manifest['quality_passed_cases'], quality_failed_cases=manifest['quality_failed_cases'])


if __name__ == '__main__':
    main()
