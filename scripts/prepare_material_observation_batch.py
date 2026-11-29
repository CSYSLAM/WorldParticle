"""Build complete, certified material-observation shards with selective VBD refinement."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--base-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    parser.add_argument('--keep-going', action='store_true',
                        help='Continue independent sources after unresolved convergence; never admit a partial source')
    parser.add_argument('--admit-certified-subset', action='store_true',
                        help='After refinement, retain unresolved inputs in reports and export only individually certified observations')
    parser.add_argument('--refinement-iterations', type=int, nargs='+', default=[360, 480],
                        help='Bounded per-source offline iteration budgets')
    parser.add_argument('--refine-time', action='store_true',
                        help='Also try finer offline integration for remaining unresolved references')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    sources = plan['sources']
    if not sources or len({source['id'] for source in sources}) != len(sources):
        raise ValueError('A nonempty set of distinct source identities is required')
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(status='RUNNING', plan=str(args.plan.resolve()), sources=[], commands=[], incomplete_sources=[])
    manifest = args.base_manifest.resolve()

    def save():
        (args.output / 'batch.json').write_text(json.dumps(report, indent=2) + '\n')

    def run(script, arguments, log):
        command = [sys.executable, '-u', 'scripts/' + script, *map(str, arguments)]
        report['commands'].append(command)
        save()
        print('Running', script, str(log.parent), flush=True)
        with log.open('w') as stream:
            code = subprocess.call(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        return code

    def accept(attempt, source, parent):
        certificate = json.loads((attempt / 'observation_audit.json').read_text())
        next_manifest = attempt / 'manifest.json'
        course = json.loads(next_manifest.read_text())
        if (certificate['status'] != 'PASS_MATERIAL_OBSERVATIONS_ONLY'
                or (certificate['queries'] != source['queries'] and not args.admit_certified_subset)
                or certificate.get('requested_queries', certificate['queries']) != source['queries']
                or Path(course['parent_manifest']).resolve() != parent
                or course['sources'][-1]['source_id'] != source['id']
                or Path(certificate['lower']['path']).resolve() != Path(source['lower']).resolve()
                or Path(certificate['higher']['path']).resolve() != Path(source['higher']).resolve()):
            raise ValueError('Existing certificate does not match the complete requested course chain')
        report['sources'].append(dict(source_id=source['id'], queries=certificate['queries'],
                                      unresolved_queries=len(certificate.get('rejected_observations', [])),
                                      audit=str((attempt / 'observation_audit.json').resolve())))
        report['manifest'] = str(next_manifest.resolve())
        save()
        print('Certified', source['id'], certificate['queries'], flush=True)
        return next_manifest.resolve()

    for source in sources:
        report.update(status='RUNNING', current_source=source['id'])
        save()
        folder = args.output / source['id']
        folder.mkdir(parents=True, exist_ok=True)
        existing = next((folder / name for name in ('refined_certificate', 'initial_certificate')
                         if (folder / name / 'manifest.json').exists()), None)
        if existing is not None:
            manifest = accept(existing, source, manifest)
            continue
        lower, higher = (Path(source[key]).resolve() for key in ('lower', 'higher'))
        for path, iterations in ((lower, 180), (higher, 240)):
            if path.exists():
                continue  # Full identity/validity checks occur in the independent exporter.
            code = run('label_grasp_prefixes.py', [
                '--prefixes', source['prefixes'], '--output', path, '--iterations', iterations,
                '--refinement', 4, '--mimic-final-only', '--device', args.device,
            ], folder / f'labels_i{iterations}.log')
            if code:
                report.update(status='FAILED_NATIVE_LABELS', failed_source=source['id'])
                save()
                raise SystemExit(code)
        common = ['--lower', lower, '--higher', higher, '--base-manifest', manifest,
                  '--source-id', source['id'], '--expected-queries', source['queries']]
        if source.get('training_reference'):
            common += ['--training-reference', source['training_reference'],
                       '--training-reference-audit', source['training_reference_audit']]
        attempt = folder / 'initial_certificate'
        if not attempt.exists():
            code = run('prepare_material_observation_course.py', common + ['--output', attempt],
                       folder / 'initial_certificate.log')
        else:
            code = 0 if (attempt / 'manifest.json').exists() else 1
        if code:
            failure = attempt / 'observation_failure_audit.json'
            if not failure.exists():
                report.update(status='FAILED_CERTIFICATE_INPUTS', failed_source=source['id'])
                save()
                raise SystemExit(code)
            refinement = Path(source.get('refinement_output', folder / 'refinement'))
            previous = refinement / 'refinement.json'
            finished = previous.exists() and json.loads(previous.read_text())['status']=='COMPLETE_ALL_HARD_INPUTS_CONVERGED'
            code = 0 if finished else run('refine_material_observation_queries.py', [
                    '--prefixes', source['prefixes'], '--lower', lower, '--higher', higher,
                    '--failure-audit', failure, '--output', refinement, '--device', args.device,
                    '--iterations', *args.refinement_iterations,
                    *(['--micro-refinements', 8, 16, 32] if args.refine_time else ['--no-time-refinement']),
                ], folder / 'refinement.log')
            if code:
                report.update(status='INCOMPLETE_NATIVE_CONVERGENCE', failed_source=source['id'])
                report['incomplete_sources'].append(source['id'])
                save()
                if args.admit_certified_subset:
                    print('Unresolved references retained; admitting individually certified inputs only', flush=True)
                elif args.keep_going:
                    print('Not admitted:', source['id'], '; continuing independent sources', flush=True)
                    continue
                else:
                    raise SystemExit(code)
            attempt = folder / 'refined_certificate'
            if not (attempt / 'manifest.json').exists():
                code = run('prepare_material_observation_course.py', common + [
                    '--refinement-pairs', refinement / 'refinement_pairs.json', '--output', attempt,
                ] + (['--admit-certified-subset'] if args.admit_certified_subset else []), folder / 'refined_certificate.log')
                if code:
                    report.update(status='FAILED_REFINED_CERTIFICATE', failed_source=source['id'])
                    save()
                    raise SystemExit(code)
        manifest = accept(attempt, source, manifest)
    report.update(status='INCOMPLETE_SOURCES' if report['incomplete_sources'] else 'COMPLETE',
                  new_queries=sum(source['queries'] for source in report['sources']),
                  unresolved_queries=sum(source.get('unresolved_queries', 0) for source in report['sources']))
    if report['unresolved_queries'] and len(report['sources']) == len(sources):
        report['status'] = 'COMPLETE_CERTIFIED_SUBSETS_UNRESOLVED_REFERENCES'
    save()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
