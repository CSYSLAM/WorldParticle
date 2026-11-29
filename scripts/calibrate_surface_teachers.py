"""Bounded, sequential VBD convergence calibration from exact saved inputs.

Runs independent offline Native jobs and whole-coupled-state audits. A
failed budget stays failed; no default model, optimizer or inference policy
is changed and rejected queries cannot silently disappear from the audit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    plan=json.loads(a.plan.read_text())
    report_path=a.plan.parent/'calibration_progress.json'
    if report_path.exists():raise FileExistsError(report_path)
    report=dict(status='RUNNING',plan_sha256=digest(a.plan),cases=[],
                scripts={str(path.relative_to(ROOT)):digest(path) for path in
                         (Path(__file__).resolve(),ROOT/'scripts/label_grasp_prefixes.py',
                          ROOT/'scripts/audit_surface_teacher_convergence.py')},
                default_changed=False,pushed=False,training_running=False,commands=[])
    began=time.perf_counter()
    def write():
        report['wall_seconds']=time.perf_counter()-began
        temporary=report_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(report_path)
    def run(args,log):
        for path,expected in report['scripts'].items():
            if digest(ROOT/path)!=expected:raise RuntimeError('Calibration code changed during execution: '+path)
        report['commands'].append(dict(args=args,log=str(log),status='RUNNING'));write()
        with log.open('w') as stream:
            process=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        report['commands'][-1]['returncode']=process.returncode
        report['commands'][-1]['status']='COMPLETE' if process.returncode==0 else 'FAILED'
        write()
        if process.returncode:raise RuntimeError('Calibration child failed; inspect '+str(log))
    write()
    try:
        for spec in plan['cases']:
            case=dict(id=spec['id'],times=spec['times'],phases=spec['phases'],roles=[])
            report['cases'].append(case);write()
            for refinement,budgets in ((1,plan['sameh_iterations']),(4,plan['refined_iterations'])):
                role=dict(refinement=refinement,status='RUNNING',budgets=[])
                case['roles'].append(role)
                labels=[spec['baseline']] if refinement==4 else []
                for iterations in budgets:
                    output=Path(spec['output'])/f'h{refinement}_i{iterations}.pt'
                    if output.exists():raise FileExistsError(output)
                    print(f"Native {spec['id']} refinement={refinement} iterations={iterations}",flush=True)
                    run(['-u','scripts/label_grasp_prefixes.py','--prefixes',spec['prefixes'],
                         '--output',str(output),'--iterations',str(iterations),'--refinement',str(refinement),
                         '--mimic-final-only','--skip-invalid','--diagnostic-only','--device',a.device],
                        output.with_suffix('.log'))
                    sidecar=json.loads(output.with_suffix('.json').read_text())
                    row=dict(iterations=iterations,path=str(output),rejected=sidecar['rejected_endpoints'])
                    role['budgets'].append(row);labels.append(str(output));write()
                    if row['rejected']:
                        role.update(status='FAIL_INVALID_ENDPOINT',failed_budget=iterations)
                        print('Rejected endpoint: no survivor-only convergence certificate',flush=True)
                        break
                    if len(labels)<2:continue
                    audit=output.with_name(output.stem+'_audit.json')
                    common_args=['scripts/audit_surface_teacher_convergence.py','--labels',*labels,
                                 '--expected-queries',str(len(spec['times'])),
                                 '--absolute-speed-tolerance',str(plan['absolute_speed_tolerance']),
                                 '--relative-tolerance',str(plan['relative_tolerance'])]
                    run([*common_args,'--output',str(audit)],audit.with_suffix('.log'))
                    result=json.loads(audit.read_text())
                    pair=next(r for r in result['fixed_dt_convergence']
                              if r['refinement']==refinement and r['iterations_after']==iterations)
                    row.update(audit=str(audit),maximum_ratio=pair['maximum_query_tolerance_ratio'],
                               passed=pair['within_declared_tolerance'])
                    print(f"Audit {spec['id']} h/{refinement}: max ratio {row['maximum_ratio']:.4f}",flush=True)
                    if row['passed']:
                        export=output.with_name(f'verified_h{refinement}.pt')
                        proof=output.with_name(f'verified_h{refinement}_proof.json')
                        run([*common_args,'--output',str(proof),'--export-refinement',str(refinement),
                             '--export-verified-labels',str(export)],proof.with_suffix('.log'))
                        role.update(status='PASS_DECLARED_TOLERANCE',selected_iterations=iterations,
                                    verified_labels=str(export),proof=str(proof))
                        break
                if role['status']=='RUNNING':role['status']='FAIL_BUDGET_EXHAUSTED'
                write()
            case['status']='COMPLETE';write()
        report['status']='COMPLETE'
    except BaseException as error:
        report.update(status='FAILED',error=str(error));write();raise
    write();print(json.dumps(dict(status=report['status'],report=str(report_path)),indent=2),flush=True)


if __name__=='__main__':main()
