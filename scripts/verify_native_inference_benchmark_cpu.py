"""Reject actual unready GPU-benchmark parents without opening CUDA."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from continue_native_inference_benchmark import check_source,selected_export,digest,benchmark_cases
    parent=ROOT/'reports/native_mixed_recovery_v262/continuation_plan.json'
    plan={'worker':str(ROOT),'root':str(ROOT),'worker_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'file_sha256':{str(ROOT/'scripts/continue_native_inference_benchmark.py'):digest(ROOT/'scripts/continue_native_inference_benchmark.py')},
        'parent_pipeline_plan':str(parent),'parent_pipeline_plan_sha256':digest(parent),'parent_stage':'shared_normal_648_v247',
        'parent_pipeline_journal':str(ROOT/'reports/native_mixed_recovery_v262/pipeline_journal.json'),
        'newton_root':'/home/oem/code/engine/newton','newton_commit':'25298aea1691e060c86f95e8d2b773c898c006d3',
        'gpu_process_budget_gib':12,'duty_cycle':.25}
    check_source(plan);refused=[]
    def reject(name,call):
        try:call()
        except ValueError as error:refused.append({'case':name,'failure':str(error)})
        else:raise AssertionError('Unqualified benchmark accepted: '+name)
    reject('actual_waiting_mixed_parent',lambda:selected_export(plan))
    failed=deepcopy(plan);failed['parent_pipeline_plan']=str(ROOT/'reports/native_mixed_course_v246/continuation_plan.json')
    failed['parent_pipeline_plan_sha256']=digest(failed['parent_pipeline_plan']);failed['parent_pipeline_journal']=str(ROOT/'reports/native_mixed_course_v246/pipeline_journal.json')
    reject('actual_failed_old_parent',lambda:selected_export(failed))
    for key,value in [('gpu_process_budget_gib',13),('duty_cycle',1.),('worker_commit','0'*40),('newton_commit','0'*40),('parent_pipeline_plan_sha256','0'*64)]:
        bad=deepcopy(plan);bad[key]=value;reject('changed_'+key,lambda bad=bad:check_source(bad))
    bad=deepcopy(plan);bad['module_sha256']['neural_precision.py']='0'*64
    reject('changed_neural_precision_code',lambda:check_source(bad))
    cases=benchmark_cases(plan);assert len(cases)==4 and not any(row[4] for row in cases)
    protected=deepcopy(plan);protected.update(include_protected_response_cases=True,protected_max_query_motion_m=.08)
    compared=benchmark_cases(protected);assert len(compared)==8 and compared[:4]==cases
    assert all(after[1:4]==before[1:4] and after[4] for before,after in zip(cases,compared[4:]))
    check_source(protected)
    for key,value in [('include_protected_response_cases','true'),('protected_max_query_motion_m',.16),('cases',[row[0] for row in cases])]:
        bad=deepcopy(protected);bad[key]=value;reject('changed_experimental_'+key,lambda bad=bad:check_source(bad))
    result={'status':'ACTUAL_UNREADY_SELECTED_PARENT_AND_CUDA_BUDGET_SOURCE_REFUSALS_CPU_VERIFIED','refusals':refused,
        'actual_waiting_parent_journal_sha256':digest(plan['parent_pipeline_journal']),
        'coordinator_sha256':digest(ROOT/'scripts/continue_native_inference_benchmark.py'),'script_sha256':digest(Path(__file__)),
        'matched_old_and_experimental_case_definitions':compared,
        'new_optimizer_updates':0,'new_training_admissions':0,'new_GPU_jobs':0,'synthetic_positive_parent_created':False,
        'scope':'Actual waiting/failed parent states and negative source/resource canaries. Source check covers current working files; positive selected42+mixed export, GPU inference, memory, speed and quality remain unproven.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
