"""Check real waiting/failed parents and resource/source refusals, without CUDA."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from continue_native_parameter_course import check_source,parent_ready,digest
    parent_plan=ROOT/'reports/native_mixed_recovery_v262/continuation_plan.json'
    plan={'worker':str(ROOT),'root':str(ROOT),'worker_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'module_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'file_sha256':{str(ROOT/'scripts/continue_native_parameter_course.py'):digest(ROOT/'scripts/continue_native_parameter_course.py')},
        'parent_pipeline_plan':str(parent_plan),'parent_pipeline_plan_sha256':digest(parent_plan),
        'parent_pipeline_journal':str(ROOT/'reports/native_mixed_recovery_v262/pipeline_journal.json'),
        'parent_stage':'shared_normal_648_v247','newton_root':'/home/oem/code/engine/newton',
        'newton_commit':'25298aea1691e060c86f95e8d2b773c898c006d3',
        'gpu_process_budget_gib':12,'duty_cycle':.25,'batch_size':1,'horizon':2}
    # This is a working-tree source check only, not a frozen launch certificate.
    check_source(plan);refusals=[]
    def reject(label,call):
        try:call()
        except ValueError as error:refusals.append({'case':label,'failure':str(error)})
        else:raise AssertionError('Unqualified continuation accepted: '+label)
    reject('actual_waiting_mixed_recovery',lambda:parent_ready(plan))
    failed=deepcopy(plan);failed['parent_pipeline_journal']=str(ROOT/'reports/native_mixed_course_v246/pipeline_journal.json')
    failed['parent_pipeline_plan']=str(ROOT/'reports/native_mixed_course_v246/continuation_plan.json')
    failed['parent_pipeline_plan_sha256']=digest(failed['parent_pipeline_plan'])
    reject('actual_failed_old_mixed_pipeline',lambda:parent_ready(failed))
    for key,value in (('gpu_process_budget_gib',13),('duty_cycle',1.),('batch_size',2),('horizon',1),('worker_commit','0'*40),('newton_commit','0'*40),('parent_pipeline_plan_sha256','0'*64)):
        bad=deepcopy(plan);bad[key]=value;reject('changed_'+key,lambda bad=bad:check_source(bad))
    bad=deepcopy(plan);bad['module_sha256']['self_contact_refresh.py']='0'*64
    reject('changed_shared_module',lambda:check_source(bad))
    bad=deepcopy(plan);bad['file_sha256'][str(ROOT/'scripts/continue_native_parameter_course.py')]='0'*64
    reject('changed_coordinator_source',lambda:check_source(bad))
    result={'status':'ACTUAL_UNREADY_PARENT_AND_SOURCE_RESOURCE_REFUSALS_CPU_VERIFIED','refusals':refusals,
        'actual_waiting_parent_journal_sha256':digest(plan['parent_pipeline_journal']),
        'actual_failed_parent_journal_sha256':digest(failed['parent_pipeline_journal']),
        'new_optimizer_updates':0,'new_training_admissions':0,'new_gpu_jobs':0,
        'synthetic_positive_parent_or_cuda_proof_created':False,'coordinator_sha256':digest(ROOT/'scripts/continue_native_parameter_course.py'),
        'script_sha256':digest(Path(__file__)),
        'scope':'Real unready parent states refuse before any tensor/device imports or course preparation. Negative source/resource canaries only; no completed positive parent, CUDA probe or future course success is claimed.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
