"""Observe existing self-window decisions without changing their outcomes."""
import argparse
import datetime
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def compare_iterations(actual, baseline):
    """Keep decisions exact; record tiny FP64 reduction differences separately."""
    if len(actual)!=len(baseline):
        return False, [{'reason':'iteration_count','actual':len(actual),'baseline':len(baseline)}]
    differences=[];matches=True
    for index,(left,right) in enumerate(zip(actual,baseline)):
        if left.keys()!=right.keys():
            return False, [{'iteration':index,'reason':'iteration_keys'}]
        for key in left:
            if left[key]==right[key]:continue
            numeric=type(left[key]) is float and type(right[key]) is float
            close=numeric and math.isclose(left[key],right[key],rel_tol=1e-12,abs_tol=1e-12)
            differences.append({'iteration':index,'field':key,'actual':left[key],'baseline':right[key],
                                'within_observation_tolerance':close})
            matches=matches and close
    return matches,differences


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--implementation-root',type=Path,required=True);parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--verifier-report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists() or args.verifier_report.exists():raise FileExistsError('Keep previous trace evidence')
    worker=args.implementation_root.resolve();baseline=json.loads(args.baseline.read_text())
    assert baseline['status']=='SELF_CONTACT_TRAINING_VIEW_REJECTED' and baseline['failed_window_index']==4
    sys.path[:0]=[str(worker/'src'),'/home/oem/code/engine/newton']
    import torch
    from wp_vbd import rigid_contact_solver as stepper,self_contact_system as physics
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    real_choose=stepper.choose;real_merit=physics.merit;real_path=physics.path_feasible
    records=[];active=[]
    def merit(scene,state,start,tx,tq,context,frozen):
        result=real_merit(scene,state,start,tx,tq,context,frozen)
        if active:
            with torch.no_grad():active[-1]['merit_totals'].append(float(result.sum()))
        return result
    def path(scene,start,end):
        result=real_path(scene,start,end)
        if active:
            snapshot=scene.candidates.self_snapshot;n=len(snapshot.reference)
            with torch.no_grad():
                travel=(end.x[0,:n]-snapshot.reference).norm(dim=-1)
                active[-1]['path_trials'].append({'original_path_valid':bool(result.all()),
                    'maximum_query_reference_travel':float(travel.max()),'query_motion_budget':snapshot.motion_budget,
                    'particles_outside_query_envelope':int((travel>snapshot.motion_budget).sum())})
        return result
    def choose(scene,current,start,update,tx,tq,context,frozen,alphas,**kwargs):
        record={'call':len(records),'hop':len(records)//5,'selection_in_hop':len(records)%5,
                'merit_totals':[],'path_trials':[]}
        snapshot=scene.candidates.self_snapshot;n=len(snapshot.reference)
        with torch.no_grad():record['current_maximum_query_reference_travel']=float((current.x[0,:n]-snapshot.reference).norm(dim=-1).max())
        records.append(record);active.append(record)
        try:
            result=real_choose(scene,current,start,update,tx,tq,context,frozen,alphas,**kwargs)
            record['selected_mobile']=int((result[1]&scene.movable[None]).sum())
            return result
        finally:active.pop()
    physics.merit=merit;physics.path_feasible=path;stepper.choose=choose
    specification=importlib.util.spec_from_file_location('frozen_self_window_probe',worker/'scripts/verify_self_contact_training_view.py')
    entry=importlib.util.module_from_spec(specification);specification.loader.exec_module(entry)
    sys.argv=[str(worker/'scripts/verify_self_contact_training_view.py'),'--data',str(ROOT/'.local/cloth_rollers_v114/rollers_authored.npz'),
        '--checkpoint',str(ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt'),'--device','cuda:0','--indices','4',
        '--broad-phase','kdtree','--self-max-rows','3000000','--self-motion-budget','.8','--responsive-self-only','--contact-family','self',
        '--train-shared-backbone','--horizon','2','--resident-adam','--host-self-trajectories','--compact-reference-constants','--trim-host-allocator',
        '--host-encoder-inputs','--retain-self-iterate','--self-geometric-step','--compact-neural-relations','--contact-metric-ray-step',
        '--elastic-prestress-metric','--compact-frozen-contact-metric','--checkpoint-contact-rows','--host-step-saved-tensors',
        '--checkpoint-relation-ffn-rows','8192','--checkpoint-attention-blocks','--gpu-memory-gib','12','--duty-cycle','.25',
        '--trace-phases','--report',str(args.verifier_report.resolve())]
    begin=time.perf_counter();error_type=None
    try:entry.main()
    except Exception as error:error_type=type(error).__name__
    finally:physics.merit=real_merit;physics.path_feasible=real_path;stepper.choose=real_choose
    try:
        actual=json.loads(args.verifier_report.read_text())
        iterations_match,differences=compare_iterations(actual.get('iterations',[]),baseline['iterations'])
        exact_keys=('status','failed_window_index','failed_physical_index','effective_model_config','checkpoint_sha256','data_sha256')
        exact={key:actual.get(key)==baseline.get(key) for key in exact_keys}
        reproduced=all(exact.values()) and iterations_match
        out={'status':'SELF_CAUSAL_WINDOW_FAILURE_REPRODUCED_WITH_READ_ONLY_DECISION_TRACE' if reproduced else 'SELF_CAUSAL_WINDOW_TRACE_BASELINE_MISMATCH',
            'error_type':error_type,'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'failed_window_index':actual.get('failed_window_index'),'failed_physical_index':actual.get('failed_physical_index'),
            'exact_baseline_fields':exact,'iteration_observations_bitexact':not differences,
            'iteration_observations_within_fp64_reduction_tolerance':iterations_match,
            'iteration_observation_tolerance':{'absolute':1e-12,'relative':1e-12},'iteration_observation_differences':differences,
            'decisions':records,'baseline_sha256':hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
            'verifier_report_sha256':hashlib.sha256(args.verifier_report.read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':actual['full_vbd_prediction_calls'],
            'scope':'Same frozen source and causal4-to5 prediction; observations return original merit/path/selection results. Report-only tolerance does not change physical acceptance. No force, candidate, alpha, budget, history or acceptance predicate changed. Not repaired or admitted.'}
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
        print(json.dumps({'status':out['status'],'selection_calls':len(records),'failed_physical_index':out['failed_physical_index']}),flush=True)
        if not reproduced:raise AssertionError('Trace retained; baseline comparisons did not pass')
    finally:
        gc.collect();torch.cuda.empty_cache()
        remaining=(time.perf_counter()-begin)*3
        print(json.dumps({'phase':'diagnostic_gpu_idle','seconds':remaining}),flush=True)
        while remaining>0:duration=min(5.,remaining);time.sleep(duration);remaining-=duration


if __name__=='__main__':main()
