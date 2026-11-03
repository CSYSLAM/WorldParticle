"""Use the next idle CUDA window after actual selected mixed training."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from run_queued_cuda_probe import identity

READY={'MEASURING_TRAINED_MIXED_NATIVE_NEURAL_CPU','MEASURING_TRAINED_MIXED_NATIVE_PHYSICAL_CPU',
       'MIXED_TRAINING_AND_FULL_NATIVE_CONTROLS_MEASURED_QUALITY_REQUIRES_REVIEW'}


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def benchmark_cases(plan):
    protected=plan.get('include_protected_response_cases',False)
    if type(protected) is not bool:raise ValueError('Explicit Boolean protected-response benchmark switch required')
    cases=[('dt600_fp32',1/600,10,'fp32',False),('dt120_fp32',1/120,2,'fp32',False),
           ('dt60_fp32',1/60,1,'fp32',False),('dt60_bf16',1/60,1,'bf16',False)]
    if protected:
        if plan.get('protected_max_query_motion_m')!=.08:raise ValueError('Preserve the CPU-tested80mm maximum complete envelope')
        cases += [('protected_'+name,dt,substeps,precision,True) for name,dt,substeps,precision,_ in cases]
    if 'cases' in plan and plan['cases']!=[case[0] for case in cases]:raise ValueError('Explicit benchmark case list differs from the fixed matched comparisons')
    return cases


def check_source(plan):
    benchmark_cases(plan)
    worker=Path(plan['worker'])
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()!=plan['worker_commit']:raise ValueError('Frozen benchmark worker changed')
    if {p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}!=plan['module_sha256']:raise ValueError('Frozen benchmark modules changed')
    for path,expected in plan['file_sha256'].items():
        if digest(path)!=expected:raise ValueError('Benchmark source/input changed: '+path)
    if digest(plan['parent_pipeline_plan'])!=plan['parent_pipeline_plan_sha256']:raise ValueError('Actual parent plan changed')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=plan['newton_root'],text=True).strip()!=plan['newton_commit'] or subprocess.run(['git','diff','--quiet'],cwd=plan['newton_root']).returncode:
        raise ValueError('Pinned clean tracked Newton source required')
    if plan['gpu_process_budget_gib']!=12 or plan['duty_cycle']!=.25:raise ValueError('Preserve12GiB/25 percent budget')


def selected_export(plan):
    prior=json.loads(Path(plan['parent_pipeline_journal']).read_text())
    if prior.get('plan_sha256')!=plan['parent_pipeline_plan_sha256'] or prior.get('status') not in READY:
        raise ValueError('Actual selected mixed training/export has not reached CPU native controls')
    root=Path(plan['root']);parent=root/'reports'/plan['parent_stage'];producer=json.loads((parent/'training.json').read_text())
    manifest=json.loads((parent/'data_manifest.json').read_text())
    from wp_vbd.native_parameter_course import selected_mixed_parent
    from wp_vbd.training_scope import load_scope
    selected,coverage=selected_mixed_parent(producer,manifest['scenes'],load_scope(ROOT))
    path=parent/'inference_checkpoint.json';evidence=json.loads(path.read_text())
    if evidence['selected_updates']!=producer['selected_step'] or evidence['trained_official_demos']!=coverage['official_demos'] or evidence['trained_custom_pure_vbd_datasets']!=coverage['custom_pure_vbd_datasets']:
        raise ValueError('Actual selected mixed export coverage differs')
    for filename,sha in ((evidence['checkpoint'],evidence['checkpoint_sha256']),
        (evidence['source_trial_checkpoint'],evidence['source_trial_checkpoint_sha256']),
        (evidence['source_training_report'],evidence['source_training_report_sha256'])):
        if digest(root/filename)!=sha:raise ValueError('Actual selected artifact changed: '+filename)
    snapshot=json.loads((root/evidence['source_training_report']).read_text());limit=producer['selected_step']
    if snapshot['source_git_commit']!=producer['source_git_commit'] or snapshot['config']!=producer['config']:
        raise ValueError('Actual selected snapshot identity differs')
    if [r for r in snapshot['optimization_samples'] if r['update']<=limit]!=[r for r in producer['optimization_samples'] if r['update']<=limit]:
        raise ValueError('Actual selected optimizer prefix differs')
    return evidence,{'parent_status':prior['status'],'selected_step':limit,'producer_sha256':digest(parent/'training.json'),
        'inference_export_sha256':digest(path),'trained_official_demo_count':len(coverage['official_demos']),
        'trained_custom_datasets':coverage['custom_pure_vbd_datasets']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true');args=parser.parse_args();plan=json.loads(args.plan.read_text());check_source(plan)
    if args.check_only:selected_export(plan);return
    worker=Path(plan['worker']);root=Path(plan['root']);out=Path(plan['report_directory']);journal=out/'pipeline_journal.json'
    if journal.exists():raise FileExistsError('Preserve the earlier benchmark journal')
    state={'status':'WAITING_FOR_SELECTED_MIXED_EXPORT_AND_IDLE_CUDA','plan_sha256':digest(args.plan),'new_optimizer_updates':0,'new_training_admissions':0}
    def persist(status):
        state['status']=status;state['observed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        temporary=journal.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(journal)
    def command(argv,log,*,cpu=False):
        environment={**os.environ,'PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        if cpu:environment['CUDA_VISIBLE_DEVICES']=''
        with Path(log).open('xb') as stream:
            child=subprocess.Popen(argv,cwd=worker,env=environment,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            state['current_child_pid']=child.pid;state['current_child_argv']=argv;persist(state['status'])
            while child.poll() is None:time.sleep(5)
        if child.returncode:raise RuntimeError(f'Actual benchmark child failed ({child.returncode}): {log}')
    persist(state['status'])
    try:
        bound=plan['bound_parent']
        while True:
            current=identity(bound['pid'])
            if current is not None and current['start_ticks']==bound['identity']['start_ticks'] and current!=bound['identity']:raise ValueError('Bound parent command changed')
            prior=json.loads(Path(plan['parent_pipeline_journal']).read_text())
            if prior.get('plan_sha256')!=plan['parent_pipeline_plan_sha256']:raise ValueError('Bound parent journal changed')
            if prior.get('status') in READY:break
            if current is None or current['start_ticks']!=bound['identity']['start_ticks']:raise ValueError('Actual mixed parent exited before producing a selected export')
            time.sleep(5)
        check_source(plan);evidence,binding=selected_export(plan);state['selected_parent']=binding;results=[]
        for name,dt,substeps,precision,protected in benchmark_cases(plan):
            from wp_vbd.gpu_ownership import claim_cuda
            persist('WAITING_FOR_CANONICAL_CUDA_SLOT_'+name)
            while True:
                try:ownership=claim_cuda('cuda:0',worker);ownership.close();break
                except RuntimeError:time.sleep(5)
            check_source(plan);run=out/(name+'_native_cuda.json')
            argv=[sys.executable,'-u','-B','scripts/run_native_asset_live.py','--asset',str(worker/'assets/live/native_five_families.json'),
                '--checkpoint',str(root/evidence['checkpoint']),'--headless','--device','cuda:0','--frames','60',
                '--set','objects.1.material.mu=1000','--set','objects.1.material.lambda=1000',
                '--set','simulation.dt='+repr(dt),'--set','simulation.substeps='+str(substeps),
                '--neural-precision',precision,'--gpu-memory-gib','12','--duty-cycle','.25','--report',str(run)]
            if protected:argv+=['--protect-complete-response','--max-query-motion',str(plan['protected_max_query_motion_m'])]
            profile=[sys.executable,'-u','-B','scripts/profile_command_host_memory.py','--report',str(out/(name+'_profile_cuda.json')),
                '--host-rss-gib','12','--no-address-limit','--minimum-available-gib','8','--',*argv]
            persist('MEASURING_ACTUAL_SELECTED_MIXED_NATIVE_CUDA_'+name);command(profile,out/(name+'_driver.log'))
            profile_result=json.loads((out/(name+'_profile_cuda.json')).read_text());actual=json.loads(run.read_text())
            if profile_result['child_exit_code']!=0 or profile_result['child_argv']!=argv:raise ValueError('Exact real CUDA child required')
            if actual['device']!='cuda:0' or actual['failure'] is not None or actual['physical_seconds']!=1. or actual['neural_response_calls']!=4*60*substeps:
                raise ValueError('Complete independent neural CUDA recording required')
            if actual['checkpoint_sha256']!=evidence['checkpoint_sha256'] or not actual['all_model_tensor_values_unchanged']:
                raise ValueError('Use the real unchanged selected mixed weights')
            if actual['full_vbd_prediction_calls']!={'construct':0,'step':0} or actual['teacher_trajectory_reads']!=0:raise ValueError('No VBD or teacher prediction')
            budget=actual['gpu_resource_budget']
            if budget['process_budget_gib']!=12 or budget['torch_allocator_cap_gib']!=10 or not 0<budget['observed_process_max_mib']<=12*1024 or actual['duty_cycle']!=.25:
                raise ValueError('Actual measured authorized CUDA budget required')
            policy=actual['neural_precision']
            if policy['policy']!=precision or policy['verified_physical_boundary_checks']!=2*actual['physical_substeps']:raise ValueError('Actual neural precision/boundary checks required')
            if precision=='bf16' and policy['observed_bf16_linear_outputs']<=0:raise ValueError('BF16 must actually execute')
            if actual['effective_model_configuration'].get('protected_complete_response',False)!=protected:
                raise ValueError('Actual complete-response policy differs from this case')
            geometry_policy=actual['geometry_query_budget_policy']
            if geometry_policy['enabled']!=protected:raise ValueError('Actual complete-query policy differs from this case')
            if protected:
                if geometry_policy['maximum_motion_budget_m']!=plan['protected_max_query_motion_m']:
                    raise ValueError('Actual maximum complete query envelope differs')
                attempts=geometry_policy['physical_step_attempts']
                if len(attempts)!=actual['physical_substeps'] or not all(row['physical_step_accepted'] and row['snapshot_ready'] for row in attempts):
                    raise ValueError('One accepted immutable query attempt per physical step required')
                if geometry_policy['actual_native_geometry_queries']!=actual['physical_substeps'] or actual['collision_queries']!=actual['physical_substeps']:
                    raise ValueError('Exactly one real complete query per physical step required')
            audits=[]
            for kind,script in [('geometry','review_native_asset.py'),('pairs','review_native_asset_pairs.py')]:
                path=out/(name+'_'+kind+'_cpu.json');command([sys.executable,'-B','scripts/'+script,'--run-report',str(run),'--report',str(path)],out/(name+'_'+kind+'_driver.log'),cpu=True)
                audits.append({'report':str(path),'sha256':digest(path)})
            results.append({'case':name,'run_report':str(run),'sha256':digest(run),'wall_seconds_including_25_percent_duty':actual['seconds'],
                'solver_seconds_excluding_duty_sleep':actual['solver_step_seconds_total'],'physical_seconds':actual['physical_seconds'],
                'observed_process_gpu_mib':budget['observed_process_max_mib'],'protected_complete_response':protected,
                'complete_query_envelopes_enabled':geometry_policy['enabled'],'audits':audits})
            state['actual_completed_cases']=results;persist('ACTUAL_CUDA_CASE_MEASURED_'+name)
        persist('SELECTED_MIXED_CUDA_INFERENCE_AND_PARTIAL_GEOMETRY_MEASURED_QUALITY_REQUIRES_REVIEW')
    except Exception as error:
        state['failure']=repr(error);persist('NATIVE_CUDA_BENCHMARK_FAILED_PRESERVE_ACTUAL_RESULTS');raise


if __name__=='__main__':main()
