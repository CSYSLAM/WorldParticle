"""Admit all three authored datasets once, train together, validate fully at end."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--resume-admissions',action='store_true',help='Reuse exact completed CUDA admissions before any optimizer launch; retain the prior journal')
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text());worker=Path(plan['worker']);root=Path(plan['root']);out=Path(plan['report_directory']);journal=out/'pipeline_journal.json'
    predecessor=None
    if journal.exists():
        if not args.resume_admissions:raise FileExistsError(journal)
        predecessor=json.loads(journal.read_text())
        if predecessor.get('status')!='SUPERSEDED_BEFORE_OPTIMIZER_FOR_SELECTION_REVIEW':raise ValueError('Explicit stopped admission-only predecessor required')
        if predecessor.get('actual_completed_updates') or (worker/'reports'/plan['next_stage']/'training.json').exists():raise ValueError('Admission resume cannot resume optimizer work')
        retained=journal.with_name('pipeline_journal_before_selection_review.json')
        if retained.exists():raise FileExistsError(retained)
        journal.rename(retained)
    def check():
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()!=plan['worker_commit']:raise ValueError('Frozen joint worker changed')
        if plan['module_sha256']!={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}:raise ValueError('Frozen joint modules changed')
        for path,sha in plan['file_sha256'].items():
            if digest(path)!=sha:raise ValueError('Joint source/input changed: '+path)
    state={'status':'PREPARING_COMBINED_THREE_AUTHORED_CUDA_ADMISSIONS','new_optimizer_updates_at_launch':0,'plan_sha256':digest(args.plan)}
    if predecessor:state['admission_predecessor']=predecessor
    def persist(status):
        state['status']=status;state['observed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        temporary=journal.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(journal)
    def command(argv,log,cpu=False,training=False):
        env={**os.environ,'PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        if cpu:env['CUDA_VISIBLE_DEVICES']=''
        with Path(log).open('xb') as stream:
            child=subprocess.Popen(argv,cwd=worker,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            state['current_child_pid']=child.pid;state['current_child_argv']=argv;persist(state['status']);last_monitors=-1
            while child.poll() is None:
                if training:
                    path=worker/'reports'/plan['next_stage']/'training.json'
                    if path.exists():
                        current=json.loads(path.read_text());count=len(current.get('loss_monitor_history',[]))
                        if count and count!=last_monitors:
                            plotted=subprocess.run([sys.executable,'-B','scripts/plot_joint_training_loss.py','--training-report',str(path),'--output',str(out/'fixed_window_loss.png')],cwd=worker,env={**env,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True)
                            state['loss_plot_returncode']=plotted.returncode;last_monitors=count
                            state.update(actual_completed_updates=current['completed_updates'],fixed_loss_monitor_count=count);persist(state['status'])
                time.sleep(2)
        if child.returncode:raise RuntimeError(f'Joint child failed ({child.returncode}): {log}')
    def acquire():
        from wp_vbd.gpu_ownership import claim_cuda
        while True:
            try:return claim_cuda('cuda:0',worker)
            except RuntimeError:time.sleep(2)
    check();persist(state['status'])
    try:
        parent=worker/'reports'/plan['parent_stage'];producer=json.loads((parent/'training.json').read_text());evidence=json.loads((parent/'inference_checkpoint.json').read_text())
        for row in plan['new_datasets']:
            check();name=row['dataset_id'];run=out/(name+'_cuda.json')
            argv=[sys.executable,'-u','-B','scripts/verify_elastic_rod_training_budget.py','--data',row['path'],'--checkpoint',evidence['checkpoint'],
                '--device','cuda:0','--indices',*[str(i) for i in row['preflight_windows']],'--self-broad-phase','kdtree',
                '--host-encoder-inputs','--host-step-saved-tensors','--checkpoint-relation-ffn-rows','8192','--checkpoint-attention-blocks',
                '--contact-activation-ray-step','--contact-motion-ray-step','--contact-structural-support','--gpu-memory-gib','12','--duty-cycle','.25','--report',str(run)]
            if plan.get('learned_contact_repair'):argv.append('--learned-contact-repair')
            profile=[sys.executable,'-B','scripts/profile_command_host_memory.py','--report',str(out/(name+'_profile_cuda.json')),'--host-rss-gib','12','--no-address-limit','--minimum-available-gib','8','--',*argv]
            ownership=acquire();ownership.close()
            profile_path=out/(name+'_profile_cuda.json')
            reused=args.resume_admissions and run.exists()
            if reused:
                # A predecessor's RSS wrapper may still be finalizing after
                # its CUDA child releases the lock. Do not repeat its graph.
                began_wait=time.monotonic()
                while not profile_path.exists() and time.monotonic()-began_wait<10:time.sleep(.1)
                from wp_vbd.native_mixed_course import verify_preflight,MIXED_POLICY
                configuration={**producer['config'],**MIXED_POLICY}
                if plan.get('learned_contact_repair'):configuration['learned_contact_repair']=True
                proof=json.loads(run.read_text())
                verify_preflight(proof,configuration=configuration,checkpoint_sha256=evidence['checkpoint_sha256'],
                    data_sha256=digest(row['path']),implementation_sha256=plan['module_sha256'],
                    required_windows=tuple(row['preflight_windows']),episode_interactions=name!='native_five_families_train_default')
                if proof['script_sha256']!=digest(worker/'scripts/verify_elastic_rod_training_budget.py'):raise ValueError('Reused CUDA probe implementation changed')
                state.setdefault('reused_actual_admissions',[]).append({'dataset':name,'proof_sha256':digest(run)})
                persist('REUSING_VERIFIED_ACTUAL_JOINT_CUDA_'+name)
            else:
                persist('MEASURING_ACTUAL_JOINT_CUDA_'+name);command(profile,out/(name+'_probe_driver.log'))
            measured=json.loads(profile_path.read_text())
            if measured['child_exit_code']!=0 or measured['child_argv']!=argv:raise ValueError('Actual unchanged successful CUDA probe required')
        manifest=worker/'reports'/plan['next_stage']/'data_manifest.json'
        builder=[sys.executable,'-B','scripts/prepare_joint_native_course.py','--parent-stage',plan['parent_stage'],
            '--selected-export',str(parent/'inference_checkpoint.json'),'--mixed-data',plan['mixed_data'],'--mixed-qualification',plan['mixed_qualification'],
            '--candidates',plan['candidates'],'--preflight-directory',str(out),'--epochs',str(plan['epochs']),'--report',str(manifest)]
        if plan.get('learned_contact_repair'):builder.append('--learned-contact-repair')
        persist('PREPARING_ONE_ALL69_COURSE');command(builder,out/'course_builder_cpu.log',cpu=True)
        built=json.loads(manifest.read_text());count=len(built['scenes']);assert count==69
        public=root/'reports'/plan['next_stage'];public.mkdir(exist_ok=True);(public/'data_manifest.json').write_bytes(manifest.read_bytes())
        target=producer['selected_step']+plan['epochs']*count
        flags=['--checkpoint-neural-encoder','--host-mixed-trajectories','--host-self-trajectories','--host-rod-trajectories',
            '--compact-host-reference-constants','--trim-host-allocator','--host-encoder-inputs','--host-step-saved-tensors',
            '--checkpoint-relation-ffn-rows','8192','--checkpoint-attention-blocks','--contact-metric-ray-step','--elastic-prestress-metric',
            '--compact-frozen-contact-metric','--checkpoint-contact-rows','--contact-activation-ray-step','--contact-motion-ray-step',
            '--contact-structural-support','--caller-pose-history','--elastic-rod-self-contact','--elastic-rod-current-geometry',
            '--elastic-rod-differentiated-residual','--self-broad-phase','kdtree']
        argv=[sys.executable,'-B','scripts/train_normal_shared_648.py','--manifest',str(manifest.relative_to(worker)),'--device','cuda:0',
            '--updates',str(target),'--validation-interval',str(plan['epochs']*count),'--loss-monitor-interval',str(count),'--joint-course',
            '--learning-rate',str(producer['optimizer']['learning_rate']),'--gpu-memory-gib','12','--duty-cycle','.25',*flags,
            '--extend-from',evidence['source_trial_checkpoint'],'--extend-report',str(Path('reports')/plan['parent_stage']/'training.json')]
        if plan.get('learned_contact_repair'):argv.append('--learned-contact-repair')
        link=public/'training.json'
        if link.exists() or link.is_symlink():raise FileExistsError(link)
        link.symlink_to(manifest.parent/'training.json')
        ownership=acquire()
        try:
            state.update(training_target_updates=target,combined_dataset_count=count,official_demo_count=42,new_authored_datasets=3,
                pretraining_full_development='DEFERRED_BY_EXPLICIT_USER_REQUEST_NOT_A_PASS')
            persist('TRAINING_ONE_SHARED_MODEL_ALL69_DATASETS_WITH_FIXED_LOSS_MONITORS');command(argv,out/'training_driver.log',training=True)
        finally:ownership.close()
        final=json.loads(link.read_text());state.update(completed_updates=final['completed_updates'],selected_step=final['selected_step'])
        state['loss_convergence']=final.get('loss_convergence')
        if final['status']!='TRAINING_COMPLETED':raise ValueError('Actual combined training did not complete')
        if not final['selected_step']:persist('JOINT_TRAINING_COMPLETED_NO_ELIGIBLE_EXPORT_REVIEW_LOSS_AND_CAPS');return
        if plan.get('require_observed_convergence') and not final.get('loss_convergence',{}).get('converged'):
            persist('JOINT_TRAINING_FINISHED_CONVERGENCE_NOT_ESTABLISHED_CANDIDATE_RETAINED_NOT_PROMOTED');return
        persist('EXPORTING_SELECTED_ALL69_SHARED_MODEL');command([sys.executable,'-B','scripts/export_normal_648_checkpoint.py','--stage',plan['next_stage']],out/'export_cpu.log',cpu=True)
        for name in ['inference_checkpoint.json','training_export_snapshot.json']:(public/name).write_bytes((manifest.parent/name).read_bytes())
        persist('JOINT_ALL69_TRAINING_AND_FINAL_DEVELOPMENT_COMPLETED_NATIVE_ACCEPTANCE_PENDING')
    except Exception as error:
        state['failure']=repr(error);persist('JOINT_COURSE_FAILED_RETAIN_ACTUAL_EVIDENCE');raise


if __name__=='__main__':main()
