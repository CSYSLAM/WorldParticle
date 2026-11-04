"""Continue an exact joint-course checkpoint with a declared optimizer schedule."""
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


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);args=parser.parse_args()
    plan=json.loads(args.plan.read_text());root=Path(plan['root']);worker=Path(plan['worker']);out=Path(plan['report_directory'])
    stage=plan['next_stage'];directory=worker/'reports'/stage;public=root/'reports'/stage
    journal=out/'pipeline_journal.json';state={'status':'RESUMING_RECORDED_JOINT_OPTIMIZER_SCHEDULE','plan_sha256':digest(args.plan)}
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()!=plan['worker_commit']:raise ValueError('Continuation worker changed')
    if plan['module_sha256']!={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}:raise ValueError('Dynamics code changed')
    for path,expected in plan['file_sha256'].items():
        if digest(path)!=expected:raise ValueError('Continuation input changed: '+path)
    def persist(status=None):
        if status:state['status']=status
        state['observed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        temporary=journal.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(journal)
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=None
    while ownership is None:
        try:ownership=claim_cuda('cuda:0',worker)
        except RuntimeError:time.sleep(1)
    observer=None
    early_monitor=None
    try:
        if plan.get('early_contact_cpu_monitor'):
            from joint_early_contact_monitor import EarlyContactMonitor
            early_monitor=EarlyContactMonitor(plan,env)
        with (out/'training_after_schedule_driver.log').open('xb') as stream:
            child=subprocess.Popen(plan['training_argv'],cwd=worker,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            state.update(current_child_pid=child.pid,current_child_argv=plan['training_argv'],
                original_course_origin=plan['course_origin'],restored_checkpoint_update=plan['source_step'])
            persist('TRAINING_ONE_SHARED_MODEL_ALL69_DATASETS_WITH_FIXED_LOSS_MONITORS')
            with (out/'monitor_driver.log').open('ab') as logs:
                observer=subprocess.Popen([sys.executable,'-u','-B',str(root/'scripts/watch_joint_training.py'),'--plan',str(args.plan),'--poll-seconds','15'],cwd=root,env={**env,'CUDA_VISIBLE_DEVICES':''},stdin=subprocess.DEVNULL,stdout=logs,stderr=subprocess.STDOUT)
            linked=False;last_update=-1;last_monitors=-1
            while child.poll() is None:
                if early_monitor:early_monitor.poll()
                path=directory/'training.json'
                if path.exists():
                    current=json.loads(path.read_text())
                    if not linked:
                        if current['resumed_valid_updates']!=plan['source_step'] or current['joint_course_origin_updates']!=plan['course_origin']:raise ValueError('Continuation lost its original prefix')
                        temporary=public/'training.schedule_link';temporary.symlink_to(path);temporary.replace(public/'training.json');linked=True
                    count=len(current.get('loss_monitor_history',[]))
                    if current['completed_updates']!=last_update or count!=last_monitors:
                        state.update(actual_completed_updates=current['completed_updates'],fixed_loss_monitor_count=count);persist();last_update=current['completed_updates']
                    if count!=last_monitors:
                        subprocess.run([sys.executable,'-B','scripts/plot_joint_training_loss.py','--training-report',str(path),'--output',str(out/'fixed_window_loss.png')],cwd=worker,env={**env,'CUDA_VISIBLE_DEVICES':''},check=True)
                        last_monitors=count
                        if early_monitor and current['loss_monitor_history'][-1]['after_update']>plan['source_step']:
                            early_monitor.submit(current['loss_monitor_history'][-1]['after_update'],path,
                                root/'checkpoints'/stage/'last.pt',directory/'data_manifest.json')
                time.sleep(2)
            if child.returncode:raise RuntimeError('Recorded continuation failed; inspect training_after_schedule_driver.log')
        if early_monitor:early_monitor.drain()
        final=json.loads((directory/'training.json').read_text());state.update(completed_updates=final['completed_updates'],selected_step=final['selected_step'],loss_convergence=final.get('loss_convergence'))
        if final['status']!='TRAINING_COMPLETED':raise ValueError('Continuation did not complete normally')
        if not final['selected_step'] or not final.get('loss_convergence',{}).get('converged'):
            persist('JOINT_TRAINING_FINISHED_NO_VERIFIED_CONVERGED_ELIGIBLE_EXPORT');return
        persist('EXPORTING_SELECTED_ALL69_SHARED_MODEL')
        with (out/'export_after_schedule_cpu.log').open('xb') as stream:
            subprocess.run([sys.executable,'-B','scripts/export_normal_648_checkpoint.py','--stage',stage],cwd=worker,env={**env,'CUDA_VISIBLE_DEVICES':''},stdout=stream,stderr=subprocess.STDOUT,check=True)
        for name in ['inference_checkpoint.json','training_export_snapshot.json']:(public/name).write_bytes((directory/name).read_bytes())
        persist('JOINT_ALL69_TRAINING_AND_FINAL_DEVELOPMENT_COMPLETED_NATIVE_ACCEPTANCE_PENDING')
    except Exception as error:
        state['failure']=repr(error);persist('JOINT_COURSE_FAILED_RETAIN_ACTUAL_EVIDENCE');raise
    finally:ownership.close()


if __name__=='__main__':main()
