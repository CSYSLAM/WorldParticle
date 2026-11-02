"""Continue a stopped selected41-demo producer only through real RJ45 gates."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from run_queued_cuda_probe import identity


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);args=parser.parse_args()
    plan=json.loads(args.plan.read_text());worker=Path(plan['worker']);root=Path(plan['root']);out=Path(plan['report_directory'])
    journal=Path(plan['journal'])
    if journal.exists():raise FileExistsError('Do not restart an existing continuation')
    state={'status':'WAITING_FOR_BOUND_PRODUCERS','plan_sha256':digest(args.plan),'new_optimizer_updates_at_launch':0}
    def persist(status):
        state['status']=status;temporary=journal.with_suffix('.tmp')
        temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(journal)
    def check_source():
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()==plan['worker_commit']
        assert plan['module_sha256']=={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=plan['newton_root'],text=True).strip()==plan['newton_commit']
        assert subprocess.run(['git','diff','--quiet'],cwd=plan['newton_root']).returncode==0
        for name,expected in plan['file_sha256'].items():assert digest(name)==expected,name
    def command(argv,log,*,cpu=False):
        environment={**os.environ,'PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        if cpu:environment['CUDA_VISIBLE_DEVICES']=''
        with Path(log).open('xb') as stream:
            child=subprocess.Popen(argv,cwd=worker,env=environment,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            state['current_child_pid']=child.pid;persist(state['status'])
            while child.poll() is None:time.sleep(5)
        return child.returncode
    def no_other_owned_cuda():
        # NVML observes actual CUDA contexts, including unrecognized script
        # names. Other user projects are not our processes to stop or control.
        pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        for item in pids.splitlines():
            if not item.strip().isdigit():continue
            try:
                cwd=Path(f'/proc/{int(item)}/cwd').resolve(strict=True)
                if cwd.is_relative_to(root):return False
            except (FileNotFoundError,ProcessLookupError,PermissionError):pass
        return True
    check_source();persist(state['status'])
    try:
        while True:
            live=[]
            for bound in plan['wait_processes']:
                found=identity(bound['pid'])
                if found and found['start_ticks']==bound['identity']['start_ticks']:
                    assert found==bound['identity'];live.append(bound['pid'])
            if not live:break
            time.sleep(5)
        check_source()
        parent_raw=Path(plan['parent_report']).read_bytes();parent=json.loads(parent_raw)
        assert parent['status'] in ('TRAINING_COMPLETED','FAILED_WITH_RETAINED_WEIGHTS')
        state.update(parent_status=parent['status'],parent_failure=parent.get('failure'),parent_report_sha256=hashlib.sha256(parent_raw).hexdigest())
        if not parent.get('selected_step'):
            persist('NO_ELIGIBLE_SELECTED_PARENT_NO_CUDA_OR_TRAINING_STARTED');return
        from wp_vbd.development_baseline import selected_parent_record
        selected_parent_record(parent)
        parent_stage=plan['parent_stage'];parent_directory=worker/'reports'/parent_stage
        parent_manifest_raw=Path(plan['parent_manifest']).read_bytes();parent_manifest=json.loads(parent_manifest_raw)
        assert parent_manifest['current_course_demo_count']==41 and parent_manifest['current_course_dataset_count']==65
        for name,payload in [('training.json',parent_raw),('data_manifest.json',parent_manifest_raw)]:
            target=parent_directory/name
            if target.exists():assert target.read_bytes()==payload
            else:target.write_bytes(payload)
        # Once the producer really exited, replace only our live report link
        # with the exact final bytes; never leave a mutable final artifact.
        public=Path(plan['public_parent_report'])
        if public.is_symlink():
            temporary=public.with_suffix('.terminal.tmp');temporary.write_bytes(parent_raw);temporary.replace(public)
        else:assert public.read_bytes()==parent_raw
        export=parent_directory/'inference_checkpoint.json'
        public_export=root/'reports'/parent_stage/'inference_checkpoint.json'
        if not export.exists() and public_export.exists():
            reusable=json.loads(public_export.read_text())
            assert reusable['selected_updates']==parent['selected_step']
            assert digest(root/reusable['source_trial_checkpoint'])==reusable['source_trial_checkpoint_sha256']
            snapshot=root/reusable['source_training_report'];assert digest(snapshot)==reusable['source_training_report_sha256']
            copied=worker/reusable['source_training_report'];copied.parent.mkdir(parents=True,exist_ok=True)
            if copied.exists():assert copied.read_bytes()==snapshot.read_bytes()
            else:copied.write_bytes(snapshot.read_bytes())
            export.write_bytes(public_export.read_bytes())
        if not export.exists():
            export_argv=[sys.executable,'-B','scripts/export_normal_648_checkpoint.py','--stage',parent_stage]
            if parent['status']=='FAILED_WITH_RETAINED_WEIGHTS':export_argv+=['--allow-failed-selected']
            persist('EXPORTING_ELIGIBLE_STOPPED_PARENT_ON_CPU')
            assert command(export_argv,out/'parent_export_cpu.log',cpu=True)==0
        evidence=json.loads(export.read_text());assert evidence['selected_updates']==parent['selected_step']
        checkpoint=worker/evidence['checkpoint'];assert digest(checkpoint)==evidence['checkpoint_sha256']
        assert evidence['trained_official_demo_count']==41
        assert digest(worker/evidence['source_trial_checkpoint'])==evidence['source_trial_checkpoint_sha256']
        assert digest(worker/evidence['source_training_report'])==evidence['source_training_report_sha256']
        state.update(parent_selected_step=parent['selected_step'],parent_checkpoint_sha256=evidence['checkpoint_sha256'],parent_export_sha256=digest(export))
        probe=[sys.executable,'-u','-B','scripts/verify_rod_contact_training_view.py','--data',plan['data'],'--checkpoint',str(checkpoint),
            '--device','cuda:0','--indices','0','5','240','480','660','--full-backbone','--resident-adam',
            '--host-rod-trajectories','--host-encoder-inputs','--host-step-saved-tensors','--checkpoint-contact-rows',
            '--fresh-rod-inputs','--contact-activation-ray-step','--contact-motion-ray-step','--contact-structural-support',
            '--caller-pose-history','--checkpoint-relation-ffn-rows','8192','--checkpoint-attention-blocks',
            '--gradient-fingerprints','--trace-phases','--gpu-memory-gib','12','--duty-cycle','.25','--report',str(out/'full_backbone_cuda.json')]
        profile=[sys.executable,'-u','-B','scripts/profile_command_host_memory.py','--report',str(out/'full_backbone_profile_cuda.json'),
            '--host-rss-gib','12','--no-address-limit','--minimum-available-gib','8','--',*probe]
        write_new(out/'resolved_probe_launch.json',{'worker_commit':plan['worker_commit'],'parent_report_sha256':state['parent_report_sha256'],
            'parent_selected_step':parent['selected_step'],'checkpoint_sha256':evidence['checkpoint_sha256'],'argv':profile,
            'new_optimizer_updates':0,'scope':'Real selected stopped41-demo parent; probe remains zero-update and is not native quality acceptance.'})
        with Path(plan['gpu_ownership_lock']).open('a') as lock:
            while True:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:time.sleep(5)
            while not no_other_owned_cuda():time.sleep(5)
            check_source();persist('RUNNING_SELECTED_PARENT_RJ45_CUDA_PREFLIGHT')
            profile_code=command(profile,out/'probe_driver.log')
            profile_result=json.loads((out/'full_backbone_profile_cuda.json').read_text())
            assert profile_code==0 and profile_result['child_exit_code']==0 and profile_result['child_argv']==probe
            proof=json.loads((out/'full_backbone_cuda.json').read_text());assert proof['status']=='PASS'
            assert proof['checkpoint_sha256']==evidence['checkpoint_sha256'] and proof['new_optimizer_updates']==proof['new_training_admissions']==0
            # The builder rechecks every physical/gradient/resource/input gate.
            proof_directory=worker/'reports'/out.name;proof_directory.mkdir(exist_ok=True)
            if proof_directory.resolve()!=out.resolve():
                target=proof_directory/'full_backbone_cuda.json';assert not target.exists();target.write_bytes((out/'full_backbone_cuda.json').read_bytes())
            stage=plan['next_stage'];manifest=worker/'reports'/stage/'data_manifest.json'
            policy=['--contact-activation-ray-step','--contact-motion-ray-step','--contact-structural-support','--caller-pose-history',
                '--checkpoint-relation-ffn-rows','8192','--checkpoint-attention-blocks','--checkpoint-contact-rows','--host-step-saved-tensors']
            builder=[sys.executable,'-B','scripts/prepare_normal_648_extension.py','--parent-stage',parent_stage,
                '--selected-export',str(export),'--course','rj45_caller_normal','--preflight-directory',str(Path('reports')/out.name),
                '--report',str(manifest),*policy]
            persist('PREPARING_COMPLETE_FORTY_TWO_DEMO_COURSE')
            assert command(builder,out/'course_builder_cpu.log',cpu=True)==0
            built=json.loads(manifest.read_text());assert built['current_course_demo_count']==42 and built['current_course_dataset_count']==66
            old={r['dataset_id']:r for r in built['scenes']};assert all(old[r['dataset_id']]==r for r in parent_manifest['scenes'])
            public_directory=root/'reports'/stage;public_directory.mkdir(exist_ok=True)
            target=public_directory/'data_manifest.json';assert not target.exists();target.write_bytes(manifest.read_bytes())
            updates=parent['selected_step']+4*len(built['scenes'])
            training=[sys.executable,'-B','scripts/train_normal_shared_648.py','--manifest',str(Path('reports')/stage/'data_manifest.json'),
                '--device','cuda:0','--updates',str(updates),'--validation-interval',str(len(built['scenes'])),
                '--learning-rate',str(parent['optimizer']['learning_rate']),'--gpu-memory-gib','12','--duty-cycle','.25',
                '--checkpoint-neural-encoder','--host-mixed-trajectories','--host-self-trajectories','--host-rod-trajectories',
                '--compact-host-reference-constants','--trim-host-allocator','--host-encoder-inputs',
                '--contact-metric-ray-step','--elastic-prestress-metric','--compact-frozen-contact-metric',*policy,
                '--self-broad-phase','kdtree','--extend-from',evidence['source_trial_checkpoint'],
                '--extend-report',str(Path('reports')/parent_stage/'training.json')]
            development=training+['--development-only'];persist('RUNNING_COMPLETE_FORTY_TWO_DEMO_DEVELOPMENT')
            while not no_other_owned_cuda():time.sleep(5)
            with (out/'development_driver.log').open('xb') as log:
                child=subprocess.Popen(development,cwd=worker,env={**os.environ,'PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'},
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            live=identity(child.pid);assert live is not None
            handoff={'worker':str(worker),'worker_commit':plan['worker_commit'],'manifest':str(Path('reports')/stage/'data_manifest.json'),
                'manifest_sha256':digest(manifest),'training_script_sha256':digest(worker/'scripts/train_normal_shared_648.py'),
                'preflight_pid':child.pid,'preflight_start_ticks':live['start_ticks'],'preflight_argv':development,
                'pretraining_report':str(Path('reports')/stage/'pretraining_development.json'),'training_argv':training,
                'training_log':str(out/'training_driver.log'),'journal':str(public_directory/'continuation_journal.json')}
            handoff_path=public_directory/'continuation_plan.json';write_new(handoff_path,handoff)
            public_training=public_directory/'training.json';assert not public_training.exists() and not public_training.is_symlink()
            public_training.symlink_to(manifest.parent/'training.json')
            write_new(public_directory/'live_report_binding.json',{'worker':str(worker),'worker_commit':plan['worker_commit'],
                'report_link':str(public_training),'report_target':str(manifest.parent/'training.json'),
                'manifest_sha256':digest(manifest),'scope':'Temporary live report link; does not imply any actual optimizer update. Materialize after producer exit.'})
            state.update(development_pid=child.pid,next_stage=stage,target_updates=updates,course_manifest_sha256=digest(manifest))
            persist('FULL_COURSE_DEVELOPMENT_AND_TRAINING_GUARDED_CHAIN_RUNNING')
            handoff_code=command([sys.executable,'-B','scripts/continue_normal_training_after_development.py','--plan',str(handoff_path)],out/'handoff_driver.log')
            child.wait();state.update(development_exit_code=child.returncode,handoff_exit_code=handoff_code)
            if (manifest.parent/'pretraining_development.json').exists():
                payload=(manifest.parent/'pretraining_development.json').read_bytes();(public_directory/'pretraining_development.json').write_bytes(payload)
            if (manifest.parent/'training.json').exists():
                payload=(manifest.parent/'training.json').read_bytes();temporary=public_training.with_suffix('.terminal.tmp');temporary.write_bytes(payload);temporary.replace(public_training)
                finished=json.loads(payload);state.update(training_status=finished['status'],completed_updates=finished['completed_updates'],selected_step=finished['selected_step'],training_report_sha256=hashlib.sha256(payload).hexdigest())
            else:public_training.unlink()
            persist('FULL_COURSE_PIPELINE_TERMINAL_REVIEW_ACTUAL_RESULTS')
    except Exception as error:
        state['failure']=repr(error);persist('PIPELINE_GATE_FAILED_NO_UNCHECKED_ADVANCE');raise


if __name__=='__main__':main()
