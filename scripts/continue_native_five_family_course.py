"""Queue the first authored mixed course after the bound full42 producer exits."""
import argparse
import datetime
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
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text())
    worker=Path(plan['worker']);root=Path(plan['root']);out=Path(plan['report_directory']);journal=Path(plan['journal'])
    if journal.exists():raise FileExistsError('Preserve the earlier continuation journal')
    state={'status':'WAITING_FOR_BOUND_FULL_OFFICIAL_COURSE','plan_sha256':digest(args.plan),'new_optimizer_updates_at_launch':0}
    def persist(status):
        state['status']=status;state['observed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        temporary=journal.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(journal)
    def check_source():
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()==plan['worker_commit']
        assert plan['module_sha256']=={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}
        for name,expected in plan['file_sha256'].items():assert digest(name)==expected,name
        assert digest(plan['parent_pipeline_plan'])==plan['parent_pipeline_plan_sha256']
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=plan['newton_root'],text=True).strip()==plan['newton_commit']
        assert subprocess.run(['git','diff','--quiet'],cwd=plan['newton_root']).returncode==0
    def command(argv,log,*,cpu=False):
        environment={**os.environ,'PYTHONUNBUFFERED':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        if cpu:environment['CUDA_VISIBLE_DEVICES']=''
        with Path(log).open('xb') as stream:
            child=subprocess.Popen(argv,cwd=worker,env=environment,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            state['current_child_pid']=child.pid;persist(state['status'])
            while child.poll() is None:time.sleep(5)
        return child.returncode
    def acquire():
        # The probe itself claims this canonical lock. Never hold the same
        # lock in a parent while asking that probe child to acquire it.
        from wp_vbd.gpu_ownership import claim_cuda
        while True:
            try:return claim_cuda('cuda:0',worker)
            except RuntimeError:time.sleep(5)
    def copy_exact(source,target):
        payload=Path(source).read_bytes();target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert target.read_bytes()==payload
        else:target.write_bytes(payload)
    check_source();persist(state['status'])
    try:
        for bound in plan['wait_processes']:
            while True:
                live=identity(bound['pid'])
                if live is None or live['start_ticks']!=bound['identity']['start_ticks']:break
                assert live==bound['identity'];time.sleep(5)
        check_source()
        prior=json.loads(Path(plan['parent_pipeline_journal']).read_text())
        assert prior['plan_sha256']==plan['parent_pipeline_plan_sha256']
        assert prior['status']=='FULL_COURSE_PIPELINE_TERMINAL_REVIEW_ACTUAL_RESULTS'
        parent_stage=plan['parent_stage'];parent=worker/'reports'/parent_stage
        for name in ('training.json','data_manifest.json'):copy_exact(root/'reports'/parent_stage/name,parent/name)
        producer=json.loads((parent/'training.json').read_text())
        from wp_vbd.native_mixed_course import selected_official_parent
        from wp_vbd.training_scope import load_scope
        selected,coverage=selected_official_parent(producer,load_scope(worker))
        state.update(parent_selected_step=producer['selected_step'],parent_official_demos=len(coverage['official_demos']),
                     parent_report_sha256=digest(parent/'training.json'))
        export=parent/'inference_checkpoint.json'
        if export.exists():raise FileExistsError('Review an existing export rather than reuse it implicitly')
        export_argv=[sys.executable,'-B','scripts/export_normal_648_checkpoint.py','--stage',parent_stage]
        if producer['status']=='FAILED_WITH_RETAINED_WEIGHTS':export_argv+=['--allow-failed-selected']
        persist('EXPORTING_SELECTED_FULL_OFFICIAL_PARENT_ON_CPU')
        assert command(export_argv,out/'parent_export_cpu.log',cpu=True)==0
        evidence=json.loads(export.read_text());assert evidence['selected_updates']==producer['selected_step'] and evidence['trained_official_demo_count']==42
        checkpoint=worker/evidence['checkpoint'];assert digest(checkpoint)==evidence['checkpoint_sha256']
        snapshot=worker/evidence['source_training_report'];assert digest(snapshot)==evidence['source_training_report_sha256']
        copy_exact(export,root/'reports'/parent_stage/'inference_checkpoint.json')
        copy_exact(snapshot,root/evidence['source_training_report'])
        probe=[sys.executable,'-u','-B','scripts/verify_elastic_rod_training_budget.py',
            '--data',plan['data'],'--checkpoint',str(checkpoint),'--device','cuda:0',
            '--indices','0','1','600','1800','2800','--self-broad-phase','kdtree',
            '--host-encoder-inputs','--host-step-saved-tensors','--checkpoint-relation-ffn-rows','8192',
            '--checkpoint-attention-blocks','--contact-activation-ray-step','--contact-motion-ray-step',
            '--contact-structural-support','--gpu-memory-gib','12','--duty-cycle','.25',
            '--report',str(out/'full_backbone_cuda.json')]
        profile=[sys.executable,'-u','-B','scripts/profile_command_host_memory.py','--report',str(out/'full_backbone_profile_cuda.json'),
            '--host-rss-gib','12','--no-address-limit','--minimum-available-gib','8','--',*probe]
        write_new(out/'resolved_probe_launch.json',{'parent_selected_step':producer['selected_step'],
            'checkpoint_sha256':evidence['checkpoint_sha256'],'argv':profile,'worker_commit':plan['worker_commit'],
            'new_optimizer_updates':0,'scope':'Zero-update CUDA preflight after a real selected42-demo parent; no mixed admission yet.'})
        ownership=acquire();ownership.close();check_source()
        persist('RUNNING_FULL_MIXED_CUDA_PREFLIGHT')
        assert command(profile,out/'probe_driver.log')==0
        profile_result=json.loads((out/'full_backbone_profile_cuda.json').read_text())
        assert profile_result['child_exit_code']==0 and profile_result['child_argv']==probe
        proof=json.loads((out/'full_backbone_cuda.json').read_text());assert proof['status']=='PASS'
        copy_exact(out/'full_backbone_cuda.json',worker/'reports'/out.name/'full_backbone_cuda.json')
        stage=plan['next_stage'];manifest=worker/'reports'/stage/'data_manifest.json'
        persist('PREPARING_FIVE_FAMILY_COURSE_WITH_ALL_OFFICIAL_REPLAY')
        builder=[sys.executable,'-B','scripts/prepare_native_five_family_course.py','--parent-stage',parent_stage,
            '--selected-export',str(export),'--preflight',str(worker/'reports'/out.name/'full_backbone_cuda.json'),
            '--data',plan['data'],'--qualification',plan['qualification'],'--report',str(manifest)]
        assert command(builder,out/'course_builder_cpu.log',cpu=True)==0
        built=json.loads(manifest.read_text());assert built['current_course_demo_count']==42 and built['current_course_custom_pure_vbd_demo_count']==1 and built['current_course_dataset_count']==67
        public=root/'reports'/stage;copy_exact(manifest,public/'data_manifest.json')
        flags=['--checkpoint-neural-encoder','--host-mixed-trajectories','--host-self-trajectories','--host-rod-trajectories',
            '--compact-host-reference-constants','--trim-host-allocator','--host-encoder-inputs','--host-step-saved-tensors',
            '--checkpoint-relation-ffn-rows','8192','--checkpoint-attention-blocks','--contact-metric-ray-step',
            '--elastic-prestress-metric','--compact-frozen-contact-metric','--checkpoint-contact-rows',
            '--contact-activation-ray-step','--contact-motion-ray-step','--contact-structural-support','--caller-pose-history',
            '--elastic-rod-self-contact','--elastic-rod-current-geometry','--elastic-rod-differentiated-residual','--self-broad-phase','kdtree']
        updates=producer['selected_step']+4*len(built['scenes'])
        training=[sys.executable,'-B','scripts/train_normal_shared_648.py','--manifest',str(Path('reports')/stage/'data_manifest.json'),
            '--device','cuda:0','--updates',str(updates),'--validation-interval',str(len(built['scenes'])),
            '--learning-rate',str(producer['optimizer']['learning_rate']),'--gpu-memory-gib','12','--duty-cycle','.25',
            *flags,'--extend-from',evidence['source_trial_checkpoint'],'--extend-report',str(Path('reports')/parent_stage/'training.json')]
        ownership=acquire()
        try:
            check_source();persist('RUNNING_ALL_OFFICIAL_AND_MIXED_DEVELOPMENT')
            assert command(training+['--development-only'],out/'development_driver.log')==0
            development=json.loads((manifest.parent/'pretraining_development.json').read_text())
            assert development['status']=='EFFECTIVE_RUNTIME_DEVELOPMENT_PASS' and development['all_mobile_objects_within_existing_caps']
            assert development['new_optimizer_updates']==0 and development['data_manifest_sha256']==digest(manifest)
            assert development['module_sha256']==plan['module_sha256']
            copy_exact(manifest.parent/'pretraining_development.json',public/'pretraining_development.json')
            live=public/'training.json';assert not live.exists() and not live.is_symlink();live.symlink_to(manifest.parent/'training.json')
            write_new(public/'live_report_binding.json',{'worker':str(worker),'worker_commit':plan['worker_commit'],
                'report_target':str(manifest.parent/'training.json'),'manifest_sha256':digest(manifest),
                'scope':'Temporary live link; mixed training coverage requires actual changed weights and selection.'})
            state.update(training_argv=training,target_updates=updates,next_stage=stage)
            persist('TRAINING_MIXED_SHARED_MODEL_WITH_ALL_OFFICIAL_REPLAY')
            code=command(training,out/'training_driver.log')
            if not (manifest.parent/'training.json').exists():
                live.unlink();raise RuntimeError('Training stopped before writing a producer report; preserve the driver failure')
            final=(manifest.parent/'training.json').read_bytes();temporary=live.with_suffix('.terminal.tmp');temporary.write_bytes(final);temporary.replace(live)
            result=json.loads(final);state.update(training_exit_code=code,training_status=result['status'],
                completed_updates=result['completed_updates'],selected_step=result['selected_step'],
                training_report_sha256=hashlib.sha256(final).hexdigest())
            persist('MIXED_COURSE_TERMINAL_REVIEW_NATIVE_QUALITY_NEXT')
        finally:ownership.close()
        if not result['selected_step']:
            persist('NO_ELIGIBLE_MIXED_SELECTED_PREFIX_NATIVE_EXPORT_NOT_STARTED');return
        # Export checks actual changed custom weights as well as all42 official
        # demos. Long native rollouts are independent of the training windows.
        export_mixed=[sys.executable,'-B','scripts/export_normal_648_checkpoint.py','--stage',stage]
        if result['status']=='FAILED_WITH_RETAINED_WEIGHTS':export_mixed+=['--allow-failed-selected']
        persist('EXPORTING_ELIGIBLE_MIXED_MODEL_ON_CPU')
        assert command(export_mixed,out/'mixed_export_cpu.log',cpu=True)==0
        mixed_export=manifest.parent/'inference_checkpoint.json';mixed=json.loads(mixed_export.read_text())
        assert mixed['trained_official_demo_count']==42 and mixed['trained_custom_pure_vbd_datasets']==['native_five_families_train_default']
        copy_exact(mixed_export,public/'inference_checkpoint.json')
        copy_exact(worker/mixed['source_training_report'],root/mixed['source_training_report'])
        native_results=[]
        for mode in ('neural','physical'):
            run=out/f'{mode}_native_300frames_cpu.json'
            native=[sys.executable,'-u','-B','scripts/run_elastic_rod_live.py',
                '--checkpoint',str(worker/mixed['checkpoint']),'--parameters',plan['parameters'],
                '--headless','--device','cpu','--frames','300','--motion-budget','.02','--report',str(run)]
            if mode=='physical':native+=['--physics-only']
            persist('MEASURING_TRAINED_MIXED_NATIVE_'+mode.upper()+'_CPU')
            assert command(native,out/f'{mode}_native_driver_cpu.log',cpu=True)==0
            measured=json.loads(run.read_text())
            assert measured['failure'] is None and measured['physical_substeps']==3000
            assert measured['full_vbd_calls']=={'construct':0,'step':0} and measured['teacher_trajectory_reads']==0
            assert measured['neural_response_calls']==(12000 if mode=='neural' else 0)
            geometry=out/f'{mode}_geometry_cpu.json'
            audit=[sys.executable,'-B','scripts/review_elastic_rod_plausibility.py','--data',plan['data'],
                '--run-report',str(run),'--report',str(geometry)]
            assert command(audit,out/f'{mode}_geometry_driver_cpu.log',cpu=True)==0
            native_results.append({'mode':mode,'measurement':'actual geometry and deformation',
                                   'review':str(geometry),'sha256':digest(geometry)})
            for reference,tape in plan['reference_tapes'].items():
                review=out/f'{mode}_{reference}_comparison_cpu.json'
                argv=[sys.executable,'-B','scripts/review_elastic_rod_native.py','--run-report',str(run),
                    '--tape',tape,'--report',str(review)]
                assert command(argv,out/f'{mode}_{reference}_review_driver_cpu.log',cpu=True)==0
                native_results.append({'mode':mode,'reference':reference,'review':str(review),'sha256':digest(review)})
        state['native_comparisons']=native_results
        persist('MIXED_TRAINING_AND_FULL_NATIVE_CONTROLS_MEASURED_QUALITY_REQUIRES_REVIEW')
    except Exception as error:
        state['failure']=repr(error);persist('MIXED_COURSE_GATE_FAILED_NO_UNCHECKED_ADVANCE');raise


if __name__=='__main__':main()
