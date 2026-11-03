"""Extend a real selected mixed parent with every qualified material episode."""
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


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def copy_exact(source,target):
    payload=Path(source).read_bytes();target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if target.read_bytes()!=payload:raise FileExistsError('Preserve conflicting evidence: '+str(target))
    else:target.write_bytes(payload)


def write_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def check_source(plan):
    worker=Path(plan['worker'])
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=worker,text=True).strip()!=plan['worker_commit']:
        raise ValueError('Frozen parameter worker commit changed')
    if plan['module_sha256']!={p.name:digest(p) for p in (worker/'src/wp_vbd').glob('*.py')}:
        raise ValueError('Frozen parameter implementation changed')
    for path,expected in plan['file_sha256'].items():
        if digest(path)!=expected:raise ValueError('Bound source or input changed: '+path)
    if digest(plan['parent_pipeline_plan'])!=plan['parent_pipeline_plan_sha256']:
        raise ValueError('Actual mixed parent pipeline plan changed')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=plan['newton_root'],text=True).strip()!=plan['newton_commit']:
        raise ValueError('Pinned Newton commit changed')
    if subprocess.run(['git','diff','--quiet'],cwd=plan['newton_root']).returncode:
        raise ValueError('Tracked Newton source changed')
    if plan['gpu_process_budget_gib']!=12 or plan['duty_cycle']!=.25 or plan['batch_size']!=1 or plan['horizon']!=2:
        raise ValueError('Preserve the authorized resource policy')


def parent_ready(plan):
    """Read actual stopped weights and their completed mixed export, no tensors."""
    worker=Path(plan['worker']);root=Path(plan['root']);prior=json.loads(Path(plan['parent_pipeline_journal']).read_text())
    if prior.get('plan_sha256')!=plan['parent_pipeline_plan_sha256'] or prior.get('status')!='MIXED_TRAINING_AND_FULL_NATIVE_CONTROLS_MEASURED_QUALITY_REQUIRES_REVIEW':
        raise ValueError('Bound mixed pipeline has not completed its actual training/native measurements')
    stage=plan['parent_stage'];public=root/'reports'/stage;parent=worker/'reports'/stage
    for name in ('training.json','data_manifest.json','inference_checkpoint.json'):copy_exact(public/name,parent/name)
    producer=json.loads((parent/'training.json').read_text());manifest=json.loads((parent/'data_manifest.json').read_text())
    from wp_vbd.native_parameter_course import selected_mixed_parent
    from wp_vbd.training_scope import load_scope
    selected,coverage=selected_mixed_parent(producer,manifest['scenes'],load_scope(worker))
    export=parent/'inference_checkpoint.json';evidence=json.loads(export.read_text())
    if evidence['selected_updates']!=producer['selected_step'] or evidence['trained_official_demos']!=coverage['official_demos'] or evidence['trained_custom_pure_vbd_datasets']!=coverage['custom_pure_vbd_datasets']:
        raise ValueError('Actual selected mixed export coverage changed')
    copy_exact(root/evidence['source_training_report'],worker/evidence['source_training_report'])
    checkpoint=worker/evidence['checkpoint']
    if digest(checkpoint)!=evidence['checkpoint_sha256']:raise ValueError('Selected mixed checkpoint changed')
    return producer,manifest,export,evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true',help='Check real source/parent without starting a job or writing a journal')
    args=parser.parse_args();plan=json.loads(args.plan.read_text());check_source(plan)
    if args.check_only:
        parent_ready(plan);print('ACTUAL_SELECTED_MIXED_PARENT_READY_NO_NEW_JOBS');return
    worker=Path(plan['worker']);root=Path(plan['root']);out=Path(plan['report_directory']);journal=Path(plan['journal'])
    if journal.exists():raise FileExistsError('Preserve the earlier parameter continuation journal')
    state={'status':'WAITING_FOR_BOUND_MIXED_PARENT','plan_sha256':digest(args.plan),'new_optimizer_updates_at_launch':0,'new_training_admissions_at_launch':0}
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
        if child.returncode:raise RuntimeError(f'Child failed ({child.returncode}); inspect {log}')
    def acquire():
        from wp_vbd.gpu_ownership import claim_cuda
        while True:
            try:return claim_cuda('cuda:0',worker)
            except RuntimeError:time.sleep(5)
    persist(state['status'])
    try:
        for bound in plan['wait_processes']:
            while True:
                live=identity(bound['pid'])
                if live is None or live['start_ticks']!=bound['identity']['start_ticks']:break
                if live!=bound['identity']:raise ValueError('Bound mixed parent command changed')
                time.sleep(5)
        check_source(plan);producer,parent,export,evidence=parent_ready(plan)
        state.update(parent_selected_step=producer['selected_step'],parent_report_sha256=digest(worker/'reports'/plan['parent_stage']/'training.json'),
            parent_official_demo_count=evidence['trained_official_demo_count'],parent_custom_datasets=evidence['trained_custom_pure_vbd_datasets'])
        from wp_vbd.native_parameter_course import PARAMETER_WINDOWS,qualified_candidate
        candidates=json.loads(Path(plan['candidates']).read_text())['candidate_rows'];proofs=[];definitions={}
        for row in candidates:
            metadata=qualified_candidate(row,worker,plan['newton_commit']);definitions[row['dataset_id']]=metadata['asset_definition']
            probe=[sys.executable,'-u','-B','scripts/verify_elastic_rod_training_budget.py','--data',row['path'],
                '--checkpoint',evidence['checkpoint'],'--device','cuda:0','--indices',*[str(i) for i in PARAMETER_WINDOWS],
                '--self-broad-phase','kdtree','--host-encoder-inputs','--host-step-saved-tensors','--checkpoint-relation-ffn-rows','8192',
                '--checkpoint-attention-blocks','--contact-activation-ray-step','--contact-motion-ray-step','--contact-structural-support',
                '--gpu-memory-gib','12','--duty-cycle','.25','--report',str(out/(row['dataset_id']+'_cuda.json'))]
            profile=[sys.executable,'-u','-B','scripts/profile_command_host_memory.py','--report',str(out/(row['dataset_id']+'_profile_cuda.json')),
                '--host-rss-gib','12','--no-address-limit','--minimum-available-gib','8','--',*probe]
            # This child claims the same canonical lock itself. The parent
            # releases its readiness claim before launching it.
            ownership=acquire();ownership.close();check_source(plan)
            persist('MEASURING_ACTUAL_PARAMETER_CUDA_'+row['dataset_id'])
            command(profile,out/(row['dataset_id']+'_probe_driver.log'))
            measured=json.loads((out/(row['dataset_id']+'_profile_cuda.json')).read_text())
            if measured['child_exit_code']!=0 or measured['child_argv']!=probe:raise ValueError('Exact actual parameter CUDA child required')
            proof=out/(row['dataset_id']+'_cuda.json');proofs.append((row['dataset_id'],proof))
        stage=plan['next_stage'];manifest=worker/'reports'/stage/'data_manifest.json';public=root/'reports'/stage
        builder=[sys.executable,'-B','scripts/prepare_native_parameter_course.py','--parent-stage',plan['parent_stage'],
            '--selected-export',str(export),'--candidates',plan['candidates'],'--report',str(manifest)]
        for dataset,proof in proofs:builder+=['--preflight',dataset+'='+str(proof)]
        persist('PREPARING_ALL_INHERITED_AND_PARAMETER_DATASETS');command(builder,out/'course_builder_cpu.log',cpu=True)
        built=json.loads(manifest.read_text())
        if built['current_course_demo_count']!=42 or len(built['scenes'])!=len(parent['scenes'])+len(candidates):raise ValueError('Every inherited/new dataset required')
        copy_exact(manifest,public/'data_manifest.json')
        flags=['--checkpoint-neural-encoder','--host-mixed-trajectories','--host-self-trajectories','--host-rod-trajectories',
            '--compact-host-reference-constants','--trim-host-allocator','--host-encoder-inputs','--host-step-saved-tensors',
            '--checkpoint-relation-ffn-rows','8192','--checkpoint-attention-blocks','--contact-metric-ray-step','--elastic-prestress-metric',
            '--compact-frozen-contact-metric','--checkpoint-contact-rows','--contact-activation-ray-step','--contact-motion-ray-step',
            '--contact-structural-support','--caller-pose-history','--elastic-rod-self-contact','--elastic-rod-current-geometry',
            '--elastic-rod-differentiated-residual','--self-broad-phase','kdtree']
        updates=producer['selected_step']+4*len(built['scenes'])
        training=[sys.executable,'-B','scripts/train_normal_shared_648.py','--manifest',str(Path('reports')/stage/'data_manifest.json'),
            '--device','cuda:0','--updates',str(updates),'--validation-interval',str(len(built['scenes'])),
            '--learning-rate',str(producer['optimizer']['learning_rate']),'--gpu-memory-gib','12','--duty-cycle','.25',*flags,
            '--extend-from',evidence['source_trial_checkpoint'],'--extend-report',str(Path('reports')/plan['parent_stage']/'training.json')]
        ownership=acquire()
        try:
            check_source(plan);persist('CHECKING_EVERY_INHERITED_AND_MATERIAL_WINDOW_CAP')
            command(training+['--development-only'],out/'development_driver.log')
            development=manifest.parent/'pretraining_development.json';checked=json.loads(development.read_text())
            if checked['status']!='EFFECTIVE_RUNTIME_DEVELOPMENT_PASS' or not checked['all_mobile_objects_within_existing_caps'] or checked['new_optimizer_updates']!=0:
                raise ValueError('Every actual inherited and material/window cap must pass')
            if checked['data_manifest_sha256']!=digest(manifest) or checked['module_sha256']!=plan['module_sha256']:raise ValueError('Actual development binding changed')
            copy_exact(development,public/'pretraining_development.json')
            live=public/'training.json'
            if live.exists() or live.is_symlink():raise FileExistsError(live)
            live.symlink_to(manifest.parent/'training.json')
            write_new(public/'live_report_binding.json',{'worker':str(worker),'worker_commit':plan['worker_commit'],
                'report_target':str(manifest.parent/'training.json'),'manifest_sha256':digest(manifest)})
            state.update(training_argv=training,target_updates=updates,next_stage=stage)
            persist('TRAINING_SAME_SHARED_MODEL_ALL_OFFICIAL_AND_MATERIAL_DATASETS')
            try:command(training,out/'training_driver.log')
            finally:
                if (manifest.parent/'training.json').exists():
                    payload=(manifest.parent/'training.json').read_bytes();temporary=live.with_suffix('.terminal.tmp');temporary.write_bytes(payload);temporary.replace(live)
                else:live.unlink()
            final=json.loads(live.read_text());state.update(training_status=final['status'],completed_updates=final['completed_updates'],
                selected_step=final['selected_step'],training_report_sha256=digest(live))
        finally:ownership.close()
        if not final['selected_step']:persist('NO_ELIGIBLE_ALL_PARAMETER_PREFIX_NO_EXPORT');return
        persist('EXPORTING_ACTUAL_SELECTED_ALL_PARAMETER_SHARED_MODEL_ON_CPU')
        command([sys.executable,'-B','scripts/export_normal_648_checkpoint.py','--stage',stage],out/'parameter_export_cpu.log',cpu=True)
        exported=manifest.parent/'inference_checkpoint.json';result=json.loads(exported.read_text())
        from wp_vbd.training_scope import CUSTOM_PURE_VBD
        required={r['dataset_id'] for r in built['scenes'] if r.get('demo') in CUSTOM_PURE_VBD}
        if result['trained_official_demo_count']!=42 or not required<=set(result['trained_custom_pure_vbd_datasets']):raise ValueError('Actual changed weights required on every added/inherited authored dataset')
        copy_exact(exported,public/'inference_checkpoint.json');copy_exact(worker/result['source_training_report'],root/result['source_training_report'])
        native=[]
        for row in candidates:
            definition=definitions[row['dataset_id']]
            # The current two qualified grid/primitive assets are completely
            # embedded; do not silently reinterpret relative external meshes.
            if definition['mesh_sha256']:raise ValueError('External training meshes require explicit resolved native preview paths')
            asset=out/(row['dataset_id']+'_resolved_asset.json');write_new(asset,definition['resolved_spec'])
            run=out/(row['dataset_id']+'_neural_300frames_cpu.json')
            argv=[sys.executable,'-u','-B','scripts/run_native_asset_live.py','--asset',str(asset),
                '--checkpoint',str(worker/result['checkpoint']),'--headless','--device','cpu','--frames','300','--report',str(run)]
            profiled=[sys.executable,'-u','-B','scripts/profile_command_host_memory.py',
                '--report',str(out/(row['dataset_id']+'_native_profile_cpu.json')),'--host-rss-gib','8',
                '--no-address-limit','--minimum-available-gib','8','--',*argv]
            persist('MEASURING_TRAINED_PARAMETER_NATIVE_'+row['dataset_id']);command(profiled,out/(row['dataset_id']+'_native_driver_cpu.log'),cpu=True)
            measured=json.loads(run.read_text())
            if measured['failure'] is not None or measured['physical_substeps']!=3000 or measured['neural_response_calls']!=12000:
                raise ValueError('Complete actual5s neural recording required')
            if measured['checkpoint_sha256']!=result['checkpoint_sha256'] or not measured['all_model_tensor_values_unchanged']:
                raise ValueError('Native recording must use the unchanged selected all-parameter weights')
            if measured['full_vbd_prediction_calls']!={'construct':0,'step':0} or measured['teacher_trajectory_reads']!=0:
                raise ValueError('No native solver or future reference during prediction')
            import numpy as np
            with np.load(measured['static_asset_descriptor'],allow_pickle=False) as captured,np.load(worker/row['path'],allow_pickle=False) as qualified:
                fields={key for key in captured.files if key.startswith('source__')}
                if len(fields)!=200 or fields!={key for key in qualified.files if key.startswith('source__')}-{'source__joint_target_q_start'}:
                    raise ValueError('All actual authored native preview fields required')
                if not all(np.array_equal(captured[key],qualified[key]) for key in fields):raise ValueError('Native preview physics differs from its qualified dataset')
            audits=[]
            for name,script in (('geometry','review_native_asset.py'),('pairs','review_native_asset_pairs.py')):
                review=out/(row['dataset_id']+'_'+name+'_cpu.json')
                command([sys.executable,'-B','scripts/'+script,'--run-report',str(run),'--report',str(review)],out/(row['dataset_id']+'_'+name+'_driver_cpu.log'),cpu=True)
                audits.append({'report':str(review),'sha256':digest(review)})
            native.append({'dataset_id':row['dataset_id'],'run_report':str(run),'sha256':digest(run),'static_numeric_fields_bitwise_equal':200,'audits':audits})
        state['actual_native_measurements']=native
        persist('PARAMETER_TRAINING_SELECTED_EXPORT_AND_NATIVE_RECORDINGS_MEASURED_QUALITY_REQUIRES_REVIEW')
    except Exception as error:
        state['failure']=repr(error);persist('PARAMETER_COURSE_GATE_FAILED_NO_UNCHECKED_ADVANCE');raise


if __name__=='__main__':main()
