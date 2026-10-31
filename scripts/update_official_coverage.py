"""Keep all VBD candidates visible, independently of training admission."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training-report',type=Path);a=p.parse_args()
    directory=ROOT/'reports/official_demos';coverage=json.loads((directory/'coverage.json').read_text())
    manifests=[]
    for name in ('v5','controlled'):
        path=directory/name/'data_manifest.json'
        if path.exists():manifests.append((name,json.loads(path.read_text())))
    training=json.loads(a.training_report.read_text()) if a.training_report else None
    history_run=bool(training and training.get('config',{}).get('model',{}).get('joint_history'))
    checkpoint_hash=None
    if history_run:
        checkpoint=ROOT/training['config']['checkpoint_dir']/'shared_strict.pt'
        if checkpoint.exists():checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if a.training_report:
        path=a.training_report.parent/'data_manifest.json'
        if path.exists():manifests.append(('active_training',json.loads(path.read_text())))
    for row in coverage['examples']:
        row.setdefault('teacher_certification','NOT_CERTIFIED')
        runtime_path=directory/(row['id']+'.json');runtime=json.loads(runtime_path.read_text())
        row['runtime_status']=runtime['status'];missing=[]
        execution=directory/'execution'/(row['id']+'.json')
        if execution.exists():
            observed=json.loads(execution.read_text());row['reference_execution_status']=observed['status'];row['reference_frames']=observed.get('frames_completed',0)
        for solver in runtime.get('solvers',[]):
            conf=solver['configuration'];counts=solver['counts']
            if conf.get('particle_enable_self_contact'):missing.append('vertex_face_and_edge_edge_self_contact_with_motion_guard')
            if conf.get('integrate_with_external_rigid_solver'):missing.append('external_solver_coupling_state_and_reactions')
            if conf.get('rigid_contact_history'):missing.append('persistent_contact_and_friction_history')
            if counts['body_count'] and conf.get('rigid_compliant_alm'):
                missing.append('rigid_contacts_and_joint_ALM_state')
            if 'material_history' in row['requirements']:missing.append('Dahl_material_history')
        if row['id'].startswith('multiphysics.'):missing.append('coupled_solver_world_views_controls_and_reactions')
        data=[{'manifest':name,**item} for name,manifest in manifests for item in manifest['scenes'] if item.get('demo')==row['id']]
        # Repeated rows appear in the combined manifest; identify unique files.
        unique={item['path']:item for item in data};data=list(unique.values())
        row['datasets']=[{k:item[k] for k in ('dataset_id','path','split','sha256','status')} for item in data]
        if data:
            missing=[];row['training_status']='DATA_READY'
            if training:
                updated=sum(training.get('sampled_training_updates',{}).get(item['dataset_id'],0) for item in data if item['split']=='train')>0
                if updated:row['training_status']='TRAINED_REQUIRES_ROLLOUT_ACCEPTANCE'
                if 'FAILED' in training.get('status',''):row['training_status']='TRAINING_FAILED_RETAINED_FOR_DIAGNOSIS'
        else:
            row['training_status']='OPERATOR_REQUIRED'
            if not missing:missing=['scene_geometry_controls_and_physical_contract_adapter']
        row['missing_operators']=sorted(set(missing));row['acceptance_status']='NOT_ACCEPTED'
        row.pop('original_final_check_status',None)
        final_directory=a.training_report.parent/'native' if history_run else directory/'prediction_final'
        final_check=final_directory/(row['id']+'.json')
        if data and final_check.exists():
            check=json.loads(final_check.read_text())
            if history_run and (checkpoint_hash is None or check.get('checkpoint_sha256')!=checkpoint_hash):
                row['original_final_check_status']='STALE_CHECKPOINT_REPORT_IGNORED'
                continue
            original_status=check.get('test_final',check['status'])
            row['original_final_check_status']=original_status
            if original_status=='PASS':row['acceptance_status']='ORIGINAL_FINAL_CHECK_PASS_QUALITY_AND_SPEED_PENDING'
            elif check.get('failure'):row['acceptance_status']='MODEL_FAILED'
            elif original_status.startswith('FAIL'):row['acceptance_status']='REVIEW_STRICT_FINAL_CHECK_FAILED'
    coverage['constructed_count']=sum(r['runtime_status']=='CONSTRUCTED' for r in coverage['examples'])
    coverage['demos_with_dataset']=sum(bool(r['datasets']) for r in coverage['examples'])
    coverage['reference_execution_ready_count']=sum(r.get('reference_execution_status')=='RAW_FRAME_REFERENCE_READY' for r in coverage['examples'])
    coverage['all_demo_acceptance']=False
    if a.training_report:
        coverage['active_training_report']=str(a.training_report)
        coverage['active_checkpoint_sha256']=checkpoint_hash
    (directory/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    print({k:v for k,v in coverage.items() if k!='examples'})

if __name__=='__main__':main()
