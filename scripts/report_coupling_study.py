"""Freeze identities and the selected evidence for the attachment study."""

import hashlib
import json
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]


def main():
    directory=ROOT/'reports/coupling_v3'
    identities={}
    for name,checkpoint in [('global','mixed_coupled_v3'),('patch','mixed_coupled_patch_v3'),('long_rollout','mixed_coupled_rollout_v3'),('replay','mixed_coupled_replay_v3'),('conditioned','mixed_conditioned_v4')]:
        path=ROOT/f'checkpoints/{checkpoint}/shared.pt'
        selected=torch.load(path,map_location='cpu',weights_only=True)
        initial=torch.load(path.with_name('initial.pt'),map_location='cpu',weights_only=True)
        changes={}
        for prefix in ('response.entity_encoders.0.','response.entity_encoders.1.','response.entity_encoders.2.','response.entity_encoders.3.','response.material_film.','coarse_gain.'):
            keys=[key for key in selected['model'] if key.startswith(prefix)]
            if keys:changes[prefix]=sum(float((selected['model'][key]-initial['model'][key]).double().square().sum()) for key in keys)**.5
        identities[name]={'architecture':selected['architecture'],'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'selected_stage_update':selected['step'],'parameter_count':sum(value.numel() for value in selected['model'].values()),'module_update_l2_since_stage_initialization':changes,'initialization_checkpoint':selected['config']['initialize_from'],'data_manifest_sha256':selected['data_manifest_sha256']}
    chosen=identities['conditioned']
    evaluation=json.loads((directory/'conditioned/evaluation/evaluation.json').read_text())
    assert chosen['checkpoint_sha256']==evaluation['checkpoint_sha256']
    windows={}
    for name in ('attached','independent','parameters'):
        value=json.loads((directory/f'conditioned/window_{name}.json').read_text())
        assert value['checkpoint_sha256']==chosen['checkpoint_sha256']
        assert value['status']=='LIVE_INFERENCE_EXECUTED' and value['physical_steps']==240
        assert value['teacher_constructor_and_step']=='FORBIDDEN' and value['trajectory_files_read']==0
        windows[name]={key:value[key] for key in ('status','frames','physical_steps','inference_p50_ms','simulated_seconds_per_wall_second')}
    training=json.loads((directory/'conditioned/training.json').read_text())
    assert training['training_source_static_values_preserved'] and training['shared_gradient_storage_verified'] and training['training_graph_count']==2
    manifest=json.loads((directory/'conditioned/data_manifest.json').read_text())
    assert all('decoupled' not in row['path'] for row in manifest['scenes'] if row['split']=='train')
    report={'status':'ATTACHMENT_STUDY_EXECUTED','selected_candidate':'mixed_conditioned_v4, mean over connected and legacy validation scenes','identities':identities,'native_windows_same_selected_checkpoint':windows,'training_graph_count':training['training_graph_count'],'source_scene_fingerprints_preserved':True,'invalid_alias_run_excluded':True,'counterfactual_trajectory_used_for_training':False,'split_counts':{split:sum(row['split']==split for row in manifest['scenes']) for split in ('train','validation','test')},'evaluation':evaluation,'scope':'One finite particle-body attachment fixture and its zero-attachment subset, no default ALM or dynamic interobject/self-contact. Development results are not final untouched official-demo acceptance.'}
    paths=[ROOT/f'src/wp_vbd/{name}.py' for name in ('attachments','mixed_state','mixed_demo','mixed_solver','mixed_physics','mixed_metric','mixed_coarse','response_operator','mixed_experiment','mixed_generate')]
    paths += [ROOT/f'scripts/{name}.py' for name in ('evaluate_coupling','verify_attachment','verify_coupled_scene','verify_material_conditioning','run_live','verify_mixed_runtime','report_coupling_study')]
    paths += [ROOT/'assets/live/mixed_attached.json',ROOT/'run-coupled-live.sh']
    report['milestone_source_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    (directory/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'selected':chosen,'windows':windows,'split_counts':report['split_counts']},indent=2))


if __name__=='__main__':main()
