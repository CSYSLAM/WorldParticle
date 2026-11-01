"""Admit, freeze and report the directional experiment without overwriting it."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
DIRECTORY=ROOT/'reports/shared_vector_v19';CKPT=ROOT/'checkpoints/shared_vector_v19'

def read(path):return json.loads(Path(path).read_text())

def admit():
    if (DIRECTORY/'training.json').exists():raise FileExistsError('Preserve optimizer evidence')
    digest=hashlib.sha256((CKPT/'architecture_probe.pt').read_bytes()).hexdigest()
    for name in ('operator_verification','runtime_initial','legacy_regression'):
        r=read(DIRECTORY/f'{name}.json');assert r['status']=='PASS',name
        if name=='runtime_initial':assert r['checkpoint_sha256']==digest
        for source,value in r.get('implementation_sha256',{}).items():assert hashlib.sha256((ROOT/'src/wp_vbd'/source).read_bytes()).hexdigest()==value
    report={'status':'PASS','checkpoint_sha256':digest,'checks':['operator_verification','runtime_initial','legacy_regression'],
        'scope':'Admit fixed 128-update experiment with predeclared per-object regression caps. Material1.33 test excluded. No new official demo or source labels admitted.'}
    (DIRECTORY/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

def freeze():
    target=CKPT/'shared_strict.pt'
    if target.exists():raise FileExistsError('Keep selected candidate immutable')
    training=read(DIRECTORY/'training.json');assert training['status']=='COMPLETED' and training['completed_updates']==128
    stored=torch.load(CKPT/'shared.pt',weights_only=True,map_location='cpu');assert stored['step']==training['selected_checkpoint_step']
    selected=next(h for h in training['history'] if h['step']==stored['step']);assert selected['validation']['selection']['eligible']
    probe=torch.load(CKPT/'architecture_probe.pt',weights_only=True,map_location='cpu')
    assert all(torch.equal(v,stored['model'][k]) for k,v in probe['model'].items() if not k.startswith('protected_response.'))
    stored=copy.deepcopy(stored);stored['config']['scope'].update(completed_updates=128,selected_update=stored['step'],default_promoted=False)
    torch.save(stored,target)
    (ROOT/'configs/shared_vector_candidate.json').write_text(json.dumps(stored['config'],indent=2)+'\n')
    report={'status':'FROZEN_EXPERIMENT_ONLY','checkpoint_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'selected_update':stored['step'],
        'regression_caps_passed':True,'default_promoted':False,'scope':'Validation-selected directional candidate, not full quality acceptance.'}
    (DIRECTORY/'candidate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

def summarize():
    r={'status':'PARTIAL_DIRECTIONAL_ARCHITECTURE_RESEARCH','active_neural_parameters':8295,'stored_legacy_parameters_unused':109332,
        'active_official_training_demo_count':1,'all_51_demo_acceptance':False,'default_promoted':False}
    r['interpretation']={
        'selection_step':'Checkpoint top-level step, candidate.selected_update and training.selected_checkpoint_step are authoritative. Inherited scope.selected_stage_update=128 is stale; selected update is 64.',
        'regression_cap_scope':'Per-object mixed endpoint score, or mean of four rod-window endpoint scores. The cap does not constrain each rod window or the full trajectory separately.',
        'learning_credit':'The large fresh133 curved-rod gain belongs to the physical-vector control. The learned model passes the original Michell check where that control fails. Neither result proves full accuracy or all-demo acceptance.',
        'future_test_scope':'Material1.33 has now been inspected; future architecture development must treat it as development rather than a fresh test.'}
    for name in ('initialization','operator_verification','runtime_initial','legacy_regression','candidate','runtime_trained','mixed_live','evaluation_jobs','training_coverage','evidence_audit'):
        p=DIRECTORY/f'{name}.json'
        if p.exists():r[name]=read(p)
    t=DIRECTORY/'training.json'
    if t.exists():
        t=read(t);r['training']={k:t[k] for k in ('status','completed_updates','selected_checkpoint_step','best_validation_score','seconds','trainable_parameters','sampled_training_updates','training_source_static_values_preserved','frozen_parameters_preserved') if k in t}
        r['validation_history']=[{k:h[k] for k in ('step','validation_score','validation')} for h in t['history']]
    for group in ('mixed','fresh133','validation_full'):
        values={}
        for mode in ('physical','physical_vector','learned'):
            p=DIRECTORY/f'{group}_{mode}/evaluation.json'
            if p.exists():values[mode]=read(p)
        if values:
            assert len({v['checkpoint_sha256'] for v in values.values()})==1
            assert len({json.dumps(v['implementation_sha256'],sort_keys=True) for v in values.values()})==1
            r[group+'_three_way']=values
            if len(values)==3:
                comparisons=[]
                for index,learned in enumerate(values['learned']['results']):
                    modes={key:value['results'][index] for key,value in values.items()}
                    assert len({v['dataset'] for v in modes.values()})==1
                    full=all(v['accepted'] and v['completed_substeps']==v['requested_substeps'] for v in modes.values())
                    objects=[]
                    for obj in learned['objects']:
                        measured={mode:next(o for o in v['objects'] if o['name']==obj['name']) for mode,v in modes.items()}
                        objects.append({'name':obj['name'],'family':obj['family'],
                            'position_rmse_over_object_length':{mode:v['rmse_over_object_length'] for mode,v in measured.items()},
                            'angular_rmse_rad':{mode:v['angular_rmse'] for mode,v in measured.items()}})
                    comparisons.append({'dataset':learned['dataset'],'all_three_full_rollouts_accepted':full,
                        'execution':{mode:{k:v[k] for k in ('accepted','completed_substeps','requested_substeps','failure','future_teacher_poison_error','step_median_ms')} for mode,v in modes.items()},'objects':objects})
                r[group+'_comparisons']=comparisons
    p=DIRECTORY/'native/summary.json'
    if p.exists():r['native']=read(p)
    p=DIRECTORY/'michell_physical_vector.json'
    if p.exists():r['closed_ring_physical_vector_control']=read(p)
    r['fresh_test_protocol']=read(ROOT/'configs/vector_holdout_v19.json')
    p=DIRECTORY/'protected_metric_counterexample.json'
    if p.exists():r['protected_metric_counterexample']=read(p)
    p=DIRECTORY/'anchored_factor_probe.json'
    if p.exists():r['anchored_factor_component_probe']=read(p)
    p=ROOT/'reports/refined_michell_v19/same_input_8192_32768.json'
    if p.exists():r['eight_state_source_refinement']=read(p)
    p=DIRECTORY/'validation_trajectory_audit.json'
    if p.exists():r['post_selection_validation_trajectory_audit']=read(p)
    p=DIRECTORY/'parameter_coverage.json'
    if p.exists():r['mixed_parameter_coverage']=read(p)
    p=ROOT/'reports/vector_holdout_v19/fresh133_refinement.json'
    if p.exists():r['fresh_source_refinement']=read(p)
    (DIRECTORY/'summary.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:r[k] for k in ('status','active_neural_parameters','active_official_training_demo_count','training') if k in r},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('admit','freeze','summarize'));args=parser.parse_args()
    globals()[args.command]()
