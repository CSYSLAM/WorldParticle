"""Check selected-parent comparison inheritance and pre-CUDA course guards."""
import argparse
import builtins
from copy import deepcopy
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.development_baseline import (extend_policies,recorded_policies,
        selected_parent_record,validate_runtime_overrides,validate_policy,PHYSICAL_KEYS)
    parent_path=ROOT/'reports/shared_normal_648_v161/training.json'
    manifest_path=parent_path.with_name('data_manifest.json')
    parent=json.loads(parent_path.read_text());manifest=json.loads(manifest_path.read_text())
    original=deepcopy(parent);old_rows=deepcopy(manifest['scenes'])
    selected=selected_parent_record(parent)
    expected={**parent['config'],'contact_motion_ray_step':True,
              'checkpoint_relation_ffn_rows':8192,'checkpoint_attention_blocks':True}
    overrides={key:value for key,value in expected.items() if value!=parent['config'].get(key)}
    assert validate_runtime_overrides(overrides)==overrides
    assert set(overrides)=={'contact_motion_ray_step','checkpoint_relation_ffn_rows','checkpoint_attention_blocks'}
    # Only a policy fixture: no data admission or optimization is performed.
    extra={'dataset_id':'cloth_rollers_train_default','demo':'cloth.example_cloth_rollers'}
    policies=extend_policies(parent,old_rows+[extra],expected)
    original_policies=recorded_policies(selected['metrics'],parent['development_comparison_policy'])
    assert all(policies[demo]==policy for demo,policy in original_policies.items())
    assert policies[extra['demo']]=={key:True for key in PHYSICAL_KEYS if expected.get(key,False)}
    assert policies[extra['demo']]['contact_motion_ray_step']
    assert 'checkpoint_relation_ffn_rows' not in policies[extra['demo']]
    assert 'checkpoint_attention_blocks' not in policies[extra['demo']]
    assert parent==original and manifest['scenes']==old_rows
    rejected=[]
    for name,call in (
        ('false_motion_migration',lambda:validate_runtime_overrides({'contact_motion_ray_step':False})),
        ('integer_motion_migration',lambda:validate_runtime_overrides({'contact_motion_ray_step':1})),
        ('negative_ffn_rows',lambda:validate_runtime_overrides({'checkpoint_relation_ffn_rows':-1})),
        ('bool_ffn_rows',lambda:validate_runtime_overrides({'checkpoint_relation_ffn_rows':True})),
        ('changed_unroll',lambda:validate_runtime_overrides({'unroll':8})),
        ('resource_in_physical_comparator',lambda:validate_policy({'checkpoint_attention_blocks':True}))):
        try:call()
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    original_import=builtins.__import__;original_argv=sys.argv;forbidden_imports=[]
    def forbid_device_modules(name,*values,**kwargs):
        if name.split('.')[0] in ('torch','warp','newton'):
            forbidden_imports.append(name);raise AssertionError('Device import before resource-policy rejection: '+name)
        return original_import(name,*values,**kwargs)
    with tempfile.TemporaryDirectory(prefix='rollers_course_policy_',dir=ROOT/'.local') as temporary:
        fixture=Path(temporary)/'manifest.json'
        fixture.write_text(json.dumps({'scenes':[],'resource_policy':{'host_self_trajectories':True}}))
        error=io.StringIO()
        try:
            builtins.__import__=forbid_device_modules
            sys.argv=[str(ROOT/'scripts/train_normal_shared_648.py'),'--manifest',str(fixture),
                      '--device','cuda:0','--contact-motion-ray-step']
            with contextlib.redirect_stderr(error):
                try:runpy.run_path(sys.argv[0],run_name='__main__')
                except SystemExit as result:assert result.code==2
                else:raise AssertionError('Missing required host storage was admitted')
        finally:builtins.__import__=original_import;sys.argv=original_argv
        assert 'requires --host-self-trajectories' in error.getvalue() and not forbidden_imports
    files=[parent_path,manifest_path,Path(__file__),ROOT/'src/wp_vbd/development_baseline.py',
           ROOT/'scripts/train_normal_shared_648.py',ROOT/'scripts/prepare_normal_648_extension.py']
    result={'status':'ROLLERS_SELECTED_PARENT_POLICY_AND_PRECUDA_RESOURCE_GUARDS_PASS',
        'parent_selected_step':parent['selected_step'],'parent_completed_optimizer_calls':parent['completed_updates'],
        'unchanged_replay_datasets':len(old_rows),'unchanged_inherited_development_comparators':len(original_policies),
        'new_demo_fixture_physical_policy':policies[extra['demo']],
        'allowed_runtime_overrides':overrides,'invalid_settings_rejected':rejected,
        'missing_required_host_storage_rejected_before_device_import':True,'device_imports':forbidden_imports,
        'new_optimizer_updates':0,'new_training_admissions':0,
        'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'scope':'Actual stopped896/selected832 parent policy and unchanged64 replay rows; one clearly synthetic additional policy fixture. No qualified rollers course, real expanded development, training, native quality or realtime implied.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='sha256'},indent=2))


if __name__=='__main__':main()
