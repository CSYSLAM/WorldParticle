"""Check actual mixed-data force-scope admission and typed filter round trips."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-data',type=Path,required=True)
    parser.add_argument('--consistent-data',type=Path,required=True)
    parser.add_argument('--allow-short-probe',action='store_true')
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.elastic_rod_configuration import decode_configuration,record_configuration,FILTER_KEYS
    from wp_vbd.elastic_rod_data import load_reference,step
    from wp_vbd.mixed_experiment import select
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0,'shape_query':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No VBD in force-scope checks')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in force-scope checks')
    def forbidden_query(*unused,**kwargs):calls['shape_query']+=1;raise AssertionError('No geometry query in force-scope checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    newton.CollisionPipeline.collide=forbidden_query
    checks=[]
    try:load_reference(args.old_data,wp,newton)
    except ValueError as error:
        assert 'force ownership differs' in str(error),str(error)
        checks.append({'case':'original_directional_teacher_refused_by_normal_loader','failure':str(error)})
    else:raise AssertionError('Original mismatched teacher admitted to normal training')
    old,_=load_reference(args.old_data,wp,newton,allow_definition_mismatch_probe=True)
    assert old.metadata['definition_mismatch_probe'] and not old.metadata['eligible_normal_course']
    assert not old.metadata['source_self_contact_definition']['compatible']
    consistent,states=load_reference(args.consistent_data,wp,newton,allow_short_probe=args.allow_short_probe)
    assert not consistent.metadata['definition_mismatch_probe']
    definition=consistent.metadata['source_self_contact_definition']
    assert definition['compatible'] and definition['source_asymmetric_EE_exclusion_count']==0
    assert definition['native_directional_exclusions_sha256']==definition['reciprocal_union_exclusions_sha256']
    configuration=consistent.metadata['solver_configuration']
    assert decode_configuration(json.loads(json.dumps(record_configuration(configuration))))==configuration
    try:step(SimpleNamespace(config={}),consistent,select(states,slice(0,1)),states,0,wp)
    except ValueError as error:
        assert 'requires current self-contact geometry' in str(error),str(error)
        checks.append({'case':'old_frozen_geometry_model_refused_before_query','failure':str(error)})
    else:raise AssertionError('A mismatched runtime physical policy was accepted')
    assert consistent.geometry_oracle.queries==0
    with np.load(args.consistent_data,allow_pickle=False) as data:source={k:data[k].copy() for k in data.files}
    with tempfile.TemporaryDirectory(prefix='elastic_definition_',dir=ROOT/'.local') as folder:
        for label in ('string_filter','noncanonical_key','boolean_target','duplicate_target','missing_source_filter','false_definition_claim'):
            values=source.copy();metadata=json.loads(str(values['metadata']));cfg=metadata['solver_configuration']
            if label=='string_filter':cfg[FILTER_KEYS[1]]='{0: {1}}'
            elif label=='noncanonical_key':cfg[FILTER_KEYS[1]]={'01':[2]}
            elif label=='boolean_target':cfg[FILTER_KEYS[1]]={'0':[True]}
            elif label=='duplicate_target':cfg[FILTER_KEYS[1]]={'0':[1,1]}
            elif label=='missing_source_filter':cfg[FILTER_KEYS[1]]=None
            elif label=='false_definition_claim':metadata['source_self_contact_definition']['compatible']=False
            values['metadata']=np.asarray(json.dumps(metadata));path=Path(folder)/(label+'.npz')
            np.savez_compressed(path,**values)
            try:load_reference(path,wp,newton,allow_short_probe=args.allow_short_probe)
            except ValueError as error:checks.append({'case':label,'failure':str(error)})
            else:raise AssertionError('Altered mixed contact definition accepted: '+label)
    assert calls=={'construct':0,'step':0,'shape_query':0}
    result={'status':'ACTUAL_MIXED_SELF_CONTACT_DEFINITION_CPU_PASS','checks':checks,
        'old_mismatched_data_remains_available_only_as_explicit_diagnostic':True,
        'consistent_source_definition':definition,'typed_filter_JSON_roundtrip_exact':True,
        'consistent_data_normal_course_length':consistent.metadata['eligible_normal_course'],
        'geometry_queries':consistent.geometry_oracle.queries,'full_solver_and_shape_calls':calls,
        'old_data_sha256':hashlib.sha256(args.old_data.read_bytes()).hexdigest(),
        'consistent_data_sha256':hashlib.sha256(args.consistent_data.read_bytes()).hexdigest(),
        'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Actual old and explicitly matched new native reference files, static source ownership checks and wrong-runtime refusal before prediction. No neural backward, GPU, Adam, new training or quality claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
