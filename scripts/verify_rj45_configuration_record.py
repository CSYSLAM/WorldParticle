"""Reproduce the real caller configuration mismatch without SDF or integration."""
import argparse
from copy import deepcopy
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,default=ROOT/'.local/rj45_caller_v216/rj45_authored120.npz')
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import warp as wp
    import newton,newton.viewer
    from wp_vbd.official import make_example,solver_configuration_record
    from wp_vbd.rod_contact_data import verify_caller_configuration
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    with np.load(args.data,allow_pickle=False) as archive:meta=json.loads(str(archive['metadata']))
    calls={'vbd_construct':0,'vbd_step':0,'shape_query':0,'suppressed_sdf_build':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['vbd_construct']+=1;raise AssertionError('No VBD in static configuration check')
    def forbidden_step(*unused,**kwargs):calls['vbd_step']+=1;raise AssertionError('No VBD step in configuration check')
    def forbidden_query(*unused,**kwargs):calls['shape_query']+=1;raise AssertionError('No shape query without actual SDF')
    def suppressed(*unused,**kwargs):calls['suppressed_sdf_build']+=1
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    newton.CollisionPipeline.collide=forbidden_query;newton.Mesh.build_sdf=suppressed
    _,solvers,_=make_example(meta['official_demo'],reference=False,preserve_defaults=True)
    raw=solver_configuration_record(solvers[0][1]);recorded=meta['solver_configuration']
    difference=sorted(k for k in raw.keys()|recorded.keys() if k not in raw or k not in recorded or raw[k]!=recorded[k])
    assert difference==['free_joint_type','rod_joint_type'] and calls['suppressed_sdf_build']==3
    assert verify_caller_configuration(solvers[0][1],recorded,newton)
    refusals=[]
    for key in ('friction_epsilon','iterations','rigid_joint_linear_ke','free_joint_type','rod_joint_type','missing_field','unknown_field'):
        bad=deepcopy(recorded)
        if key=='missing_field':bad.pop('rigid_body_contact_buffer_size')
        elif key=='unknown_field':bad['unregistered_physical_override']=True
        else:bad[key]+=1
        try:verify_caller_configuration(solvers[0][1],bad,newton)
        except ValueError as error:refusals.append({'case':key,'failure':str(error)})
        else:raise AssertionError('Altered caller configuration accepted: '+key)
    assert calls=={'vbd_construct':0,'vbd_step':0,'shape_query':0,'suppressed_sdf_build':3}
    result={'status':'ACTUAL_RJ45_DERIVED_ENUM_CONFIGURATION_BINDING_CPU_VERIFIED',
        'pre_fix_difference_keys':difference,'all_actual_constructor_physical_fields_preserved':True,
        'derived_ids':{'free_joint_type':int(newton.JointType.FREE),'rod_joint_type':int(newton.JointType.ROD)},
        'seven_altered_physical_or_descriptor_cases_refused':refusals,'forbidden_operation_counts':calls,
        'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'module_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in ('rod_adapter.py','rod_contact_data.py')},
        'scope':'Real authored constructor configuration with three explicitly suppressed SDF builds. Derived enum identities are restored before exact configuration comparison; no physical field is ignored. This static check is not a CUDA SDF loader, gradient/resource preflight, training admission or native quality result.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
