"""Audit unchanged source physics and all shared pre-overflow tape fields."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--failed-tape',type=Path,required=True)
    parser.add_argument('--expanded-tape',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    from wp_vbd.reference_tape import read_tape
    paths=[p/'manifest.json' for p in (args.failed_tape,args.expanded_tape)]
    old,new=[json.loads(p.read_text()) for p in paths]
    assert old['status']=='COLLECTION_FAILED' and 'overflow' in old['error']
    assert new['status']=='PHYSICAL_SUBSTEP_TRACE_READY'
    for key in ('id','source_sha','vbd_instances','collision_refresh_policy','environment'):
        assert old[key]==new[key],key
    allowed={'particle_vertex_contact_buffer_size','particle_edge_contact_buffer_size'}
    overrides=new['contact_capacity_overrides'];assert overrides and set(overrides)<=allowed
    assert len(old['solvers'])==len(new['solvers'])==1
    left,right=old['solvers'][0],new['solvers'][0]
    assert {k:v for k,v in left.items() if k!='configuration'}=={k:v for k,v in right.items() if k!='configuration'}
    a,b=left['configuration'],right['configuration']
    assert a.keys()==b.keys()
    for key in a:
        if key in overrides:assert b[key]==overrides[key]>=a[key]
        else:assert a[key]==b[key],key
    differences={};checked=0;field_observations=0
    for (a,ta),(b,tb) in zip(read_tape(args.failed_tape),read_tape(args.expanded_tape)):
        assert ta==tb and a.keys()==b.keys()
        for key,value in a.items():
            field_observations+=1
            if np.array_equal(value,b[key]):continue
            row=differences.setdefault(key,{'first_physical_step':checked,'mismatched_steps':0,'maximum_absolute_difference':0.})
            row['mismatched_steps']+=1
            if value.shape!=b[key].shape:row['shape_difference_observed']=True
            elif value.size:
                distance=np.abs(value.astype(float)-b[key].astype(float))
                row['maximum_absolute_difference']=max(row['maximum_absolute_difference'],float(np.nanmax(distance)))
        checked+=1
    assert checked==old['physical_vbd_calls']<=new['physical_vbd_calls']
    physical={k:v for k,v in differences.items() if k.startswith(('input__','output__','control__','model_input__'))}
    result={'status':'CAPACITY_EXPANSION_SHARED_PREFIX_EXACT' if not differences else 'CAPACITY_EXPANSION_SHARED_PREFIX_DIFFERENCES_MEASURED',
            'demo':old['id'],'failed_reference_error':old['error'],'expanded_contact_capacity':overrides,
            'same_source_material_timestep_iteration_and_collision_cadence':True,
            'shared_physical_steps_checked':checked,'field_observations_checked':field_observations,
            'all_shared_fields_exact':not differences,'all_shared_physical_state_control_material_fields_exact':not physical,
            'field_differences':differences,'expanded_physical_steps':new['physical_vbd_calls'],
            'expanded_frames':new['frames_completed'],
            'source_manifests_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'scope':'Independent audit of original VBD offline capacity expansion. Every compared chunk hash is checked. Complete expanded source trace and shared prefix only; final-task checks, new-model candidate completeness, training and native acceptance are separate. Differences would be retained, not hidden by relaxing thresholds.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
