"""Check real qualified caller data/serialization and reject unsafe CPU loading."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--qualification',type=Path,required=True);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import newton
    from wp_vbd.caller_program_io import from_values,to_values,time_channels
    from wp_vbd.rigid_mesh_reference import MASS_FIELDS,restore_mass_inputs,filter_pairs,mesh_identity
    from wp_vbd.rod_contact_data import load_reference
    torch.set_num_threads(1)
    proof=json.loads(args.qualification.read_text());digest=hashlib.sha256(args.data.read_bytes()).hexdigest()
    assert proof['status']=='RJ45_AUTHORED_CAUSAL_TEACHER_QUALIFIED_FOR_MESH_PREFLIGHT' and proof['sha256']==digest
    with np.load(args.data,allow_pickle=False) as archive:
        meta=json.loads(str(archive['metadata']));values={k:archive[k].copy() for k in archive.files if k!='metadata'}
    com=torch.tensor(values['body_com'],dtype=torch.float64);mass=torch.tensor(values['mass'],dtype=torch.float64)
    scene=SimpleNamespace(device=torch.device('cpu'),body_com=torch.cat((com,com.new_zeros(1,3))),
        mass=torch.cat((mass,mass.new_zeros(1))),metadata=meta)
    scene.caller_program=from_values(scene,values)
    assert all(np.array_equal(v,values[k]) for k,v in to_values(scene.caller_program).items())
    channels=time_channels(scene,values,'cpu')
    assert len(channels['history__caller_phase'])==meta['teacher_substeps']+1
    rejected=[]
    def refuse(label,call):
        try:call()
        except ValueError as error:rejected.append({'case':label,'reason':str(error)})
        else:raise AssertionError('Expected refusal: '+label)
    refuse('cpu_has_no_authored_sdf_oracle',lambda:load_reference(args.data,None,newton,'cpu'))
    for name,edit in [
        ('history__caller_phase',lambda a:a.__setitem__(5,-1)),
        ('history__caller_align',lambda a:a.__setitem__(0,True)),
        ('history__caller_target',lambda a:a.__setitem__((6,1),a[6,1]+.01)),
        ('input_caller_stiffness',lambda a:a.__setitem__(0,-1.)),
        ('input_caller_picked_body',lambda a:a.__setitem__(0,0))]:
        bad=values[name].copy();edit(bad);refuse(name,lambda name=name,bad=bad:time_channels(scene,{**values,name:bad},'cpu'))
    for name in ['input_force','input_torque','input_pin_x','input_pin_q']:
        refuse(name,lambda name=name:time_channels(scene,{**values,name:np.zeros((1,1,3))},'cpu'))
    refuse('float_primary_index',lambda:from_values(scene,{**values,'caller__primary':np.asarray(0.,np.float64)}))
    bad=values['caller__align_ids'].copy();bad[0]=len(scene.mass)
    refuse('out_of_range_alignment_owner',lambda:from_values(scene,{**values,'caller__align_ids':bad}))
    # Parameter restoration is atomic after validating all five fields.
    class Array:
        def __init__(self,value):self.value=value.copy();self.assigns=0
        def numpy(self):return self.value.copy()
        def assign(self,value):self.value=np.asarray(value).copy();self.assigns+=1
    reference={name:values['source__'+name] for name in MASS_FIELDS}
    model=SimpleNamespace(body_count=meta['body_count'],**{k:Array(v) for k,v in reference.items()})
    bad={**reference,'body_inv_inertia':reference['body_inv_inertia'].copy()};bad['body_inv_inertia'][0]*=1.01
    refuse('mass_change_exceeds_reduction_bound',lambda:restore_mass_inputs(model,bad))
    assert not any(getattr(model,k).assigns for k in MASS_FIELDS)
    model.body_mass.value[0]*=np.float32(1+1e-6);restore_mass_inputs(model,reference)
    assert all(np.array_equal(getattr(model,k).numpy(),v) for k,v in reference.items())
    pairs=values['source__shape_collision_filter_pairs'];model.shape_collision_filter_pairs=SimpleNamespace(pairs_array=lambda:pairs[::-1])
    np.testing.assert_array_equal(filter_pairs(model),pairs)
    mesh_model=SimpleNamespace(shape_type=Array(np.asarray([int(newton.GeoType.MESH)],np.int32)),
        shape_source=[SimpleNamespace(sdf=None,vertices=np.zeros((3,3),np.float32),indices=np.arange(3,dtype=np.int32))])
    refuse('missing_real_sdf',lambda:mesh_identity(mesh_model,newton,require_sdf=True))
    result={'status':'RJ45_REAL_CALLER_DATA_IO_AND_REFUSALS_CPU_PASS','data_sha256':digest,
        'teacher_frames':meta['teacher_frames'],'teacher_substeps':meta['teacher_substeps'],
        'caller_program_serialization_exact':True,'all_reference_target_samples_and_phases_verified':True,
        'reference_mass_input_restoration_atomic_and_exact':True,'filter_pair_order_independent_identity':True,
        'invalid_cases_rejected':rejected,'actual_nn_calls':0,'actual_geometry_queries':0,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),args.qualification,ROOT/'src/wp_vbd/caller_program_io.py',ROOT/'src/wp_vbd/rigid_mesh_reference.py',ROOT/'src/wp_vbd/rod_contact_data.py']},
        'scope':'Actual qualified reference arrays and static caller program, CPU format validation and negative geometry/parameter guards only. No positive SDF loader, GPU, neural gradient, training admission or native quality proof.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
