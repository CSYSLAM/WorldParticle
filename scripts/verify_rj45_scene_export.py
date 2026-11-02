"""Export the real frozen RJ45 asset without constructing SDFs or dynamics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,default=ROOT/'.local/official_substeps_v1/contacts.example_contacts_rj45_plug')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import newton
    from wp_vbd.reference_tape import arrays,read_tape
    from wp_vbd.rod_joint_scene import export_model
    from wp_vbd.rod_contact_scene import export_components
    torch.set_num_threads(1)
    manifest=json.loads((args.trace/'manifest.json').read_text())
    assert manifest['id']=='contacts.example_contacts_rj45_plug' and manifest['status']=='PHYSICAL_SUBSTEP_TRACE_READY'
    static=args.trace/manifest['static']['path']
    assert hashlib.sha256(static.read_bytes()).hexdigest()==manifest['static']['sha256']
    with np.load(static,allow_pickle=False) as stored:
        fields={key.removeprefix('solver0__model__'):stored[key].copy()
                for key in stored.files if key.startswith('solver0__model__')}
    counts={'vbd_construct':0,'vbd_step':0,'sdf_build':0,'model_finalize':0}
    def forbidden(name):
        def reject(*unused,**kwargs):counts[name]+=1;raise AssertionError('Forbidden frozen-asset operation: '+name)
        return reject
    newton.solvers.SolverVBD.__init__=forbidden('vbd_construct')
    newton.solvers.SolverVBD.step=forbidden('vbd_step')
    newton.Mesh.build_sdf=forbidden('sdf_build')
    newton.ModelBuilder.finalize=forbidden('model_finalize')
    class FrozenArray(np.ndarray):
        def numpy(self):return np.asarray(self)
    model=SimpleNamespace()
    for key,value in fields.items():
        target=model;parts=key.split('__')
        for part in parts[:-1]:
            if not hasattr(target,part):setattr(target,part,SimpleNamespace())
            target=getattr(target,part)
        setattr(target,parts[-1],value.item() if value.ndim==0 else value.view(FrozenArray))
    # This public alias is not stored separately by the pinned raw schema.
    model.joint_target_q_start=model.joint_q_start
    first,record=next(read_tape(args.trace))
    assert record['sequence']==0 and record['solver_slot']==0
    model.control=lambda:SimpleNamespace(**{key:first['control__'+key].view(FrozenArray)
        for key in ('joint_target_q','joint_target_qd','joint_f')})
    configuration=manifest['solvers'][0]['configuration'];dt=record['dt']
    before=arrays(model);rejected=[]
    for name,call in (
        ('mesh_not_opted_in',lambda:export_model(model,configuration,manifest['id'],newton,dt)),
        ('nonboolean_mesh_policy',lambda:export_model(model,configuration,manifest['id'],newton,dt,sdf_mesh_contacts=1)),
        ('massless_without_boundary_history',lambda:export_components(model,configuration,manifest['id'],newton,dt,massless_prescribed=True)),
        ('analytic_only_capacity_for_mesh',lambda:export_model(model,configuration,manifest['id'],newton,dt,sdf_mesh_contacts=True,bounded_analytic_buffers=True))):
        try:call()
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    scene=export_model(model,configuration,manifest['id'],newton,dt,sdf_mesh_contacts=True,massless_prescribed=True)
    rod_ids=scene.rod.source_joint_ids.cpu().numpy();finite_ids=scene.joint_spec.source_joint_ids.cpu().numpy()
    expected=np.flatnonzero(model.joint_type!=int(newton.JointType.FREE))
    assert np.array_equal(np.sort(np.concatenate((rod_ids,finite_ids))),expected)
    assert len(rod_ids)==34 and len(finite_ids)==2 and model.body_count==37
    prescribed=np.flatnonzero((model.body_mass==0)&(model.body_inv_mass==0))
    assert prescribed.tolist()==[2,3,4,5,36] and scene.prescribed_ids.tolist()==prescribed.tolist()
    assert np.all(model.body_flags[prescribed]==int(newton.BodyFlags.DYNAMIC))
    assert not scene.movable[scene.prescribed_ids].any() and not scene.dof[scene.prescribed_ids].any()
    assert torch.count_nonzero(scene.inverse_inertia[scene.prescribed_ids])==0
    for key,value in (('mass','body_mass'),('inertia','body_inertia'),('inverse_mass','body_inv_mass'),('inverse_inertia','body_inv_inertia')):
        assert np.array_equal(scene.values[key].numpy(),fields[value])
    after=arrays(model)
    assert before.keys()==after.keys() and all(np.array_equal(before[k],after[k]) for k in before)
    assert scene.metadata['mesh_shape_ids']==np.flatnonzero(model.shape_type==int(newton.GeoType.MESH)).tolist()
    assert len(scene.metadata['mesh_shape_ids'])==3 and not any(counts.values())
    result={'status':'RJ45_REAL_FROZEN_ASSET_STATIC_SCENE_EXPORT_CPU_PASS',
        'body_count':model.body_count,'rod_count':len(rod_ids),'finite_joint_count':len(finite_ids),
        'mesh_shape_ids':scene.metadata['mesh_shape_ids'],'prescribed_body_ids':scene.prescribed_ids.tolist(),
        'all_prescribed_native_flags_still_dynamic':True,'native_mass_inertia_and_complete_static_fields_unchanged':True,
        'rod_finite_partition_complete':True,'effective_prescribed_response_zero':True,
        'invalid_contracts_rejected':rejected,'forbidden_operation_counts':counts,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'static_trace_sha256':manifest['static']['sha256'],
        'first_chunk_sha256':manifest['chunks'][0]['sha256'],'physical_dt_from_first_trace_record':dt,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'module_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest()
                         for name in ('rod_contact_scene.py','rod_joint_scene.py','prescribed_motion.py')},
        'scope':'Actual frozen source mass/geometry type/rod/finite-joint fields, first recorded controls and physical dt. No mesh/SDF construction, collision query, contact-force, controller/velocity-history, full-backbone inference, qualified teacher, training or native quality proof.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='module_sha256'},indent=2))


if __name__=='__main__':main()
