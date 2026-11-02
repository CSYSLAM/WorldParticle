"""Compare real recorded mesh-witness forces with the pinned pure VBD law."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,default=ROOT/'.local/official_substeps_v1/contacts.example_contacts_rj45_plug')
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--inward-pair-probe',action='store_true',help='Explicit isolated inward translations at recorded frozen witnesses; not an authored scene trajectory')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd import math3d as so3
    from wp_vbd.reference_tape import read_tape
    from wp_vbd.rigid_contact_rows import ContactContext,evaluate
    from verify_rigid_contact_rows import pinned
    torch.set_num_threads(1);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    manifest=json.loads((args.trace/'manifest.json').read_text());assert manifest['id']=='contacts.example_contacts_rj45_plug'
    assert not manifest['solvers'][0]['configuration']['rigid_contact_history']
    static=args.trace/manifest['static']['path'];assert hashlib.sha256(static.read_bytes()).hexdigest()==manifest['static']['sha256']
    with np.load(static,allow_pickle=False) as archive:
        fields={key.removeprefix('solver0__model__'):archive[key].copy() for key in archive.files if key.startswith('solver0__model__')}
    forbidden_counts={'construct':0,'step':0,'sdf_build':0,'model_finalize':0}
    def forbid(name):
        def reject(*unused,**kwargs):forbidden_counts[name]+=1;raise AssertionError(name)
        return reject
    newton.solvers.SolverVBD.__init__=forbid('construct');newton.solvers.SolverVBD.step=forbid('step')
    newton.Mesh.build_sdf=forbid('sdf_build');newton.ModelBuilder.finalize=forbid('model_finalize')
    records=[];selected={0,240,480,719};mesh_shapes=fields['shape_type']==int(newton.GeoType.MESH)
    material=lambda name,pair:torch.as_tensor(fields[name][pair].copy())
    for current,metadata in read_tape(args.trace):
        sequence=metadata['sequence']
        if sequence not in selected:continue
        count=int(current['contacts_before__rigid_contact_count'][0])
        assert not current['contacts_before___reduction_overflow'].any() and not current['contacts_before___soft_contact_source_overflow'].any()
        s0=current['contacts_before__rigid_contact_shape0'][:count];s1=current['contacts_before__rigid_contact_shape1'][:count]
        assert count<=len(s0) and count<=len(s1)
        valid=(s0>=0)&(s1>=0)
        pair=np.stack((s0[valid],s1[valid]),-1)
        slots=np.flatnonzero(valid)[mesh_shapes[pair].any(-1)];pair=np.stack((s0[slots],s1[slots]),-1)
        if not len(slots):raise AssertionError('Requested actual mesh phase has no witnesses: '+str(sequence))
        owners=fields['shape_body'][pair];world=len(fields['body_q']);owners=np.where(owners<0,world,owners)
        def pose(name):return torch.as_tensor(np.concatenate((current[name],np.array([[0,0,0,0,0,0,1]],np.float32))))[owners]
        current_pose=pose('input__body_q');previous_pose=pose('aux_before__body_q_prev')
        com=torch.as_tensor(np.concatenate((fields['body_com'],np.zeros((1,3),np.float32))))[owners]
        def geometry(name):return torch.as_tensor(current['contacts_before__'+name][slots].copy())
        point=torch.stack((geometry('rigid_contact_point0'),geometry('rigid_contact_point1')),1)
        offset=torch.stack((geometry('rigid_contact_offset0'),geometry('rigid_contact_offset1')),1)
        normal=geometry('rigid_contact_normal')
        skeleton=current_pose[...,:3]+so3.rotate(current_pose[...,3:],point)
        depth=geometry('rigid_contact_margin0')+geometry('rigid_contact_margin1')-((skeleton[:,1]-skeleton[:,0])*normal).sum(-1)
        recorded_depth=depth.clone()
        if args.inward_pair_probe:
            # Exercise pressure at the SAME real local witnesses/materials.
            # Pairs are isolated operator probes, not a coherent scene pose.
            inverse=np.concatenate((fields['body_inv_mass'],np.zeros(1,np.float32)))[owners]
            moving_first=torch.as_tensor(inverse[:,0]>0);moving_second=torch.as_tensor(inverse[:,1]>0)
            inward=(depth.neg().clamp_min(0)+1e-4)[:,None]*normal
            current_pose=current_pose.clone()
            current_pose[:,1,:3]-=torch.where(moving_second[:,None],inward,0.)
            current_pose[:,0,:3]+=torch.where((moving_first&~moving_second)[:,None],inward,0.)
            skeleton=current_pose[...,:3]+so3.rotate(current_pose[...,3:],point)
            depth=geometry('rigid_contact_margin0')+geometry('rigid_contact_margin1')-((skeleton[:,1]-skeleton[:,0])*normal).sum(-1)
        ke=material('shape_material_ke',pair).mean(-1);kd=material('shape_material_kd',pair).mean(-1)
        mu=material('shape_material_mu',pair).prod(-1).sqrt()
        assert torch.count_nonzero(mu)==0,'This audit must state the authored frictionless mesh contract'
        rho=torch.as_tensor(current['aux_after__body_body_contact_normal_rho'][slots].copy())
        rho_t=torch.as_tensor(current['aux_after__body_body_contact_tangent_rho'][slots].copy())
        epsilon=torch.full_like(ke,manifest['solvers'][0]['configuration']['friction_epsilon'])
        zero=torch.zeros_like(normal);dt=metadata['dt']
        context=ContactContext(ke,rho,rho_t,kd,mu,zero,zero,epsilon,dt,'compliant')
        actual=evaluate(current_pose[...,:3],current_pose[...,3:],previous_pose[...,:3],previous_pose[...,3:],com,point,offset,normal,depth,zero,context)
        assert actual['valid'].all()
        parameters=torch.stack((ke,rho,rho_t,kd,mu,epsilon,depth),-1)
        def array(tensor,dtype):return wp.array(tensor.contiguous().numpy(),dtype=dtype,device='cpu')
        arguments=[array(current_pose.flatten(0,1),wp.transform),array(previous_pose.flatten(0,1),wp.transform),array(com.flatten(0,1),wp.vec3),
            array(point,wp.vec3),array(offset,wp.vec3),array(normal,wp.vec3),array(zero,wp.vec3),array(zero,wp.vec3),array(zero,wp.vec3),array(zero,wp.vec3),array(parameters,float)]
        wrench=wp.zeros((len(slots),2,6),dtype=float,device='cpu');metric=wp.zeros((len(slots),2,6,6),dtype=float,device='cpu');dual=wp.zeros(len(slots),dtype=wp.vec3,device='cpu')
        wp.launch(pinned,len(slots),arguments+[0,dt,wrench,metric,dual],device='cpu')
        observed=torch.cat((actual['force'],actual['torque']),-1).numpy()
        np.testing.assert_allclose(observed,wrench.numpy(),rtol=5e-5,atol=5e-5)
        np.testing.assert_allclose(actual['self_metric'].numpy(),metric.numpy(),rtol=5e-5,atol=3e-3)
        records.append({'physical_sequence':sequence,'recorded_rigid_rows':count,'mesh_witness_rows':len(slots),
            'positive_depth_mesh_rows':int((depth>0).sum()),'positive_mesh_normal_load_rows':int((actual['normal_load_before_damping']>0).sum()),
            'maximum_force_torque_difference':float(np.abs(observed-wrench.numpy()).max()),
            'maximum_self_metric_difference':float(np.abs(actual['self_metric'].numpy()-metric.numpy()).max()),
            'maximum_recorded_depth':float(recorded_depth.max()),'maximum_evaluated_depth':float(depth.max()),
            'maximum_recorded_normal_support':float(rho.max()),
            'all_authored_mesh_pair_friction_zero':True})
    assert {r['physical_sequence'] for r in records}==selected
    loaded=any(r['positive_mesh_normal_load_rows']>0 for r in records)
    assert not any(forbidden_counts.values())
    result={'status':('RJ45_INWARD_PAIR_PROBE_PURE_FORCE_LAW_CPU_PASS' if args.inward_pair_probe else 'RJ45_RECORDED_MESH_WITNESS_PURE_FORCE_LAW_CPU_PASS') if loaded else 'REQUESTED_MESH_NORMAL_FORCE_LOAD_NOT_EXERCISED',
        'cases':records,'explicit_isolated_inward_pair_probe':args.inward_pair_probe,'positive_mesh_normal_load_exercised':loaded,
        'native_reference_function':'newton._src.solvers.vbd.rigid_vbd_kernels.evaluate_rigid_contact_from_collision',
        'conditioning':'Recorded per-step support rho; cold history dual/C0 and zero mesh mu as authored.',
        'forbidden_operation_counts':forbidden_counts,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'static_sha256':manifest['static']['sha256'],'all_read_tape_chunk_hashes_verified':True,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Actual recorded mesh witnesses/materials and source pure force law only; any explicit pair translations are isolated operator probes, not authored scene evidence. Before-contact snapshots and after-setup supports are verification inputs, not model inference inputs or training admission. No independent SDF/query completeness, new state/history step, frictional-mesh scenario, quality or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
    if not loaded:raise AssertionError('No mesh normal load; comparisons retained but no loaded-family pass')


if __name__=='__main__':main()
