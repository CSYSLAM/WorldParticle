"""Check structural contact weights against pinned kernels without integration."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace,ModuleType

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd import math3d as so3
    from wp_vbd.data import State
    from wp_vbd.contact_conditioning import body_structural_stiffness,series
    from wp_vbd.rigid_collision import supports
    from wp_vbd.general_joint_export import export_spec
    from audit_contact_structural_support import pinned_weights,source
    torch.set_num_threads(1);torch.manual_seed(213);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip()=='25298aea1691e060c86f95e8d2b773c898c006d3'
    calls={'reference_construct':0,'reference_step':0};original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def construct(*values,**options):calls['reference_construct']+=1;return original(*values,**options)
    def forbidden(*unused,**kwargs):calls['reference_step']+=1;raise AssertionError('No integration in this reference audit')
    newton.solvers.SolverVBD.__init__=construct;newton.solvers.SolverVBD.step=forbidden
    builder=newton.ModelBuilder(gravity=(0.,0.,0.));axes=np.eye(3).tolist()
    labels=[]
    def body():
        i=builder.add_link(xform=wp.transform((len(builder.body_q)*2.,0.,0.),wp.quat_identity()))
        builder.add_shape_box(i,hx=.1,hy=.13,hz=.17);return i
    for kind in ['BALL','FIXED','REVOLUTE','PRISMATIC','FREE','FIXED_DISABLED']:
        child=body();method=getattr(builder,'add_joint_'+kind.split('_')[0].lower())
        options={'child':child}
        if kind!='FREE':options['parent']=-1
        if kind.endswith('DISABLED'):options['enabled']=False
        builder.add_articulation([method(**options)]);labels.append(kind)
    for lin in range(4):
        for ang in range(4):
            configs=lambda n:[newton.ModelBuilder.JointDofConfig(axis=a,target_ke=7e5,limit_ke=9e5) for a in axes[:n]]
            j=builder.add_joint_d6(-1,body(),linear_axes=configs(lin),angular_axes=configs(ang))
            builder.add_articulation([j]);labels.append(f'D6_{lin}_{ang}')
    for stretch,shear in [(11.,97.),(101.,13.),(0.,0.)]:
        j=builder.add_joint_rod(body(),body(),stretch_stiffness=stretch,shear_stiffness=shear,bend_stiffness=3.,twist_stiffness=5.)
        builder.add_articulation([j]);labels.append(f'ROD_{stretch}_{shear}')
    builder.color();model=builder.finalize()
    config={'rigid_compliant_alm':True,'rigid_joint_linear_ke':137.,'rigid_joint_angular_ke':251.,'rigid_joint_linear_kd':0.,'rigid_joint_angular_kd':0.}
    native=newton.solvers.SolverVBD(model,rigid_joint_linear_ke=137.,rigid_joint_angular_ke=251.)
    ids=np.flatnonzero(model.joint_type.numpy()==int(newton.JointType.ROD))
    owners=np.stack((model.joint_parent.numpy()[ids],model.joint_child.numpy()[ids]),-1)
    def descriptor():
        dofs=model.joint_qd_start.numpy()[ids,None]+np.arange(6)
        return SimpleNamespace(mass=torch.tensor(np.r_[model.body_mass.numpy(),0.],dtype=torch.float64),world=model.body_count,
            joint_spec=export_spec(model,config,newton,allow_rods=True),
            rod=SimpleNamespace(joints=torch.tensor(owners),joint_stiffness=torch.tensor(model.joint_target_ke.numpy()[dofs],dtype=torch.float64)))
    scene=descriptor();summary=body_structural_stiffness(scene)
    torch.testing.assert_close(summary[:-1],torch.tensor(native.body_structural_k.numpy(),dtype=torch.float64),rtol=0,atol=0)
    assert summary[-1]==0
    before=summary.clone();material=model.joint_target_ke.numpy();material*=1.7;model.joint_target_ke.assign(material)
    enabled=model.joint_enabled.numpy();enabled[1]=False;model.joint_enabled.assign(enabled)
    native.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES|newton.ModelFlags.JOINT_DOF_PROPERTIES)
    summary=body_structural_stiffness(descriptor())
    torch.testing.assert_close(summary[:-1],torch.tensor(native.body_structural_k.numpy(),dtype=torch.float64),rtol=0,atol=0)
    assert not torch.equal(before,summary)
    print('all native joint summaries and property refresh matched',flush=True)
    # Include world, static and prescribed endpoints, a mobile endpoint with
    # zero structure, zero material, noncentral COMs, and every ordered pair.
    count=9;world=count;dtype=torch.float64
    mass=.2+torch.rand(count+1,dtype=dtype);mass[-1]=0
    mobile=torch.tensor([True]*6+[False]*4)
    k=torch.tensor([0.,1e2,1e5,1e9,0.,9e4,7e8,0.,3e6,0.],dtype=dtype)
    eye=torch.eye(3,dtype=dtype);a=torch.randn(count+1,3,3,dtype=dtype)
    inverse=a@a.transpose(-1,-2)+eye;inverse[-1]=0
    spec=SimpleNamespace(owners=torch.stack((torch.full((count,),world),torch.arange(count)),-1),
        stiffness=k[:count,None].expand(-1,6).clone(),enabled=torch.ones(count,dtype=torch.bool),dof_index=torch.full((count,6),-1))
    scene=SimpleNamespace(mass=mass,world=world,movable=mobile,inverse_inertia=inverse,
        body_com=.03*torch.randn(count+1,3,dtype=dtype),joint_spec=spec)
    scene.body_com[-1]=0
    owners=torch.cartesian_prod(torch.arange(count+1),torch.arange(count+1));rows=len(owners)
    contacts=SimpleNamespace(owners=owners,shapes=owners,points=.1*torch.randn(rows,2,3,dtype=dtype),offsets=.02*torch.randn(rows,2,3,dtype=dtype),
        normal=so3.normalize(torch.randn(rows,3,dtype=dtype)),material=torch.ones(rows,dtype=dtype)*1e4)
    contacts.material[::17]=0
    state=State(torch.randn(3,count+1,3,dtype=dtype),so3.exp(torch.randn(3,count+1,3,dtype=dtype)),None,None)
    state.q[:,-1]=torch.tensor([0.,0.,0.,1.]);state.x[:,-1]=0
    old_text=subprocess.check_output(['git','show','0870df2:src/wp_vbd/rigid_collision.py'],cwd=ROOT,text=True)
    old=ModuleType('wp_vbd._structural_legacy_check');old.__package__='wp_vbd';sys.modules[old.__name__]=old;exec(compile(old_text,'pinned_legacy_rigid_collision','exec'),old.__dict__)
    def array(value,kind):return wp.array(np.ascontiguousarray(value),dtype=kind,device='cpu')
    flags=np.full(count,int(newton.BodyFlags.DYNAMIC),np.int32);flags[6]=int(newton.BodyFlags.KINEMATIC)
    shape_body=np.r_[np.arange(count),-1].astype(np.int32)
    invmass=torch.where(mobile,mass.clamp_min(1e-30).reciprocal(),0.)
    effective_inverse=torch.where(mobile[:,None,None],inverse,0.)
    comparisons=[]
    for dt in [1/60,1/600,1/6000]:
        legacy=supports(scene,state,contacts,dt);expected=old.supports(scene,state,contacts,dt)
        assert all(torch.equal(a,b) for a,b in zip(legacy,expected))
        scene.contact_structural_support=True;actual=supports(scene,state,contacts,dt)
        for batch in range(3):
            out=wp.zeros((rows,2),dtype=float,device='cpu')
            pose=torch.cat((state.x[batch]-so3.rotate(state.q[batch],scene.body_com),state.q[batch]),-1)
            wp.launch(pinned_weights,rows,[array(owners[:,0].numpy(),int),array(owners[:,1].numpy(),int),
                array(contacts.points[:,0].numpy(),wp.vec3),array(contacts.points[:,1].numpy(),wp.vec3),
                array(contacts.offsets[:,0].numpy(),wp.vec3),array(contacts.offsets[:,1].numpy(),wp.vec3),array(contacts.normal.numpy(),wp.vec3),
                array(shape_body,int),array(flags,int),array(pose[:-1].numpy(),wp.transform),array(scene.body_com[:-1].numpy(),wp.vec3),
                array(invmass[:-1].numpy(),float),array(effective_inverse[:-1].numpy(),wp.mat33),array(k[:-1].numpy(),float),
                array(contacts.material.numpy(),float),1/dt**2,int(newton.BodyFlags.PROXY),out],device='cpu')
            values=torch.stack([a[batch] for a in actual],-1).detach().numpy()
            np.testing.assert_allclose(values,out.numpy(),rtol=8e-5,atol=1e-4)
            comparisons.append({'dt':dt,'batch':batch,'rows':rows,'maximum_relative_error':float(np.max(np.abs(values-out.numpy())/np.maximum(np.abs(out.numpy()),1.)))})
        scene.contact_structural_support=False
    # Full production supports' pose/material derivatives, away from max and
    # eigenvalue ties; fixed descriptors and contact geometry stay frozen.
    contacts.owners=owners[[1,2,12,23,34,45]];contacts.shapes=contacts.owners
    for name in ['points','offsets','normal','material']:setattr(contacts,name,getattr(contacts,name)[[1,2,12,23,34,45]])
    scene.contact_structural_support=True;baseline=spec.stiffness.clone()
    def differentiable(rotation,stiffness):
        spec.stiffness=baseline*stiffness
        current=State(state.x,so3.multiply(so3.exp(rotation),state.q),None,None)
        return torch.stack(supports(scene,current,contacts,1/600),-1)
    rotation=torch.zeros_like(state.x,requires_grad=True);scale=torch.tensor(1.,dtype=dtype,requires_grad=True)
    assert torch.autograd.gradcheck(differentiable,(rotation,scale),eps=1e-5,atol=2e-3,rtol=2e-4,fast_mode=True)
    contacts.owners=torch.empty(0,2,dtype=torch.long);contacts.normal=contacts.normal[:0];contacts.points=contacts.points[:0];contacts.offsets=contacts.offsets[:0];contacts.material=contacts.material[:0]
    assert all(v.shape==(3,0) for v in supports(scene,state,contacts,1/600))
    assert torch.isfinite(series(torch.tensor(3e38),torch.tensor(3e38)))
    assert calls=={'reference_construct':1,'reference_step':0}
    result={'status':'PASS','device':'cpu','reference_calls':calls,'source_joint_layout_cases':labels,
        'native_body_structural_summary_and_property_refresh_exact':True,'kernel_comparisons':comparisons,
        'default_supports_bitexact_to_commit':'0870df2','production_pose_and_material_gradcheck':True,
        'empty_rows_and_large_series_pass':True,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/wp_vbd/contact_conditioning.py',ROOT/'src/wp_vbd/rigid_collision.py',Path(source.__file__)]},
        'scope':'Offline reference constructor initializes only material slots. No VBD integration. All25 joint layouts and refresh plus900 ordered endpoint/pose/timestep rows against original pure kernels; independent finite-difference derivatives and exact legacy default. Native tracking, shared training and realtime remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()
