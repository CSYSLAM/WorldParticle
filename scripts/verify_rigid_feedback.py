"""Check differentiable feedback and every recorded RJ45 input wrench."""
import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--trace',type=Path,default=ROOT/'.local/official_substeps_v1/contacts.example_contacts_rj45_plug')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd import math3d as so3
    from wp_vbd.data import State
    from wp_vbd.rigid_feedback import RigidTargetFeedback
    from wp_vbd.reference_tape import read_tape
    torch.set_num_threads(1);torch.manual_seed(202)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    com=torch.randn(4,3,dtype=torch.float64)*.02;mass=torch.tensor([2.,.5,1.,0.],dtype=torch.float64)
    feedback=RigidTargetFeedback(com,mass,0,torch.tensor([1]),torch.tensor([0,1]))
    x=torch.randn(2,4,3,dtype=torch.float64,requires_grad=True)
    angle=(torch.randn_like(x)*.1).requires_grad_();velocity=torch.randn_like(x,requires_grad=True)
    target=torch.randn(2,3,dtype=torch.float64,requires_grad=True);gravity=torch.tensor([0.,0.,-9.81],dtype=torch.float64)
    picked=torch.tensor([-1,2]);history={'sentinel':torch.tensor([202.])};before=history['sentinel'].clone()
    def operation(position,rotation,v,goal):
        state=State(position,so3.exp(rotation),v,torch.zeros_like(v),history)
        return feedback.forces(state,goal,gravity,50.,10.,picked)[0]
    assert torch.autograd.gradcheck(operation,(x,angle,velocity,target),eps=1e-6,atol=2e-6,rtol=2e-5)
    state=State(x,so3.exp(angle),velocity,torch.zeros_like(velocity),history)
    held=feedback.sample_target(state,target,torch.tensor([False,True,False]),torch.tensor([False,True]))
    assert torch.equal(held[0],target[0])
    origin=x[:,0]-so3.rotate(state.q[:,0],com[0])
    assert held[1,1]==origin[1,1] and torch.equal(held[1,[0,2]],target[1,[0,2]])
    gx,=torch.autograd.grad(held[:,1].sum(),x,retain_graph=True)
    assert gx[0].abs().sum()==0 and gx[1,0,1]==1
    f,w=feedback.forces(state,target,gravity,50.,10.,torch.tensor([0,1]))
    assert torch.equal(f[0,0],-mass[0]*gravity) and torch.equal(f[1,1],-mass[1]*gravity) and torch.count_nonzero(w)==0
    assert torch.equal(history['sentinel'],before)
    rejected=[]
    for name,call in (
        ('zero_primary_mass',lambda:RigidTargetFeedback(com,mass,3,torch.tensor([]).long(),torch.tensor([]).long())),
        ('duplicate_controlled_owner',lambda:RigidTargetFeedback(com,mass,0,torch.tensor([0]),torch.tensor([0]))),
        ('negative_stiffness',lambda:feedback.forces(state,target,gravity,-1.,10.,picked)),
        ('invalid_pick',lambda:feedback.forces(state,target,gravity,50.,10.,torch.tensor([-2,9])))):
        try:call()
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    manifest=json.loads((args.trace/'manifest.json').read_text())
    assert manifest['id']=='contacts.example_contacts_rj45_plug'
    static=args.trace/manifest['static']['path'];assert hashlib.sha256(static.read_bytes()).hexdigest()==manifest['static']['sha256']
    with np.load(static,allow_pickle=False) as archive:
        fields={key.removeprefix('solver0__model__'):archive[key].copy() for key in archive.files if key.startswith('solver0__model__')}
    source=importlib.import_module('newton.examples.'+manifest['id']);source_path=Path(source.__file__)
    constants={}
    for node in ast.walk(ast.parse(source_path.read_text())):
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
            for out in node.targets:
                if isinstance(out,ast.Attribute) and isinstance(out.value,ast.Name) and out.value.id=='self' and out.attr in ('pick_stiffness','pick_damping','sim_substeps'):
                    constants[out.attr]=ast.literal_eval(node.value)
    assert set(constants)=={'pick_stiffness','pick_damping','sim_substeps'}
    n=len(fields['body_q']);types=fields['joint_type'];d6=np.flatnonzero(types==int(newton.JointType.D6));hinge=np.flatnonzero(types==int(newton.JointType.REVOLUTE))
    assert len(d6)==len(hinge)==1
    plug=int(fields['joint_child'][d6[0]]);latch=int(fields['joint_child'][hinge[0]])
    assert fields['joint_parent'][d6[0]]==-1 and fields['joint_parent'][hinge[0]]==plug
    com=torch.as_tensor(fields['body_com'].astype(np.float64));mass=torch.as_tensor(fields['body_mass'].astype(np.float64))
    feedback=RigidTargetFeedback(com,mass,plug,torch.tensor([latch]),torch.tensor([plug,latch]))
    gravity=torch.as_tensor(fields['gravity'].reshape(-1,3)[0].astype(np.float64))
    target=torch.as_tensor(fields['body_q'][plug,:3].astype(np.float64))[None].clone()
    pose=wp.empty(n,dtype=wp.transform,device='cpu');v=wp.empty(n,dtype=wp.spatial_vector,device='cpu')
    force=wp.zeros(n,dtype=wp.spatial_vector,device='cpu');native_mass=wp.array(fields['body_mass'],dtype=float,device='cpu')
    native_target=wp.empty(1,dtype=wp.vec3,device='cpu');native_pick=wp.array([-1],dtype=int,device='cpu')
    maximum_torch=0.;maximum_native=0.;sampled_frames=0;calls=0
    for current,metadata in read_tape(args.trace):
        assert metadata['sequence']==calls and metadata['frame']==calls//constants['sim_substeps']
        input_pose=torch.as_tensor(current['input__body_q'].astype(np.float64));q=input_pose[:,3:][None]
        center=input_pose[:,:3][None]+so3.rotate(q,com)
        velocity=torch.as_tensor(current['input__body_qd'].astype(np.float64))[None]
        state=State(center,q,velocity[...,:3],velocity[...,3:],history)
        actual,torque=feedback.forces(state,target,gravity,constants['pick_stiffness'],constants['pick_damping'],torch.tensor([-1]))
        expected=current['input__body_f']
        maximum_torch=max(maximum_torch,float(np.abs(torch.cat((actual,torque),-1)[0].detach().numpy()-expected).max()))
        np.testing.assert_allclose(torch.cat((actual,torque),-1)[0].detach().numpy(),expected,rtol=2e-5,atol=1e-4)
        pose.assign(current['input__body_q']);v.assign(current['input__body_qd']);force.zero_();native_target.assign(target.float().numpy())
        wp.launch(source._apply_gizmo_force,1,[pose,v,force,native_mass,native_target,constants['pick_stiffness'],constants['pick_damping'],native_pick,plug,latch,wp.vec3(*gravity.tolist())],device='cpu')
        maximum_native=max(maximum_native,float(np.abs(force.numpy()-expected).max()))
        np.testing.assert_allclose(force.numpy(),expected,rtol=2e-5,atol=1e-4)
        calls+=1
        if calls%constants['sim_substeps']==0:
            # Only a PAST accepted frame output initializes the next frame's
            # held action; a training rollout must substitute its prediction.
            output=torch.as_tensor(current['output__body_q'].astype(np.float64));q=output[:,3:][None]
            state=State(output[:,:3][None]+so3.rotate(q,com),q,state.v,state.omega,history)
            target=feedback.sample_target(state,target,torch.tensor([False,True,False]),torch.tensor([True]))
            sampled_frames+=1
    assert calls==manifest['physical_vbd_calls']==720 and sampled_frames==manifest['frames_completed']==120
    result={'status':'RIGID_FEEDBACK_GRADIENT_AND_ALL_RJ45_CAUSAL_FORCE_TRANSITIONS_CPU_PASS',
        'physical_inputs_compared':calls,'frame_target_samples':sampled_frames,'source_constants':constants,
        'maximum_torch_fp64_wrench_difference':maximum_torch,'maximum_pinned_cpu_wrench_difference':maximum_native,
        'nonzero_com_finite_difference_vjp':True,'picked_mode_other_body_damping':True,
        'sampled_target_uses_previous_accepted_output_and_holds_between_samples':True,
        'history_unchanged':True,'invalid_inputs_rejected':rejected,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_path,static,Path(__file__),ROOT/'src/wp_vbd/rigid_feedback.py')},
        'scope':'Differentiable feedback and original frame-held target reconstruction on actual720 raw input wrenches. Past recorded frame outputs validate controller timing only; model training must sample its predicted outputs. No full native inference, qualified RJ45 teacher, mesh query/force load or training admission implied.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()
