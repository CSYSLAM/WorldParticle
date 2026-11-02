"""Check caller-program timing and native velocity finalization on raw records."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,default=ROOT/'.local/official_substeps_v1/contacts.example_contacts_rj45_plug')
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from pxr import Usd
    from wp_vbd import math3d as so3,rod_contact_system as rod,joint_history as material
    from wp_vbd.data import State
    from wp_vbd.caller_pose import RigidCallerPose
    from wp_vbd.rigid_feedback import RigidTargetFeedback
    from wp_vbd.rigid_caller_program import RigidCallerProgram,CallerMemory,physical_state,attach_memory
    from wp_vbd.reference_tape import read_tape
    from wp_vbd.rod_joint_scene import export_model
    torch.set_num_threads(1);torch.manual_seed(215)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'vbd_constructor':0,'vbd_step':0,'model_finalize':0,'sdf_build':0}
    def forbidden(name):
        def reject(*unused,**kwargs):calls[name]+=1;raise AssertionError('No integration or geometry construction: '+name)
        return reject
    newton.solvers.SolverVBD.__init__=forbidden('vbd_constructor');newton.solvers.SolverVBD.step=forbidden('vbd_step')
    newton.ModelBuilder.finalize=forbidden('model_finalize');newton.Mesh.build_sdf=forbidden('sdf_build')
    manifest=json.loads((args.trace/'manifest.json').read_text());static=args.trace/manifest['static']['path']
    assert manifest['id']=='contacts.example_contacts_rj45_plug'
    assert hashlib.sha256(static.read_bytes()).hexdigest()==manifest['static']['sha256']
    with np.load(static,allow_pickle=False) as archive:
        fields={k.removeprefix('solver0__model__'):archive[k].copy() for k in archive.files if k.startswith('solver0__model__')}
    class FrozenArray(np.ndarray):
        def numpy(self):return np.asarray(self)
    model=SimpleNamespace()
    for key,value in fields.items():
        owner=model;parts=key.split('__')
        for name in parts[:-1]:
            if not hasattr(owner,name):setattr(owner,name,SimpleNamespace())
            owner=getattr(owner,name)
        setattr(owner,parts[-1],value.item() if value.ndim==0 else value.view(FrozenArray))
    model.joint_target_q_start=model.joint_q_start
    first,first_timing=next(read_tape(args.trace))
    model.control=lambda:SimpleNamespace(**{k:first['control__'+k].view(FrozenArray) for k in ['joint_target_q','joint_target_qd','joint_f']})
    scene=export_model(model,manifest['solvers'][0]['configuration'],manifest['id'],newton,first_timing['dt'],'cpu',sdf_mesh_contacts=True,massless_prescribed=True)
    scene.rod_prescribed_inputs=True
    source=importlib.import_module('newton.examples.'+manifest['id']);asset=Path(newton.examples.get_asset('rj45_plug.usd'))
    points=source._load_cable_centerline(Usd.Stage.Open(str(asset)));frames=newton.Rod(points,radius=source.CABLE_RADIUS)
    n=model.body_count;k=source.CABLE_KINEMATIC_COUNT;ids=np.arange(2,n)
    begin=max(k-1,0);align=ids[begin:-1];nxt=ids[begin+1:]
    offsets=[[0.,0.,-.5*float(wp.length(points[i+2]-points[i+1]))] for i in range(begin,len(ids)-1)]
    com=torch.tensor(fields['body_com'],dtype=torch.float64);mass=torch.tensor(fields['body_mass'],dtype=torch.float64)
    plug=int(fields['joint_child'][np.flatnonzero(fields['joint_type']==int(newton.JointType.D6))[0]])
    latch=int(fields['joint_child'][np.flatnonzero(fields['joint_type']==int(newton.JointType.REVOLUTE))[0]])
    editor=RigidCallerPose(com,torch.tensor(align),torch.tensor(nxt),torch.tensor(offsets,dtype=torch.float64),
        torch.tensor(ids[:k]),torch.full((k,),plug),
        torch.tensor([list(.5*(points[i]+points[i+1])-wp.vec3(*fields['body_q'][plug,:3])) for i in range(k)],dtype=torch.float64),
        torch.tensor(frames.quaternions[:k],dtype=torch.float64))
    feedback=RigidTargetFeedback(com,mass,plug,torch.tensor([latch]),torch.tensor([plug,latch]))
    program=RigidCallerProgram(editor,feedback,6,torch.tensor([False,True,False]))
    # These two source constants were independently AST-checked in v202.
    stiffness,damping=50.,10.;gravity=torch.tensor(fields['gravity'][0],dtype=torch.float64)
    def state(pose,velocity,history,world=False):
        pose=torch.tensor(np.asarray(pose),dtype=torch.float64);q=so3.normalize(pose[:,3:])[None]
        x=pose[:,:3][None]+so3.rotate(q,com);v=torch.tensor(np.asarray(velocity),dtype=torch.float64)[None]
        if world:
            x=torch.cat((x,x.new_zeros(1,1,3)),1);q=torch.cat((q,q.new_tensor([[[0.,0.,0.,1.]]])),1)
            v=torch.cat((v,v.new_zeros(1,1,6)),1)
        return State(x,q,v[...,:3],v[...,3:],history)
    physical={'sentinel':torch.tensor([215.])};before=physical['sentinel'].clone()
    current=state(fields['body_q'],first['input__body_qd'],physical)
    memory=CallerMemory(torch.tensor(fields['body_q'][plug,:3],dtype=torch.float64)[None],torch.tensor([0]),torch.tensor([False]))
    initial=state(fields['body_q'],first['input__body_qd'],None,True);h=rod.initial_history(scene,initial)
    maximum_x=maximum_q=maximum_force=maximum_velocity=maximum_legacy_dynamic=0.;samples=0;count=0
    for data,timing in read_tape(args.trace):
        assert timing['sequence']==count and timing['frame']==count//program.steps_per_sample
        prepared,force,torque=program.prepare(current,memory,gravity,stiffness,damping,torch.tensor([-1]))
        origin=prepared.x-so3.rotate(prepared.q,com);expected=data['input__body_q']
        maximum_x=max(maximum_x,float(np.abs(origin[0].numpy()-expected[:,:3]).max()))
        angle=so3.log(so3.multiply(prepared.q,so3.conjugate(so3.normalize(torch.tensor(expected[:,3:],dtype=torch.float64))[None]))).norm(dim=-1)
        maximum_q=max(maximum_q,float(angle.max()))
        maximum_force=max(maximum_force,float(np.abs(torch.cat((force,torque),-1)[0].numpy()-data['input__body_f']).max()))
        np.testing.assert_allclose(torch.cat((prepared.v,prepared.omega),-1)[0].numpy(),data['input__body_qd'],rtol=0,atol=0)
        assert prepared.history is physical and torch.equal(before,physical['sentinel'])
        raw=state(data['output__body_q'],data['output__body_qd'],physical)
        next_memory=program.commit(raw,memory,torch.tensor([True]))
        if count%6==5:samples+=1
        # Exercise the actual production finisher with reference poses only.
        # No collision rows, NN or dynamics are evaluated by this probe.
        start=state(data['input__body_q'],data['input__body_qd'],h,True)
        output=state(data['output__body_q'],data['output__body_qd'],None,True)
        previous=State(h['rod_previous_x'],h['rod_previous_q'],start.v,start.omega)
        old_strain=rod.strain(scene,previous);spec=scene.rod
        frozen,_,_=material.begin_dahl(material.DahlMemory(h['rod_kappa'],h['rod_increment'],h['rod_stress']),
            old_strain[...,3:],spec.joint_stiffness[:,3:],spec.rod_dahl_eps,spec.rod_dahl_tau,
            torch.ones_like(old_strain[...,0],dtype=torch.bool),~h['rod_initialized'][:,None])
        context=SimpleNamespace(rod_memory=frozen,rod=SimpleNamespace(dual=h['rod_dual']),material_start=previous,dt=timing['dt'])
        scene.rod_caller_pose_history=False;legacy=rod.finish(scene,start,output,context,torch.tensor([True]))
        scene.rod_caller_pose_history=True;corrected=rod.finish(scene,start,output,context,torch.tensor([True]))
        expected_v=torch.tensor(data['output__body_qd'],dtype=torch.float64)[None]
        values=torch.cat((corrected.v[:,:n],corrected.omega[:,:n]),-1)
        maximum_velocity=max(maximum_velocity,float((values-expected_v).abs().max()))
        # The legacy assembler's dynamic outputs were measured from edited
        # input poses by rigid_contact_solver, rather than raw physical history.
        old_v=(output.x-start.x)/timing['dt'];old_w=so3.log(so3.multiply(output.q,so3.conjugate(start.q)))/timing['dt']
        mobile=scene.movable[:n]
        maximum_legacy_dynamic=max(maximum_legacy_dynamic,float((torch.cat((old_v[:,:n],old_w[:,:n]),-1)[:,mobile]-expected_v[:,mobile]).abs().max()))
        np.testing.assert_allclose(values.numpy(),expected_v.numpy(),rtol=2e-4,atol=5e-4)
        h=corrected.history;current=raw;memory=next_memory;count+=1
    assert count==720 and samples==120
    assert maximum_x<1e-7 and maximum_q<5e-5 and maximum_force<1e-4
    assert maximum_legacy_dynamic>10*max(maximum_velocity,1e-6)
    print(json.dumps({'recorded_calls_checked':count,'maximum_pose_origin_error':maximum_x,'maximum_force_error':maximum_force,
        'corrected_velocity_error':maximum_velocity,'legacy_dynamic_velocity_error':maximum_legacy_dynamic}),flush=True)
    # Controller memory is transactional and round-trips separately from the
    # backend's physical history; a rejected step cannot advance frame phase.
    attached=attach_memory(current,memory);roundtrip=CallerMemory.from_history(attached.history)
    assert physical_state(attached).history.keys()==physical.keys()
    rejected=program.commit(current,memory,torch.tensor([False]))
    assert all(torch.equal(a,b) for a,b in zip(rejected.history().values(),memory.history().values()))
    # Finite differences across a frame boundary use a perturbed predicted
    # output, independent of any stored next input, force or target.
    mem=CallerMemory(memory.target.clone(),torch.tensor([5]),torch.tensor([True]))
    position=current.x.clone().requires_grad_();angle=torch.randn_like(position,requires_grad=True)*.03
    def transition(x,a):
        output=State(x,so3.multiply(so3.exp(a),current.q),current.v,current.omega,physical)
        m=program.commit(output,mem,torch.tensor([True]))
        p,f,t=program.prepare(output,m,gravity,stiffness,damping,torch.tensor([-1]))
        return p.x,p.q,f,m.target
    assert torch.autograd.gradcheck(transition,(position,angle),eps=1e-6,atol=3e-5,rtol=3e-4,fast_mode=True)
    sampled=transition(position,angle)[-1]
    derivative,=torch.autograd.grad(sampled[:,1].sum(),position)
    assert derivative[:,plug,1].item()==1.
    assert not any(calls.values())
    result={'status':'CAUSAL_RIGID_CALLER_PROGRAM_AND_RAW_POSE_VELOCITY_CPU_PASS',
        'physical_records_compared':count,'frame_target_samples':samples,'maximum_input_origin_difference_m':maximum_x,
        'maximum_input_orientation_difference_rad':maximum_q,'maximum_feedback_wrench_difference':maximum_force,
        'production_finisher_maximum_velocity_difference':maximum_velocity,'legacy_edited_start_dynamic_velocity_maximum_error':maximum_legacy_dynamic,
        'physical_history_unmodified_by_prepare':True,'rejected_transaction_preserves_caller_memory':True,
        'predicted_frame_boundary_finite_difference_gradient':True,'sample_target_prediction_gradient':True,'forbidden_calls':calls,
        'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),static,asset,Path(source.__file__),ROOT/'src/wp_vbd/caller_pose.py',ROOT/'src/wp_vbd/rigid_caller_program.py',ROOT/'src/wp_vbd/rod_contact_system.py']},
        'scope':'Read-only raw records validate source caller timing and actual production velocity postprocessor, not an NN rollout. No Model/SDF reconstruction, collisions or integration. Predicted-state finite differences are independent controller probes. Qualified teacher, loader, GPU, shared training and full native quality remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()
