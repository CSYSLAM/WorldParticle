"""Verify commanded rod boundaries, first-step velocity and physical rollback."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu');parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--native-float64-state',action='store_true')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.rod_contact_runtime import RodContactExampleSolver
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd import math3d as so3,joint_history as memory,rod_contact_system as physics
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    _,configurations,_=make_example('cable.example_cable_twist',reference=False,preserve_defaults=True)
    builder=newton.ModelBuilder(gravity=(0.,0.,-9.8));newton.solvers.SolverVBD.register_custom_attributes(builder)
    cfg=builder.default_shape_cfg.copy();cfg.ke=1000.;cfg.kd=.1;cfg.mu=.8
    rod=newton.Rod.create_straight(start=wp.vec3(0.,0.,.014),direction=wp.vec3(1.,0.,0.),length=.2,segment_count=4,radius=.015)
    bodies,_=builder.add_rod(rod=rod,cfg=cfg,stretch_stiffness=1000.,bend_stiffness=10.,bend_damping=.1,body_frame_origin='start')
    builder.body_mass[bodies[0]]=0.;builder.body_inertia[bodies[0]]=wp.mat33(0.)
    builder.add_ground_plane();builder.color();asset=builder.finalize()
    asset.vbd.dahl_eps_max.fill_(.02);asset.vbd.dahl_tau.fill_(.1)
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in prescribed rod verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    checkpoint=ROOT/'checkpoints/shared_rod_branch_v43/shared_strict.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location=args.device)
    configuration={**stored['config']['model'],'rod_contact_force_ports':True,'rod_prescribed_fresh_inputs':True}
    if args.native_float64_state:configuration['rod_native_float64_state']=True
    network=MixedSolver(configuration).to(args.device).eval();network.load_state_dict(stored['model'])
    dt=.001;commits=0;contexts=[]
    original_commit=memory.commit_dahl;original_begin=physics.begin
    def commit(*a,**kw):
        nonlocal commits
        commits+=1;return original_commit(*a,**kw)
    def begin(*a,**kw):
        context=original_begin(*a,**kw);contexts.append(context.material_start);return context
    memory.commit_dahl=commit;physics.begin=begin
    def snapshot(state):return {key:getattr(state,key).numpy().copy() for key in ('body_q','body_qd')}
    def native(values):
        result=asset.state()
        for key,value in values.items():getattr(result,key).assign(value)
        return result
    def runtime(state,history=None,steps=0):
        scene=export_model(asset,configurations[0][1],'research.prescribed_rod',newton,dt,args.device)
        solver=RodContactExampleSolver(network,scene,state,dt,wp,newton,asset)
        if history is not None:solver.history={key:value.clone() for key,value in history.items()}
        solver.steps=steps;return solver
    first_errors={}
    def advance(solver,current,count):
        output=asset.state()
        for _ in range(count):
            old=solver.read(current);pose=wp.to_torch(current.body_q)
            pose[0,:3]+=pose.new_tensor([.00001,0.,0.])
            pose[0,3:]=so3.multiply(so3.exp(pose.new_tensor([.001,0.,.0005])),pose[0,3:])
            commanded=solver.read(current);current.clear_forces()
            solver.set_rigid_history_update(solver.steps%3==0)
            before=commits;solver.step(current,output,None,None,dt);assert commits==before+1
            actual=wp.to_torch(output.body_qd)[0].double()
            expected_v=(commanded.x[0,0]-old.x[0,0])/dt
            expected_w=so3.log(so3.multiply(commanded.q[0,0],so3.conjugate(old.q[0,0])))/dt
            assert torch.allclose(actual[:3],expected_v,atol=1e-6,rtol=1e-6)
            assert torch.allclose(actual[3:],expected_w,atol=1e-6,rtol=1e-6)
            if solver.steps==1:
                assert torch.equal(contexts[-1].x[:,0],old.x[:,0]) and torch.equal(contexts[-1].q[:,0],old.q[:,0])
                first_errors.update(linear_velocity_max_error=float((actual[:3]-expected_v).abs().max()),
                                    angular_velocity_max_error=float((actual[3:]-expected_w).abs().max()),
                                    actual_first_angular_speed=float(actual[3:].norm()))
            current,output=output,current
        return current
    try:
        initial=snapshot(asset.state());solver=runtime(native(initial));current=advance(solver,native(initial),4)
        saved=snapshot(current);history={key:value.clone() for key,value in solver.history.items()}
        if args.native_float64_state:
            velocity=wp.to_torch(current.body_qd);original_velocity=velocity.clone()
            velocity[3,0]+=.1;read=solver.read(current)
            assert float(read.v[0,3,0])==float(velocity[3,0].double())
            assert all(torch.equal(value,solver.history[key]) for key,value in history.items())
            velocity.copy_(original_velocity)
        final=advance(solver,current,4);expected=snapshot(final);final_history={key:value.clone() for key,value in solver.history.items()}
        resumed=runtime(native(saved),history,4);other=advance(resumed,native(saved),4)
        assert all(np.array_equal(expected[key],snapshot(other)[key]) for key in expected)
        assert all(torch.equal(value,resumed.history[key]) for key,value in final_history.items())
        assert solver.source_cache_reuse_requests==5
        rejected=runtime(native(initial));incoming=native(initial);output=asset.state()
        wp.to_torch(incoming.body_q)[0,0]+=1.
        before_input=snapshot(incoming);before_output=snapshot(output)
        before_history={key:value.clone() for key,value in rejected.history.items()};before=commits
        rejected.set_rigid_history_update(False)
        try:rejected.step(incoming,output,None,None,dt)
        except RuntimeError:pass
        else:raise AssertionError('An excessive first prescribed motion was accepted')
        assert rejected.steps==0 and commits==before
        assert all(np.array_equal(before_input[key],snapshot(incoming)[key]) for key in before_input)
        assert all(np.array_equal(before_output[key],snapshot(output)[key]) for key in before_output)
        assert all(torch.equal(value,rejected.history[key]) for key,value in before_history.items())
        if args.native_float64_state:
            cached=rejected.history.pop('rod_native_v');queries=rejected.oracle.queries
            try:rejected.step(incoming,output,None,None,dt)
            except ValueError:pass
            else:raise AssertionError('Missing accepted velocity cache was accepted')
            assert rejected.oracle.queries==queries and rejected.steps==0
            rejected.history['rod_native_v']=cached
    finally:memory.commit_dahl=original_commit;physics.begin=original_begin
    result={'status':'PASS','device':args.device,'body_count':asset.body_count,'maximum_COM_offset_m':float(asset.body_com.numpy().max()),
            'native_float64_state_contract':args.native_float64_state,
            'changed_native_velocity_input_honored_without_mutating_history':args.native_float64_state,
            'missing_native_velocity_cache_rejected_before_query':args.native_float64_state,
            'first_command_uses_prior_accepted_pose':True,'first_command_velocity_errors':first_errors,
            'four_plus_four_restart_state_and_history_bitexact':True,'Dahl_commit_once_per_accepted_physical_step':True,
            'rejected_first_command_preserves_input_output_history_clock':True,'explicit_source_cache_reuse_requests_overridden':solver.source_cache_reuse_requests,
            'fresh_collision_queries':solver.oracle.queries,'accepted_steps':solver.steps,
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Bounded prescribed rod pose inputs with first-step damping/contact motion, nonzero COM, Dahl commits, restart and first-step rejection. Explicit fresh-geometry override; no persistent matched-contact equivalence or full authored-task claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
