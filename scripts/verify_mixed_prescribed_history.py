"""Check prescribed rigid boundaries inside elastic/self-contact native steps."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_rod_memory_v54/shared_strict.pt')
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton,newton.viewer
    from wp_vbd import self_contact_system as physics,prescribed_motion as prescribed
    from wp_vbd.data import State
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.self_contact_scene import export_model
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd.official import make_example
    torch.set_num_threads(1);torch.manual_seed(122)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    _,configurations,_=make_example('cloth.example_cloth_bending',reference=False,preserve_defaults=True)
    configuration={**configurations[0][1],'particle_self_contact_margin':.05,'particle_self_contact_gap':.05}
    def forbidden(*unused,**kwargs):raise AssertionError('Complete VBD forbidden in mixed prescribed verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    builder=newton.ModelBuilder()
    for position in ((0.,0.,.6),(.03,.02,.63)):
        builder.add_cloth_grid(pos=position,rot=wp.quat_identity(),vel=(0.,0.,0.),dim_x=2,dim_y=2,
                               cell_x=.1,cell_y=.1,mass=.01,tri_ke=50.,tri_ka=50.,tri_kd=5.,
                               edge_ke=10.,edge_kd=10.,fix_left=True)
    body=builder.add_body(xform=wp.transform((.03,.03,.48),wp.quat_identity()))
    shape=newton.ModelBuilder.ShapeConfig();shape.density=0.;shape.ke=100.;shape.kd=2.;shape.mu=.5
    builder.add_shape_sphere(body,radius=.14,cfg=shape)
    asset=builder.finalize(device='cpu');asset.body_com.assign(np.array([[.02,-.01,.015]],np.float32))
    asset.soft_contact_ke,asset.soft_contact_kd,asset.soft_contact_mu=100.,2.,.5
    dt=1/600;checkpoint=args.checkpoint
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    network=MixedSolver({**stored['config']['model'],'particle_self_contact_v58':True,
                         'self_retain_accepted_primal_iterate':True,'self_geometric_step_cap':True}).eval()
    network.load_state_dict(stored['model'])
    for name,p in network.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    def assembly():return export_model(asset,configuration,'research.mixed_prescribed',newton,dt,
                                       motion_budget=.01,broad_phase='kdtree',prescribed_massless_bodies=True)
    scene=assembly();n=asset.particle_count;owner=n+body
    assert not bool(scene.dof[:n,3:].any()) and not bool(scene.dof[owner].any())
    assert not bool(scene.inverse_inertia[owner].any()) and not bool(scene.inverse_inertia_sqrt[owner].any())
    assert np.array_equal(asset.body_flags.numpy(),np.array([1])) and asset.body_mass.numpy()[0]==0
    assert scene.elastic_scene.dof is scene.dof and scene.objective_scene.movable is scene.movable
    native=asset.state();other=asset.state();runtime=SelfContactExampleSolver(network,scene,dt,wp,newton,asset,native)
    def command(state,index):
        pose=state.body_q.numpy();pose[body,0]=asset.body_q.numpy()[body,0]+.0002*(index+1);state.body_q.assign(pose)
        state.clear_forces();return pose.copy()
    imposed=command(native,0);runtime.step(native,other,asset.control(),None,dt);native,other=other,native
    assert np.array_equal(imposed,native.body_q.numpy()) and np.array_equal(native.body_qd.numpy()[body],np.zeros(6))
    assert bool(runtime.history['prescribed_initialized'].all())
    saved=({name:getattr(native,name).numpy().copy() for name in ('particle_q','particle_qd','body_q','body_qd')},
           {key:value.clone() for key,value in runtime.history.items()},runtime.steps)
    command(native,1);start=runtime.read(native);candidates=runtime.oracle.query(start)
    scene.candidates,scene.candidate_kind,scene.geometry_oracle=candidates,candidates.relation_kind,runtime.oracle
    context=physics.begin(scene,start,candidates,dt)
    assert torch.equal(context.material_start.x[:,scene.prescribed_ids],start.history['prescribed_x_prev'])
    loaded=physics.rows(scene,start,start,context)
    reset=start.clone();reset.history['prescribed_initialized'].fill_(False)
    fresh=physics.begin(scene,reset,candidates,dt);unloaded=physics.rows(scene,reset,reset,fresh)
    traction=float(-(loaded['soft_rows']['residual']-unloaded['soft_rows']['residual'])[0,:n,0].sum())
    assert traction>1e-7,traction
    scene.use_exact_inertia=True;tx,tq=predictor(scene,start,dt)
    residual,metric,frozen=physics.system(scene,start,start,tx,tq,context)
    delta=torch.zeros_like(start.x,requires_grad=True)
    trial=State(start.x+delta,start.q,start.v,start.omega,start.history)
    gradient=torch.autograd.grad(physics.merit(scene,trial,start,tx,tq,context,frozen).sum(),delta)[0]
    derivative_error=float((gradient*scene.dof[:,:3]-residual[...,:3]).abs().max())
    assert derivative_error<1e-7,derivative_error
    predicted,diagnostic=network(scene,start,dt)
    assert bool(diagnostic['accepted'].all()),diagnostic['iterations']
    objective=(predicted.x[:,scene.movable,0].square().sum()+predicted.x[:,scene.movable,2].sum())
    objective.backward()
    gradients=[p.grad for p in network.protected_response.parameters() if p.grad is not None]
    norm=sum(float(g.norm()) for g in gradients)
    assert gradients and norm>0 and all(bool(torch.isfinite(g).all()) for g in gradients)
    network.zero_grad(set_to_none=True)
    assert diagnostic['active_prescribed_particle_body_rows_by_body']['0']>0
    maximum_native_velocity_error=0.
    for index in range(1,4):
        previous_x=runtime.history['prescribed_x_prev'].clone()
        imposed=command(native,index);commanded=runtime.read(native)
        expected_velocity=(commanded.x[:,scene.prescribed_ids]-previous_x)/dt
        runtime.step(native,other,asset.control(),None,dt);native,other=other,native
        assert np.array_equal(imposed,native.body_q.numpy())
        error=float((torch.from_numpy(native.body_qd.numpy()[None,:,:3]).double()-expected_velocity).abs().max())
        maximum_native_velocity_error=max(maximum_native_velocity_error,error)
        assert error<1e-6,error
    final={name:getattr(native,name).numpy().copy() for name in saved[0]};final_h={k:v.clone() for k,v in runtime.history.items()}
    scene2=assembly();restarted=SelfContactExampleSolver(network,scene2,dt,wp,newton,asset,asset.state())
    native=asset.state();other=asset.state()
    for name,value in saved[0].items():getattr(native,name).assign(value)
    restarted.history={k:v.clone() for k,v in saved[1].items()};restarted.steps=saved[2]
    for index in range(1,4):
        command(native,index);restarted.step(native,other,asset.control(),None,dt);native,other=other,native
    assert all(np.array_equal(value,getattr(native,name).numpy()) for name,value in final.items())
    assert all(torch.equal(value,restarted.history[key]) for key,value in final_h.items())
    before={name:getattr(other,name).numpy().copy() for name in final};old_h={k:v.clone() for k,v in restarted.history.items()};steps=restarted.steps
    pose=native.body_q.numpy();pose[body,0]+=1.;native.body_q.assign(pose)
    try:restarted.step(native,other,asset.control(),None,dt)
    except RuntimeError:pass
    else:raise AssertionError('Oversized prescribed motion accepted')
    assert steps==restarted.steps and all(np.array_equal(value,getattr(other,name).numpy()) for name,value in before.items())
    assert all(torch.equal(value,restarted.history[key]) for key,value in old_h.items())
    bad=start.clone();del bad.history['prescribed_q_prev']
    try:physics.validate_history(scene,bad)
    except ValueError:pass
    else:raise AssertionError('Incomplete rigid history accepted')
    bad=start.clone();bad.history['prescribed_q_prev'].zero_()
    try:physics.validate_history(scene,bad)
    except ValueError:pass
    else:raise AssertionError('Nonunit prescribed quaternion accepted')
    try:prescribed.configure(scene,prescribed_ids=torch.tensor([0]))
    except ValueError:pass
    else:raise AssertionError('Particle accepted as a rigid owner')
    result={'status':'PASS','device':'cpu','fixture':'two_pinned_cloths_and_massless_commanded_sphere_with_nonzero_COM',
            'particle_count':n,'body_count':1,'source_dynamic_flag_and_zero_mass_preserved':True,
            'particle_angular_DOFs_absent_and_prescribed_response_zero':True,'first_command_rebaseline_has_zero_output_velocity':True,
            'accepted_previous_COM_pose_induces_positive_contact_traction_N':traction,
            'complete_mobile_merit_residual_derivative_max_error':derivative_error,'shared_parameter_gradient_norm_sum':norm,
            'effective_trainable_parameters':sum(p.numel() for p in network.parameters() if p.requires_grad),
            'four_native_steps_keep_prescribed_pose_bitexact':True,'restart_after_first_step_bitexact':True,
            'maximum_native_prescribed_linear_velocity_error':maximum_native_velocity_error,
            'active_prescribed_particle_body_rows_by_body':diagnostic['active_prescribed_particle_body_rows_by_body'],
            'oversized_command_rejects_without_native_output_history_or_clock_changes':True,
            'incomplete_history_nonunit_quaternion_and_particle_owner_rejected':True,
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'implementation_sha256':{name:hashlib.sha256((ROOT/'src/wp_vbd'/name).read_bytes()).hexdigest() for name in
                ('prescribed_motion.py','surface_joint_scene.py','surface_joint_system.py','self_contact_scene.py','self_contact_runtime.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Mixed physical history/native lifecycle with the explicitly supplied shared weights and nonzero shared gradients. No optimizer, GPU resource admission, full official task or realtime claim; analytic shape CCD is not asserted.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
