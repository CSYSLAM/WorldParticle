"""Verify composed geometry policy leaves legacy inference and backward intact."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--differentiated-residual',action='store_true')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.self_contact_scene import export_model
    from wp_vbd.self_contact_runtime import SelfContactExampleSolver
    from wp_vbd.elastic_rod_data import load_reference,step
    from wp_vbd.mixed_experiment import select,loss
    from wp_vbd.training_window import transfer_window
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    configuration={k:v.default for k,v in inspect.signature(newton.solvers.SolverVBD).parameters.items()
                   if k not in ('model','collision_pipeline')}
    configuration.update(particle_enable_self_contact=True,particle_self_contact_margin=.05,particle_self_contact_gap=.02)
    calls={'construct':0,'step':0}
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No full VBD in policy isolation checks')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No VBD step in policy isolation checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    builder=newton.ModelBuilder()
    for position in ((0.,0.,.6),(.03,.02,.63)):
        builder.add_cloth_grid(pos=wp.vec3(*position),rot=wp.quat_identity(),vel=wp.vec3(0.),
            dim_x=2,dim_y=2,cell_x=.1,cell_y=.1,mass=.01,tri_ke=50.,tri_ka=50.,tri_kd=5.,
            edge_ke=10.,edge_kd=10.,fix_left=True)
    builder.add_ground_plane();builder.color();asset=builder.finalize(device='cpu')
    asset.soft_contact_ke,asset.soft_contact_kd,asset.soft_contact_mu=100.,2.,.5
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    network=MixedSolver({**stored['config']['model'],'elastic_rod_self_contact':True,
                         'self_contact_refresh_geometry':False,'elastic_rod_refresh_self_geometry':True}).train()
    network.load_state_dict(stored['model']);dt=1/600
    network.config['elastic_rod_differentiated_residual_backward']=args.differentiated_residual
    def legacy():
        scene=export_model(asset,configuration,None,newton,dt,motion_budget=.02)
        incoming=asset.state();outgoing=asset.state()
        runtime=SelfContactExampleSolver(network,scene,dt,wp,newton,asset,incoming)
        for _ in range(2):
            incoming.clear_forces();runtime.step(incoming,outgoing,asset.control(),None,dt)
            incoming,outgoing=outgoing,incoming
        assert scene.self_contact_refresh_geometry is False
        return incoming.particle_q.numpy().copy(),incoming.particle_qd.numpy().copy(),{k:v.clone() for k,v in runtime.history.items()}
    network.config['elastic_rod_refresh_self_geometry']=False;without=legacy()
    network.config['elastic_rod_refresh_self_geometry']=True;with_policy=legacy()
    assert np.array_equal(without[0],with_policy[0]) and np.array_equal(without[1],with_policy[1])
    assert all(torch.equal(v,with_policy[2][k]) for k,v in without[2].items())
    def legacy_gradient():
        network.zero_grad(set_to_none=True)
        scene=export_model(asset,configuration,None,newton,dt,motion_budget=.02)
        runtime=SelfContactExampleSolver(network,scene,dt,wp,newton,asset,asset.state())
        scene.geometry_oracle=runtime.oracle
        runtime.refresh_control(asset.control());current=runtime.read(asset.state())
        for _ in range(2):
            scene.candidates=runtime.oracle.query(current)
            scene.candidate_kind=scene.candidates.relation_kind
            current,d=network(scene,current,dt)
            assert bool(d['accepted'].all())
        objective=(current.x[:,scene.movable].square().mean()+current.q[:,scene.movable].square().mean())
        objective.backward();fingerprint=hashlib.sha256()
        for name,p in network.named_parameters():
            if p.grad is not None:
                assert bool(torch.isfinite(p.grad).all());fingerprint.update(name.encode());fingerprint.update(p.grad.detach().contiguous().numpy().tobytes())
        return fingerprint.hexdigest()
    network.config['elastic_rod_differentiated_residual_backward']=False;legacy_plain_gradient=legacy_gradient()
    network.config['elastic_rod_differentiated_residual_backward']=True;legacy_flag_gradient=legacy_gradient()
    assert legacy_plain_gradient==legacy_flag_gradient
    network.config['elastic_rod_differentiated_residual_backward']=args.differentiated_residual
    def mixed(interleave):
        network.zero_grad(set_to_none=True);scene,states=load_reference(args.data,wp,newton)
        window=transfer_window(states,0,2,'cpu');current=select(window,slice(0,1));objective=0.
        for offset in range(2):
            current,d=step(network,scene,current,window,offset,wp)
            assert bool(d['accepted'].all()) and scene.self_contact_refresh_geometry is True
            objective=objective+loss(scene,current,select(window,slice(offset+1,offset+2)))
        if interleave:legacy()
        queries=scene.geometry_oracle.queries;versions={k:v._version for k,v in current.history.items()}
        objective.backward()
        assert queries==scene.geometry_oracle.queries==2
        assert versions=={k:v._version for k,v in current.history.items()}
        gradients={k:p.grad for k,p in network.named_parameters() if p.grad is not None}
        assert all(bool(torch.isfinite(g).all()) for g in gradients.values())
        fingerprint=hashlib.sha256()
        for name,g in gradients.items():fingerprint.update(name.encode());fingerprint.update(g.detach().contiguous().numpy().tobytes())
        return current,fingerprint.hexdigest(),sum(g.numel() for g in gradients.values())
    reference,plain,parameters=mixed(False);interleaved,mixed_hash,other_parameters=mixed(True)
    assert plain==mixed_hash and parameters==other_parameters==46882811
    assert all(torch.equal(getattr(reference,k),getattr(interleaved,k)) for k in ('x','q','v','omega'))
    assert all(torch.equal(v,interleaved.history[k]) for k,v in reference.history.items())
    scene,states=load_reference(args.data,wp,newton);network.config['elastic_rod_refresh_self_geometry']=False
    try:step(network,scene,select(states,slice(0,1)),states,0,wp)
    except ValueError as error:assert 'requires current self-contact geometry' in str(error)
    else:raise AssertionError('Wrong composed numerical policy accepted')
    assert scene.geometry_oracle.queries==0
    assert calls=={'construct':0,'step':0}
    assert all(torch.equal(v,network.state_dict()[k]) for k,v in stored['model'].items())
    result={'status':'COMPOSED_GEOMETRY_POLICY_LEGACY_AND_INTERLEAVED_BACKWARD_CPU_PASS',
        'composed_differentiated_residual_enabled':args.differentiated_residual,
        'legacy_two_hop_gradients_bitexact_with_composed_backward_flag':True,
        'legacy_two_hop_gradient_sha256':legacy_plain_gradient,
        'legacy_native_pose_velocity_history_bitexact':True,
        'global_geometry_refresh_enabled':False,'composed_policy_only_controls_composed_contract':True,
        'actual_mixed_two_hop_parameter_gradients':parameters,'mixed_parameter_gradient_sha256':plain,
        'legacy_inference_between_mixed_forward_and_backward_preserves_gradients_bitexact':True,
        'mixed_outputs_and_history_bitexact':True,'wrong_policy_refused_before_query':True,
        'all_model_weights_unchanged':True,'full_vbd_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Actual legacy cloth and full mixed reference share one648-wide NN with separate physical contracts. Verifies unchanged legacy behavior and interleaved full backward; not CUDA, expanded course admission, new training or native quality.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
