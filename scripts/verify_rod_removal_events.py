"""Check explicit geometry release, Dahl memory, restart and rejection."""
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
    from wp_vbd.rod_prescribed_events import rebase_removed_geometry,validate_removal_bodies
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd import math3d as so3,joint_history as memory,rod_contact_system as physics
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    _,source,_=make_example('cable.example_cable_twist',reference=False,preserve_defaults=True)
    builder=newton.ModelBuilder(gravity=(0.,0.,-9.8));newton.solvers.SolverVBD.register_custom_attributes(builder)
    cfg=builder.default_shape_cfg.copy();cfg.ke=1000.;cfg.kd=.1;cfg.mu=.8
    rod=newton.Rod.create_straight(start=wp.vec3(0.,0.,.014),direction=wp.vec3(1.,0.,0.),length=.2,segment_count=4,radius=.015)
    bodies,_=builder.add_rod(rod=rod,cfg=cfg,stretch_stiffness=1000.,bend_stiffness=10.,bend_damping=.1,body_frame_origin='start')
    builder.body_mass[bodies[0]]=0.;builder.body_inertia[bodies[0]]=wp.mat33(0.)
    obstacle=builder.add_body(xform=wp.transform(wp.vec3(.1,.06,.02),wp.quat_identity()),mass=0.)
    builder.add_shape_sphere(body=obstacle,radius=.015,cfg=cfg)
    builder.body_mass[obstacle]=0.;builder.body_inertia[obstacle]=wp.mat33(0.)
    builder.add_ground_plane();builder.color();asset=builder.finalize()
    asset.vbd.dahl_eps_max.fill_(.02);asset.vbd.dahl_tau.fill_(.1)
    def forbidden(*a,**kw):raise AssertionError('Full VBD forbidden during event verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    checkpoint=ROOT/'checkpoints/shared_rod_driven_v50/shared_strict.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location=args.device)
    config={**stored['config']['model'],'rod_native_float64_state':True,'rod_prescribed_removal_events':True,'rod_dahl_history_features':True}
    model=MixedSolver(config).to(args.device).eval();model.load_state_dict(stored['model'])
    dt=.001;commits=0;features=[]
    original_commit=memory.commit_dahl;original_features=physics.relation_features
    def commit(*a,**kw):
        nonlocal commits
        commits+=1;return original_commit(*a,**kw)
    def feature(*a,**kw):
        value=original_features(*a,**kw);features.append(float(value[:,-3:,6:9].abs().max()));return value
    memory.commit_dahl=commit;physics.relation_features=feature
    def snapshot(state):return {key:getattr(state,key).numpy().copy() for key in ('body_q','body_qd')}
    def native(values):
        state=asset.state()
        for key,value in values.items():getattr(state,key).assign(value)
        return state
    def runtime(current,history=None,steps=0):
        scene=export_model(asset,source[0][1],'research.rod_removal',newton,dt,args.device)
        result=RodContactExampleSolver(model,scene,current,dt,wp,newton,asset)
        if history is not None:result.history={k:v.clone() for k,v in history.items()}
        result.steps=steps
        result.prescribed_event_provider=lambda state,start: [obstacle] if result.steps==4 else []
        return result
    def advance(solver,current,count):
        output=asset.state()
        for _ in range(count):
            pose=wp.to_torch(current.body_q)
            pose[0,3:]=so3.multiply(so3.exp(pose.new_tensor([.001,0.,.0005])),pose[0,3:])
            if solver.steps==4:pose[obstacle,2]+=10.
            elif solver.steps<4:pose[obstacle,1]+=.00001
            current.clear_forces();before=commits;solver.step(current,output,None,None,dt)
            assert commits==before+1
            if solver.steps==5:assert not bool(wp.to_torch(output.body_qd)[obstacle].any())
            current,output=output,current
        return current
    try:
        initial=snapshot(asset.state());solver=runtime(native(initial));current=advance(solver,native(initial),4)
        saved=snapshot(current);history={k:v.clone() for k,v in solver.history.items()}
        before=solver.read(current);old={k:v.clone() for k,v in before.history.items()}
        rebased=rebase_removed_geometry(solver.scene,before,[obstacle])
        for key in ('rod_dual','rod_kappa','rod_increment','rod_stress'):
            assert torch.equal(rebased.history[key],old[key])
        assert all(torch.equal(value,before.history[key]) for key,value in old.items())
        for bad in ([0],[1],[solver.scene.world],[-1],[obstacle,obstacle]):
            try:validate_removal_bodies(solver.scene,bad)
            except ValueError:pass
            else:raise AssertionError('Invalid removal ownership admitted')
        final=advance(solver,current,4);expected=snapshot(final);final_history={k:v.clone() for k,v in solver.history.items()}
        assert float(final_history['rod_stress'].abs().max())>0 and max(features)>0
        resumed=runtime(native(saved),history,4);other=advance(resumed,native(saved),4)
        assert all(np.array_equal(value,snapshot(other)[key]) for key,value in expected.items())
        assert all(torch.equal(value,resumed.history[key]) for key,value in final_history.items())
        assert solver.geometry_removal_event_steps==resumed.geometry_removal_event_steps==[{'physical_step':5,'bodies':[obstacle]}]
        for mode in ('unannounced','disabled_contract','rejected_force'):
            incoming=native(saved);output=asset.state();rejected=runtime(incoming,history,4)
            wp.to_torch(incoming.body_q)[obstacle,2]+=10.
            if mode=='unannounced':rejected.prescribed_event_provider=None
            if mode=='disabled_contract':rejected.removal_event_contract=False
            if mode=='rejected_force':wp.to_torch(incoming.body_f)[1,0]=1e12
            before_in=snapshot(incoming);before_out=snapshot(output);before_commits=commits
            before_history={k:v.clone() for k,v in rejected.history.items()}
            try:rejected.step(incoming,output,None,None,dt)
            except (ValueError,RuntimeError):pass
            else:raise AssertionError('Invalid/rejected event accepted: '+mode)
            assert rejected.steps==4 and commits==before_commits and not rejected.geometry_removal_event_steps
            assert all(np.array_equal(value,snapshot(incoming)[key]) for key,value in before_in.items())
            assert all(np.array_equal(value,snapshot(output)[key]) for key,value in before_out.items())
            assert all(torch.equal(value,rejected.history[key]) for key,value in before_history.items())
    finally:memory.commit_dahl=original_commit;physics.relation_features=original_features
    report={'status':'PASS','device':args.device,'body_count':asset.body_count,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'four_plus_four_restart_bitexact':True,'Dahl_commit_once_per_accepted_step':True,
            'release_velocity_zero':True,'removal_rebase_preserves_rod_memory_and_input_history':True,
            'unannounced_teleport_disabled_contract_and_rejected_force_preserve_state_history_clock_event_log':True,
            'rod_connected_dynamic_world_negative_duplicate_removal_rejected':True,
            'nonzero_Dahl_stress_max':float(final_history['rod_stress'].abs().max()),'encoded_Dahl_feature_max':max(features),
            'geometry_removal_events':solver.geometry_removal_event_steps,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Explicit prescribed non-rod geometry removal with nonzero COM and Dahl memory; model restart assumes the same external commands. Full controller restart and complete bundle task are separate gates.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
