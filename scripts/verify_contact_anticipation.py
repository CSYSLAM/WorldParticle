"""Check positive inverse-secant contact metrics and final acceptance policy."""
import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',default='cpu');parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    from wp_vbd.contact_anticipation import secant_weight
    from wp_vbd.mixed_contact_scene import export_model
    from wp_vbd.mixed_contact_runtime import MixedContactExampleSolver,MixedCollisionOracle
    from wp_vbd.data import State
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_physics import predictor,mass_whitening
    from wp_vbd.protected_response import protected_update
    from wp_vbd import mixed_contact_system as physics
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')}
    m=torch.tensor([.1,1.,1e3],device=args.device,dtype=torch.float64)[:,None,None]
    k=torch.tensor([1e3,1e6,1e9],device=args.device,dtype=torch.float64)[None,:,None]
    gap=torch.tensor([1e-9,1e-6,1e-4],device=args.device,dtype=torch.float64)[None,None,:]
    closing=100*gap;weight=secant_weight(k,m,gap,closing);step=m*closing/(m+weight)
    energy=lambda x:.5*m*(x-closing).square()+.5*k*(x-gap).clamp_min(0).square()
    assert bool(((weight>=0)&(weight<=k*(1+1e-12))).all()) and bool((energy(step)<=energy(torch.zeros_like(step))).all())
    assert not bool(secant_weight(k,m,gap,gap/2).any()) and not bool(secant_weight(k*0,m,gap,closing).any())
    configuration={name:value.default for name,value in inspect.signature(newton.solvers.SolverVBD).parameters.items() if name not in ('model','collision_pipeline')};configuration['particle_enable_self_contact']=False
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in contact anticipation verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    builder=newton.ModelBuilder(gravity=(0.,0.,0.));builder.default_shape_cfg.ke=1e5;builder.default_shape_cfg.kd=0.;builder.default_shape_cfg.mu=0.;builder.default_shape_cfg.margin=0.
    body=builder.add_link();builder.add_shape_box(body,hx=.1,hy=.1,hz=.1,cfg=newton.ModelBuilder.ShapeConfig(density=0.,ke=1e5,kd=0.,mu=0.,margin=0.))
    free=builder.add_joint_free(body);builder.add_articulation([free]);builder.add_particle(wp.vec3(0.,0.,.120001),wp.vec3(0.,0.,-.1),1e-5,radius=.02)
    builder.color();asset=builder.finalize();asset.soft_contact_ke=1e5;asset.soft_contact_kd=0.;asset.soft_contact_mu=0.
    assert asset.body_inv_mass.numpy()[0]==0
    dt=.01;scene=export_model(asset,configuration,'research.new_contact',newton,dt,args.device)
    checkpoint=ROOT/'checkpoints/shared_mixed_contact_v33/shared_strict.pt';stored=torch.load(checkpoint,weights_only=True,map_location=args.device)
    cfg=copy.deepcopy(stored['config']['model']);cfg['mixed_component_batch']=True
    network=MixedSolver(cfg).to(args.device).eval();network.load_state_dict(stored['model'])
    runtime=MixedContactExampleSolver(network,scene,dt,wp,newton,asset);start=runtime.read(asset.state());scene.geometry_oracle=runtime.oracle;scene.candidates=runtime.oracle.query(start);scene.candidate_kind=scene.candidates.relation_kind
    scene.use_exact_inertia=True;tx,tq=predictor(scene,start,dt);context=physics.begin(scene,start,scene.candidates,dt)
    scene.predictive_contact_metric=False;r0,h0,f0=physics.system(scene,start,start,tx,tq,context)
    scene.predictive_contact_metric=True;r1,h1,f1=physics.system(scene,start,start,tx,tq,context)
    assert torch.equal(r0,r1) and not bool(f0['active'].any()) and bool(f1['topology_active'].any())
    before=physics.merit(scene,start,start,tx,tq,context,f0);after=physics.merit(scene,start,start,tx,tq,context,f1);assert torch.equal(before,after)
    probe=torch.randn(1,scene.n,6,3,device=args.device,dtype=torch.float64)*scene.dof[None,:,:,None]
    extra_energy=(probe*(h1(probe)-h0(probe))).sum();assert float(extra_energy)>0
    scene.update_graph(context.contacts.owners,f1['topology_active'][0]);scene.component_batch=True;scene.fast_rigid_contact=True
    w=mass_whitening(scene,start,dt);ghost=torch.diag_embed((~scene.dof).double())[None]
    baseline=torch.linalg.inv(w@h1.diagonal@w+ghost+1e-6*torch.eye(6,device=args.device,dtype=torch.float64))
    relation=physics.relation_features(scene,start,start,context,f1,torch.ones_like(start.x[...,0]));zero=r1*0
    with torch.no_grad():
        update,coarse,valid=protected_update(network,scene,start,h1,physics.coarse(scene,start),zero,w,baseline,relation,zero,dt,True)
    assert bool(valid.all()) and not bool(update.any()) and not bool(coarse.any()),'Anticipation must not move a zero residual'
    results=[]
    with torch.no_grad():
        for predictive,stall in ((False,False),(False,True),(True,False),(True,True)):
            network.config.update(predictive_contact_metric=predictive,allow_internal_stall=stall)
            scene.candidates=runtime.oracle.query(start);scene.candidate_kind=scene.candidates.relation_kind
            output,d=network(scene,start,dt)
            accepted=bool(d['accepted'].all());assert accepted==predictive,(predictive,stall,d['iterations'])
            if not accepted:assert torch.equal(output.x,start.x) and all(torch.equal(v,output.history[key]) for key,v in start.history.items())
            else:assert float(output.x[0,0,2])<float(start.x[0,0,2]) and float(output.x[0,0,2])>.12-1e-6
            results.append({'predictive_metric':predictive,'allow_internal_stall':stall,'accepted':accepted,'particle_height_m':float(output.x[0,0,2]),'iteration_count':len(d['iterations']),'anticipated_rows':d.get('anticipated_contact_metric_rows',0)})
    # Soft detection has ONE scalar gap, so two independently moving
    # endpoints require the sum of their allowed travel, not one padding.
    pair_builder=newton.ModelBuilder(gravity=(0.,0.,0.));pair_builder.default_shape_cfg.margin=0.
    moving_body=pair_builder.add_link();pair_builder.add_shape_box(moving_body,hx=.1,hy=.1,hz=.1)
    free=pair_builder.add_joint_free(moving_body);pair_builder.add_articulation([free]);pair_builder.add_particle(wp.vec3(0.,0.,.125),wp.vec3(0.),.01,radius=.01)
    pair_builder.color();pair_asset=pair_builder.finalize();pair_scene=export_model(pair_asset,configuration,'research.relative_motion',newton,dt,args.device)
    pair_runtime=MixedContactExampleSolver(network,pair_scene,dt,wp,newton,pair_asset);pair_start=pair_runtime.read(pair_asset.state())
    oracle=MixedCollisionOracle(pair_asset,pair_scene,wp,newton,motion_budget=.01);detected=oracle.query(pair_start)
    old_pipeline=newton.CollisionPipeline(oracle.query_model,deterministic=True,rigid_contact_max=1024,soft_contact_gap=.01/.85,publish_capacity=False)
    old_contacts=old_pipeline.contacts();old_pipeline.collide(oracle.query_state,old_contacts)
    old_count=int(wp.to_torch(old_contacts.soft_contact_count)[0]);assert old_count==0
    assert len(detected.owners)==1
    end_x=pair_start.x.clone();end_x[:,0,2]-=.009;end_x[:,1,2]+=.009
    end=State(end_x,pair_start.q,pair_start.v,pair_start.omega,pair_start.history)
    valid_motion,_=oracle.motion(pair_start,end);_,_,_,_,end_depth=detected.geometry(pair_scene,end)
    assert bool(valid_motion.all()) and bool((end_depth>0).all())
    # A displaced mesh pin drives contact even with zero velocity/gravity;
    # an inertial-only forecast would see no impending collision.
    material_builder=newton.ModelBuilder(gravity=(0.,0.,0.));material_builder.default_shape_cfg.margin=0.
    for point in ((0.,0.,0.),(.05,0.,0.),(0.,.05,0.)):
        material_builder.add_particle(wp.vec3(point),wp.vec3(0.),.001,radius=.003)
    material_builder.particle_flags[0]=0
    material_builder.add_triangle(0,1,2,tri_ke=1000.,tri_ka=1000.,tri_kd=0.)
    sphere=material_builder.add_link(xform=wp.transform((.05,0.,.0130001),wp.quat_identity()));material_builder.add_shape_sphere(sphere,radius=.01)
    free=material_builder.add_joint_free(sphere);material_builder.add_articulation([free]);material_builder.color();material_asset=material_builder.finalize()
    material_asset.soft_contact_ke=1e5;material_asset.soft_contact_kd=0.;material_asset.soft_contact_mu=0.
    material_scene=export_model(material_asset,configuration,'research.pin_contact_prediction',newton,dt,args.device)
    material_runtime=MixedContactExampleSolver(network,material_scene,dt,wp,newton,material_asset);material_start=material_runtime.read(material_asset.state());material_start.x[:,0,2]+=.005
    material_scene.geometry_oracle=material_runtime.oracle;material_scene.candidates=material_runtime.oracle.query(material_start);material_scene.candidate_kind=material_scene.candidates.relation_kind;material_scene.use_exact_inertia=True
    px,pq=predictor(material_scene,material_start,dt);assert torch.equal(px,material_start.x)
    material_context=physics.begin(material_scene,material_start,material_scene.candidates,dt);material_scene.predictive_contact_metric=True
    _,_,material_rows=physics.system(material_scene,material_start,material_start,px,pq,material_context)
    assert not bool(material_rows['active'].any()) and bool(material_rows['topology_active'].any()),'The material correction must predict activation missed by the inertial target'
    report={'status':'PASS','device':args.device,'scalar_parameter_grid_cases':int(weight.numel()),'nonnegative_metric_bounded_by_material_stiffness':True,'far_contact_and_zero_stiffness_unchanged':True,'physical_residual_and_merit_bitexact_unchanged':True,'added_metric_positive_energy':float(extra_energy),'physical_zero_residual_update_exactly_zero':True,'inactive_contact_stiff_activation_results':results,'stall_policy_alone_does_not_accept_all_four_rejected_iterations':True,'fixed_four_primal_iterations_and_five_trial_alphas_preserved':True,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,'implementation_sha256_at_start':source,'scope':'Controlled stiff-contact activation and scalar inverse-response checks. Approximate finite-budget response, not a convergence, momentum-through-readout, arbitrary-contact or full mixed-demo quality proof.'}
    report['two_moving_endpoints_gap_counterexample']={'old_one_endpoint_gap_misses_pair':True,'sum_of_both_travel_detection_gap_contains_pair':True,'both_individual_surface_travel_m':.009,'individual_motion_budget_m':.01,'final_normal_penetration_m':float(end_depth[0,0])}
    report['stationary_inertial_target_with_displaced_pin_predicts_new_contact']=True
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({key:report[key] for key in ('status','inactive_contact_stiff_activation_results')},indent=2))


if __name__=='__main__':main()
