"""Compare partial-DOF segmented coarse/vector response with its sparse baseline."""
import argparse
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',default='cpu');parser.add_argument('--report',type=Path,required=True);parser.add_argument('--indices',type=int,nargs='+',default=[160,600,900,1200]);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd.mixed_contact_data import load_reference,apply_pin_input,query
    from wp_vbd import mixed_contact_system as physics
    from wp_vbd.mixed_contact_scene import export_model
    from wp_vbd.mixed_contact_runtime import MixedContactExampleSolver
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.protected_response import ProtectedCoarse
    from wp_vbd.component_batch import ComponentLayout,BatchedRigidCoarse
    from wp_vbd.mixed_metric import MetricTerm
    from wp_vbd.rigid_contact_system import ContactMetric
    torch.set_num_threads(1);torch.manual_seed(3401);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')}
    data=ROOT/'.local/mixed_contact_v33/soft_rigid_authored.npz';scene,states=load_reference(data,wp,newton,args.device)
    configuration={name:value.default for name,value in inspect.signature(newton.solvers.SolverVBD).parameters.items() if name not in ('model','collision_pipeline')};configuration['particle_enable_self_contact']=False
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in partial-DOF component verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    checkpoint=ROOT/'checkpoints/shared_mixed_contact_v33/shared_strict.pt';stored=torch.load(checkpoint,weights_only=True,map_location=args.device)
    slow=MixedSolver(stored['config']['model']).to(args.device).eval();slow.load_state_dict(stored['model'])
    cfg=copy.deepcopy(stored['config']['model']);cfg['mixed_component_batch']=True
    fast=MixedSolver(cfg).to(args.device).eval();fast.load_state_dict(stored['model'])
    for model in (slow,fast):
        for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.coarse_response.'))
    results=[]
    for index in args.indices:
        start=apply_pin_input(scene,select(states,slice(index,index+1)),states,index);query(scene,start,wp)
        scene.use_exact_inertia=True;tx,tq=predictor(scene,start,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
        context=physics.begin(scene,start,scene.candidates,scene.metadata['dt']);residual,metric,rows=physics.system(scene,start,start,tx,tq,context)
        scene.update_graph(context.contacts.owners,rows['active'][0])
        scene.component_batch=False;scene.fast_rigid_contact=False
        reference=ProtectedCoarse(scene,metric,physics.coarse(scene,start).blocks)
        scene.component_batch=True
        packed=BatchedRigidCoarse(scene,metric,physics.coarse(scene,start).blocks)
        assert packed.packed and bool(reference.valid.all()&packed.valid.all()),index
        probe=torch.randn(1,scene.n,6,2,device=args.device,dtype=torch.float64)
        a=reference(probe);b=packed(probe)
        operator_error=float((a-b).norm()/a.norm().clamp_min(1e-30));assert operator_error<1e-9,(index,operator_error)
        outputs=[];timings=[]
        with torch.no_grad():
            for model in (slow,fast):
                query(scene,start,wp)
                if args.device.startswith('cuda'):torch.cuda.synchronize()
                begin=time.perf_counter();result,diagnostic=model(scene,start,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
                if args.device.startswith('cuda'):torch.cuda.synchronize()
                timings.append(time.perf_counter()-begin);assert bool(diagnostic['accepted'].all()),(index,diagnostic['iterations'])
                outputs.append(result)
        differences={name:float((getattr(outputs[0],name)-getattr(outputs[1],name)).abs().max())*(scene.metadata['dt'] if name in ('v','omega') else 1.) for name in ('x','q','v','omega')}
        assert max(differences.values())<3e-6,(index,differences)
        assert all(torch.equal(value,outputs[1].history[name]) for name,value in outputs[0].history.items())
        results.append({'index':index,'coarse_operator_relative_error':operator_error,'scaled_state_max_differences':differences,'snapshot_full_step_seconds_slow_fast':timings,'packed_six_column_factor_used':True})
        print(json.dumps(results[-1]),flush=True)
    # A genuine two-step supervised loss checks gradients as well as values.
    gradients=[];losses=[];index=600
    for model in (slow,fast):
        model.zero_grad(set_to_none=True);current=select(states,slice(index,index+1));objective=current.x.new_zeros(())
        for offset in range(2):
            current=apply_pin_input(scene,current,states,index+offset);query(scene,current,wp)
            current,diagnostic=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index+offset,index+offset+1)))
            assert bool(diagnostic['accepted'].all());objective=objective+loss(scene,current,select(states,slice(index+offset+1,index+offset+2)))/2
        objective.backward();vector=torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad and p.grad is not None]).double()
        assert bool(torch.isfinite(vector).all()) and float(vector.norm())>0;gradients.append(vector);losses.append(float(objective.detach()))
    gradient_relative_error=float((gradients[0]-gradients[1]).norm()/gradients[0].norm());assert gradient_relative_error<3e-3,gradient_relative_error
    # A three-DOF singleton cannot be treated as a complete six-DOF inverse.
    builder=newton.ModelBuilder(gravity=(0.,0.,0.));builder.add_particle(wp.vec3(4.,0.,4.),wp.vec3(0.),1.,radius=.01)
    body=builder.add_link(xform=wp.transform((0.,0.,1.),wp.quat_identity()));builder.add_shape_box(body,hx=.1,hy=.1,hz=.1)
    free=builder.add_joint_free(body);builder.add_articulation([free]);builder.color();asset=builder.finalize()
    fixture=export_model(asset,configuration,'research.partial_dof_singleton',newton,.002,args.device)
    runtime=MixedContactExampleSolver(fast,fixture,.002,wp,newton,asset);start=runtime.read(asset.state());fixture.geometry_oracle=runtime.oracle;fixture.candidates=runtime.oracle.query(start);fixture.candidate_kind=fixture.candidates.relation_kind
    ctx=physics.begin(fixture,start,fixture.candidates,.002);fixture.use_exact_inertia=True;tx,tq=predictor(fixture,start,.002);_,metric,rows=physics.system(fixture,start,start,tx,tq,ctx);fixture.update_graph(ctx.contacts.owners,rows['active'][0])
    fixture.component_batch=True;coarse=BatchedRigidCoarse(fixture,metric,physics.coarse(fixture,start).blocks)
    assert not coarse.packed and coarse.fallback is not None and bool(coarse.valid.all())
    ranks=[int(rank[0]) for rank in coarse.ranks];assert 3 in ranks and 6 in ranks,ranks
    probe=start.x.new_ones(1,fixture.n,6);assert not bool(coarse(probe)[0,0,3:].any())
    original=fixture.dof;wrong=original.clone();wrong[0,3:]=True;fixture.dof=wrong
    try:
        try:ComponentLayout(fixture)
        except ValueError:pass
        else:raise AssertionError('Unphysical particle rotational DOFs accepted')
    finally:fixture.dof=original
    # A stale grouping cannot hide a nonzero mixed particle/body cross term.
    jac=start.x.new_zeros(1,1,1,2,6);jac[...,0,0]=1.;jac[...,1,0]=-1.
    bad_metric=ContactMetric(metric.local,[MetricTerm(torch.tensor([[0,1]],device=args.device),jac,start.x.new_ones(1,1,1))],fixture.dof)
    invalid=BatchedRigidCoarse(fixture,bad_metric,physics.coarse(fixture,start).blocks);assert not bool(invalid.valid.all())
    # Inverse mass cannot grant ownership of kinematic or proxy bodies.
    original_flags=asset.body_flags.numpy().copy();rejected_flags=[]
    try:
        for flag in (0,int(newton.BodyFlags.KINEMATIC),int(newton.BodyFlags.DYNAMIC)|int(newton.BodyFlags.PROXY),int(newton.BodyFlags.KINEMATIC)|int(newton.BodyFlags.PROXY),int(newton.BodyFlags.ALL)):
            asset.body_flags.assign(np.full_like(original_flags,flag))
            try:export_model(asset,configuration,'research.invalid_body_owner',newton,.002,args.device)
            except ValueError:rejected_flags.append(flag)
            else:raise AssertionError('Non-owned body flag admitted: '+str(flag))
    finally:asset.body_flags.assign(original_flags)
    report={'status':'PASS','device':args.device,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'results':results,'two_step_losses_slow_fast':losses,'head_gradient_norms':[float(g.norm()) for g in gradients],'gradient_relative_error':gradient_relative_error,'partial_singleton_sparse_rank_fallback':ranks,'particle_rotational_DOF_error_rejected':True,'stale_mixed_component_metric_rejected':True,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,'implementation_sha256_at_start':source,'scope':'Same 21-demo neural weights, physical rows, fixed K and six-column spaces; partial DOFs and component coefficients remain separate. Snapshot timings include eager Torch physics but exclude query/render and are not a realtime or full native quality claim.'}
    report['prescribed_proxy_and_invalid_stored_flags_rejected']=rejected_flags
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
