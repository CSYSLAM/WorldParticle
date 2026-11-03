"""Check the real five-family asset, one shared metric and transactional history."""
import argparse
import functools
import hashlib
import inspect
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--neural',action='store_true')
    parser.add_argument('--native',action='store_true')
    parser.add_argument('--refresh-self-geometry',action='store_true')
    parser.add_argument('--elastic-rod-current-geometry',action='store_true')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    from wp_vbd import math3d as so3,elastic_rod_system as physics
    from wp_vbd.data import State
    from wp_vbd.elastic_rod_demo import build_asset
    from wp_vbd.elastic_rod_scene import export_model
    from wp_vbd.elastic_rod_runtime import ElasticRodExampleSolver
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.protected_response import ProtectedCoarse,metric_action
    torch.set_num_threads(1);torch.manual_seed(222);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    configuration={k:v.default for k,v in inspect.signature(newton.solvers.SolverVBD).parameters.items()
                   if k not in ('model','collision_pipeline')}
    configuration.update(particle_enable_self_contact=True,particle_self_contact_margin=.05,
                         particle_self_contact_gap=.02)
    original=newton.solvers.SolverVBD.__init__;calls={'construct':0,'step':0}
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('No complete VBD in composition checks')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('No complete VBD step in composition checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    asset,description=build_asset(newton,wp)
    checkpoint=ROOT/'checkpoints/shared_normal_648_v161/shared_step_000832.pt'
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    network=MixedSolver({**stored['config']['model'],'elastic_rod_self_contact':True,
                         'self_contact_refresh_geometry':args.refresh_self_geometry,
                         'elastic_rod_refresh_self_geometry':args.elastic_rod_current_geometry or args.refresh_self_geometry}).eval()
    network.load_state_dict(stored['model'])
    dt=.001;scene=export_model(asset,configuration,'research.native_five_families',newton,dt,
                               motion_budget=.01,full_surface=True)
    from wp_vbd.rod_adapter import export_model as legacy_rod_export
    from wp_vbd.self_contact_scene import export_model as legacy_self_export
    for exporter,kwargs in [(legacy_rod_export,{}),(legacy_self_export,{'motion_budget':.01})]:
        try:exporter(asset,configuration,'research.native_five_families',newton,dt,**kwargs)
        except ValueError:pass
        else:raise AssertionError('A legacy adapter silently admitted incomplete mixed physics')
    native=asset.state();runtime=ElasticRodExampleSolver(network,scene,dt,wp,newton,asset,native)
    start=runtime.read(native);scene.geometry_oracle=runtime.oracle
    scene.candidates=runtime.oracle.query(start);scene.candidate_kind=scene.candidates.relation_kind
    network.config['elastic_rod_self_contact']=False
    try:network(scene,start,dt)
    except ValueError:pass
    else:raise AssertionError('Composition ran without its explicit model flag')
    finally:network.config['elastic_rod_self_contact']=True
    scene.use_exact_inertia=True;scene.component_batch=False;scene.fast_rigid_contact=False
    scene.rod_force_ports=True;scene.rod_gravity_ports=True;scene.contact_structural_support=True
    scene.predictive_contact_metric=True
    from wp_vbd.self_contact_refresh import enabled as refresh_self_geometry
    scene.self_contact_refresh_geometry=refresh_self_geometry(network.config,scene.metadata.get('contract'))
    assert scene.n==asset.particle_count+asset.body_count+1 and len(scene.joints)==0
    assert set(torch.unique(scene.kind).tolist())=={0,1,2,3}
    assert len(scene.joint_spec.owners)==1 and len(scene.rod.joints)>0
    context=physics.begin(scene,start,scene.candidates,dt);tx,tq=predictor(scene,start,dt)
    delta=torch.randn(1,scene.n,6,dtype=torch.float64)*1e-6*scene.dof
    current=State(start.x+delta[...,:3],so3.multiply(so3.exp(delta[...,3:]),start.q),start.v,start.omega,start.history)
    residual,metric,frozen=physics.system(scene,current,start,tx,tq,context)
    assert bool(frozen['valid'].all())
    scene.update_graph(scene.candidates.owners,frozen['active'][0])
    increment=torch.zeros_like(delta,requires_grad=True);applied=increment*scene.dof
    trial=State(current.x+applied[...,:3],so3.multiply(so3.exp(applied[...,3:]),current.q),current.v,current.omega,current.history)
    derivative,=torch.autograd.grad(physics.merit(scene,trial,start,tx,tq,context,frozen).sum(),increment)
    error=float((derivative-residual).abs().max());scale=max(1.,float(residual.abs().max()))
    assert error<1e-8*scale,(error,scale)
    features=physics.relation_features(scene,current,start,context,frozen,torch.ones_like(start.x[...,0]))
    assert features.shape==(1,len(scene.layout.relation_kind),32) and bool(torch.isfinite(features).all())
    assert bool((scene.layout.relation_kind[-len(scene.rod.joints):]==4).all())
    a=torch.randn(1,scene.n,6,3,dtype=torch.float64)*scene.dof[None,:,:,None]
    b=torch.randn_like(a)*scene.dof[None,:,:,None];ha,hb=metric(a),metric(b)
    symmetry=float(((a*hb).sum()-(b*ha).sum()).abs()/max(1.,float(a.norm()*hb.norm())))
    assert symmetry<1e-12 and float((a*ha).sum())>0
    coarse=ProtectedCoarse(scene,metric,physics.coarse(scene,current).blocks,maximum_columns=18)
    assert bool(coarse.valid.all());gram_error=0.
    for ids,q in coarse.groups:
        if not q.shape[-1]:continue
        full=q.new_zeros(1,scene.n,6,q.shape[-1]).index_copy(1,ids,q)
        gram=torch.einsum('bnip,bniq->bpq',q,metric_action(metric,full)[:,ids])
        expected=torch.diag_embed((q.square().sum((1,2))>0).to(q.dtype))
        gram_error=max(gram_error,float((gram-expected).abs().max()))
    assert gram_error<1e-8,gram_error
    before={k:v.clone() for k,v in start.history.items()}
    physics.update_internal(scene,current,context,frozen)
    rejected=physics.finish(scene,start,current,context,torch.tensor([False]))
    assert all(torch.equal(v,rejected.history[k]) for k,v in before.items())
    accepted=physics.finish(scene,start,current,context,torch.tensor([True]))
    physics.validate_history(scene,accepted)
    assert torch.equal(accepted.history['rod_previous_x'],current.x)
    assert all(torch.equal(v,start.history[k]) for k,v in before.items())
    bad=State(accepted.x,accepted.q,accepted.v,accepted.omega,{**accepted.history})
    bad.history['pin_x_prev']=bad.history['pin_x_prev']+.001
    try:physics.validate_history(scene,bad)
    except ValueError:pass
    else:raise AssertionError('Mismatched accepted histories were admitted')
    loaded_rows=physics.diagnostics(scene,frozen)
    ports=scene.candidates.soft.ports
    participating=(ports.owners>=0)&(ports.weights>0).any(1)
    node_kind=scene.kind[ports.ids]
    cable_contact=((node_kind==3)&participating).any(-1)
    loaded_rows['active_cable_contact_rows_by_particle_kind']={str(kind):int((
        frozen['soft_rows']['active']&cable_contact[None]&
        ((node_kind==kind)&participating).any(-1)[None]).sum()) for kind in (0,1)}
    assert all(value>0 for value in loaded_rows['active_cable_contact_rows_by_particle_kind'].values()),loaded_rows
    neural=None
    if args.neural:
        current=start;hops=[]
        for hop in range(2):
            if hop:
                scene.candidates=runtime.oracle.query(current);scene.candidate_kind=scene.candidates.relation_kind
            predicted,diagnostic=network(scene,current,dt)
            assert bool(diagnostic['accepted'].all()),diagnostic['iterations']
            hops.append({k:diagnostic[k] for k in ('active_self_rows_by_kind','active_soft_cloth_self_rows','rod_rows_with_nonzero_wrench')})
            current=predicted
        objective=((current.x-start.x)/scene.length).square().sum()+so3.log(so3.multiply(current.q,so3.conjugate(start.q))).square().sum()
        objective.backward()
        gradients={name:p.grad for name,p in network.named_parameters() if p.requires_grad and p.grad is not None}
        assert gradients and all(bool(torch.isfinite(v).all()) for v in gradients.values())
        total=sum(float(v.norm()) for v in gradients.values());assert total>0
        from wp_vbd.self_contact_learning import EMBEDDING
        typed={str(k):float(gradients[EMBEDDING][k].norm()) for k in (0,1,2,3,4,7,8,9,10,11,12)}
        assert all(typed[str(k)]>0 for k in (0,1,4,8,9,10)),typed
        neural={'two_hops':hops,'gradient_tensor_count':len(gradients),'gradient_norm_sum':total,
                'parameter_elements_with_grad':sum(p.numel() for p in network.parameters() if p.grad is not None),
                'relation_embedding_gradient_norms':typed,
                'all_weights_unchanged':all(torch.equal(v,network.state_dict()[k]) for k,v in stored['model'].items())}
        assert neural['all_weights_unchanged']
    lifecycle=None
    if args.native:
        names=('particle_q','particle_qd','body_q','body_qd')
        def snapshot(native):return {k:getattr(native,k).numpy().copy() for k in names}
        def restore(values):
            native=asset.state()
            for k,v in values.items():getattr(native,k).assign(v)
            return native
        def create(native,history=None):
            other=export_model(asset,configuration,'research.native_five_families',newton,dt,
                               motion_budget=.01,full_surface=True)
            result=ElasticRodExampleSolver(network,other,dt,wp,newton,asset,native)
            if history is not None:result.history={k:v.clone() for k,v in history.items()}
            return result
        def advance(runtime,native,count):
            output=asset.state()
            for _ in range(count):
                native.clear_forces();runtime.step(native,output,asset.control(),None,dt)
                native,output=output,native
            return native
        runtime=create(asset.state());mid=advance(runtime,asset.state(),2)
        saved=snapshot(mid);history={k:v.clone() for k,v in runtime.history.items()}
        final=advance(runtime,restore(saved),2)
        restarted=create(restore(saved),history);again=advance(restarted,restore(saved),2)
        assert all(np.array_equal(v,snapshot(again)[k]) for k,v in snapshot(final).items())
        assert all(torch.equal(v,restarted.history[k]) for k,v in runtime.history.items())
        output=asset.state();before=snapshot(output);incoming=snapshot(again)
        history={k:v.clone() for k,v in restarted.history.items()};steps=restarted.steps
        force=np.zeros_like(incoming['particle_q']);force[scene.movable[:asset.particle_count].numpy(),0]=1e8
        again.particle_f.assign(force)
        try:restarted.step(again,output,asset.control(),None,dt)
        except RuntimeError:pass
        else:raise AssertionError('Out-of-envelope force advanced the mixed native state')
        assert restarted.steps==steps
        assert all(np.array_equal(v,snapshot(output)[k]) for k,v in before.items())
        assert all(np.array_equal(v,snapshot(again)[k]) for k,v in incoming.items())
        assert all(torch.equal(v,restarted.history[k]) for k,v in history.items())
        lifecycle={'uninterrupted_native_steps':runtime.steps,'restart_steps':restarted.steps,
                   'native_poses_velocities_and_history_restart_bitexact':True,
                   'excessive_force_rejects_without_changing_input_output_history_or_steps':True}
    result={'status':'NATIVE_FIVE_FAMILY_OPERATOR_CPU_PASS','asset':description,
        'self_contact_refresh_geometry':scene.self_contact_refresh_geometry,
        'particle_count':asset.particle_count,'body_count':asset.body_count,'rod_rows':len(scene.rod.joints),
        'finite_joint_rows':len(scene.joint_spec.owners),'tet_count':len(scene.tets),
        'node_counts_by_kind':{str(k):int((scene.kind==k).sum()) for k in (0,1,2,3)},
        'one_world_slot':True,'duplicate_legacy_joint_rows':len(scene.joints),
        'complete_merit_gradient_max_error':error,'residual_scale':scale,
        'metric_symmetry_relative_error':symmetry,'positive_metric_probe':float((a*ha).sum()),
        'protected_metric_orthonormality_max_error':gram_error,'relation_feature_shape':list(features.shape),
        'relation_kinds':sorted(torch.unique(scene.layout.relation_kind).tolist()),
        'actual_loaded_rows':loaded_rows,'neural':neural,'native_lifecycle':lifecycle,
        'accepted_shared_history_valid':True,'rejected_history_unchanged':True,
        'mismatched_history_refused':True,'input_history_unchanged':True,
        'legacy_adapters_still_refuse_incomplete_composition':True,'composition_requires_explicit_model_flag':True,
        'full_vbd_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'module_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Actual authored small mixed asset and complete operator. Neural two-hop/backward only when explicitly recorded. No training coverage, complete trajectory, independent GPU result or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='module_sha256'},indent=2))


if __name__=='__main__':main()
