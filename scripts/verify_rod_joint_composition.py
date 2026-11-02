"""Check the full authored slide asset's unified rod/joint/contact operator."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--contact-structural-support',action='store_true')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd import math3d as so3,rod_joint_system as physics
    from wp_vbd.data import State
    from wp_vbd.official import make_example
    from wp_vbd.rod_joint_scene import export_model
    from wp_vbd.rigid_contact_runtime import CollisionOracle
    from wp_vbd.rigid_contact_memory import authored_policy
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.protected_response import ProtectedCoarse,metric_action
    torch.set_num_threads(1);torch.manual_seed(143);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    original=newton.solvers.SolverVBD.__init__
    calls={'construct':0,'step':0}
    @functools.wraps(original)
    def forbidden_init(*unused,**kwargs):
        calls['construct']+=1;raise AssertionError('Complete VBD construction forbidden')
    def forbidden_step(*unused,**kwargs):
        calls['step']+=1;raise AssertionError('Complete VBD step forbidden')
    newton.solvers.SolverVBD.__init__=forbidden_init;newton.solvers.SolverVBD.step=forbidden_step
    demo='cable.example_cable_cross_slide_table'
    example,solvers,_=make_example(demo,reference=False,preserve_defaults=True)
    assert len(solvers)==1
    model=example.model;configuration=solvers[0][1]
    names=('body_mass','body_inv_mass','body_inertia','body_inv_inertia','body_flags','body_com',
           'joint_type','joint_target_ke','joint_target_kd','joint_limit_ke','joint_limit_kd')
    native={key:getattr(model,key).numpy().copy() for key in names}
    scene=export_model(model,configuration,demo,newton,example.sim_dt,'cpu',contact_policy=authored_policy(example))
    scene.contact_structural_support=args.contact_structural_support
    assert all(np.array_equal(getattr(model,key).numpy(),value) for key,value in native.items())
    prescribed=scene.prescribed_ids
    assert len(prescribed)>0 and bool((scene.mass[prescribed]>0).all())
    assert not bool(scene.dof[prescribed].any()) and not bool(scene.inverse_inertia[prescribed].any())
    assert not bool(scene.rod.rod_inverse_mass[prescribed].any()) and not bool(scene.rod.rod_inverse_inertia[prescribed].any())
    start=scene.initial_state(model,wp)
    oracle=CollisionOracle(model,scene,wp,newton);scene.geometry_oracle=oracle
    scene.candidates=oracle.query(start);scene.use_exact_inertia=True;scene.component_batch=False;scene.fast_rigid_contact=False
    scene.rod_force_ports=True;scene.rod_prescribed_inputs=True
    context=physics.begin(scene,start,scene.candidates,example.sim_dt);tx,tq=predictor(scene,start,example.sim_dt)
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
    for ids,enabled in [(scene.rod.joints,(scene.rod.joint_stiffness+scene.rod.rod_damping).sum(-1)>0),
                        (scene.joint_spec.owners,scene.joint_potential().reshape(3,-1).any(0))]:
        for pair in ids[enabled].tolist():
            dynamic=[i for i in pair if scene.movable[i]]
            assert len({int(scene.interaction_id[i]) for i in dynamic})<=1
    a=torch.randn(1,scene.n,6,3,dtype=torch.float64)*scene.dof[None,:,:,None]
    b=torch.randn_like(a)*scene.dof[None,:,:,None];ha,hb=metric(a),metric(b)
    symmetry=float(((a*hb).sum()-(b*ha).sum()).abs()/max(1.,float(a.norm()*hb.norm())))
    assert symmetry<1e-12 and float((a*ha).sum())>0
    coarse=ProtectedCoarse(scene,metric,physics.coarse(scene,current).blocks)
    assert bool(coarse.valid.all());gram_error=0.
    for ids,q in coarse.groups:
        if not q.shape[-1]:continue
        full=q.new_zeros(1,scene.n,6,q.shape[-1]).index_copy(1,ids,q)
        gram=torch.einsum('bnip,bniq->bpq',q,metric_action(metric,full)[:,ids])
        expected=torch.diag_embed((q.square().sum((1,2))>0).to(q.dtype))
        gram_error=max(gram_error,float((gram-expected).abs().max()))
    assert gram_error<1e-8,gram_error
    assert calls=={'construct':0,'step':0}
    result={'status':'AUTHORED_ROD_FINITE_JOINT_COMPOSITION_CPU_PASS','demo':demo,
        'newton_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip(),
        'body_count':model.body_count,'rod_rows':len(scene.rod.joints),'finite_joint_rows':len(scene.joint_spec.owners),
        'finite_source_joint_ids':scene.joint_spec.source_joint_ids.tolist(),
        'joint_types':{newton.JointType(int(k)).name:int(v) for k,v in zip(*np.unique(model.joint_type.numpy(),return_counts=True))},
        'prescribed_positive_mass_bodies':prescribed.tolist(),'native_asset_arrays_unchanged':True,
        'effective_prescribed_response_zero':True,'authored_nonfree_joint_partition_complete_disjoint':True,
        'complete_merit_gradient_max_error':error,'residual_scale':scale,'one_inertia_only':True,
        'matrix_free_metric_symmetry_relative_error':symmetry,'positive_metric_probe':float((a*ha).sum()),
        'protected_metric_orthonormality_max_error':gram_error,
        'relation_feature_shape':list(features.shape),'relation_kinds':sorted(torch.unique(scene.layout.relation_kind).tolist()),
        'actual_loaded_rows':physics.diagnostics(scene,frozen),
        'matching_policy':scene.metadata['contact_matching_policy'],'history_keys':sorted(start.history),
        'contact_structural_support':args.contact_structural_support,
        'full_vbd_calls':calls,'new_optimizer_updates':0,'new_training_admissions':0,
        'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Full authored115-body asset, all rod and finite joint rows and original prescribed ownership. Independent merit derivative and complete shared metric/graph checks. No native trajectory, neural gradient, training, controller tracking or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2))


if __name__=='__main__':main()
