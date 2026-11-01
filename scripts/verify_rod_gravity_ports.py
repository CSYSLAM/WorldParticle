"""Audit gravity-moment fields on the authored branched, re-rooted rod tree."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.rod_contact_data import load_reference,query
    from wp_vbd.rod_gravity_ports import profile,subtree_sum
    from wp_vbd.rod_material_ports import fields
    from wp_vbd.rod_rows import RodContext,automatic_rho
    from wp_vbd import rod_contact_system as physics,math3d as so3
    from wp_vbd.data import State
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,loss
    from wp_vbd.rigid_contact_solver import predictor
    from wp_vbd.protected_response import ProtectedCoarse,metric_action
    torch.set_num_threads(1);torch.manual_seed(55);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    scene,states=load_reference(ROOT/'.local/rod_branch_v43/y_junction_authored.npz',wp,newton,'cpu')
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden in gravity field verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    random=torch.randn(2,scene.n,6,dtype=torch.float64);expected=random.clone()
    for row in reversed(scene.rod_integration_order):
        expected[:,scene.rod_integration_parent[row]]+=expected[:,scene.rod_integration_child[row]]
    actual=subtree_sum(scene,random);sum_error=float((actual-expected).abs().max())
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    start=select(states,slice(0,1));spec=scene.rod;dt=scene.metadata['dt'];c=physics.strain(scene,start)
    rho=automatic_rho(spec.joint_stiffness,spec.rod_inverse_mass[spec.joints],spec.rod_inverse_inertia[spec.joints],dt)
    z=torch.zeros_like(c[...,3:]);ctx=RodContext(spec.joint_stiffness,rho,torch.zeros_like(c),c,c,spec.rod_damping,z,z,dt,0.,True)
    def rows(state):return physics.material_rows(scene,state,SimpleNamespace(rod=ctx))
    with torch.no_grad():
        row=rows(start);weight=ctx.terms(row['coordinates'])[1]
        load,valid=profile(scene,start,row['jacobian'],weight);assert bool(valid.all())
        basis,valid=fields(scene,row['jacobian'],load);assert bool(valid.all())
        shifted=State(start.x+start.x.new_tensor([[[2.,-3.,4.]]]),start.q,start.v,start.omega,start.history)
        other,_=profile(scene,shifted,rows(shifted)['jacobian'],weight)
        translation_error=float((other-load).abs().max());torch.testing.assert_close(other,load,rtol=1e-10,atol=1e-12)
        rotation=so3.exp(start.x.new_tensor([[[.3,-.2,.1]]]))
        rotated=State(so3.rotate(rotation,start.x),so3.multiply(rotation,start.q),start.v,start.omega,start.history)
        original_g=scene.gravity.clone();scene.gravity=so3.rotate(rotation[0,0],original_g)
        rr=rows(rotated);other,_=profile(scene,rotated,rr['jacobian'],weight)
        rbasis,valid=fields(scene,rr['jacobian'],other);assert bool(valid.all())
        rotation_error=float((other-load).abs().max());torch.testing.assert_close(other,load,rtol=1e-9,atol=1e-12)
        expected_basis=torch.cat((so3.rotate(rotation[...,None,:],basis[...,:3,:].transpose(-1,-2)),so3.rotate(rotation[...,None,:],basis[...,3:,:].transpose(-1,-2))),-1).transpose(-1,-2)
        covariance_error=float((rbasis-expected_basis).abs().max());torch.testing.assert_close(rbasis,expected_basis,rtol=1e-8,atol=1e-10)
        scene.gravity=original_g
        scene.rod_force_ports=True;scene.rod_gravity_ports=True;scene.rod_prescribed_inputs=True
        query(scene,start,wp);context=physics.begin(scene,start,scene.candidates,dt);tx,tq=predictor(scene,start,dt,None,None)
        _,metric,result=physics.system(scene,start,start,tx,tq,context)
        scene.update_graph(scene.candidates.owners,result['active'][0]);raw=physics.coarse(scene,start)
        coarse=ProtectedCoarse(scene,metric,raw.blocks,maximum_columns=18);assert bool(coarse.valid.all())
        orth_error=0.
        for ids,q in coarse.groups:
            if not q.shape[-1]:continue
            full=q.new_zeros(len(q),scene.n,6,q.shape[-1]).index_copy(1,ids,q)
            gram=torch.einsum('bnip,bniq->bpq',q,metric_action(metric,full)[:,ids])
            expected=torch.diag_embed((gram.diagonal(dim1=-2,dim2=-1)>.5).to(gram.dtype))
            orth_error=max(orth_error,float((gram-expected).abs().max()))
        assert orth_error<1e-8
    checkpoint=ROOT/'checkpoints/shared_rod_memory_v54/shared_strict.pt';stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    model=MixedSolver({**stored['config']['model'],'rod_gravity_material_ports':True}).eval();model.load_state_dict(stored['model'])
    for name,value in model.named_parameters():value.requires_grad_(name.startswith('protected_response.coarse_response.'))
    current=select(states,slice(160,161));objective=current.x.new_zeros(())
    for step in (160,161):
        query(scene,current,wp);current,diag=model(scene,current,dt)
        assert bool(diag['accepted'].all());objective=objective+loss(scene,current,select(states,slice(step+1,step+2)))/2
    objective.backward();gradient=torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad and p.grad is not None])
    assert bool(torch.isfinite(gradient).all()) and float(gradient.norm())>0
    result={'status':'PASS','body_count':scene.world,'rod_count':len(spec.joints),'reversed_integration_rows':int((scene.rod_integration_child_role==0).sum()),
            'parallel_subtree_vs_independent_serial_max_error':sum_error,'gravity_profile_translation_error':translation_error,
            'gravity_profile_rotation_error':rotation_error,'field_rotation_covariance_error':covariance_error,
            'eighteen_column_H_orthogonality_max_error':orth_error,'retained_ranks':[r.tolist() for r in coarse.ranks],
            'two_step_loss':float(objective.detach()),'shared_head_gradient_norm':float(gradient.norm()),
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'new_optimizer_updates':0,'new_training_admissions':0,
            'full_vbd_prediction_calls':0,'new_neural_parameters':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Experimental known-gravity load basis on the actual branch/reroot geometry; explicit total 18 columns, fixed four rounds and existing acceptance. No full native sag, other task or acceleration claim.'}
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
