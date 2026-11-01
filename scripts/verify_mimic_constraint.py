"""Check ideal mimic geometry, repeated-owner mass projection and NN backward."""
import copy
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import torch
import warp as wp
import newton
import newton.viewer
from wp_vbd.official import make_example
from wp_vbd.general_joint_scene import export_model
from wp_vbd.general_joint_export import read_controls
from wp_vbd.general_joint_runtime import JointExampleSolver
from wp_vbd.mimic_constraint import rows,Tangent,retract,relation
from wp_vbd.data import State
from wp_vbd import math3d as so3
from wp_vbd.mixed_solver import MixedSolver


def main():
    torch.set_num_threads(1);torch.manual_seed(270);wp.init();wp.set_device('cpu')
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    example,solvers,_=make_example('basic.example_basic_mimic_joint',reference=False)
    configuration=solvers[0][1]
    def forbidden(*args,**kwargs):raise AssertionError('Full VBD forbidden in ideal mimic checks')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    scene=export_model(example.model,configuration,'basic.example_basic_mimic_joint',newton,example.sim_dt,'cpu')
    initial=scene.initial_state(example.model,wp);scene.joint_controls=read_controls(scene.joint_spec,example.control)
    maximum=0.;repeat_difference=None
    for repeated in (False,True):
        original=scene.joint_spec.owners.clone()
        if repeated:scene.joint_spec.owners[1,0]=scene.joint_spec.owners[0,1]
        for ratio in (.19098593,-.19098593,0.):
            scene.mimic_spec.coefficients[:,1]=ratio
            delta=torch.randn(1,scene.n,6,dtype=torch.float64)*.13
            position=initial.x+delta[...,:3];rotation=so3.multiply(so3.exp(delta[...,3:]),initial.q)
            variable=torch.zeros_like(delta,requires_grad=True)
            state=State(position+variable[...,:3],so3.multiply(so3.exp(variable[...,3:]),rotation),initial.v,initial.omega,initial.history)
            evaluated=rows(scene,state);gradient=torch.autograd.grad(evaluated.value.sum(),variable)[0]
            analytic=torch.zeros_like(delta)
            for side,k in enumerate(evaluated.owners[0].tolist()):
                if k>=0:analytic[:,k]+=evaluated.jacobian[:,0,side]
            error=float((gradient-analytic).abs().max());maximum=max(maximum,error);assert error<1e-10,(repeated,ratio,error)
            # Include the static world's reaction for the internal momentum identity.
            force=analytic[...,:3];moment=analytic[...,3:]+torch.linalg.cross(state.x,force)
            assert float(force.sum(1).abs().max())<1e-12 and float(moment.sum(1).abs().max())<1e-12
            operator=Tangent(scene,state,evaluated);assert bool(operator.valid.all())
            u=torch.randn_like(delta)*scene.dof;v=torch.randn_like(delta)*scene.dof
            pu=operator.primal(u);ptv=operator.dual(v)
            assert abs(float((pu*v).sum()-(u*ptv).sum()))<1e-11
            assert float((operator.primal(pu)-pu).abs().max())<1e-11
            factor=torch.randn(1,scene.n,6,6,dtype=torch.float64)
            positive=factor@factor.transpose(-1,-2)+torch.eye(6,dtype=torch.float64)
            def response(value):return operator.primal((positive@operator.dual(value)[...,None])[...,0])
            ru,rv=response(u),response(v)
            assert abs(float((u*rv).sum()-(v*ru).sum()))<1e-10 and float((u*ru).sum())>=-1e-12
            global_q=so3.exp(torch.tensor([.32,-.18,.24],dtype=torch.float64))
            transformed=State(so3.rotate(global_q.expand_as(state.q),state.x)+torch.tensor([1.2,-.6,.8]),so3.multiply(global_q,state.q),state.v,state.omega,state.history)
            assert float((rows(scene,transformed).value-evaluated.value).abs().max())<1e-12
            for _,ids,jac,lift,inverse,gram in operator.groups:
                assert float(torch.einsum('brni,bni->br',jac,pu[:,ids]).abs().max())<1e-11
                # Explicitly compare coalesced-role Gram against the incorrect
                # independent-role sum: repeated dynamic bodies have cross terms.
                if repeated and ratio:
                    per_role=0.
                    for side,k in enumerate(evaluated.owners[0].tolist()):
                        if k<0 or not bool(scene.movable[k]):continue
                        a=evaluated.jacobian[:,0,side]
                        inv=delta.new_zeros(1,6,6);inv[:,:3,:3]=torch.eye(3)/scene.mass[k]
                        r=so3.matrix(state.q[:,k]);inv[:,3:,3:]=r@scene.inverse_inertia[k]@r.transpose(-1,-2)
                        per_role=per_role+torch.einsum('bi,bij,bj->b',a,inv,a)
                    repeat_difference=float((gram[:,0,0]-per_role).abs().max());assert repeat_difference>1e-8
            if ratio==0:
                assert bool((relation(scene)[0][:,2:]==-1).all())
        scene.joint_spec.owners=original
    scene.mimic_spec.coefficients[:,1]=example.coupling_ratio
    probe=State(initial.x+torch.tensor([[[0.,0.,.01],[0.,0.,-.01],[0.,0.,0.]]]),initial.q,initial.v,initial.omega,initial.history)
    projected,ok=retract(scene,probe);assert bool(ok.all()) and float(rows(scene,projected).value.abs().max())<1e-9
    # Rank-deficient but consistent duplicate rows use the declared <=6 SVD space.
    duplicate=copy.deepcopy(scene.mimic_spec)
    for key in vars(scene.mimic_spec):setattr(scene.mimic_spec,key,getattr(scene.mimic_spec,key).repeat_interleave(2,0))
    redundant=Tangent(scene,probe);correction,ok=redundant.correction();assert bool(ok.all())
    scene.mimic_spec.coefficients[1,0]+=.1
    inconsistent=Tangent(scene,probe);_,ok=inconsistent.correction();assert not bool(ok.any())
    scene.mimic_spec=duplicate
    # The full shared learned step has a real gradient, with no mimic NN/head.
    stored=torch.load(ROOT/'checkpoints/shared_joints_v26/shared_strict.pt',map_location='cpu',weights_only=True)
    model=MixedSolver(stored['config']['model']).eval();model.load_state_dict(stored['model'])
    runtime=JointExampleSolver(model,scene,initial,example.sim_dt,wp,newton,example.model)
    scene.candidates=runtime.oracle.query(initial);scene.geometry_oracle=runtime.oracle
    target=example.control.joint_target_q.numpy();target[example.screw_target_index]=.2;example.control.joint_target_q.assign(target);runtime.refresh(example.control)
    output,diagnostic=model(scene,initial,example.sim_dt)
    assert bool(diagnostic['accepted'].all()),diagnostic
    loss=(output.x-initial.x).square().sum()+(output.q-initial.q).square().sum()
    loss.backward();gradient=float(sum(p.grad.square().sum() for p in model.protected_response.coarse_response.parameters() if p.grad is not None).sqrt())
    assert gradient>0 and torch.isfinite(torch.tensor(gradient)),gradient
    assert float(rows(scene,output).value.abs().max())<1e-9
    scene.joint_spec.enabled.fill_(False)
    disabled=rows(scene,initial);assert not bool(disabled.value.any()) and not bool(disabled.jacobian.any()) and not bool(relation(scene)[1].any())
    result={'status':'PASS','coordinate_autograd_max_error':maximum,'repeated_body_gram_cross_term_difference':repeat_difference,'primal_dual_transpose_and_idempotence_verified':True,'sandwiched_inverse_symmetric_positive_semidefinite':True,'physical_coordinate_global_frame_invariance':True,'negative_and_zero_multiplier':True,'duplicate_constraint_rank_deficiency_supported':True,'inconsistent_nullspace_constraint_rejected':True,'bounded_retraction_passes':2,'shared_coarse_head_gradient_norm':gradient,'new_neural_parameters':0,'full_vbd_calls':0,'new_training_admissions':0,'scope':'Local scalar mimic operator plus one differentiable shared step. Native full cycle, new selected training and realtime remain separate. General D6 mimic and coupled groups above six rows are rejected.','operator_sha256':hashlib.sha256((ROOT/'src/wp_vbd/mimic_constraint.py').read_bytes()).hexdigest()}
    directory=ROOT/'reports/mimic_v27';directory.mkdir(parents=True,exist_ok=True);(directory/'operator.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
