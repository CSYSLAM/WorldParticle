"""Executable checks of the redesigned response algebra, independent of VBD."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

import torch
from wp_vbd.response_operator import RelationLayout, RelationResponse, point_pair_jacobian


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=parser.parse_args()
    torch.set_default_device(args.device)
    torch.manual_seed(20261030)
    torch.set_num_threads(2)
    dtype = torch.float64
    layout = RelationLayout(torch.tensor([[0,1],[1,2],[3,4],[4,5]]),torch.tensor([0,1,2,3,2,1]),torch.tensor([0,6,4,3]),torch.tensor([0,1,2,3]),torch.tensor([0,0,1,1]))
    model = RelationResponse().to(dtype).eval()
    entity = torch.randn(2,6,24,dtype=dtype)
    relation = torch.randn(2,4,32,dtype=dtype)
    residual = torch.randn(2,6,6,dtype=dtype)
    jacobian = torch.zeros(2,4,6,2,6,dtype=dtype)
    jacobian[:,:,:3] = point_pair_jacobian(torch.randn(2,4,3,dtype=dtype),torch.randn(2,4,3,dtype=dtype))
    inverse_sqrt = torch.diag_embed(.5+torch.rand(2,6,6,dtype=dtype))
    baseline = torch.diag_embed(.1+torch.rand(2,6,6,dtype=dtype))
    def apply(r=residual, e=entity, f=relation, j=jacobian, m=inverse_sqrt, b=baseline, graph=layout):
        return model(graph,r,m,b,j,e,f)
    result = apply()
    assert torch.isfinite(result).all()
    zero = apply(r=torch.zeros_like(residual))
    assert torch.count_nonzero(zero) == 0, "A solved candidate must stay solved for arbitrary weights"
    descent = (residual*result).sum((-1,-2))
    assert bool((descent < 0).all())
    other = torch.randn_like(residual)
    symmetry = float(((other*result).sum()-(residual*apply(r=other)).sum()).abs())
    assert symmetry < 1e-10
    e2,f2,r2 = entity.clone(),relation.clone(),residual.clone()
    e2[:,3:] *= 100; f2[:,2:] *= 100; r2[:,3:] *= 100
    isolation = float((apply(r=r2,e=e2,f=f2)[:,:3]-result[:,:3]).abs().max())
    assert isolation < 1e-12
    # Reindex entities, relations and pool IDs; none are physical features.
    order = torch.tensor([5,1,3,0,4,2]); inverse = torch.argsort(order)
    row_order = torch.tensor([2,0,3,1])
    shuffled = RelationLayout(inverse[layout.incidence[row_order]],layout.entity_kind[order],layout.relation_kind[row_order],layout.pool[row_order],layout.pool_component)
    permuted = apply(r=residual[:,order],e=entity[:,order],f=relation[:,row_order],j=jacobian[:,row_order],m=inverse_sqrt[:,order],b=baseline[:,order],graph=shuffled)
    permutation_error = float((permuted[:,inverse]-result).abs().max())
    assert permutation_error < 1e-10
    # Adjoint scatter gives both endpoint forces and lever-arm torques.
    center_a=torch.tensor([0.,0.,0.],dtype=dtype); center_b=torch.tensor([1.,.2,.3],dtype=dtype)
    point=torch.tensor([.4,.1,.7],dtype=dtype)
    j=point_pair_jacobian(point-center_a,point-center_b)
    traction=torch.tensor([.3,-.7,1.1],dtype=dtype)
    forces=torch.einsum('dsu,d->su',j,traction)
    force_balance=float(forces[:,:3].sum(0).abs().max())
    angular_balance=float((torch.linalg.cross(center_a,forces[0,:3])+torch.linalg.cross(center_b,forces[1,:3])+forces[:,3:].sum(0)).abs().max())
    assert force_balance < 1e-12 and angular_balance < 1e-12
    direction=torch.randn(2,6,dtype=dtype)
    virtual_work=float(((torch.einsum('dsu,su->d',j,direction)*traction).sum()-(forces*direction).sum()).abs())
    assert virtual_work < 1e-12
    pair_layout=RelationLayout(torch.tensor([[0,1]]),torch.tensor([2,2]),torch.tensor([6]),torch.tensor([0]),torch.tensor([0]))
    pair_j=torch.zeros(2,1,6,2,6,dtype=dtype);pair_j[:,:, :3]=j
    pair_w=inverse_sqrt[:,:2]
    learned_update=model(pair_layout,residual[:,:2],pair_w,torch.zeros_like(baseline[:,:2]),pair_j,entity[:,:2],relation[:,:1])
    reaction=learned_update/pair_w.diagonal(dim1=-2,dim2=-1).square()
    learned_force_balance=float(reaction[:,:,:3].sum(1).abs().max())
    learned_moment=torch.linalg.cross(center_a.expand(2,3),reaction[:,0,:3])+torch.linalg.cross(center_b.expand(2,3),reaction[:,1,:3])+reaction[:,:,3:].sum(1)
    learned_angular_balance=float(learned_moment.abs().max())
    assert learned_force_balance < 1e-12 and learned_angular_balance < 1e-12
    # Fixed and particle rotational DOFs are excluded by the physical map W.
    masked=inverse_sqrt.clone();masked[:,0]=0;masked[:,1,3:,:]=0;masked[:,1,:,3:]=0
    masked_update=apply(m=masked)
    assert torch.count_nonzero(masked_update[:,0]) == 0 and torch.count_nonzero(masked_update[:,1,3:]) == 0
    empty=RelationLayout(torch.empty(0,2,dtype=torch.long),layout.entity_kind,torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long))
    free=model(empty,residual,inverse_sqrt,baseline,jacobian[:,:0],entity,relation[:,:0])
    expected=-torch.einsum('bnij,bnj->bni',inverse_sqrt,torch.einsum('bnij,bnj->bni',baseline,torch.einsum('bnij,bnj->bni',inverse_sqrt,residual)))
    assert torch.equal(free,expected)
    # A complete tet relation can use nine objective metric entries, rather
    # than unconstrained pair edges or nine non-objective world F components.
    tet_points=torch.tensor([[0.,0.,0.],[1.1,.1,0.],[.1,1.,.1],[0.,.1,.9]],dtype=dtype)
    def metric_points(p):
        deformation=(p[1:]-p[:1]).T
        return (deformation.T@deformation).flatten()
    tet_j=torch.zeros(1,1,9,4,6,dtype=dtype)
    tet_j[0,0,:,:,:3]=torch.autograd.functional.jacobian(metric_points,tet_points)
    tet_layout=RelationLayout(torch.tensor([[0,1,2,3]]),torch.zeros(4,dtype=torch.long),torch.tensor([0]),torch.tensor([0]),torch.tensor([0]))
    tet_w=torch.eye(6,dtype=dtype).expand(1,4,6,6).clone();tet_w[:,:,3:,:]=0
    tet_residual=residual[:1,:4]
    tet_update=model(tet_layout,tet_residual,tet_w,torch.zeros_like(tet_w),tet_j,entity[:1,:4],relation[:1,:1])
    tet_force=float(tet_update[0,:,:3].sum(0).abs().max())
    tet_moment=float(torch.linalg.cross(tet_points,tet_update[0,:,:3]).sum(0).abs().max())
    assert tet_force < 1e-12 and tet_moment < 1e-12
    rotation=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=dtype)
    rotated_j=tet_j.clone();rotated_j[...,:3]=tet_j[...,:3]@rotation.T
    rotated_residual=tet_residual.clone();rotated_residual[...,:3]=tet_residual[...,:3]@rotation.T
    rotated=model(tet_layout,rotated_residual,tet_w,torch.zeros_like(tet_w),rotated_j,entity[:1,:4],relation[:1,:1])
    objective_error=float((rotated[...,:3]-tet_update[...,:3]@rotation.T).abs().max())
    assert objective_error < 1e-12
    # The mixed solver's additional relation response is bounded relative to
    # its local physical metric, including eight orders of stiffness spread.
    guarded=RelationResponse(metric_normalization=True).to(dtype).eval()
    guarded.load_state_dict(model.state_dict())
    dimension=6*len(layout.entity_kind)
    basis=torch.eye(dimension,dtype=dtype).reshape(dimension,len(layout.entity_kind),6)
    diagonal=torch.logspace(-4,4,6,dtype=dtype).repeat(len(layout.entity_kind))
    metric=torch.diag_embed(diagonal.reshape(len(layout.entity_kind),6))[None].expand(dimension,-1,-1,-1)
    identity=torch.eye(6,dtype=dtype).expand_as(metric)
    with torch.no_grad():
        response=guarded(layout,basis,identity,metric,jacobian[:1].expand(dimension,-1,-1,-1,-1),entity[:1].expand(dimension,-1,-1),relation[:1].expand(dimension,-1,-1))
    matrix=-response.flatten(1).T
    normalized=matrix/diagonal.sqrt()[:,None]/diagonal.sqrt()[None,:]
    eigen=torch.linalg.eigvalsh(.5*(normalized+normalized.T))
    assert float(eigen.min())>=1-1e-8 and float(eigen.max())<=1.181,eigen
    # An indefinite Hessian is not required for synchronous overshoot.
    h=torch.full((3,3),.75,dtype=dtype);h.diagonal().fill_(1)
    x=torch.ones(3,dtype=dtype);gradient=h@x
    energy=lambda v:float(.5*v@h@v)
    energies=[energy(x-a*gradient) for a in (1.,.5,.25)]
    assert energies[0] > energy(x) and energies[1] < energy(x)
    # Operator differentiability, including both the fine and coarse factors.
    result.square().mean().backward()
    gradients={name:float(parameter.grad.norm()) for name,parameter in model.named_parameters() if parameter.grad is not None}
    assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None)
    assert gradients['local_head.weight'] > 0 and gradients['coarse_head.weight'] > 0
    report={"status":"PASS","architecture":model.architecture_id,"parameters":sum(p.numel() for p in model.parameters()),"exact_zero_residual_update":float(zero.abs().max()),"residual_dot_update":descent.tolist(),"symmetric_operator_error":symmetry,"isolated_component_error":isolation,"entity_relation_permutation_error":permutation_error,"pair_force_balance_error":force_balance,"pair_angular_balance_error":angular_balance,"learned_reaction_force_balance_error":learned_force_balance,"learned_reaction_angular_balance_error":learned_angular_balance,"fixed_and_particle_rotation_mask":True,"virtual_work_error":virtual_work,"synchronous_quadratic":{"initial_energy":energy(x),"step_sizes":[1,.5,.25],"candidate_energies":energies},"finite_backward":True,"scope":"Algebraic prototype only. No trained dynamics, full constitutive Jacobian, contact acceptance or whole-step conservation claim."}
    report['device']=args.device
    report['no_relation_free_body_uses_local_response']=True
    report['tet_complete_relation']={'force_balance_error':tet_force,'angular_balance_error':tet_moment,'rotation_covariance_error_with_invariant_features':objective_error}
    report['physical_metric_bound']={'stiffness_ratio':1e8,'normalized_response_min_eigenvalue':float(eigen.min()),'normalized_response_max_eigenvalue':float(eigen.max()),'bound_with_regularization':1.181}
    name='response_operator.json' if args.device=='cpu' else 'response_operator_cuda.json'
    path=ROOT/'reports/architecture_v2'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
