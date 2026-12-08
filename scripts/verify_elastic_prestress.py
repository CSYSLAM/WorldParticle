"""Check positive prestress against exact material energies and virtual work."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.elastic_prestress import PositiveStress, positive_prestress_factor
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);torch.manual_seed(98)
    dtype=torch.float64;cases=[]
    mu,lam=200.,100.
    rotation=so3.matrix(so3.exp(torch.tensor([.2,-.1,.3],dtype=dtype)))
    omega=torch.tensor([[0.,-.2,.1],[.2,0.,-.15],[-.1,.15,0.]],dtype=dtype)
    for dimension in (2,3):
        dm=torch.eye(dimension,dtype=dtype)[None]
        material=torch.tensor([[mu,lam,0.]],dtype=dtype)
        measure=torch.tensor([.75],dtype=dtype)
        for stretch in (.8,1.,1.1):
            f=(stretch*torch.eye(3,dtype=dtype)[:,:dimension])[None,None]
            direction=omega@f
            delta=torch.cat((torch.zeros(1,1,1,3,dtype=dtype),direction.transpose(-1,-2)),2)
            update=torch.nn.functional.pad(delta,(0,3))
            jac,weight=positive_prestress_factor(f,dm,material,measure)
            image=torch.einsum('brcsi,brsi->brc',jac,update)
            energy=(weight*image.square()).sum()
            variable=f.clone().requires_grad_(True)
            determinant=torch.linalg.det(variable) if dimension==3 else torch.linalg.cross(variable[...,0],variable[...,1]).norm(dim=-1)
            potential=(measure*(.5*mu*variable.square().sum((-1,-2))+.5*(mu+lam)*(determinant-1-mu/(mu+lam)).square())).sum()
            gradient=torch.autograd.grad(potential,variable,create_graph=True)[0]
            hessian_direction=torch.autograd.grad((gradient*direction).sum(),variable)[0]
            exact=(hessian_direction*direction).sum()
            dc=f.transpose(-1,-2)@direction+direction.transpose(-1,-2)@f
            assert float(dc.abs().max())<1e-15
            if stretch>1:assert torch.allclose(energy,exact,atol=2e-12,rtol=2e-12) and float(energy)>0
            else:assert float(energy)==0 and float(exact)<1e-10
            j2,w2=positive_prestress_factor(rotation@f,dm,material,measure)
            moved=rotation@delta[...,None];moved=moved[...,0]
            q2=torch.einsum('brcsi,brsi->brc',j2,torch.nn.functional.pad(moved,(0,3)))
            e2=(w2*q2.square()).sum()
            assert torch.allclose(energy,e2,atol=2e-12,rtol=2e-12)
            assert not jac.requires_grad and not weight.requires_grad
            cases.append({'dimension':dimension,'uniform_stretch':stretch,'old_objective_rotational_ray':float(dc.square().sum()),
                          'new_positive_geometric_ray':float(energy),'exact_material_linear_path_curvature':float(exact),
                          'frame_covariant':True})
        # A generic anisotropic diagonal state has an independent diagonal
        # stress oracle, avoiding reliance on the implementation's eigenbasis.
        scales=torch.tensor([1.15,.92,1.07][:dimension],dtype=dtype)
        f=(torch.eye(3,dtype=dtype)[:,:dimension]*scales)[None,None]
        dx=torch.randn(1,1,dimension+1,3,dtype=dtype)
        df=(dx[:,:,1:]-dx[:,:,:1]).transpose(-1,-2)
        j,w=positive_prestress_factor(f,dm,material,measure)
        image=torch.einsum('brcsi,brsi->brc',j,torch.nn.functional.pad(dx,(0,3)))
        determinant=scales.prod();pressure=(mu+lam)*(determinant-1)-mu
        diagonal=(mu+pressure*determinant/scales.square()).clamp_min(0)
        oracle=(measure*(df.square()*diagonal).sum((-1,-2))).sum()
        assert torch.allclose((w*image.square()).sum(),oracle,atol=1e-11,rtol=1e-12)
    invalid=[]
    for name,value,mat in (('singular_active_geometry',f*0,material),('negative_orientation',f*torch.tensor([1,1,-1],dtype=dtype)[None,None,:,None],material),
                           ('nonfinite_geometry',f+float('nan'),material),('negative_lame',f,material*torch.tensor([1.,-1.,1.],dtype=dtype))):
        try:positive_prestress_factor(value,dm,mat,measure)
        except ValueError:invalid.append(name)
        else:raise AssertionError(name)
    j,w=positive_prestress_factor(f*0,dm,material*0,measure)
    assert not bool(w.any()) and bool(torch.isfinite(j).all())
    j,w=positive_prestress_factor(f[:,:0],dm[:0],material[:0],measure[:0])
    assert j.shape==(1,0,9,4,6) and w.shape==(1,0,9)
    # Exercise the real sparse assembler and its overlap ordering on a
    # prestretched membrane. Force values must not depend on the metric flag.
    from wp_vbd.data import State
    from wp_vbd.mixed_metric import FrozenMixedMetric,metric_topology
    from wp_vbd.physics import elastic_nodes
    integer=lambda *shape:torch.zeros(*shape,dtype=torch.long)
    x=torch.tensor([[[0.,0,0],[1.1,0,0],[0,1.1,0],[0,0,0]]],dtype=dtype)
    q=torch.zeros(1,4,4,dtype=dtype);q[...,3]=1
    state=State(x,q,torch.zeros_like(x),torch.zeros_like(x))
    dof=torch.zeros(4,6,dtype=torch.bool);dof[:3,:3]=True
    scene=SimpleNamespace(dof=dof,tets=integer(0,4),triangles=torch.tensor([[0,1,2]]),
        tet_Dm=torch.empty(0,3,3,dtype=dtype),tri_Dm=torch.eye(2,dtype=dtype)[None],
        tet_material=torch.empty(0,3,dtype=dtype),tri_material=material,
        tet_volume=torch.empty(0,dtype=dtype),tri_area=measure,
        bend_edges=integer(0,4),bending_indices=integer(0),bend_material=torch.empty(0,2,dtype=dtype),
        bend_length=torch.empty(0,dtype=dtype),joints=integer(0,2),attachments=integer(0,2),
        joint_stiffness=torch.empty(0,6,dtype=dtype),attachment_stiffness=torch.empty(0,dtype=dtype),
        structural_slices={'bend_edges':(slice(0,0),integer(0))},material_damping_flags=(False,False,False),
        values={'triangles':True})
    extras=[None,torch.empty(1,0,6,2,6,dtype=dtype),None,None,None,None,None,
            torch.empty(1,0,3,2,6,dtype=dtype),[]]
    base=torch.eye(6,dtype=dtype).expand(1,4,6,6)
    relation=torch.empty(1,0,9,4,6,dtype=dtype)
    force_before=elastic_nodes(scene,x)[0].clone()
    scene.elastic_prestress_metric=False
    off=FrozenMixedMetric(scene,state,state,x,q,.01,extras,relation,base=base,elastic_mode='objective')
    scene.elastic_prestress_metric=True
    on=FrozenMixedMetric(scene,state,state,x,q,.01,extras,relation,base=base,elastic_mode='objective')
    assert len(on.terms)==len(metric_topology(scene))==len(off.terms)+2
    assert all(torch.equal(t.ids,ids) for t,ids in zip(on.terms,metric_topology(scene)))
    assert torch.equal(force_before,elastic_nodes(scene,x)[0])
    direction=(omega@x[...,None])[...,0];vector=torch.nn.functional.pad(direction,(0,3))[...,None]
    added=(vector*(on(vector)-off(vector))).sum()
    assert float(added)>0 and torch.allclose(added,torch.tensor(cases[2]['new_positive_geometric_ray'],dtype=dtype),atol=2e-12,rtol=2e-12)
    scene.residual_material_metric_gradient = True

    def diagonal(position):
        pose = State(position, q, state.v, state.omega)
        return FrozenMixedMetric(scene, pose, state, x, q, .01, extras, relation,
                                 base=base, elastic_mode='objective').diagonal

    position = x.detach().requires_grad_()
    assert torch.equal(diagonal(position).detach(), on.diagonal)
    assert torch.autograd.gradcheck(diagonal, (position,), eps=1e-6, atol=1e-6)

    def positive_part(matrix):
        return PositiveStress.apply((matrix + matrix.T) / 2)

    for repeated in (torch.eye(2, dtype=dtype), torch.zeros((2, 2), dtype=dtype)):
        assert torch.autograd.gradcheck(positive_part, (repeated.requires_grad_(),), eps=1e-6, atol=1e-6)
    result={'status':'ELASTIC_PRESTRESS_EXACT_ROTATIONAL_CURVATURE_AND_PSD_PASS','device':'cpu','cases':cases,
            'anisotropic_dense_stress_energy_oracle_passed':True,'zero_material_and_empty_batches_passed':True,
            'real_frozen_metric_force_unchanged_and_sparse_topology_order_passed':True,
            'assembled_metric_diagonal_gradient_and_repeated_eigenvalues_passed':True,
            'invalid_cases_rejected':invalid,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd/elastic_prestress.py',Path(__file__))},
            'scope':'Stable Neo-Hookean energy Hessian on linear rotational paths, frame covariance, anisotropic positive stress energy and finite differences for the local metric diagonal.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
