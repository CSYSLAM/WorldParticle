"""Check reciprocal, budgeted neural contact corrections without a solver."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=ROOT/'outputs/direct_v37/contact_trust_seed_checks.json')
    args=parser.parse_args()
    import torch
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.soft_surface_ports import SoftSurfacePorts
    from wp_vbd.contact_response_trust import filter_fields
    from wp_vbd.data import State
    torch.set_num_threads(1)
    dtype=torch.float64
    owners=torch.tensor([[0,1]])
    weights=torch.eye(2,dtype=dtype)[None]
    ports=PointPorts(owners,weights,torch.tensor([[True,False]]),torch.zeros(1,2,3,dtype=dtype),torch.tensor([True,False,True]))
    soft=SoftSurfacePorts(ports,torch.tensor([0]),torch.tensor([0]),torch.tensor([[1,-1,-1]]),torch.tensor([1]),
        torch.tensor([-1]),torch.tensor([[0.,0.,1.]],dtype=dtype),torch.tensor([.002],dtype=dtype),
        torch.zeros(1,dtype=dtype),torch.zeros(1,3,dtype=dtype))
    scene=NS(n=3,device='cpu',world=2,body=torch.tensor([True,False,True]),body_com=torch.zeros(3,3,dtype=dtype),
        metadata={},joint_spec=NS(owners=torch.tensor([[2,0]]),drive_k=torch.ones(1,1),drive_d=torch.zeros(1,1),enabled=torch.tensor([True])))
    material=NS(friction=torch.ones(1,dtype=dtype),stiffness=torch.full((1,),1e5,dtype=dtype))
    scene.candidates=NS(soft=soft,soft_material=material)
    x=torch.zeros(1,3,3,dtype=dtype);q=torch.zeros(1,3,4,dtype=dtype);q[...,3]=1
    state=State(x,q,x.clone(),x.clone());point,jac,depth=soft.geometry(state,scene.body_com)
    row=dict(jacobian=jac,raw_depth=depth,force_eligible=torch.ones(1,1,dtype=torch.bool),
        normal_load=depth*material.stiffness,tangent_force=torch.zeros(1,1,3,dtype=dtype))
    mass=torch.eye(6,dtype=dtype)[None,None].expand(1,3,-1,-1).clone();mass[:,2]=0
    zero=torch.zeros(1,3,2,6,dtype=dtype)
    def run(value,**kw):return filter_fields(scene,state,kw.pop('start',state),value,.01,{'soft_rows':row},mass,**kw)
    assert torch.equal(run(zero)[0],zero)
    fields=zero.clone();fields[:,1,:,0]=.01;fields.requires_grad_()
    filtered,audit=run(fields)
    assert filtered[:,1,:,0].abs().max()<.01
    assert torch.allclose(filtered[:,:2].sum(1),fields[:,:2].sum(1),atol=1e-14)
    (filtered.square().sum()).backward();assert torch.isfinite(fields.grad).all() and fields.grad.norm()>0
    # Two endpoints and two sweeps may not multiply the available force.
    cap=(row['normal_load']*material.friction*.01**2).item()
    assert (fields.detach()-filtered).abs().sum().item()/2<=cap+1e-12
    material.friction.zero_();assert torch.equal(run(fields.detach())[0],fields.detach());material.friction.fill_(1)
    row['tangent_force'][...,0]=row['normal_load'];assert torch.equal(run(fields.detach())[0],fields.detach());row['tangent_force'].zero_()
    opening=zero.clone();opening[:,1,:,2]=.001
    protected=run(opening)[0];assert protected[:,1,:,2].max()<.001
    scene.joint_spec.enabled.zero_();unprotected=run(opening)[0];assert torch.equal(unprotected,opening)
    scene.joint_spec.enabled.fill_(True)
    old=State(x.clone(),q,x.clone(),x.clone());old.x[:,1,2]=-.001
    assert torch.equal(run(zero,start=old)[0],zero),'Never undo A1 motion with a zero learned increment'
    assert run(opening,start=old)[0][:,1,:,2].max()<.001,'An opening but still active seed must not lose grasp protection'
    released=State(x.clone(),q,x.clone(),x.clone());released.x[:,1,2]=.003
    released_depth=soft.geometry(released,scene.body_com,jacobian=False)[-1]
    released_row={**row,'raw_depth':released_depth,'normal_load':released_depth.clamp_min(0)*material.stiffness}
    assert torch.equal(filter_fields(scene,released,state,opening,.01,{'soft_rows':released_row},mass)[0],opening)
    # One finger row opens while the opposing row closes. The satisfied row
    # must not halve the correction through the Jacobi degree count.
    from dataclasses import replace
    opposing_ports=PointPorts(owners.expand(2,-1).clone(),weights.expand(2,-1,-1).clone(),
        torch.tensor([[True,False],[True,False]]),torch.zeros(2,2,3,dtype=dtype),scene.body)
    opposing=replace(soft,ports=opposing_ports,shape=torch.tensor([0,0]),normal=torch.tensor([[0.,0.,1.],[0.,0.,-1.]],dtype=dtype),
        radius=soft.radius.expand(2),shape_margin=soft.shape_margin.expand(2))
    scene.candidates=NS(soft=opposing,soft_material=NS(friction=material.friction.expand(2),stiffness=material.stiffness.expand(2)))
    _,opposing_j,opposing_depth=opposing.geometry(state,scene.body_com)
    opposing_row={**row,'jacobian':opposing_j,'raw_depth':opposing_depth,'normal_load':opposing_depth*1e5,
        'tangent_force':torch.zeros(1,2,3,dtype=dtype)}
    projected,_=filter_fields(scene,state,state,opening,.01,{'soft_rows':opposing_row},mass,sweeps=1)
    assert (projected[:,1,:,2]-projected[:,0,:,2]).abs().max()<=1.00001e-7
    # Full relative-increment preservation must also handle duplicated rows.
    projected,_=filter_fields(scene,state,state,opening,.01,{'soft_rows':opposing_row},mass,sweeps=1,preserve_relative=True)
    assert (projected[:,1]-projected[:,0]).norm(dim=-1).max()<=1.00001e-7
    scene.candidates=NS(soft=soft,soft_material=material)
    slid=State(x.clone(),q,x.clone(),x.clone());slid.x[:,1,0]=.001
    slip_field=zero.clone();slip_field[:,1,:,0]=.001;slip_field.requires_grad_()
    projected,_=filter_fields(scene,slid,state,slip_field,.01,{'soft_rows':row},mass,preserve_relative=True)
    assert (projected[:,1]-projected[:,0]).norm(dim=-1).max()<=1.00001e-7
    total_relative=slid.x[:,1]-slid.x[:,0]+projected[:,1,0,:3]-projected[:,0,0,:3]
    assert abs(total_relative[0,0]-.001)<1.1e-7,'A1 sliding must remain, not reset to old contact state'
    assert torch.allclose(projected[:,:2].sum(1),slip_field[:,:2].sum(1),atol=1e-14)
    projected.square().sum().backward();assert torch.isfinite(slip_field.grad).all() and slip_field.grad.norm()>0
    assert torch.equal(filter_fields(scene,released,state,opening,.01,{'soft_rows':released_row},mass,preserve_relative=True)[0],opening)
    from wp_vbd.direct_objective import DirectObjective
    scene.movable=torch.tensor([True,True,False]);scene.object_id=torch.tensor([0,1,-1]);scene.rest_x=x[0]
    objective=DirectObjective(scene,contact_slip_weight=1.)
    slipped_x=x.clone();slipped_x[:,1,0]=.001;slipped_x.requires_grad_()
    slipped=State(slipped_x,q,x.clone(),x.clone())
    assert objective.contact_retention(slipped,state)==0,'Fixture must slip without changing depth'
    slip=objective.contact_slip(slipped,state)
    assert slip>0 and objective.contact_slip(state,state)==0
    slip.backward();assert torch.isfinite(slipped_x.grad).all() and slipped_x.grad.norm()>0
    common=x.clone();common[...,0]+=.001
    assert objective.contact_slip(State(common,q,x.clone(),x.clone()),state)==0
    # A raw neural field can be nonzero on a fixed node. Mask it BEFORE the
    # contact map, otherwise an imaginary world movement can move real nodes.
    from unittest.mock import patch
    from wp_vbd.direct_response import DirectResponse
    scene.dof=torch.tensor([[1,1,1,1,1,1],[1,1,1,0,0,0],[0,0,0,0,0,0]],dtype=dtype)
    scene.length=1.;scene.gravity=torch.zeros(3,dtype=dtype)
    fake=NS(nodes=torch.zeros(1,3,28),relation=torch.zeros(1,0,8),material=torch.zeros(1,0,9),
        mask=torch.zeros(1,0,9),active=torch.zeros(1,0),polar=torch.ones(1,3,6,3,dtype=dtype),axial=torch.ones(1,3,6,3,dtype=dtype))
    class Backbone:
        maximum_super_tokens=1
        def __call__(self,*args,**kwargs):return torch.zeros(1,3,2)
    model=DirectResponse(width=2,contact_trust=True).eval();captured=[]
    def capture(*args,**kwargs):captured.append(args[3].clone());return args[3],None
    with torch.no_grad():
        model.local[-1].bias.fill_(.1);model.velocity[-1].bias.fill_(.1)
        with patch('wp_vbd.direct_response.inputs',return_value=fake),patch('wp_vbd.direct_response.build_plan',return_value=None), \
             patch('wp_vbd.geometric_response.split_response',side_effect=lambda s,t,value,*args,**kwargs:value), \
             patch('wp_vbd.contact_response_trust.filter_fields',side_effect=capture):
            model(Backbone(),scene,state,state,.01,contact={},mass_inverse=mass)
    assert captured and captured[0][:,0].abs().sum()>0
    assert captured[0][:,2].abs().sum()==0 and captured[0][:,1,:,3:].abs().sum()==0
    report=dict(status='PASS',zero_noop=True,reciprocal_momentum=True,shared_coulomb_budget=True,
        exhausted_budget_noop=True,zero_friction_noop=True,static_world_no_normal_glue=True,
        analytic_motion_not_undone=True,released_seed_free=True,opening_active_seed_protected=True,
        opposing_satisfied_contact_does_not_weaken_projection=True,
        fixed_and_disabled_dofs_masked_before_contact_projection=True,
        relative_increment_projection_preserves_A1_sliding_and_release=True,
        duplicate_contact_rows_do_not_oscillate=True,
        finite_nonzero_gradient=True,slip_without_depth_change_is_supervised=True,
        teacher_sliding_not_clamped=True,common_translation_invariant=True,scope='Physical point-port algebra, not full task acceptance')
    target=args.report;target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
