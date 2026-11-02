"""Prospective-group isolation, weighted ports, self material and frozen VJP."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    from wp_vbd.contact_activation_step import activation_rows,scale_proposal
    from wp_vbd.data import State
    from wp_vbd.rigid_contact_system import ContactMetric
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.self_contact_rows import SelfPointContacts,normal_potential
    torch.set_num_threads(1);dtype=torch.float64;n=5
    x=torch.zeros(1,n,3,dtype=dtype);x[0,1,0]=.11;x[0,2,0]=.11
    q=torch.zeros(1,n,4,dtype=dtype);q[...,3]=1
    dof=torch.ones(n,6,dtype=torch.bool);dof[4]=False
    scene=NS(n=n,dof=dof,movable=dof.any(-1),body_com=x[0]*0,metadata={'contact_alpha':0.})
    state=State(x,q,x*0,x*0);owners=torch.tensor([[0,1],[4,2]])
    normal=torch.tensor([[1.,0,0],[1.,0,0]],dtype=dtype);material=torch.tensor([1000.,1000.],dtype=dtype)
    contacts=NS(owners=owners,normal=normal,material=material)
    raw=torch.full((1,2),-.01,dtype=dtype)
    jac=torch.cat((torch.eye(3,dtype=dtype),torch.zeros(3,3,dtype=dtype)),-1)[None,None,None].repeat(1,2,2,1,1)
    jac[:,:,0]*=-1
    frozen={'raw_depth':raw,'skeleton':x[:,owners],'relative_skeleton_jacobian':jac}
    context=NS(contacts=contacts,depth0=raw)
    local=torch.eye(6,dtype=dtype)[None,None].repeat(1,n,1,1)
    metric=ContactMetric(local,[],dof);labels=torch.tensor([0,0,2,3,4])
    update=torch.zeros(1,n,6,dtype=dtype);update[0,0,0]=.02;update[0,1,0]=-.02;update[0,2,0]=-.1;update[0,3,0]=.3
    update.requires_grad_();residual=(-125*update.detach()).requires_grad_()
    actual,valid,detail=scale_proposal(scene,state,context,frozen,metric,residual,update,labels)
    assert bool(valid.all())
    expected=torch.ones(1,n,1,dtype=dtype);expected[:,[0,1]]=float((125*.0008)/(.0008+.9));expected[:,2]=float((125*.01)/(.01+8.1))
    assert torch.allclose(actual,update*expected,atol=2e-16,rtol=2e-14)
    assert torch.equal(actual[:,3],update[:,3])
    frozen_scale=torch.ones_like(expected)
    for row in detail:frozen_scale[:,labels==row['component'],0]=torch.tensor(row['scale'],dtype=dtype)[:,None]
    actual.sum().backward();assert torch.equal(update.grad,frozen_scale*dof[None]) and residual.grad is None
    changed=residual.detach().clone();changed[:,2]*=.2
    other=scale_proposal(scene,state,context,frozen,metric,changed,update.detach(),labels)[0]
    assert torch.equal(actual[:,:2],other[:,:2]) and torch.equal(other[:,3],update[:,3])
    assert torch.equal(scale_proposal(scene,state,context,frozen,metric,torch.zeros_like(update),torch.zeros_like(update),labels)[0],torch.zeros_like(update))
    rejected=[]
    try:scale_proposal(scene,state,context,frozen,metric,residual,update,torch.arange(n))
    except ValueError:rejected.append('activating_pair_split_across_current_components')
    else:raise AssertionError('Prospective coupling omitted')
    bad=residual.detach().clone();bad[:,:2]*=-1
    value,good,_=scale_proposal(scene,state,context,frozen,metric,bad,update.detach(),labels)
    assert not bool(good.all()) and not bool(value.any())
    bad=residual.detach().clone();bad[0,2,0]=float('nan')
    value,good,_=scale_proposal(scene,state,context,frozen,metric,bad,update.detach(),labels)
    assert not bool(good.all()) and not bool(value.any())
    empty=NS(owners=torch.empty(0,2,dtype=torch.long))
    empty_context=NS(contacts=empty);empty_frozen={}
    assert torch.equal(scale_proposal(scene,state,empty_context,empty_frozen,metric,residual,update,labels)[0],update*dof)

    # Body-local point with nonzero COM plus a weighted material edge. Padded
    # slots may not allocate energy to their clamped owner zero a second time.
    body_mask=torch.tensor([True,False,False,False,True])
    edge_owners=torch.tensor([[0,1,2,-1]])
    weights=torch.tensor([[[1.,0,0,0],[0,.25,.75,0]]],dtype=dtype)
    rigid=torch.tensor([[True,False]])
    points=torch.tensor([[[.02,0,0],[0,0,0]]],dtype=dtype)
    ports=PointPorts(edge_owners,weights,rigid,points,body_mask)
    com=scene.body_com.clone();com[0,0]=.01;scene.body_com=com;scene.dof[1:4,3:]=False
    x[0,1]=torch.tensor([.2,.03,0]);x[0,2]=torch.tensor([.2,-.01,0])
    point,jacobian=ports.geometry(state,com)
    soft=NS(ports=ports,normal=normal[:1]);packet=NS(rigid=empty,soft=soft)
    soft_context=NS(contacts=packet,rigid=NS(),soft=NS(material=NS(stiffness=material[:1])))
    soft_frozen={'rigid_rows':{},'soft_rows':{'raw_depth':raw[:,:1],'point':point,'jacobian':jacobian}}
    proposal=torch.zeros_like(update);proposal[0,0,0]=.02;proposal[0,0,5]=.2;proposal[0,1:3,0]=-.04;proposal[0,3,1]=.5
    residual2=-proposal*.1;labels2=torch.tensor([0,0,0,3,4])
    rows=activation_rows(scene,state,proposal,soft_context,soft_frozen)
    expected_coefficient=1000*(.05+.5*.01*.2**2)**2
    assert abs(float(rows[1][2][0,0])-expected_coefficient)<2e-14
    result,good,details=scale_proposal(scene,state,soft_context,soft_frozen,metric,residual2,proposal,labels2)
    norm=proposal[:,:3].square().sum();ratio=float(.1*norm/(norm+expected_coefficient))
    assert bool(good.all()) and abs(details[0]['new_contact_curvature'][0]-expected_coefficient)<2e-14
    assert torch.allclose(result[:,:3],proposal[:,:3]*ratio,atol=1e-16,rtol=2e-14)
    assert torch.equal(result[:,3],proposal[:,3])

    # VF/EE normal energy is a continued log barrier, not the quadratic
    # shape law. Its actual endpoint energy must determine the coefficient.
    body_mask.zero_();self_owners=torch.tensor([[0,1,2,3]])
    self_weights=torch.tensor([[[1.,0,0,0],[0,1/3,1/3,1/3]]],dtype=dtype)
    self_ports=PointPorts(self_owners,self_weights,torch.zeros(1,2,dtype=torch.bool),torch.zeros(1,2,3,dtype=dtype),body_mask)
    self_snapshot=SelfPointContacts(self_ports,normal[:1],torch.tensor([.02],dtype=dtype),torch.tensor([9]))
    zero_ports=PointPorts(torch.empty(0,4,dtype=torch.long),torch.empty(0,2,4,dtype=dtype),torch.empty(0,2,dtype=torch.bool),torch.empty(0,2,3,dtype=dtype),body_mask)
    packet=NS(rigid=empty,soft=NS(ports=zero_ports),self_contacts=self_snapshot)
    self_context=NS(contacts=packet,rigid=NS(),soft=NS(),self_contact=NS(stiffness=torch.tensor([1000.],dtype=dtype)))
    self_frozen={'rigid_rows':{},'soft_rows':{},'self_rows':{'raw_depth':raw[:,:1],'jacobian':None}}
    proposal=torch.zeros_like(update);proposal[0,0,0]=.1
    rows=activation_rows(scene,state,proposal,self_context,self_frozen)
    coefficient=float(rows[-1][2][0,0]);expected=2*float(normal_potential(torch.tensor([-.07],dtype=dtype),self_snapshot.margin,self_context.self_contact.stiffness)[0][0])
    assert abs(coefficient-expected)<1e-9*max(1.,expected)
    assert coefficient>1000*.09**2*1000
    t=torch.linspace(0,1,257,dtype=dtype)
    energy=normal_potential(.03-t*.1,self_snapshot.margin,self_context.self_contact.stiffness)[0]
    assert bool((energy<=.5*coefficient*t.square()+1e-9*max(1.,coefficient)).all())
    result={'status':'CONTACT_ACTIVATION_GROUPS_PORTS_SELF_LAW_AND_FROZEN_BACKWARD_PASS','device':'cpu',
        'prospective_pair_unified_and_static_world_does_not_join_independent_pairs':True,
        'disconnected_component_update_and_residual_isolation_exact':True,'zero_residual_zero_update_and_empty_contacts_exact':True,
        'frozen_scale_backward_exact':True,'non_descent_and_nonfinite_batch_rejected':True,
        'weighted_body_edge_nonzero_com_and_padding_share_verified':True,
        'self_barrier_coefficient_uses_actual_continued_potential':True,'self_barrier_sampled_prefixes':257,
        'invalid_cases_rejected':rejected,'new_optimizer_updates':0,'new_training_admissions':0,
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (ROOT/'src/wp_vbd/contact_activation_step.py',ROOT/'src/wp_vbd/contact_activation_bound.py',Path(__file__))},
        'scope':'Synthetic exact quadratic, real weighted-port kinematics and actual pinned self potential. No native model/long task, CUDA budget or selected training claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
