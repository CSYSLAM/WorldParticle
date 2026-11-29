"""Check reciprocal neural increments on active/released rigid grasps."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.contact_response_trust import filter_fields
    from wp_vbd.data import State
    torch.set_num_threads(1);dtype=torch.float64
    x=torch.zeros(1,3,3,dtype=dtype);q=torch.zeros(1,3,4,dtype=dtype);q[...,3]=1
    state=State(x,q,x.clone(),x.clone())
    ports=NS(owners=torch.empty(0,2,dtype=torch.long),ids=torch.empty(0,2,dtype=torch.long),
             relative_jacobian=lambda unused:torch.zeros(1,0,2,3,6,dtype=dtype))
    soft=NS(ports=ports,normal=torch.zeros(0,3,dtype=dtype))
    rigid=NS(owners=torch.tensor([[0,1]]),points=torch.tensor([[[0.,.1,0.],[0.,.1,0.]]],dtype=dtype),
             offsets=torch.zeros(1,2,3,dtype=dtype),normal=torch.tensor([[1.,0.,0.]],dtype=dtype),
             mu=torch.ones(1,dtype=dtype),material=torch.full((1,),1000.,dtype=dtype))
    scene=NS(n=3,world=2,device='cpu',body=torch.ones(3,dtype=torch.bool),body_com=torch.zeros(3,3,dtype=dtype),
        metadata={'rigid_contact_increment_trust':True},candidates=NS(soft=soft,rigid=rigid,
        soft_material=NS(friction=torch.zeros(0,dtype=dtype),stiffness=torch.zeros(0,dtype=dtype))),
        joint_spec=NS(owners=torch.tensor([[2,0]]),drive_k=torch.ones(1,1),drive_d=torch.zeros(1,1),enabled=torch.tensor([True])))
    empty=torch.zeros(1,0,dtype=dtype)
    contact={'soft_rows':dict(jacobian=None,raw_depth=empty,normal_load=empty,tangent_force=torch.zeros(1,0,3,dtype=dtype)),
             'rigid_rows':dict(raw_depth=torch.full((1,1),.001,dtype=dtype),active=torch.ones(1,1,dtype=torch.bool),
                               normal_load=torch.ones(1,1,dtype=dtype),tangent_force=torch.zeros(1,1,3,dtype=dtype))}
    inverse=torch.eye(6,dtype=dtype)[None,None].expand(1,3,-1,-1).clone();inverse[:,1]*=.5;inverse[:,2]=0
    fields=torch.zeros(1,3,2,6,dtype=dtype);fields[:,1,:,2]=-.003;fields.requires_grad_()
    out,audit=filter_fields(scene,state,state,fields,.01,contact,inverse,preserve_relative=True)
    correction=fields-out
    # Different masses must receive equal-and-opposite impulses; the offset
    # contact also transfers angular momentum rather than translating only.
    impulse=torch.einsum('bnij,bnkj->bnki',torch.linalg.inv(inverse[:,:2]),correction[:,:2])
    torch.testing.assert_close(impulse.sum(1),torch.zeros(1,2,6,dtype=dtype),atol=1e-14,rtol=0)
    assert correction[...,:3].norm()>0 and correction[...,3:].norm()>0
    out.square().sum().backward();assert torch.isfinite(fields.grad).all() and fields.grad.norm()>0
    # Row convention reversal cannot reverse the physical protection.
    rigid.owners=rigid.owners.flip(-1);rigid.points=rigid.points.flip(1);rigid.normal=-rigid.normal
    reverse,_=filter_fields(scene,state,state,fields.detach(),.01,contact,inverse,preserve_relative=True)
    torch.testing.assert_close(out,reverse)
    contact['rigid_rows']['raw_depth'].zero_()
    released,_=filter_fields(scene,state,state,fields.detach(),.01,contact,inverse,preserve_relative=True)
    torch.testing.assert_close(released,fields.detach())
    contact['rigid_rows']['raw_depth'].fill_(.001)
    rigid.owners=torch.tensor([[0,2]])
    world,_=filter_fields(scene,state,state,fields.detach(),.01,contact,inverse,preserve_relative=True)
    torch.testing.assert_close(world,fields.detach())
    result=dict(status='PASS',rigid_only_manifold_supported=True,force_and_torque_reciprocal=True,
        finite_nonzero_field_gradient=True,reversed_pair_same_physical_output=True,released_contact_free=True,
        world_support_not_glued=True,network_calls_added=0,full_metric_solves_added=0,
        scope='Point-local linear trust algebra; complete task rollout still required')
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
