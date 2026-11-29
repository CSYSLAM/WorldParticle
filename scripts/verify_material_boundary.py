"""Check material-only contact boundaries without pinning physical state."""
import json,sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

def main():
    import torch
    from wp_vbd.actuated_response import material_boundary_nodes
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.direct_response import DirectResponse
    from wp_vbd.data import State
    torch.set_num_threads(1);d=torch.float64
    body=torch.tensor([True,False,False,True]);owners=torch.tensor([[0,1,2]])
    weights=torch.tensor([[[1.,0.,0.],[0.,1.,0.]]],dtype=d)
    ports=PointPorts(owners,weights,torch.tensor([[True,False]]),torch.zeros(1,2,3,dtype=d),body)
    scene=NS(n=4,device='cpu',world=3,body=body,metadata={},length=1.,gravity=torch.zeros(3,dtype=d),
        dof=torch.tensor([[1,1,1,1,1,1],[1,1,1,0,0,0],[1,1,1,0,0,0],[0,0,0,0,0,0]],dtype=d),
        joint_spec=NS(owners=torch.tensor([[3,0]]),drive_k=torch.ones(1,1),drive_d=torch.zeros(1,1),enabled=torch.tensor([True])),
        candidates=NS(soft=NS(ports=ports)))
    x=torch.zeros(1,4,3,dtype=d);q=torch.zeros(1,4,4,dtype=d);q[...,3]=1
    state=State(x,q,x.clone(),x.clone())
    contact={'soft_rows':{'raw_depth':torch.tensor([[.001]],dtype=d),'force_eligible':torch.ones(1,1,dtype=torch.bool)}}
    mask=material_boundary_nodes(scene,contact,x)
    assert mask.tolist()==[[False,True,False,False]],'Zero barycentric weight is not a real supported owner'
    contact['soft_rows']['raw_depth'].neg_();assert not material_boundary_nodes(scene,contact,x).any()
    contact['soft_rows']['raw_depth'].neg_();scene.joint_spec.enabled.zero_();assert not material_boundary_nodes(scene,contact,x).any()
    scene.joint_spec.enabled.fill_(True)
    fake=NS(nodes=torch.zeros(1,4,28),relation=torch.zeros(1,0,8),material=torch.zeros(1,0,9),mask=torch.zeros(1,0,9),
        active=torch.zeros(1,0),polar=torch.zeros(1,4,6,3,dtype=d),axial=torch.zeros(1,4,6,3,dtype=d),
        strain_nodes=torch.zeros(1,4,2),strain_relation=torch.zeros(1,0,2),material_directions=torch.zeros(1,4,2,3,dtype=d))
    fake.material_directions[:,2,0,0]=.01
    class Backbone:
        maximum_super_tokens=1
        def __call__(self,*args,**kwargs):return torch.tensor([0.,1.])[None,None].expand(1,4,-1)
    model=DirectResponse(width=2,excitation_gated=True,seed_preconditioned=True,incremental_motion=True,
        material_strain=True,material_boundary=True).train()
    with torch.no_grad():model.material_local[-1].bias[0]=.1
    # Deliberately spread a free-node material field onto all nodes, like a
    # global geometric mode. Boundary handling must occur after that split.
    with patch('wp_vbd.direct_response.inputs',return_value=fake),patch('wp_vbd.direct_response.build_plan',return_value=None), \
         patch('wp_vbd.geometric_response.split_response',side_effect=lambda s,t,value,*args,**kwargs:value+value.mean(1,keepdim=True)):
        update=model(Backbone(),scene,state,state,.01,contact=contact,seed_inverse=torch.eye(6,dtype=d)[None,None].expand(1,4,6,6))
    assert update[:,1].abs().sum()==0 and update[:,2].abs().sum()>0
    assert model.last_unfiltered_update[:,1].abs().sum()>0,'Raw unsafe material proposal still receives supervision'
    assert torch.equal(state.x,x) and torch.equal(scene.dof[1,:3],torch.ones(3,dtype=d))
    update.square().sum().backward();assert model.material_local[-1].weight.grad.norm()>0
    report=dict(status='PASS',real_owner_weights_respected=True,released_contacts_free=True,unactuated_support_free=True,
        global_mode_cannot_reintroduce_boundary_material_increment=True,physical_state_and_dofs_unchanged=True,
        raw_proposal_kept_for_supervision=True,finite_new_head_gradient=True,scope='Material decoder boundary contract, not a complete dynamics task')
    (ROOT/'outputs/direct_v37/material_boundary_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(report)

if __name__=='__main__':main()
