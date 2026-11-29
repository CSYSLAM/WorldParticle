"""Check force-limited static grasp completion, not a pose attachment."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    import torch
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.soft_surface_ports import SoftSurfacePorts
    from wp_vbd.contact_response_trust import filter_fields
    from wp_vbd.data import State
    torch.set_num_threads(1);dtype=torch.float64
    owners=torch.tensor([[0,1]]);body=torch.tensor([True,False,True])
    ports=PointPorts(owners,torch.eye(2,dtype=dtype)[None],torch.tensor([[True,False]]),torch.zeros(1,2,3,dtype=dtype),body)
    soft=SoftSurfacePorts(ports,torch.tensor([0]),torch.tensor([0]),torch.tensor([[1,-1,-1]]),torch.tensor([1]),
        torch.tensor([-1]),torch.tensor([[0.,0.,1.]],dtype=dtype),torch.tensor([.002],dtype=dtype),torch.zeros(1,dtype=dtype),torch.zeros(1,3,dtype=dtype))
    scene=NS(n=3,world=2,device='cpu',body=body,kind=torch.tensor([3,0,3]),body_com=torch.zeros(3,3,dtype=dtype),metadata={},
        joint_spec=NS(owners=torch.tensor([[2,0]]),drive_k=torch.ones(1,1),drive_d=torch.zeros(1,1),enabled=torch.tensor([True])))
    material=NS(friction=torch.ones(1,dtype=dtype),stiffness=torch.full((1,),1e5,dtype=dtype));scene.candidates=NS(soft=soft,soft_material=material)
    x=torch.zeros(1,3,3,dtype=dtype);q=torch.zeros(1,3,4,dtype=dtype);q[...,3]=1
    start=State(x,q,x.clone(),x.clone());seed=State(x.clone(),q,x.clone(),x.clone());seed.x[:,1,0]=.001
    point,jac,depth=soft.geometry(seed,scene.body_com)
    row=dict(point=point,jacobian=jac,raw_depth=depth,normal_load=depth*material.stiffness,tangent_force=torch.zeros(1,1,3,dtype=dtype),force_eligible=torch.ones(1,1,dtype=torch.bool))
    inverse=torch.eye(6,dtype=dtype)[None,None].expand(1,3,-1,-1).clone();inverse[:,2]=0
    velocity=torch.zeros(1,3,6,dtype=dtype);velocity[:,1,0]=.1;zero=torch.zeros(1,3,2,6,dtype=dtype)
    def run():return filter_fields(scene,seed,start,zero,.01,{'soft_rows':row},inverse,preserve_relative=True,seed_velocity=velocity,complete_grasp_friction=True)[0]
    out=run();relative=out[:,1,:,0]-out[:,0,:,0]
    assert (relative+.001).abs().max()<1.1e-7
    torch.testing.assert_close(out[:,:2].sum(1),torch.zeros(1,2,6,dtype=dtype),rtol=0,atol=1e-15)
    material.friction.fill_(.001);limited=run()
    budget=(material.friction*row['normal_load']*.01**2).item()
    assert limited.abs().sum()/2<=budget+1e-14
    assert (limited[:,1,:,0]-limited[:,0,:,0]+.001).min()>0
    material.friction.zero_();torch.testing.assert_close(run(),zero)
    material.friction.fill_(1);row['raw_depth'].zero_();torch.testing.assert_close(run(),zero)
    row['raw_depth'].fill_(.002);scene.joint_spec.enabled.zero_();torch.testing.assert_close(run(),zero)
    scene.joint_spec.enabled.fill_(True);scene.kind[1]=1;torch.testing.assert_close(run(),zero)
    result=dict(status='PASS',physical_repair_can_reduce_A1_slip_with_zero_N=True,
        equal_and_opposite_correction=True,shared_force_budget_across_two_fields_and_sweeps=True,
        insufficient_friction_preserves_remaining_sliding=True,zero_friction_release_and_free_support_no_repair=True,
        cloth_not_repaired=True,scope='Physical local completion algebra only; full tasks and deformation still require audit')
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
