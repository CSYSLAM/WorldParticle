"""Verify that contact trust permits learned seed-error compensation only."""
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
    from wp_vbd.contact_correction_cache import snapshot,restore
    from wp_vbd.data import State
    torch.set_num_threads(1);dtype=torch.float64
    owners=torch.tensor([[0,1]]);body=torch.tensor([True,False,True])
    ports=PointPorts(owners,torch.eye(2,dtype=dtype)[None],torch.tensor([[True,False]]),torch.zeros(1,2,3,dtype=dtype),body)
    soft=SoftSurfacePorts(ports,torch.tensor([0]),torch.tensor([0]),torch.tensor([[1,-1,-1]]),torch.tensor([1]),
        torch.tensor([-1]),torch.tensor([[0.,0.,1.]],dtype=dtype),torch.tensor([.002],dtype=dtype),
        torch.zeros(1,dtype=dtype),torch.zeros(1,3,dtype=dtype))
    scene=NS(n=3,device='cpu',world=2,body=body,kind=torch.tensor([2,0,2]),body_com=torch.zeros(3,3,dtype=dtype),metadata={},
        joint_spec=NS(owners=torch.tensor([[2,0]]),drive_k=torch.ones(1,1),drive_d=torch.zeros(1,1),enabled=torch.tensor([True])))
    material=NS(friction=torch.ones(1,dtype=dtype),stiffness=torch.full((1,),1e5,dtype=dtype))
    scene.candidates=NS(soft=soft,soft_material=material)
    x=torch.zeros(1,3,3,dtype=dtype);q=torch.zeros(1,3,4,dtype=dtype);q[...,3]=1
    start=State(x,q,x.clone(),x.clone());seed=State(x.clone(),q,x.clone(),x.clone());seed.x[:,1,0]=.001
    point,jac,depth=soft.geometry(seed,scene.body_com)
    row=dict(point=point,jacobian=jac,raw_depth=depth,normal_load=depth*material.stiffness,
        tangent_force=torch.zeros(1,1,3,dtype=dtype),force_eligible=torch.ones(1,1,dtype=torch.bool))
    contact={'soft_rows':row};inverse=torch.eye(6,dtype=dtype)[None,None].expand(1,3,-1,-1).clone();inverse[:,2]=0
    velocity=torch.zeros(1,3,6,dtype=dtype);velocity[:,1,0]=.1
    zero=torch.zeros(1,3,2,6,dtype=dtype)
    def run(value,**kwargs):
        return filter_fields(scene,seed,start,value,.01,contact,inverse,preserve_relative=True,
            allow_seed_slip_correction=True,seed_velocity=velocity,**kwargs)[0]
    torch.testing.assert_close(run(zero),zero)
    corrective=zero.clone();corrective[:,1,:,0]=-.0005;corrective.requires_grad_()
    allowed=run(corrective)
    torch.testing.assert_close(allowed,corrective)
    old,_=filter_fields(scene,seed,start,corrective,.01,contact,inverse,preserve_relative=True)
    assert (old[:,1]-old[:,0]).norm(dim=-1).max()<1.1e-7
    scene.kind[1]=1
    torch.testing.assert_close(run(corrective),old,rtol=0,atol=1e-15)
    surface=run(corrective,allow_surface_slip_correction=True)
    torch.testing.assert_close(surface,allowed,rtol=0,atol=0)
    normal=zero.clone();normal[:,1,:,2]=.0001
    bounded=run(normal,allow_surface_slip_correction=True,allow_surface_normal_correction=True)
    torch.testing.assert_close(bounded,normal)
    excessive=normal*100
    bounded=run(excessive,allow_surface_slip_correction=True,allow_surface_normal_correction=True)
    normal_cap=.00025*(.01*180)**2
    assert (bounded[:,1,:,2]-bounded[:,0,:,2]).abs().max()<=normal_cap+1.1e-7
    bounded=run(-excessive,allow_surface_slip_correction=True,allow_surface_normal_correction=True)
    assert (bounded[:,1,:,2]-bounded[:,0,:,2]).abs().max()<=normal_cap+1.1e-7
    torch.testing.assert_close(run(zero,allow_surface_slip_correction=True,allow_surface_normal_correction=True),zero,rtol=0,atol=0)
    torch.testing.assert_close(run(zero,allow_surface_slip_correction=True),zero,rtol=0,atol=0)
    material.friction.zero_()
    stopped=run(corrective,allow_surface_slip_correction=True)
    assert (stopped[:,1]-stopped[:,0]).norm(dim=-1).max()<1.1e-7
    material.friction.fill_(1)
    row['tangent_force'][...,0]=row['normal_load']
    exhausted=run(corrective,allow_surface_slip_correction=True)
    assert (exhausted[:,1]-exhausted[:,0]).norm(dim=-1).max()<1.1e-7
    row['tangent_force'].zero_()
    row['raw_depth'].zero_();torch.testing.assert_close(run(corrective,allow_surface_slip_correction=True),corrective)
    row['raw_depth'].fill_(.002)
    scene.kind[1]=0
    torch.testing.assert_close(run(corrective,allow_surface_slip_correction=True),allowed,rtol=0,atol=0)
    torch.testing.assert_close(run(corrective,allow_surface_slip_correction=True,allow_surface_normal_correction=True),allowed,rtol=0,atol=0)
    # Continuing the slip is blocked; overshoot is clipped at zero seed slip.
    worsening=zero.clone();worsening[:,1,:,0]=.0005
    assert (run(worsening)[:,1]-run(worsening)[:,0]).norm(dim=-1).max()<1.1e-7
    wrong=worsening.clone().requires_grad_();blocked=run(wrong)
    post_error=(blocked[:,1,:,0]-blocked[:,0,:,0]+.0005).square().sum()
    post_grad=torch.autograd.grad(post_error,wrong,retain_graph=True)[0]
    raw_error=(wrong[:,1,:,0]-wrong[:,0,:,0]+.0005).square().sum()
    raw_grad=torch.autograd.grad(raw_error,wrong)[0]
    assert post_grad.abs().max()<1e-9 and raw_grad.abs().max()>1e-4
    over=zero.clone();over[:,1,:,0]=-.004
    clipped=run(over);relative=clipped[:,1,:,0]-clipped[:,0,:,0]
    assert bool((relative>=-.00100011).all())
    material.friction.zero_()
    assert (run(corrective)[:,1]-run(corrective)[:,0]).norm(dim=-1).max()<1.1e-7
    material.friction.fill_(1)
    row['tangent_force'][...,0]=row['normal_load']
    assert (run(corrective)[:,1]-run(corrective)[:,0]).norm(dim=-1).max()<1.1e-7
    row['tangent_force'].zero_()
    row['raw_depth'].zero_();torch.testing.assert_close(run(corrective),corrective)
    row['raw_depth'].fill_(.002)
    torch.testing.assert_close((corrective-allowed).sum(1),torch.zeros(1,2,6,dtype=dtype))
    allowed.square().sum().backward();assert torch.isfinite(corrective.grad).all() and corrective.grad.norm()>0
    packet=snapshot(scene,contact,inverse,velocity)
    restored_scene=NS(**{k:v for k,v in vars(scene).items() if k not in ('candidates','joint_spec')})
    restored_contact,restored_inverse,restored_velocity=restore(restored_scene,packet)
    restored,_=filter_fields(restored_scene,seed,start,corrective.detach(),.01,restored_contact,restored_inverse,
        preserve_relative=True,allow_seed_slip_correction=True,seed_velocity=restored_velocity)
    torch.testing.assert_close(restored,allowed.detach())
    result=dict(status='PASS',zero_network_no_synthetic_sticking=True,
        corrective_gradient_survives_old_projection=True,slip_acceleration_and_reversal_bounded=True,
        zero_friction_and_exhausted_capacity_no_compensation=True,release_free=True,
        frozen_contact_cache_roundtrip=True,scope='Local algebra and gradients; no optimizer updates or task-quality claim')
    result['raw_teacher_auxiliary_loss_escapes_clipped_wrong_sign_dead_zone']=True
    result['cloth_keeps_original_relative_increment_rule']=True
    result['explicit_surface_flag_enables_supervised_cancellation']=True
    result['surface_zero_N_zero_friction_exhausted_capacity_release_checked']=True
    result['volume_outputs_bit_exact_with_surface_flag']=True
    result['surface_normal_correction_bounded_by_depth_and_h_squared']=True
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
