"""Check detected intrinsic bending modes against finite geometry and energy."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from wp_vbd.data import State
from wp_vbd.mixed_experiment import load_sample,select
from wp_vbd.mixed_state import MixedScene
from wp_vbd.mixed_solver import geometry_scale,apply_update
from wp_vbd.material_damping import metric_coordinate,metric_jacobian

def main():
    torch.manual_seed(72);torch.use_deterministic_algorithms(True)
    original,states=load_sample(ROOT/'.local/official_v5/default/cloth_train.npz')
    scene=MixedScene({k:v.double() if v.is_floating_point() else v for k,v in original.values.items()},original.metadata)
    assert len(scene.bending_plans)==1
    plan=scene.bending_plans[0]
    start=State(*(getattr(select(states,slice(0,1)),k).double() for k in ('x','q','v','omega')))
    modes=plan.modes(start);coefficients=modes.new_tensor([[.8,-.3,.2,.1,-.1,.15]])
    update=start.x.new_zeros(1,scene.n,6).index_copy(1,plan.mobile,torch.einsum('bnip,bp->bni',modes,coefficients))
    scene.use_collective_retraction=True;scene.use_bending_retraction=True
    moved=apply_update(scene,start,update,torch.ones(1,scene.n,device=scene.device))
    edges=torch.cat((scene.triangles[:,[0,1]],scene.triangles[:,[1,2]],scene.triangles[:,[2,0]]),0)
    before=(start.x[:,edges[:,1]]-start.x[:,edges[:,0]]).norm(dim=-1)
    after=(moved.x[:,edges[:,1]]-moved.x[:,edges[:,0]]).norm(dim=-1)
    length_error=float(((after-before)/before).abs().max());assert length_error<1e-5,length_error
    assert torch.equal(moved.x[:,~scene.movable],start.x[:,~scene.movable])
    assert torch.equal(apply_update(scene,start,update*0,torch.ones(1,scene.n,device=scene.device)).x,start.x)
    epsilon=1e-6
    positive=apply_update(scene,start,update,torch.ones(1,scene.n,device=scene.device)*epsilon)
    negative=apply_update(scene,start,update,torch.ones(1,scene.n,device=scene.device)*-epsilon)
    tangent_error=float(((positive.x-negative.x)/(2*epsilon)-update[...,:3]).abs().max());assert tangent_error<1e-8,tangent_error
    argument=update.detach().clone().requires_grad_(True);direction=torch.randn_like(update)*scene.dof
    weight=torch.randn_like(start.x)
    fn=lambda value:(apply_update(scene,start,value,torch.ones(1,scene.n,device=scene.device)).x*weight).sum()
    exact=(torch.autograd.grad(fn(argument),argument)[0]*direction).sum()
    fd=(fn(argument+epsilon*direction)-fn(argument-epsilon*direction))/(2*epsilon)
    gradient_error=float((exact-fd).abs()/exact.abs().clamp_min(1));assert gradient_error<1e-7,gradient_error
    _,f=metric_coordinate(scene,start.x,'triangles');jac=metric_jacobian(scene,f,'triangles')
    field=start.x.new_zeros(1,scene.n,3,6).index_copy(1,plan.mobile,modes[:,:,:3])
    strain=torch.einsum('brcsi,brsiq->brcq',jac,field[:,scene.triangles])
    strain_error=float(strain.abs().max());assert strain_error<2e-5,strain_error
    low=State(start.x-start.x.new_tensor([0,0,1.5]),start.q,start.v,start.omega)
    proposal=update*8;scale,valid=geometry_scale(scene,low,proposal)
    clearance=float('inf')
    for alpha in torch.linspace(0,1,101):
        trial=apply_update(scene,low,proposal,scale*alpha)
        clearance=min(clearance,float(trial.x[:,scene.site_owner,2].min()))
    assert bool(valid.all()) and clearance>=0,clearance
    stretch,_=load_sample(ROOT/'.local/official_v5/controlled/stretch_train.npz')
    assert len(stretch.bending_plans)==0
    report={'status':'PASS','sections':len(plan.sections),'modes':modes.shape[-1],'new_neural_parameters':0,'maximum_relative_edge_length_error':length_error,'maximum_membrane_strain_direction':strain_error,'proposal_tangent_error':tangent_error,'backward_FD_relative_error':gradient_error,'minimum_sampled_plane_clearance':clearance,'fixed_positions_bit_exact':True,'zero_update_bit_exact':True,'two_fixed_edges_declined':True,'scope':'Geometry-detected planar grid with one fully pinned edge; bounded section arcs plus local strain remainder.'}
    (ROOT/'reports/official_demos/bending_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
