"""Independent energy, momentum, GN and winding checks for general joint rows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from wp_vbd import math3d as so3
from wp_vbd.general_joint_rows import coordinates,evaluate


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--report',type=Path);args=parser.parse_args()
    if args.report and args.report.exists():raise FileExistsError(args.report)
    torch.set_num_threads(1);torch.manual_seed(941);torch.set_default_dtype(torch.float64)
    count=30;eye=torch.eye(3);identity=torch.tensor([0.,0.,0.,1.]);mode=torch.tensor([0,1,0,2,3]*6)
    basis=so3.matrix(so3.exp(.2*torch.randn(count,3))).transpose(-1,-2).contiguous()
    linear_axes=basis.clone();angular_axes=basis.clone()
    linear_count=torch.tensor([0,0,1,2,3]*6);angular_count=torch.tensor([0,1,0,2,3]*6)
    linear_axes*=torch.arange(3)[None,:,None]<linear_count[:,None,None]
    angular_axes*=torch.arange(3)[None,:,None]<angular_count[:,None,None]
    lp=eye-torch.einsum('jic,jid->jcd',linear_axes,linear_axes)
    ap=eye-torch.einsum('jic,jid->jcd',angular_axes,angular_axes)
    ap[::5]=0 # ball joints; no angular structural rows or drives
    frames=torch.cat((.1*torch.randn(count,2,3),so3.exp(.1*torch.randn(count,2,3))),-1)
    x=.2*torch.randn(1,count,2,3);q=so3.exp(.2*torch.randn(1,count,2,3));com=.04*torch.randn(count,2,3)
    axis_mask=torch.cat((linear_axes.norm(dim=-1)>0,angular_axes.norm(dim=-1)>0),-1)
    spec=SimpleNamespace(frames=frames,rest_parent=so3.multiply(q[0,:,0],frames[:,0,3:]),rest_child=so3.multiply(q[0,:,1],frames[:,1,3:]),angular_mode=mode,linear_projector=lp,angular_projector=ap,linear_axes=linear_axes,angular_axes=angular_axes,coordinate_offset=torch.zeros(count,6),stiffness=10**(2*torch.rand(count,6)),damping=torch.rand(count,6),drive_k=20*torch.rand(count,6)*axis_mask,drive_d=torch.rand(count,6)*axis_mask,lower=torch.full((count,6),-.15),upper=torch.full((count,6),.2),limit_k=30*torch.rand(count,6)*axis_mask,limit_d=torch.rand(count,6)*axis_mask,enabled=torch.ones(count,dtype=torch.bool))
    spec.enabled[-1]=False
    spec.lower[1::7]=-torch.inf;spec.upper[1::7]=torch.inf;spec.limit_k[1::7]=0;spec.limit_d[1::7]=0
    dt=1/600;start=coordinates(spec,x,q,com)
    perturb=.02*torch.randn(1,count,2,6)
    position=x+perturb[...,:3];rotation=so3.multiply(so3.exp(perturb[...,3:]),q)
    current=coordinates(spec,position,rotation,com,previous_angle=start.axis[...,3])
    target=.3*torch.randn(1,count,6);target_rate=.2*torch.randn(1,count,6)
    result=evaluate(spec,current,start,dt,target,target_rate)
    values=coordinates(spec,position,rotation,com,previous_angle=start.axis[...,3],jacobian=False)
    for name in ('structural','axis','anchors','valid'):assert torch.equal(getattr(values,name),getattr(current,name)),name
    assert values.structural_jacobian is None and values.axis_jacobian is None
    only=evaluate(spec,values,start,dt,target,target_rate,frozen_bound=result['bound_lower'],derivatives=False)
    for name in ('energy','bound_lower','valid'):assert torch.equal(only[name],result[name]),name
    assert only['pair_residual'] is None and only['jacobian'] is None and only['weight'] is None
    try:evaluate(spec,values,start,dt,target,target_rate)
    except ValueError:pass
    else:raise AssertionError('Force request silently accepted missing coordinate Jacobians')
    delta=torch.zeros_like(perturb,requires_grad=True)
    def moved(amount):return coordinates(spec,position+amount[...,:3],so3.multiply(so3.exp(amount[...,3:]),rotation),com,previous_angle=start.axis[...,3])
    def energy(amount):return evaluate(spec,moved(amount),start,dt,target,target_rate,frozen_bound=result['bound_lower'])['energy'].sum()
    analytic=torch.autograd.grad(energy(delta),delta)[0]
    value_only=coordinates(spec,position+delta[...,:3],so3.multiply(so3.exp(delta[...,3:]),rotation),com,previous_angle=start.axis[...,3],jacobian=False)
    value_gradient=torch.autograd.grad(evaluate(spec,value_only,start,dt,target,target_rate,frozen_bound=result['bound_lower'],derivatives=False)['energy'].sum(),delta)[0]
    assert torch.equal(analytic,value_gradient)
    residual_error=float((analytic-result['pair_residual']).abs().max());assert residual_error<1e-8,residual_error
    direction=torch.randn_like(delta);eps=1e-6
    difference=(energy(eps*direction)-energy(-eps*direction))/(2*eps)
    predicted=(result['pair_residual']*direction).sum()
    torch.testing.assert_close(difference,predicted,rtol=2e-7,atol=1e-7)
    jac=result['jacobian'].flatten(-2);dense=torch.einsum('bjci,bjc,bjck->bjik',jac,result['weight'],jac)
    symmetry=float((dense-dense.transpose(-1,-2)).abs().max());minimum=float(torch.linalg.eigvalsh(dense).min())
    assert symmetry<1e-10 and minimum>-1e-9
    force=result['pair_residual'][...,:3];torque=result['pair_residual'][...,3:]
    net_force=force.sum(-2);net_moment=(torque+torch.linalg.cross(position,force)).sum(-2)
    assert float(net_force.abs().max())<1e-9 and float(net_moment.abs().max())<1e-9
    assert not bool(result['pair_residual'][:,-1].any()) and not bool(result['weight'][:,-1].any())
    current.valid[:,-1]=False
    assert bool(evaluate(spec,current,start,dt,target,target_rate)['valid'].all())
    # More than nine turns: principal SO(3) coordinates alone lose this state.
    rod=SimpleNamespace(**spec.__dict__)
    for key,value in spec.__dict__.items():
        if torch.is_tensor(value):setattr(rod,key,value[:1].clone())
    rod.angular_mode[:]=1;rod.angular_axes[:]=0;rod.angular_axes[:,0,2]=1
    rod.frames[:]=0;rod.frames[...,3:]=identity;rod.rest_parent[:]=identity;rod.rest_child[:]=identity
    x0=torch.zeros(1,1,2,3);q0=identity.expand(1,1,2,4).clone();previous=torch.zeros(1,1)
    winding_error=0.
    for angle in torch.linspace(0,19*torch.pi,300):
        trial=q0.clone();trial[:,:,1]=so3.exp(torch.tensor([0.,0.,1.])*angle)
        coordinate=coordinates(rod,x0,trial,torch.zeros(1,2,3),previous_angle=previous)
        primal=coordinates(rod,x0,trial,torch.zeros(1,2,3),previous_angle=previous,jacobian=False)
        assert torch.equal(coordinate.axis,primal.axis) and torch.equal(coordinate.valid,primal.valid)
        previous=coordinate.axis[...,3];winding_error=max(winding_error,float((previous-angle).abs().max()))
    # math3d.log clamps |cos(theta/2)| to 1e-12 exactly at odd pi.
    assert winding_error<5e-12
    gimbal=SimpleNamespace(**{key:value.clone() if torch.is_tensor(value) else value for key,value in vars(rod).items()})
    gimbal.angular_mode[:]=3;gimbal.angular_axes[:]=torch.eye(3)
    for angle in (torch.pi/2-1e-3,torch.pi/2-1e-6,torch.pi/2,torch.pi/2+1e-6):
        trial=q0.clone();trial[:,:,1]=so3.exp(torch.tensor([0.,angle,0.]))
        full=coordinates(gimbal,x0,trial,torch.zeros(1,2,3));primal=coordinates(gimbal,x0,trial,torch.zeros(1,2,3),jacobian=False)
        assert torch.equal(full.axis,primal.axis) and torch.equal(full.valid,primal.valid)
        assert bool(full.valid.all())==(abs(angle-torch.pi/2)>1e-4)
    report={'status':'PASS','joint_cases':count,'coordinate_modes':['BALL','REVOLUTE','PRISMATIC','D6_2_ANGULAR','D6_3_ANGULAR'],'energy_gradient_max_error':residual_error,'directional_derivative_error':float(abs(difference-predicted)),'gn_symmetry_max_error':symmetry,'gn_minimum_eigenvalue':minimum,'internal_force_max_error':float(net_force.abs().max()),'internal_moment_max_error':float(net_moment.abs().max()),'disabled_force_and_metric_zero':True,'infinite_absent_limits_checked':True,'winding_radians':float(previous[0,0]),'winding_max_error':winding_error,'operator_sha256':hashlib.sha256((ROOT/'src/wp_vbd/general_joint_rows.py').read_bytes()).hexdigest(),'training_updates':0,'scope':'Local objective finite-material rows only; no model export, solver integration, history commit/rollback, source discretization equivalence, native task or new training coverage claimed.'}
    report.update(energy_only_values_exact=True,energy_only_pose_gradient_max_error=float((analytic-value_gradient).abs().max()),energy_only_winding_and_gimbal_domain_exact=True,force_requires_coordinate_jacobians=True)
    output=args.report or ROOT/'reports/general_joint_rows_v24/finite_rows.json';output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
