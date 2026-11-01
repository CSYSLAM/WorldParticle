"""Compare joint coordinate/constitutive primitives to pinned local kernels."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
from newton._src.solvers.vbd import rigid_vbd_kernels as source
from newton._src.sim.articulation import eval_angular_coordinates
from wp_vbd import math3d as so3
from wp_vbd.joint_coordinates import log_coordinates,d6_angular_coordinates,anchor_coordinates,drive_limit_force,unwrap_near


@wp.kernel
def coordinates(parent:wp.array[wp.quat],child:wp.array[wp.quat],rest_parent:wp.array[wp.quat],rest_child:wp.array[wp.quat],axes:wp.array[wp.vec3],count:int,output:wp.array[wp.vec3],jacobian:wp.array[wp.mat33]):
    i=wp.tid()
    if count==1:
        value,j=source.compute_kappa_and_jacobian(parent[i],child[i],rest_parent[i],rest_child[i])
        output[i]=value;jacobian[i]=wp.transpose(j)
    else:
        value,j=eval_angular_coordinates(axes,3*i,count,parent[i],child[i])
        output[i]=value;jacobian[i]=j


@wp.kernel
def drive(parameters:wp.array2d[float],duals:wp.array2d[float],dt:float,output:wp.array2d[float]):
    i=wp.tid();a=source.JointAxisDriveLimit()
    a.drive_ke=parameters[i,4];a.material_drive_ke=parameters[i,4];a.drive_kd=parameters[i,5]
    a.lower=parameters[i,6];a.upper=parameters[i,7];a.limit_ke=parameters[i,8];a.material_limit_ke=parameters[i,8];a.limit_kd=parameters[i,9]
    a.target_pos=parameters[i,2];a.target_vel=parameters[i,3]
    has_drive=source._drive_row_applies_force(a.drive_ke,a.drive_kd)
    has_limit=source._limit_row_exists(a.limit_ke,a.lower,a.upper)
    f,h=source._eval_joint_axis_drive_limit(a,parameters[i,0],parameters[i,1],has_drive,has_limit,parameters[i,10],duals[i,0],duals[i,1],1,1.0/dt)
    output[i,0]=f;output[i,1]=h


def main():
    torch.set_num_threads(1);torch.manual_seed(145)
    sha=subprocess.check_output(['git','-C','/home/oem/code/engine/newton','rev-parse','HEAD'],text=True).strip();assert sha=='25298aea1691e060c86f95e8d2b773c898c006d3'
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init()
    count=240;parent=so3.exp(.5*torch.randn(count,3));rest_parent=so3.exp(.3*torch.randn(count,3));rest_child=so3.exp(.4*torch.randn(count,3))
    axes=so3.matrix(so3.exp(.5*torch.randn(count,3))).transpose(-1,-2).contiguous();axes[::2,2]*=-1
    arrays=lambda v,dtype:wp.array(v.detach().contiguous().numpy(),dtype=dtype,device='cpu')
    output=wp.zeros(count,dtype=wp.vec3,device='cpu');jacobian=wp.zeros(count,dtype=wp.mat33,device='cpu');results=[]
    for angular_count in (1,2,3):
        if angular_count==1:child=so3.exp(1.1*torch.randn(count,3))
        else:
            angles=torch.rand(count,3)*5.4-2.7
            if angular_count==2:
                a0=axes[:,0];a2=axes[:,1];a1=torch.linalg.cross(a0,a2);angles[:,1]*=.02
            else:a0,a1,a2=axes.unbind(1);angles[:,1]*=.25
            child=so3.multiply(parent,so3.multiply(so3.multiply(so3.exp(a0*angles[:,:1]),so3.exp(a1*angles[:,1:2])),so3.exp(a2*angles[:,2:3])))
        wp.launch(coordinates,count,[arrays(parent,wp.quat),arrays(child,wp.quat),arrays(rest_parent,wp.quat),arrays(rest_child,wp.quat),arrays(axes.flatten(0,1),wp.vec3),angular_count,output,jacobian],device='cpu')
        if angular_count==1:actual,j=log_coordinates(parent,child,rest_parent,rest_child,source_approx=True)
        else:actual,j,valid=d6_angular_coordinates(axes,angular_count,parent,child);assert bool(valid.all())
        np.testing.assert_allclose(actual.numpy(),output.numpy(),rtol=8e-5,atol=8e-5)
        np.testing.assert_allclose(j.numpy(),jacobian.numpy(),rtol=8e-5,atol=8e-5)
        results.append({'angular_count':angular_count,'cases':count,'max_coordinate_difference':float(np.abs(actual.numpy()-output.numpy()).max()),'max_covector_difference':float(np.abs(j.numpy()-jacobian.numpy()).max()),'left_handed_axes_included':angular_count==3})
    dt=1/600
    q=torch.randn(count);rate=torch.randn(count);target=2*torch.randn(count);target_rate=torch.randn(count)
    drive_k=10**(torch.rand(count)*4);drive_d=torch.rand(count)*3;lower=torch.full((count,),-1.);upper=torch.ones(count);limit_k=10**(torch.rand(count)*4);limit_d=torch.rand(count)*2;support=10**(torch.rand(count)*5)
    drive_k[::7]=0;drive_d[::11]=0;limit_k[::13]=0;lower[::17]=-1e10;upper[::17]=1e10;support[::19]=0
    actual=drive_limit_force(q,rate,target,target_rate,drive_k,drive_d,lower,upper,limit_k,limit_d,dt,support=support)
    parameters=torch.stack((q,rate,target,target_rate,drive_k,drive_d,lower,upper,limit_k,limit_d,support),-1)
    duals=torch.stack((actual['drive_force'],actual['limit_force']),-1);expected=wp.zeros((count,2),dtype=float,device='cpu')
    wp.launch(drive,count,[arrays(parameters,float),arrays(duals,float),dt,expected],device='cpu')
    np.testing.assert_allclose((actual['drive_force']+actual['limit_force']).numpy(),expected.numpy()[:,0],rtol=8e-5,atol=3e-3)
    probe=torch.tensor([.2],dtype=torch.float64,requires_grad=True)
    z=torch.zeros_like(probe);one=torch.ones_like(probe)
    absent=drive_limit_force(probe,z,z,z,one,z,torch.full_like(probe,-torch.inf),torch.full_like(probe,torch.inf),z,z,dt)
    assert all(torch.isfinite(value).all() for value in absent.values())
    (absent['drive_force']+absent['limit_force']).sum().backward();torch.testing.assert_close(probe.grad,one)
    # Exact physical Jacobian against independent finite SO(3) perturbations.
    p=so3.exp(torch.tensor([[.2,-.1,.3]],dtype=torch.float64));c=so3.exp(torch.tensor([[.4,.2,-.3]],dtype=torch.float64));identity=torch.tensor([[0.,0.,0.,1.]],dtype=torch.float64)
    value,covector=log_coordinates(p,c,identity,identity)
    delta=torch.randn(1,3,dtype=torch.float64);eps=1e-6
    plus=log_coordinates(p,so3.multiply(so3.exp(eps*delta),c),identity,identity)[0];minus=log_coordinates(p,so3.multiply(so3.exp(-eps*delta),c),identity,identity)[0]
    torch.testing.assert_close((plus-minus)/(2*eps),(covector@delta[...,None])[...,0],rtol=1e-8,atol=1e-9)
    # Parent-frame anchor derivative must include axis-frame rotation.
    x=torch.tensor([[[.1,0.,.2],[.3,.05,.1]]],dtype=torch.float64);rot=torch.stack((p,c),1);com=torch.tensor([[[.01,0.,.02],[-.02,.01,0.]]],dtype=torch.float64)
    frames=torch.tensor([[[.02,0.,.01,0.,0.,0.,1.],[-.01,.02,0.,0.,0.,0.,1.]]],dtype=torch.float64)
    value,j,anchors,_=anchor_coordinates(x,rot,com,frames);perturb=torch.randn(1,2,6,dtype=torch.float64)
    def moved(amount):return anchor_coordinates(x+amount*perturb[...,:3],so3.multiply(so3.exp(amount*perturb[...,3:]),rot),com,frames)[0]
    fd=(moved(eps)-moved(-eps))/(2*eps);exact=torch.einsum('bcsi,bsi->bc',j,perturb)
    torch.testing.assert_close(fd,exact,rtol=1e-8,atol=1e-9)
    common=torch.cat((torch.linalg.cross(delta[:,None].expand(-1,2,-1),x),delta[:,None].expand(-1,2,-1)),-1)
    assert float(torch.einsum('bcsi,bsi->bc',j,common).abs().max())<1e-12
    theta=torch.tensor([-.1,.1,1.,-2.],dtype=torch.float64);previous=theta+6*torch.pi
    torch.testing.assert_close(unwrap_near(theta,previous),previous,rtol=0,atol=1e-14)
    report={'status':'PASS','coordinate_cases':results,'drive_and_limit_cases':count,'drive_limit_fixed_point_force_matches':True,'pure_drive_damper_and_zero_support_included':True,'infinite_absent_limits_finite_gradient_checked':True,'exact_log_coordinate_jacobian_checked':True,'objective_anchor_jacobian_checked':True,'common_rigid_motion_anchor_nullspace_checked':True,'single_axis_winding_primitive_checked':True,'newton_sha':sha,'operator_sha256':hashlib.sha256((ROOT/'src/wp_vbd/joint_coordinates.py').read_bytes()).hexdigest(),'new_training_admissions':0,'scope':'Independent local coordinate and finite constitutive primitives only. Full joint model export, live controllers, history commit/rollback, mimic and complete neural demo integration remain separate.'}
    directory=ROOT/'reports/general_joint_rows_v24';directory.mkdir(parents=True,exist_ok=True);(directory/'.gitignore').write_text('*.log\n*.npz\n');(directory/'coordinates.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
