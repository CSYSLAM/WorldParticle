"""Compare a bidirectional attachment to Newton local functions, not VBD step."""

import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,'/home/oem/code/engine/newton')

import numpy as np
import torch
import warp as wp

from newton._src.solvers.vbd.rigid_vbd_kernels import evaluate_body_particle_attachment_particle_force_hessian, _point_force_to_body_torque_and_hessian
from wp_vbd import math3d as so3
from wp_vbd.attachments import particle_body_attachment


@wp.kernel
def reference(particle:wp.array[wp.vec3],pose:wp.array[wp.transform],com:wp.array[wp.vec3],anchor:wp.array[wp.vec3],ke:wp.array[float],force:wp.array[wp.vec3],torque:wp.array[wp.vec3],ll:wp.array[wp.mat33],al:wp.array[wp.mat33],aa:wp.array[wp.mat33]):
    i=wp.tid()
    f,h=evaluate_body_particle_attachment_particle_force_hessian(particle[i],particle[i],pose[i],pose[i],anchor[i],ke[i],0.,1./120.)
    arm=wp.transform_point(pose[i],anchor[i])-wp.transform_point(pose[i],com[i])
    t,cross,angular=_point_force_to_body_torque_and_hessian(arm,-f,h)
    force[i]=f;torque[i]=t;ll[i]=h;al[i]=cross;aa[i]=angular


def main():
    torch.set_num_threads(2);torch.manual_seed(20261030)
    dtype=torch.float64
    particle=torch.randn(2,3,3,dtype=dtype)
    center=torch.randn_like(particle)
    q=so3.exp(torch.randn_like(particle)*.3)
    local=torch.randn(3,3,dtype=dtype)*.1
    ke=torch.tensor([100.,1000.,2000.],dtype=dtype)
    result=particle_body_attachment(particle,center,q,local,ke)
    direction=torch.randn(2,3,2,6,dtype=dtype);direction[:,:,0,3:]=0
    def energy(scale):
        qq=so3.multiply(so3.exp(scale*direction[:,:,1,3:]),q)
        return particle_body_attachment(particle+scale*direction[:,:,0,:3],center+scale*direction[:,:,1,:3],qq,local,ke).energy.sum()
    epsilon=1e-6
    finite=(energy(epsilon)-energy(-epsilon))/(2*epsilon)
    analytic=(result.residual*direction).sum()
    derivative_error=float((finite-analytic).abs()/analytic.abs().clamp_min(1))
    assert derivative_error<1e-8,derivative_error
    force=-result.residual
    linear=float(force[...,:3].sum(-2).abs().max())
    moment=torch.linalg.cross(particle,force[:,:,0,:3])+torch.linalg.cross(center,force[:,:,1,:3])+force[:,:,1,3:]
    angular=float(moment.abs().max())
    assert linear<1e-10 and angular<1e-10,(linear,angular)
    solved=particle_body_attachment(center+so3.rotate(q,local),center,q,local,ke)
    assert torch.count_nonzero(solved.residual)==0
    delta=torch.zeros_like(direction,requires_grad=True)
    evaluation=particle_body_attachment(particle+delta[:,:,0,:3],center+delta[:,:,1,:3],so3.multiply(so3.exp(delta[:,:,1,3:]),q),local,ke)
    evaluation.energy.sum().backward()
    autograd=float((delta.grad-result.residual).abs().max())
    assert autograd<1e-9,autograd

    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init()
    position=particle[0].float().cuda();origin=center[0].float().cuda()
    orientation=q[0].float().cuda();com=torch.tensor([[.02,.01,-.03]]*3,device='cuda')
    body_center=origin+so3.rotate(orientation,com)
    body_anchor=local.float().cuda()+com
    actual=particle_body_attachment(position[None],body_center[None],orientation[None],local.float().cuda(),ke.float().cuda())
    data=lambda value,kind:wp.array(value.detach().cpu().numpy(),dtype=kind,device='cuda')
    force_out=wp.zeros(3,dtype=wp.vec3,device='cuda');torque_out=wp.zeros_like(force_out)
    blocks=[wp.zeros(3,dtype=wp.mat33,device='cuda') for _ in range(3)]
    wp.launch(reference,dim=3,inputs=[data(position,wp.vec3),data(torch.cat((origin,orientation),-1),wp.transform),data(com,wp.vec3),data(body_anchor,wp.vec3),data(ke.float(),float)],outputs=[force_out,torque_out,*blocks],device='cuda')
    relative=lambda a,b:float(np.max(np.abs(a-b))/max(1.,float(np.max(np.abs(b)))))
    force_error=relative(-actual.residual[0,:,0,:3].cpu().numpy(),force_out.numpy())
    torque_error=relative(-actual.residual[0,:,1,3:].cpu().numpy(),torque_out.numpy())
    h=np.zeros((3,6,6),np.float32);h[:,:3,:3]=blocks[0].numpy();h[:,3:,:3]=blocks[1].numpy();h[:,:3,3:]=blocks[1].numpy().swapaxes(-1,-2);h[:,3:,3:]=blocks[2].numpy()
    block_error=relative(actual.diagonal[0,:,1].cpu().numpy(),h)
    assert max(force_error,torque_error,block_error)<1e-5,(force_error,torque_error,block_error)
    report={'status':'PASS','energy_directional_derivative_relative_error':derivative_error,'autograd_residual_max_error':autograd,'internal_force_balance_error':linear,'internal_angular_balance_error':angular,'newton_particle_force_relative_error':force_error,'newton_body_torque_relative_error':torque_error,'newton_body_GN_block_relative_error':block_error,'exact_zero_gap_zero_residual':True,'teacher_full_solver_used':False,'newton_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip(),'scope':'Finite elastic local particle-body attachment, zero damping; not yet whole-scene coupling or a trained deployment.'}
    directory=ROOT/'reports/coupling_v3';directory.mkdir(exist_ok=True)
    (directory/'attachment_operator.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
