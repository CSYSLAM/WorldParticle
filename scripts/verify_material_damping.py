"""Independent pinned-Newton kernel and scalar energy checks for damping."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
import numpy as np
import torch
import warp as wp
from newton._src.solvers.vbd.particle_vbd_kernels import (
    evaluate_volumetric_neo_hookean_force_and_hessian as tet,
    evaluate_neo_hookean_membrane_force_hessian as tri,
    evaluate_dihedral_angle_based_bending_force_hessian as bend,
)
from wp_vbd.material_damping import damping_system,damping_potential,metric_coordinate,metric_jacobian

@wp.kernel
def reference(old:wp.array[wp.vec3],pos:wp.array[wp.vec3],ids:wp.array2d[int],angle:wp.array[float],length:wp.array[float],family:int,force:wp.array[wp.vec3],blocks:wp.array[wp.mat33]):
    i=wp.tid()
    f=wp.vec3(0.0);h=wp.mat33(0.0);f0=wp.vec3(0.0);h0=wp.mat33(0.0)
    if family==0:
        f,h=tet(0,i,old,pos,ids,wp.identity(3,float),1.0,1.0,2.0,0.01)
        f0,h0=tet(0,i,old,pos,ids,wp.identity(3,float),1.0,1.0,0.0,0.01)
    elif family==1:
        f,h=tri(0,i,pos,old,ids,wp.identity(2,float),0.5,1.0,1.0,2.0,0.01)
        f0,h0=tri(0,i,pos,old,ids,wp.identity(2,float),0.5,1.0,1.0,0.0,0.01)
    else:
        f,h=bend(0,i,pos,old,ids,angle,length,1.0,2.0,0.01)
        f0,h0=bend(0,i,pos,old,ids,angle,length,1.0,0.0,0.01)
    force[i]=f-f0;blocks[i]=h-h0

def main():
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init()
    torch.manual_seed(15);torch.use_deterministic_algorithms(True)
    results=[]
    for family in range(3):
        rest=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],np.float32)
        if family==1:rest=rest[:3]
        if family==2:rest=np.array([[.2,1,.1],[.3,-1,-.1],[0,0,0],[1,0,0]],np.float32)
        old=rest+.025*np.random.default_rng(11).normal(size=rest.shape).astype(np.float32)
        pos=old+.015*np.random.default_rng(12).normal(size=rest.shape).astype(np.float32)
        count=len(pos);ids=np.arange(count,dtype=np.int32)[None]
        f=wp.zeros(count,dtype=wp.vec3,device='cuda:0');h=wp.zeros(count,dtype=wp.mat33,device='cuda:0')
        wp.launch(reference,count,[wp.array(old,dtype=wp.vec3),wp.array(pos,dtype=wp.vec3),wp.array(ids,dtype=int),wp.array([0.],dtype=float),wp.array([1.],dtype=float),family,f,h],device='cuda:0')
        def t(value,dtype=torch.float64):return torch.as_tensor(value,dtype=dtype,device='cuda:0')
        scene=SimpleNamespace(material_damping_flags=tuple(i==family for i in range(3)),tets=t(ids if family==0 else np.empty((0,4)),torch.long),triangles=t(ids if family==1 else np.empty((0,3)),torch.long),tet_Dm=t(np.eye(3)[None]),tri_Dm=t(np.eye(2)[None]),tet_material=t([[1,1,2]]),tri_material=t([[1,1,2,0,0]]),tet_volume=t([1/6]),tri_area=t([.5]),bend_edges=t(ids,torch.long),bending_indices=t([0],torch.long),bend_material=t([[1,2]]),bend_length=t([1]))
        x=t(pos)[None].requires_grad_(True);previous=t(old)[None]
        r,diagonal,_=damping_system(scene,x,previous,.01)
        gradient=torch.autograd.grad(damping_potential(scene,x,previous,.01).sum(),x)[0]
        force_error=float((r+t(f.numpy())[None]).abs().max()/r.abs().max().clamp_min(1))
        block_error=float((diagonal-t(h.numpy())[None]).abs().max()/diagonal.abs().max().clamp_min(1))
        energy_error=float((r-gradient).abs().max()/r.abs().max().clamp_min(1))
        assert max(force_error,block_error)<2e-5,(family,force_error,block_error)
        assert energy_error<1e-10,(family,energy_error)
        a=.7;rotation=t([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        moved=previous@rotation.T+t([.2,-.3,.7])
        objective_force=damping_system(scene,moved,previous,.01)[0]
        rotation_error=float(objective_force.abs().max())
        assert rotation_error<1e-10,(family,rotation_error)
        # The C metric must annihilate infinitesimal rigid rotation even at
        # high stiffness; projected J_F does not have this property.
        null_error=None
        if family<2:
            key='tets' if family==0 else 'triangles'
            _,deformation=metric_coordinate(scene,previous,key)
            jac=metric_jacobian(scene,deformation,key)
            tangent=torch.linalg.cross(t([.3,-.2,.4]).expand_as(previous),previous)
            null_error=float(torch.einsum('brcsi,brsi->brc',jac,tangent[:,getattr(scene,key)]).abs().max())
            assert null_error<1e-12,null_error
        results.append({'family':['tet','membrane','bending'][family],'newton_force_relative_error':force_error,'newton_GN_block_relative_error':block_error,'potential_gradient_relative_error':energy_error,'rigid_rotation_force_max':rotation_error,'coarse_rotation_null_error':null_error})
    report={'status':'PASS','newton_sha':'25298aea1691e060c86f95e8d2b773c898c006d3','checks':results}
    path=ROOT/'reports/official_demos/material_verification.json';path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
