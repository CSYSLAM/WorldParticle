"""Compare rotating finite-radius contact and transported anchors to Newton."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,'/home/oem/code/engine/newton')
import numpy as np
import torch
import warp as wp
from newton._src.sim.contacts import contact_surface_point
from newton._src.solvers.vbd.rigid_vbd_kernels import compute_projected_isotropic_friction
from wp_vbd.data import State
from wp_vbd import math3d as so3
from wp_vbd.mixed_physics import plane_system


@wp.kernel
def expected(now:wp.array[wp.transform],old:wp.array[wp.transform],mu:wp.array[float],force:wp.array[wp.spatial_vector],ll:wp.array[wp.mat33],al:wp.array[wp.mat33],aa:wp.array[wp.mat33]):
    i=wp.tid();normal=wp.vec3(0,0,1);radius=.015
    local=wp.vec3(0,0,-.05)
    offset=wp.quat_rotate_inv(wp.transform_get_rotation(old[i]),-radius*normal)
    axis=wp.transform_point(now[i],local)
    surface=contact_surface_point(now[i],local,offset)
    previous=contact_surface_point(old[i],local,offset)
    load=5000.*wp.max(0.,.01+radius-axis[2])
    fn=load*normal
    ft,kt=compute_projected_isotropic_friction(mu[i],load,normal,surface-previous,.01/120.)
    origin=wp.transform_get_translation(now[i]);rn=axis-origin;rt=surface-origin
    force[i]=wp.spatial_vector(fn+ft,wp.cross(rn,fn)+wp.cross(rt,ft))
    kn=5000.*wp.outer(normal,normal)
    ll[i]=kn+kt;al[i]=wp.skew(rn)*kn+wp.skew(rt)*kt
    aa[i]=wp.transpose(wp.skew(rn))*kn*wp.skew(rn)+wp.transpose(wp.skew(rt))*kt*wp.skew(rt)


def main():
    torch.set_num_threads(2);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init()
    t=lambda v:torch.tensor(v,device='cuda',dtype=torch.float32)
    old_q=so3.exp(t([[0,0,0],[0,0,0],[.05,-.05,.03]]))[None]
    q=so3.multiply(so3.exp(t([[.1,.2,.05],[-.2,.1,.1],[.05,.1,-.04]]))[None],old_q)
    x=t([[[.004,.002,.065],[.004,.002,.065],[.005,-.001,.065]]]);old_x=t([[[0,0,.07],[0,0,.07],[.001,-.001,.07]]])
    zero=torch.zeros_like(x)
    current,start=State(x,q,zero,zero),State(old_x,old_q,zero,zero)
    scene=SimpleNamespace(n=3,site_owner=torch.arange(3,device='cuda'),site_local=t([[0,0,-.05]]*3),site_radius=t([.015]*3),site_margin=t([.01]*3),site_mu=t([.4,0,.65]),contact_ke=t(5000),contact_kd=t(0),friction_epsilon=t(.01),plane_height=t(0),axis_z=t([0,0,1]),axis_xy=t([1,1,0]),box_sites=[])
    gradient,metric,*_=plane_system(scene,current,start,1/120)
    poses=wp.array(torch.cat((x[0],q[0]),-1).cpu().numpy(),dtype=wp.transform,device='cuda')
    previous=wp.array(torch.cat((old_x[0],old_q[0]),-1).cpu().numpy(),dtype=wp.transform,device='cuda')
    coeff=wp.array(scene.site_mu.cpu().numpy(),device='cuda');f=wp.zeros(3,dtype=wp.spatial_vector,device='cuda');blocks=[wp.zeros(3,dtype=wp.mat33,device='cuda') for _ in range(3)]
    wp.launch(expected,dim=3,inputs=[poses,previous,coeff],outputs=[f,*blocks],device='cuda')
    reference=f.numpy();force_error=float(np.abs(-gradient[0].cpu().numpy()-reference).max()/max(1.,np.abs(reference).max()))
    h=np.zeros((3,6,6),np.float32);h[:,:3,:3]=blocks[0].numpy();h[:,3:,:3]=blocks[1].numpy();h[:,:3,3:]=blocks[1].numpy().swapaxes(-1,-2);h[:,3:,3:]=blocks[2].numpy()
    metric_error=float(np.abs(metric[0].cpu().numpy()-h).max()/max(1.,np.abs(h).max()))
    assert force_error<2e-6 and metric_error<2e-6,(force_error,metric_error)
    actual=-gradient[0].cpu().numpy();actual_h=metric[0].cpu().numpy()
    relative=lambda a,b:float(np.max(np.abs(a-b))/max(1.,float(np.max(np.abs(b)))))
    by_units={'force_N':relative(actual[:,:3],reference[:,:3]),'torque_Nm':relative(actual[:,3:],reference[:,3:]),'linear_metric_N_per_m':relative(actual_h[:,:3,:3],h[:,:3,:3]),'cross_metric':relative(actual_h[:,3:,:3],h[:,3:,:3]),'angular_metric_Nm_per_rad':relative(actual_h[:,3:,3:],h[:,3:,3:])}
    assert all(value<1e-5 for value in by_units.values()),by_units
    report={'status':'PASS','contract':'finite_elastic_plane_ipc_v1','source':'Newton PRE_INIT transported contact_surface_point plus regularized Coulomb local function','cases':3,'force_and_torque_relative_error':force_error,'coupled_6D_metric_relative_error':metric_error,'zero_mu_horizontal_force':float(gradient[0,1,:2].abs().max()),'scope':'Local rotating capsule contacts; no full solver call or general-contact guarantee'}
    report['relative_errors_by_unit']=by_units
    path=ROOT/'reports/mixed_response_v1/capsule_contact.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
