"""Check plane force law against pinned Newton and CUDA replay against eager."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(ROOT/'src'))
config=json.loads((ROOT/'configs/live_v2.json').read_text())
sys.path.insert(0,config['newton_root'])

import numpy as np
import torch
import warp as wp
from newton._src.solvers.vbd.rigid_vbd_kernels import _compute_body_particle_contact_force
from wp_vbd.data import load_trajectory,select_state
from wp_vbd.model import SharedSolver
from wp_vbd.physics import plane_contact
from wp_vbd.feasibility import accepted_scale
from wp_vbd.runtime import CapturedStepper


@wp.kernel
def reference_force(x:wp.array[wp.vec3],anchor:wp.array[wp.vec3],force:wp.array[wp.vec3],metric:wp.array[wp.mat33]):
    i=wp.tid()
    if x[i][2] < .01:
        f,h=_compute_body_particle_contact_force(x[i][2],.01,wp.vec3(0,0,1),x[i]-anchor[i],5000.,3.,.4,.01,1./120.,False)
        force[i]=f;metric[i]=h


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache')
    wp.init()
    scene,states=load_trajectory(ROOT/config['data_dir']/'cloth_slide_07.npz','cuda')
    scene.contact_material.copy_(torch.tensor([5000.,3.,.4,.01],device='cuda'))
    x=scene.rest_x[None].clone();x[0,:,2]=torch.linspace(.001,.02,scene.n,device='cuda')
    anchor=x.clone();anchor[0,:,0]-=torch.tensor([0,1e-7,1e-5,.01],device='cuda').repeat(4);anchor[0,:,2]+=.001
    gradient,metric=plane_contact(scene,x,anchor,config['dt'])
    xf=wp.array(x[0].cpu().numpy(),dtype=wp.vec3,device='cuda');af=wp.array(anchor[0].cpu().numpy(),dtype=wp.vec3,device='cuda')
    f=wp.zeros(scene.n,dtype=wp.vec3,device='cuda');h=wp.zeros(scene.n,dtype=wp.mat33,device='cuda')
    wp.launch(reference_force,dim=scene.n,inputs=[xf,af],outputs=[f,h],device='cuda')
    reference=f.numpy();reference_metric=h.numpy()
    force_error=float(np.abs(-gradient[0].cpu().numpy()-reference).max()/max(1.,np.abs(reference).max()))
    metric_error=float(np.abs(metric[0].cpu().numpy()-reference_metric).max()/max(1.,np.abs(reference_metric).max()))
    assert force_error < 1e-6 and metric_error < 1e-6,(force_error,metric_error)
    scene.contact_material[2]=0
    zero_mu,_=plane_contact(scene,x,anchor,config['dt'])
    assert float(zero_mu[...,:2].abs().max()) == 0
    end=x.clone();end[...,2]-=.1
    alpha,valid=accepted_scale(scene,x,end)
    minimum=float((x+alpha[:,None,None]*(end-x))[...,2].min())
    assert bool(valid.all()) and minimum >= 0 and float(alpha)<1
    checkpoint_path=ROOT/config['checkpoint_dir']/'shared.pt'
    checkpoint=torch.load(checkpoint_path,weights_only=True)
    model=SharedSolver(config['model']).cuda().eval();model.load_state_dict(checkpoint['model'])
    cases={}
    for family in config['families']:
        scene,states=load_trajectory(ROOT/config['data_dir']/f'{family}_07.npz','cuda')
        a=select_state(states,slice(0,1));b=a
        graph=CapturedStepper(model,scene,a,config['dt'])
        with torch.no_grad():
            for _ in range(12):
                a,_=model(scene,a,config['dt'],force=torch.zeros_like(a.x),torque=torch.zeros_like(a.omega) if family in ('joint','rod') else None)
                b,d=graph.step(b)
                assert bool(d['accepted'].all())
        errors={key:float((getattr(a,key)-getattr(b,key)).abs().max()) for key in ('x','q','v','omega')}
        # FP32 positions and velocities have different units and error scales:
        # velocity recovery divides position differences by h (=1/120 s).
        tolerances={'x':1e-6,'q':1e-6,'v':2e-5,'omega':2e-5}
        assert all(errors[key] < tolerances[key] for key in errors),(family,errors)
        # An owned output snapshot must survive the next replay.
        retained=b.x.clone()
        graph.step(b)
        assert torch.equal(b.x,retained)
        times=[]
        for _ in range(30):
            torch.cuda.synchronize();start=time.perf_counter();candidate,_=graph.step(b);torch.cuda.synchronize();times.append(time.perf_counter()-start)
        cases[family]={'12_step_eager_replay_max_error_by_field':errors,'tolerances_by_field':tolerances,'owned_snapshot_preserved':True,'step_p50_ms':1000*float(np.median(times))}
    report={'status':'PASS','checkpoint_sha256':hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),'plane_force_relative_error':force_error,'plane_metric_relative_error':metric_error,'zero_mu_zero_tangential_force':True,'guarded_physical_plane_minimum_height':minimum,'cuda_replay':cases,'scope':'Pilot execution/force-law checks only, no long-rollout quality or new architecture acceptance.'}
    path=ROOT/'reports/live_v2/runtime_verification.json';path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
