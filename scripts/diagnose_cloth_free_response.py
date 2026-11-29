"""Ablate ONLY free-cloth neural fields on a held training-material state.

One recorded state initializes each run; subsequent states are autonomous.
The robot, actual contact neighborhoods and original A1 remain enabled.
This intervention is a diagnostic, never a deployed/checkpoint result.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=120)
    p.add_argument('--scales',type=float,nargs='+',default=[1.,.25,0.]);p.add_argument('--device',default='cuda:0')
    p.add_argument('--linear-iterations',type=int,default=0,help='Explicit optional analytic cloth-block experiment after the existing material solve')
    a=p.parse_args()
    if a.steps<1 or any(not 0<=v<=1 for v in a.scales):p.error('Positive steps and scales in [0,1] required')
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.direct_response import DirectResponse
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow
    from wp_vbd.cloth_drape_metrics import drape_metrics
    from wp_vbd.franka_cloth_corner_scene import TOOL_OFFSET
    from wp_vbd.inference_policy import configure
    from wp_vbd import math3d as so3
    from wp_vbd import analytic_material_response
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(configure({**saved['model_config'],'frozen_residual_backward':False,'contact_row_checkpointing':False,
        'mimic_metric_tangent':True,'contact_aware_warm_start':True,'periodic_bending':True},'assembly')).to(a.device).eval();model.load_state_dict(saved['model']);model.requires_grad_(False)
    calls={'native_dynamics':0}
    def forbid(*args,**kwargs):calls['native_dynamics']+=1;raise AssertionError('Native dynamics forbidden')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=forbid;cls.step=forbid
    original=DirectResponse.forward;scale=1.;impulses=[]
    original_material=analytic_material_response.correct
    linear_calls=0
    def material(scene,state,metric,coarse,residual,update,**kwargs):
        nonlocal linear_calls
        value,valid=original_material(scene,state,metric,coarse,residual,update,**kwargs)
        if a.linear_iterations:
            from wp_vbd.surface_linear_response import correct
            value=correct(scene,metric,residual,value,iterations=a.linear_iterations);linear_calls+=1
        return value,valid
    analytic_material_response.correct=material
    def ablated(self,backbone,scene,seed,start,dt,**kwargs):
        delta=original(self,backbone,scene,seed,start,dt,**kwargs)
        ids=torch.where((scene.kind==1)&scene.movable)[0]
        protected=SurfaceDynamicsDecoder.contact_neighborhood(scene,seed,kwargs.get('contact'),ids,2)
        factor=delta.new_ones(len(delta),scene.n,1)
        factor[:,ids]=torch.where(protected,1.,scale)[...,None].to(factor)
        free=~protected
        if bool(free.any()):
            direction=scene.gravity.to(delta);direction=direction/direction.norm().clamp_min(1e-12)
            seed_change=(self.last_seed_velocity[:,ids,:3]-start.v[:,ids])
            impulses.append(dict(a1_gravity_velocity_change=float((seed_change*direction).sum(-1)[free].mean()),
                neural_gravity_velocity_change=float((self.last_velocity[:,ids,:3]*direction).sum(-1)[free].mean())))
        self.last_velocity=self.last_velocity*factor.to(self.last_velocity)
        if self.last_surface_residual_fields is not None:self.last_surface_residual_fields=self.last_surface_residual_fields*factor[...,None,:].to(self.last_surface_residual_fields)
        return delta*factor
    DirectResponse.forward=ablated
    report=dict(status='RUNNING',checkpoint=str(a.checkpoint),reference=str(a.reference),initial_reference_states=1,
        intervention='Only neural translation/rotation fields at free cloth vertices beyond two actual-contact mesh rings; A1 and robot/clamp NN unchanged',
        diagnostic_only=True,valid_for_training=False,cases=[],forbidden_solver_calls=calls)
    report['analytic_cloth_linear_iterations']=a.linear_iterations
    a.output.parent.mkdir(parents=True,exist_ok=True)
    def write():a.output.write_text(json.dumps(report,indent=2)+'\n')
    write()
    try:
        for scale in a.scales:
            env=ClothReferenceWindow(a.reference,model,wp,newton,a.device);env.reset(0)
            n=env.e.model.particle_count;faces=env.e.model.tri_indices.numpy();rest=env.e.material_rest
            wrist=next(i for i,label in enumerate(env.e.model.body_label) if label.rsplit('/',1)[-1]=='fr3_link7')+n
            rows=[];impulses.clear();began=time.perf_counter();error=None
            with torch.no_grad():
                try:
                    for i in range(a.steps):
                        state,info=env.step()
                        if (i+1)%30==0 or i==a.steps-1:
                            x=state.x[0,:n].cpu().numpy();d=drape_metrics(rest,x,faces,env.e.corner_id)
                            tool=state.x[:,wrist]+so3.rotate(state.q[:,wrist],state.x.new_tensor(TOOL_OFFSET)-env.scene.body_com[wrist])
                            d.update(time=(i+1)/180,corner_tool_distance_m=float((state.x[:,env.e.corner_id]-tool).norm()),
                                minimum_cloth_z_m=float(state.x[:,:n,2].min()))
                            rows.append(d);print(json.dumps(dict(scale=scale,**d)),flush=True)
                except Exception:error=traceback.format_exc();print(error,flush=True)
            case=dict(scale=scale,status='FAILED' if error else 'COMPLETE',error=error,curve=rows,wall_seconds=time.perf_counter()-began,
                mean_a1_gravity_velocity_change=sum(r['a1_gravity_velocity_change'] for r in impulses)/max(1,len(impulses)),
                mean_unscaled_neural_gravity_velocity_change=sum(r['neural_gravity_velocity_change'] for r in impulses)/max(1,len(impulses)))
            report['cases'].append(case);write()
    finally:
        DirectResponse.forward=original
        analytic_material_response.correct=original_material
        report['analytic_linear_calls']=linear_calls
    report['status']='COMPLETE';write()


if __name__=='__main__':main()
