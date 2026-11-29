"""Compare approximate rollout gradients with actual inference perturbations."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--horizon',type=int,default=6)
    p.add_argument('--endpoint-only',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda('cuda:0',ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow,window_objective
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    cfg=configure({**saved['model_config'],'direct_surface_residual_endpoint':True,
        'direct_surface_residual_endpoint_factor':6.,'direct_surface_learned_slip_correction':False,
        'direct_surface_normal_correction':False,'direct_surface_residual_contact_hops':-1,
        'frozen_residual_backward':False,'contact_row_checkpointing':False,
        'mimic_metric_tangent':True,'contact_aware_warm_start':True,'periodic_bending':True},'assembly')
    model=MixedSolver(cfg).cuda().eval();missing,unexpected=model.load_state_dict(saved['model'],strict=False)
    assert not unexpected and all('endpoint_delta.' in k for k in missing)
    params=[]
    for name,value in model.named_parameters():
        endpoint='surface_direction_head.endpoint_delta.' in name
        train=endpoint or not a.endpoint_only and name.startswith(('direct_response.surface_',))
        value.requires_grad_(train)
        if train:params.append((name,value,1e-4 if endpoint else 1e-5))
    forbidden={'native_calls':0}
    def forbid(*args,**kwargs):forbidden['native_calls']+=1;raise AssertionError('Native dynamics forbidden')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=forbid;cls.step=forbid
    env=ClothReferenceWindow(a.reference,model,wp,newton,'cuda:0')
    with torch.no_grad():
        env.reset(a.index)
        for _ in range(16):env.step()
        warm=env.state.detach().clone()
    def rollout(grad,rewarm=False):
        env.reset(a.index if rewarm else a.index+16)
        if rewarm:
            with torch.no_grad():
                for _ in range(16):env.step()
        else:env.state=warm.clone()
        loss=0.;parts={}
        with torch.set_grad_enabled(grad):
            for _ in range(a.horizon):
                previous=env.state;prediction,_=env.step()
                value,terms=window_objective(env,prediction,env.target(env.index),previous)
                loss=loss+value/a.horizon
                for key in ('tool_relative_corner_position','tool_relative_corner_velocity','cloth_bend','surface_deformation_increment'):
                    parts[key]=parts.get(key,0.)+float(terms[key].detach())/a.horizon
        return loss,parts
    loss,parts=rollout(True);loss.backward()
    records=[];direction=[];slope=0.;norm=0.
    for name,value,lr in params:
        if value.grad is None:continue
        if not torch.isfinite(value.grad).all():raise AssertionError('Nonfinite gradient')
        delta=-lr*value.grad/(value.grad.abs()+1e-8)
        slope+=float((value.grad*delta).sum());norm+=float(value.grad.square().sum())
        direction.append((value,value.detach().clone(),delta))
    baseline=float(loss.detach());del loss
    for fraction in (0.,-.1,.001,.01,.1,1.):
        with torch.no_grad():
            for value,original,delta in direction:value.copy_(original+fraction*delta)
        result,terms=rollout(False)
        row=dict(fraction=fraction,loss=float(result),change=float(result)-baseline,terms=terms)
        records.append(row);print(json.dumps(row),flush=True)
    with torch.no_grad():
        for value,original,delta in direction:value.copy_(original+.1*delta)
    rewarm,rewarm_terms=rollout(False,rewarm=True)
    env.assert_reference_unchanged()
    report=dict(reference=str(a.reference),index=a.index,horizon=a.horizon,endpoint_only=a.endpoint_only,
        baseline=baseline,baseline_terms=parts,approximate_gradient_norm=norm**.5,
        predicted_adam_unit_slope=slope,actual_frozen_start_perturbations=records,
        actual_recomputed_warmup=dict(fraction=.1,loss=float(rewarm),terms=rewarm_terms),**forbidden)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
