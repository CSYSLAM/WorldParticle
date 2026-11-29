"""Compare recurrent and truncated derivatives along identical cloth states."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--warmup',type=int,default=12)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--device',default='cpu');a=p.parse_args()
    if a.warmup<0 or not 1<=a.steps<=12:p.error('Use nonnegative warmup and 1..12 gradient steps')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow,window_objective
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if not saved['model_config'].get('direct_surface_normal_bending'):p.error('Requires a normal-bending checkpoint')
    model=MixedSolver(configure(saved['model_config'],'assembly')).to(a.device).eval()
    model.load_state_dict(saved['model']);model.requires_grad_(False)
    model.direct_response.surface_direction_head.normal_bending.requires_grad_(True)
    parameters=[v for v in model.parameters() if v.requires_grad]
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        def forbid(*args,**kwargs):raise AssertionError('No native dynamics in student gradient diagnosis')
        cls.__init__=forbid;cls.step=forbid
    env=ClothReferenceWindow(a.reference,model,wp,newton,a.device)
    report=dict(checkpoint=str(a.checkpoint),reference=str(a.reference),device=a.device,
        warmup=a.warmup,steps=a.steps,native_solver_calls=0,modes={})
    expected=[];maximum={k:0. for k in ('x','q','v','omega')}
    for mode in ('recurrent','detached_step'):
        env.reset(0)
        with torch.no_grad():
            for _ in range(a.warmup):env.step()
        rows=[]
        for i in range(a.steps):
            if mode=='detached_step':env.state=env.state.detach()
            previous=env.state;state,_=env.step()
            current={k:getattr(state,k).detach().cpu().clone() for k in maximum}
            if mode=='recurrent':expected.append(current)
            else:
                for k in maximum:
                    maximum[k]=max(maximum[k],float((current[k]-expected[i][k]).abs().max()))
            value,_=window_objective(env,state,env.target(env.index),previous,
                elapsed=(a.warmup+i+1)/180,material_only=True)
            gradients=torch.autograd.grad(value,parameters,allow_unused=True,retain_graph=True)
            if not all(bool(torch.isfinite(g).all()) for g in gradients if g is not None):
                raise AssertionError('Nonfinite gradient')
            norm=sum(float(g.detach().double().square().sum()) for g in gradients if g is not None)**.5
            rows.append(dict(step=i+1,loss=float(value.detach()),gradient_norm=norm))
            print(mode,rows[-1],flush=True)
        del gradients,value,state,previous
        report['modes'][mode]=rows
    env.assert_reference_unchanged()
    report['forward_maximum_differences']=maximum
    if any(maximum.values()):raise AssertionError('Truncation changed forward values')
    report['status']='PASS'
    report['scope']='Frozen legacy network; normal-head gradients only. A finite truncated gradient does not establish task quality or an exact physics adjoint.'
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
