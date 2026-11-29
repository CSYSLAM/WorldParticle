"""Compare actual deployment with gradient-enabled surface training forward.

Uses fixed weights, identical controls and initial states. No targets,
optimizer or native dynamics are evaluated. State derivative truncation
changes the training graph only and must not change accepted trajectories.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','reference','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--steps',type=int,default=90)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    p.add_argument('--deployment-training-stepper',action='store_true')
    p.add_argument('--horizons',type=int,nargs='+',default=[1,3])
    p.add_argument('--initial-own-prefixes',type=Path)
    p.add_argument('--coupled-boundary-only',action='store_true',
                   help='Verify gradients only through driven-body and local material-contact readouts')
    p.add_argument('--normal-material-only',action='store_true',
                   help='Verify the new normal velocity/quadrature and its conditioning')
    p.add_argument('--free-material-frame-only',action='store_true',
                   help='Verify both bounded material-frame heads and their shared conditioning')
    a=p.parse_args()
    if a.steps<30:p.error('Cover at least30actual intervals')
    if any(not 1<=h<=6 or a.steps%h for h in a.horizons):p.error('Horizons within1..6 must divide the path length')
    os.environ.update(WP_VBD_NEWTON_ROOT=str(ROOT/'.local/newton_pinned_25298'),WP_VBD_STATE_RESIDENCY='native')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbid(*args,**kwargs):raise AssertionError('Native dynamics forbidden')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):cls.__init__=cls.step=forbid
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(configure(dict(saved['model_config']),'assembly')).to(a.device).eval()
    model.load_state_dict(saved['model'],strict=True)
    prefixes=('direct_response.surface_velocity.',*(f'direct_response.surface_additive.{name}.'
        for name in ('output','chart_gate','contact_material_output','coupled_free_output','coupled_free_adapter')))
    if a.coupled_boundary_only:
        branch=model.direct_response.surface_additive
        if any(getattr(branch,name) is None for name in ('body_contact','contact_material_output')):
            raise ValueError('Boundary verification requires both initialized readouts')
        prefixes=tuple(f'direct_response.surface_additive.{name}.' for name in ('body_contact','contact_material_output'))
    if a.normal_material_only or a.free_material_frame_only:
        if a.coupled_boundary_only or (a.normal_material_only and a.free_material_frame_only):p.error('Choose one gradient scope')
        from wp_vbd.material_velocity_scope import MaterialVelocityScope
        scope=MaterialVelocityScope(model,normal_fields_only=a.normal_material_only,
            free_frame_only=a.free_material_frame_only,train_conditioning=True)
    else:
        for name,parameter in model.named_parameters():parameter.requires_grad_(name.startswith(prefixes))
    env=ClothReferenceWindow(a.reference,model,wp,newton,a.device,
        deployment_training_stepper=a.deployment_training_stepper);fields=('x','q','v','omega')
    if a.initial_own_prefixes:
        from native_continuation_history import load_initial_history
        env.initial_history,env.initial_history_metadata=load_initial_history(
            a.initial_own_prefixes,env.run,env.arrays,saved['model'])
    calls=[0];hook=model.protected_response.hierarchy.register_forward_hook(lambda *args:calls.__setitem__(0,calls[0]+1))
    deployment=[];env.reset(0)
    try:
        for step in range(a.steps):
            state,_=env.inference_step()
            deployment.append({key:getattr(state,key).detach().clone() for key in fields})
        deployment_calls=calls[0]
        deployment_substeps=env.runtime.steps
        rows=[]
        horizons=a.horizons
        for horizon in horizons:
            before_calls=calls[0]
            env.reset(0);first=None;worst={key:0. for key in fields}
            for step in range(a.steps):
                if step%horizon==0:env.state=env.state.detach()
                with torch.enable_grad():state,_=env.step()
                differences={key:float((getattr(state,key).detach()-deployment[step][key]).abs().max()) for key in fields}
                for key,value in differences.items():worst[key]=max(worst[key],value)
                if first is None and (differences['x']>3e-6 or differences['v']>1e-3):
                    first=dict(step=step+1,maximum_absolute_differences=differences)
                if (step+1)%30==0:print('horizon',horizon,'step',step+1,differences,flush=True)
            parameters=[p for p in model.parameters() if p.requires_grad]
            probe=state.x.square().mean()+state.v.square().mean()
            gradients=torch.autograd.grad(probe,parameters,allow_unused=True)
            gradient_norm=sum(float(g.square().sum()) for g in gradients if g is not None)**.5
            if not math.isfinite(gradient_norm) or gradient_norm<=0:
                raise AssertionError('Missing or nonfinite local parameter gradient')
            rows.append(dict(state_gradient_horizon=horizon,maximum_absolute_differences=worst,
                             encoder_calls=calls[0]-before_calls,parameter_gradient_norm=gradient_norm,
                             first_forward_violation=first,passed=first is None))
        env.assert_reference_unchanged()
    finally:hook.remove()
    assert all(torch.equal(value.detach().cpu(),saved['model'][name]) for name,value in model.state_dict().items())
    assert calls[0]==deployment_calls+sum(row['encoder_calls'] for row in rows)
    if not a.deployment_training_stepper:
        assert calls[0]==deployment_calls+len(horizons)*a.steps
    report=dict(status='PASS' if all(r['passed'] for r in rows) else 'FAIL_FORWARD_PARITY',
        checkpoint_sha256=hashlib.file_digest(a.checkpoint.open('rb'),'sha256').hexdigest(),
        reference=str(a.reference),device=a.device,steps_per_path=a.steps,paths=rows,encoder_calls=calls[0],
        deployment_encoder_calls=deployment_calls,deployment_accepted_substeps=deployment_substeps,
        gradient_path_encoder_calls=sum(row['encoder_calls'] for row in rows),
        deployment_training_stepper=a.deployment_training_stepper,
        coupled_boundary_only=a.coupled_boundary_only,
        normal_material_only=a.normal_material_only,
        free_material_frame_only=a.free_material_frame_only,
        initial_own_history=env.initial_history_metadata,
        native_calls=0,optimizer_updates=0,all_weights_unchanged=True,scope=__doc__)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
