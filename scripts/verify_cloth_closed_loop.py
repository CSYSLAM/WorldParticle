"""Real-runtime parity and cross-step contact gradients; no native dynamics."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--residual-contact-authority',action='store_true')
    p.add_argument('--material-endpoint-filter',action='store_true')
    p.add_argument('--integrated-residual',action='store_true')
    p.add_argument('--residual-trunk',action='store_true')
    p.add_argument('--residual-geometry',action='store_true')
    p.add_argument('--trained-residual',action='store_true',help='Preserve saved residual options and omit the zero-head-only legacy comparison')
    p.add_argument('--full-network',action='store_true',help='Check finite gradients through the shared, temporal and all response modules')
    p.add_argument('--material-readouts-only',action='store_true',help='Check only endpoint/defect/normal parameters; preserve shared/base/contact tensors')
    p.add_argument('--material-residual-only',action='store_true',help='Check trainable material features and readouts, with independent frozen base/contact functions')
    p.add_argument('--detect-anomaly',action='store_true',help='Locate a nonfinite cross-step backward without changing forward states')
    a=p.parse_args()
    if a.material_readouts_only and a.full_network:p.error('Select one gradient scope')
    if a.material_residual_only and (a.material_readouts_only or a.full_network):p.error('Select one gradient scope')
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow,window_objective
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    torch.autograd.set_detect_anomaly(a.detect_anomaly)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if a.trained_residual:
        if not saved['model_config'].get('direct_surface_residual_endpoint',False):raise ValueError('A trained residual checkpoint is required')
        for option,key in (('residual_contact_authority','direct_surface_residual_contact_authority'),
            ('material_endpoint_filter','direct_surface_material_endpoint_filter'),('integrated_residual','direct_surface_integrated_residual'),
            ('residual_trunk','direct_surface_residual_trunk'),('residual_geometry','direct_surface_residual_geometry')):
            setattr(a,option,saved['model_config'].get(key,False))
    config=configure({**saved['model_config'],'direct_surface_residual_endpoint':True,
        'direct_surface_residual_endpoint_factor':6.,'direct_surface_learned_slip_correction':False,
        'direct_surface_normal_correction':False,
        'direct_surface_residual_contact_hops':saved['model_config'].get('direct_surface_residual_contact_hops',-1),
        'direct_surface_residual_contact_authority':a.residual_contact_authority,
        'direct_surface_material_endpoint_filter':a.material_endpoint_filter,
        'direct_surface_integrated_residual':a.integrated_residual,
        'direct_surface_residual_trunk':a.residual_trunk,
        'direct_surface_residual_geometry':a.residual_geometry,
        'contact_row_checkpointing':False,
        'frozen_residual_backward':False,'mimic_metric_tangent':True,'contact_aware_warm_start':True,'periodic_bending':True},'assembly')
    model=MixedSolver(config).to(a.device).eval();missing,unexpected=model.load_state_dict(saved['model'],strict=False)
    assert not unexpected and all(k.startswith(('direct_response.surface_direction_head.endpoint_delta.','direct_response.surface_direction_head.residual_defect.','direct_response.surface_direction_head.residual_geometry.')) for k in missing)
    model.requires_grad_(a.full_network)
    if not a.full_network:model.direct_response.surface_direction_head.endpoint_delta.requires_grad_(True)
    if a.material_readouts_only:
        for name,parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(tuple('direct_response.surface_direction_head.'+part for part in ('endpoint_delta.','residual_defect.','normal_bending.'))))
    if a.material_residual_only:
        if not config.get('direct_surface_residual_trunk',False) or config.get('direct_surface_contact_feature_source')!='legacy':raise ValueError('Material feature check requires an initialized trunk and independent legacy contact features')
        for name,parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(tuple('direct_response.surface_direction_head.'+part for part in ('residual_','endpoint_delta.','normal_bending.'))))
    calls=dict(vbd_construct=0,vbd_step=0,featherstone_construct=0,featherstone_step=0)
    for cls,name in [(newton.solvers.SolverVBD,'vbd'),(newton.solvers.SolverFeatherstone,'featherstone')]:
        def forbid(*args,_name=name,**kwargs):calls[_name+'_step']+=1;raise AssertionError('Native dynamics forbidden')
        cls.__init__=forbid;cls.step=forbid
    env=ClothReferenceWindow(a.reference,model,wp,newton,a.device)
    began=time.perf_counter()
    with torch.no_grad():
        env.reset(a.index)
        for _ in range(a.steps):student,_=env.step()
        expected={k:getattr(student,k).clone() for k in ('x','q','v','omega')}
        env.reset(a.index)
        for i in range(a.steps):
            env.command(a.index+i+1)
            env.runtime.step(env.e.state_0,env.e.state_1,env.e.control,None,1/180)
            env.e.state_0,env.e.state_1=env.e.state_1,env.e.state_0
        actual=env.runtime.read(env.e.state_0)
    differences={k:float((expected[k]-getattr(actual,k)).abs().max()) for k in expected}
    print('Native-I/O parity',differences,flush=True)
    if differences['x']>3e-6 or differences['v']>1e-3:raise AssertionError('Short-loop forward differs from ordinary inference')
    env.reset(a.index)
    for _ in range(a.steps):gradient_state,_=env.step()
    gradient_forward_differences={k:float((expected[k]-getattr(gradient_state,k).detach()).abs().max()) for k in expected}
    if gradient_forward_differences['x']>3e-6 or gradient_forward_differences['v']>1e-3:
        raise AssertionError('Gradient-enabled forward differs from ordinary inference')
    del gradient_state
    legacy_differences=None
    if a.residual_contact_authority and not a.trained_residual:
        with torch.no_grad():
            model.direct_response.surface_residual_contact_authority=False
            model.direct_response.surface_integrated_residual=False
            env.reset(a.index)
            for _ in range(a.steps):legacy,_=env.step()
            legacy_differences={k:float((expected[k]-getattr(legacy,k)).abs().max()) for k in expected}
            if any(legacy_differences.values()):raise AssertionError('Zero new authority changed the parent forward')
            model.direct_response.surface_residual_contact_authority=True
            model.direct_response.surface_integrated_residual=a.integrated_residual
    env.reset(a.index)
    # Fill true accepted past history without teacher resets. These steps
    # use the same model; only the subsequent short horizon retains a graph.
    with torch.no_grad():
        for _ in range(16):env.step()
    states=[];value=0.;last_terms=None;step_policies=[];protected_at_first=[]
    head=model.direct_response.surface_direction_head;original_neighborhood=head.contact_neighborhood
    def capture_neighborhood(*args,**kwargs):
        result=original_neighborhood(*args,**kwargs)
        if not protected_at_first:
            protected_at_first.append((args[3].detach().clone(),(result[0] if isinstance(result,tuple) else result).detach().clone()))
        return result
    head.contact_neighborhood=capture_neighborhood
    for _ in range(a.steps):
        previous=env.state;predicted,info=env.step();states.append(predicted)
        scale=info.get('direct_response_work',{}).get('correction_scale')
        step_policies.append(dict(index=env.index,direct_scale=None if scale is None else scale.detach().cpu().tolist()))
        loss,last_terms=window_objective(env,predicted,env.target(env.index),previous)
        value=value+loss/a.steps
    head.contact_neighborhood=original_neighborhood
    contact=4*last_terms['tool_relative_corner_position']+last_terms['tool_relative_corner_velocity']
    print('Autonomous gradient-step policies',step_policies,flush=True)
    cross=torch.autograd.grad(contact,states[0].x,retain_graph=True,allow_unused=True)[0]
    if cross is None:raise AssertionError('Contact loss has no earlier-state gradient')
    free=torch.ones(env.e.model.particle_count,device=a.device,dtype=torch.bool)
    free[torch.as_tensor(env.e.patch_ids,device=a.device)]=False
    cross_norm=float(cross[0,:len(free)][free].norm())
    far_norm=None;material_contact_norm=None
    if a.material_readouts_only or a.material_residual_only:
        if not protected_at_first:raise AssertionError('Missing actual material contact mask')
        ids,protected=protected_at_first[0]
        far=torch.zeros(env.scene.n,device=a.device,dtype=torch.bool);far[ids]=~protected[0]
        far_norm=float(cross[:,far].norm())
        contact_gradients=torch.autograd.grad(contact,[p for p in model.parameters() if p.requires_grad],retain_graph=True,allow_unused=True)
        material_contact_norm=sum(float(g.detach().double().square().sum()) for g in contact_gradients if g is not None)**.5
        if not far_norm>0 or not material_contact_norm>0 or not math.isfinite(far_norm) or not math.isfinite(material_contact_norm):raise AssertionError('Later contact does not finitely supervise the actual free-material parameter scope')
    print('Cross-step free-cloth gradient',dict(norm=cross_norm,finite=bool(torch.isfinite(cross).all())),flush=True)
    if not cross_norm>0 or not torch.isfinite(cross).all():
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(dict(status='FAIL',reason='Missing or invalid material/contact cross-step gradient',
            checkpoint=str(a.checkpoint),gradient_step_policies=step_policies,cross_step_gradient_norm=cross_norm,
            gradient_finite=bool(torch.isfinite(cross).all()),ordinary_native_io_maximum_differences=differences,
            native_solver_calls=calls),indent=2)+'\n')
        raise AssertionError('Missing or invalid material/contact cross-step gradient')
    value.backward()
    grads=[v.grad for v in model.parameters() if v.requires_grad and v.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):raise AssertionError('Nonfinite training gradient')
    norm=sum(float(g.square().sum()) for g in grads)**.5
    if norm<=0:raise AssertionError('Zero learning gradient')
    env.assert_reference_unchanged()
    report=dict(status='PASS',ordinary_native_io_maximum_differences=differences,
        residual_contact_hops=config['direct_surface_residual_contact_hops'],
        trained_residual_checkpoint=a.trained_residual,
        full_network_gradient=a.full_network,
        material_readouts_only=a.material_readouts_only,
        material_residual_only=a.material_residual_only,
        later_contact_gradient_beyond_protected_rings=far_norm,
        material_parameters_later_contact_gradient_norm=material_contact_norm,
        gradient_enabled_forward_maximum_differences=gradient_forward_differences,
        zero_residual_legacy_forward_maximum_differences=legacy_differences,
        self_rollout_warmup=16,gradient_steps=a.steps,no_intermediate_teacher_resets=True,
        gradient_step_policies=step_policies,
        total_loss=float(value.detach()),new_head_gradient_norm=norm,
        later_contact_loss_gradient_at_earlier_free_cloth=cross_norm,
        model_reference_unchanged=True,native_solver_calls=calls,wall_seconds=time.perf_counter()-began,
        peak_torch_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
        scope='Real student forward states and fresh collision queries. Frozen metric/active-set derivatives; differentiated residual and straight-through FP32 boundary, not an exact all-physics adjoint or full-task quality pass.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
