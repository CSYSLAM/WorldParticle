"""Verify actual loaded contact windows before optimizer admission."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT/'.local/cloth_self_contact_v60/bending_authored.npz')
    parser.add_argument('--indices',type=int,nargs='+',default=[880,950,1050,1300,1700])
    parser.add_argument('--broad-phase',choices=('chunked','kdtree'),default='chunked')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_rod_memory_v54/shared_strict.pt')
    parser.add_argument('--contact-family',choices=('particle_shape','self','soft_cloth','none'),default='particle_shape')
    parser.add_argument('--typed-self-learning',action='store_true')
    parser.add_argument('--self-max-rows',type=int)
    parser.add_argument('--self-motion-budget',type=float)
    parser.add_argument('--responsive-self-only',action='store_true')
    parser.add_argument('--retain-self-iterate',action='store_true')
    parser.add_argument('--self-geometric-step',action='store_true')
    parser.add_argument('--compact-neural-relations',action='store_true')
    parser.add_argument('--contact-metric-ray-step',action='store_true')
    parser.add_argument('--contact-activation-ray-step',action='store_true')
    parser.add_argument('--contact-motion-ray-step',action='store_true',help='Bound proposals by the remaining original collision-query motion envelope')
    parser.add_argument('--elastic-prestress-metric',action='store_true')
    parser.add_argument('--compact-frozen-contact-metric',action='store_true')
    parser.add_argument('--checkpoint-contact-rows',action='store_true')
    parser.add_argument('--host-step-saved-tensors',action='store_true')
    parser.add_argument('--trace-phases',action='store_true')
    parser.add_argument('--fingerprint-gradients',action='store_true')
    parser.add_argument('--train-shared-backbone',action='store_true')
    parser.add_argument('--horizon',type=int,choices=(1,2),default=2)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--profile-optimizer-step',action='store_true')
    parser.add_argument('--resident-adam',action='store_true',help='Include resident Adam moments without changing weights')
    parser.add_argument('--host-self-trajectories',action='store_true',help='Keep the full reference on CPU and transfer only the complete current causal window')
    parser.add_argument('--compact-reference-constants',action='store_true',help='Share only byte-identical complete time rows of the read-only host reference')
    parser.add_argument('--trim-host-allocator',action='store_true',help='Reclaim unused glibc pages at query/forward/backward boundaries; preserve all live tensors')
    parser.add_argument('--host-encoder-inputs',action='store_true',help='Keep exact encoder checkpoint inputs on CPU between forward and backward')
    parser.add_argument('--checkpoint-relation-ffn-rows',type=int,default=0,help='Bound pure relation FiLM/FFN work with checkpointed row chunks; retain every row')
    parser.add_argument('--checkpoint-attention-blocks',action='store_true',help='Recompute pure attention blocks inside the outer encoder checkpoint')
    parser.add_argument('--gpu-memory-gib',type=float,default=12.)
    parser.add_argument('--duty-cycle',type=float,default=.25,help='CUDA compute-window duty cycle; idle after releasing each window graph')
    args = parser.parse_args()
    if args.self_max_rows is not None and args.self_max_rows<=0:parser.error('Positive complete candidate capacity required')
    if args.self_motion_budget is not None and (not math.isfinite(args.self_motion_budget) or args.self_motion_budget<=0):parser.error('Finite positive complete motion envelope required')
    if args.train_shared_backbone and args.typed_self_learning:parser.error('Full backbone training includes all relation rows; typed-only masking is a separate policy')
    if args.host_encoder_inputs and not args.train_shared_backbone:parser.error('Host encoder inputs require full-backbone training and encoder recomputation')
    if args.contact_family=='none' and not args.train_shared_backbone:parser.error('A material-only window requires explicit full-backbone diagnosis')
    if args.gpu_memory_gib<=2:parser.error('Keep device-library/native-geometry headroom')
    if args.checkpoint_relation_ffn_rows<0:parser.error('Nonnegative relation FFN chunk size required')
    if not 0<args.duty_cycle<=1:parser.error('Duty cycle must be in (0,1]')
    if args.compact_reference_constants and args.device.startswith('cuda') and not args.host_self_trajectories:parser.error('Constant reference sharing requires host trajectories')
    if args.report.exists():
        raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, external_inputs, loss
    from wp_vbd.mixed_contact_data import apply_pin_input, query
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.self_contact_learning import configure_parameters,EMBEDDING,HEAD
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.training_window import transfer_window
    if args.trace_phases:
        import faulthandler, signal
        faulthandler.enable()
        faulthandler.register(signal.SIGUSR1,all_threads=True)
    def phase(name,**values):
        if args.trace_phases:print(json.dumps({'phase':name,**values}),flush=True)
    budget=GpuBudget(args.device,args.gpu_memory_gib)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    path = args.data
    scene, reference_states = load_reference(path, wp, newton,args.device,
                                             state_device='cpu' if args.host_self_trajectories else None,
                                             compact_reference_constants=args.compact_reference_constants)
    if args.broad_phase!='chunked' or args.self_max_rows is not None or args.responsive_self_only or args.self_motion_budget is not None:
        from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
        source=scene.geometry_oracle.source_model
        scene.metadata['self_contact_broad_phase']=args.broad_phase
        if args.self_max_rows is not None:scene.metadata['self_contact_max_rows']=args.self_max_rows
        if args.responsive_self_only:scene.metadata['self_contact_responsive_pairs_only']=True
        if args.self_motion_budget is not None:scene.metadata['self_contact_motion_budget']=args.self_motion_budget
        scene.geometry_oracle=SelfContactCollisionOracle(source,scene,wp,newton)
    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD forbidden during training view checks')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    checkpoint = args.checkpoint
    stored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    base_config=stored['config']['model'] if 'config' in stored else stored['model_config']
    config={**base_config,'particle_self_contact_v58':True}
    if args.retain_self_iterate:config['self_retain_accepted_primal_iterate']=True
    if args.self_geometric_step:config['self_geometric_step_cap']=True
    if args.compact_neural_relations:config['compact_neural_relations']=True
    if args.contact_metric_ray_step:config['contact_metric_ray_step']=True
    if args.contact_activation_ray_step:config['contact_activation_ray_step']=True
    if args.contact_motion_ray_step:config['contact_motion_ray_step']=True
    if args.elastic_prestress_metric:config['elastic_prestress_metric']=True
    if args.compact_frozen_contact_metric:config['compact_frozen_contact_metric']=True
    if args.checkpoint_contact_rows:config['contact_row_checkpointing']=True
    if args.checkpoint_relation_ffn_rows:config['checkpoint_relation_ffn_rows']=args.checkpoint_relation_ffn_rows
    if args.checkpoint_attention_blocks:config['checkpoint_attention_blocks']=True
    model = MixedSolver(config).to(args.device).eval()
    model.load_state_dict(stored['model'])
    if args.host_encoder_inputs and not config.get('neural_encoder_checkpointing'):parser.error('Encoder checkpointing must already be enabled')
    model.protected_response.checkpoint_inputs_on_cpu=args.host_encoder_inputs
    model.step_saved_tensors_on_cpu=args.host_step_saved_tensors
    if args.train_shared_backbone:
        for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
        model.train()
        effective_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:_,effective_parameters=configure_parameters(model,typed_self=args.typed_self_learning)
    optimizer=None
    optimizer_updates=0
    if args.profile_optimizer_step or args.resident_adam:
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,eps=1e-12,weight_decay=0.,foreach=False)
        # Include resident Adam moments during forward/backward, as in an
        # established training run. Zero initialization changes no weights.
        for group in optimizer.param_groups:
            for p in group['params']:
                optimizer.state[p]={'step':torch.tensor(0.),'exp_avg':torch.zeros_like(p),'exp_avg_sq':torch.zeros_like(p)}
    results = [];host_trims=[]
    def trim_host(phase_name,index=None):
        if args.trim_host_allocator:
            from wp_vbd.host_allocator import release_unused_host_memory
            row={'phase':phase_name,'index':index,**release_unused_host_memory()}
            host_trims.append(row)
            if args.trace_phases:print(json.dumps({'host_allocator_trim':row}),flush=True)
    trim_host('reference_model_ready')
    def tensor_fingerprint(value):
        if value is None:return None
        value=value.detach().cpu().contiguous()
        digest=hashlib.sha256(str((str(value.dtype),tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()
    for index in args.indices:
        if not 0<=index<len(reference_states['x'])-args.horizon:raise ValueError('Complete physical prediction horizon required')
        model.zero_grad(set_to_none=True)
        if args.device.startswith('cuda'):torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        states=transfer_window(reference_states,index,args.horizon,args.device) if args.host_self_trajectories else reference_states
        physical_index=0 if args.host_self_trajectories else index
        current = select(states, slice(physical_index, physical_index+1))
        objective = current.x.new_zeros(())
        phase('window_begin',index=index)
        active_ground, active_self = 0, {str(kind): 0 for kind in (9, 10)}
        active_dynamic_particle_body=0
        active_prescribed_by_body={}
        active_soft_cloth=0
        pin_motion=0.
        minimum_geometry_scale=1.
        ray_scales=[];activation_scales=[];motion_scales=[]
        for offset in range(args.horizon):
            step = physical_index+offset
            set_controls(scene, states, step)
            pins=scene.fixed_particle_ids
            if len(pins):pin_motion=max(pin_motion,float((states['input_pin_x'][step:step+1]-current.history['pin_x_prev']).norm(dim=-1).max()))
            current = apply_pin_input(scene, current, states, step)
            phase('query_begin',index=index+offset)
            query(scene, current, wp)
            trim_host('query_complete',index+offset)
            print(f'predict index={index+offset} candidates={len(scene.candidates.owners)}',flush=True)
            phase('forward_begin',index=index+offset)
            predicted, diagnostic = model(scene, current, scene.metadata['dt'],
                                           **external_inputs(states, slice(step, step+1)))
            phase('forward_end',index=index+offset,accepted=bool(diagnostic['accepted'].all()))
            if not bool(diagnostic['accepted'].all()):
                failure={'status':'SELF_CONTACT_TRAINING_VIEW_REJECTED','device':args.device,
                         'demo':scene.metadata['official_demo'],'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                         'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'host_self_trajectories':args.host_self_trajectories,
                         'effective_model_config':config,
                         'failed_window_index':index,'failed_physical_index':index+offset,'completed_cases':results,
                         'prediction_diagnostics':{k:diagnostic[k] for k in ('finite','geometric_step_domain_valid','geometric_step_caps','contact_metric_ray_scales','contact_motion_ray_scales','contact_motion_domain_valid') if k in diagnostic},
                         'iterations':[{**{k:v for k,v in row.items() if k!='selected'},
                                        'rejected_mobile':sum(not value and bool(scene.movable[i]) for i,value in enumerate(row['selected'][0]))}
                                       for row in diagnostic['iterations']],
                         'new_optimizer_updates':optimizer_updates,'new_training_admissions':0,'full_vbd_prediction_calls':0,
                         'scope':'Rejected physical window; this file is failure evidence and cannot qualify a training course.'}
                args.report.parent.mkdir(parents=True,exist_ok=True)
                args.report.write_text(json.dumps(failure,indent=2)+'\n')
                raise AssertionError(failure)
            assert torch.equal(current.x[:, ~scene.movable], predicted.x[:, ~scene.movable])
            active_ground = max(active_ground, diagnostic['active_particle_shape_rows'])
            active_dynamic_particle_body=max(active_dynamic_particle_body,diagnostic.get('active_dynamic_particle_body_rows',0))
            for owner,count in diagnostic.get('active_prescribed_particle_body_rows_by_body',{}).items():
                active_prescribed_by_body[owner]=max(active_prescribed_by_body.get(owner,0),count)
            active_soft_cloth=max(active_soft_cloth,diagnostic.get('active_soft_cloth_self_rows',0))
            for cap in diagnostic.get('geometric_step_caps',[]):minimum_geometry_scale=min(minimum_geometry_scale,cap['scale'])
            ray_scales.append(diagnostic.get('contact_metric_ray_scales',[]))
            activation_scales.append(diagnostic.get('contact_activation_ray_scales',[]))
            motion_scales.append(diagnostic.get('contact_motion_ray_scales',[]))
            for key, value in diagnostic['active_self_rows_by_kind'].items():
                active_self[key] = max(active_self[key], value)
            target = select(states, slice(step+1, step+2))
            loss_scale=(1/120/scene.metadata['dt'])**4 if args.train_shared_backbone else 1.
            objective = objective+loss(scene, predicted, target)*loss_scale/args.horizon
            current = predicted
            trim_host('forward_complete',index+offset)
        query_count_before_backward=scene.geometry_oracle.queries
        history_before_backward={key:value.detach().clone() for key,value in current.history.items()}
        trim_host('before_backward',index)
        phase('backward_begin',index=index)
        objective.backward()
        phase('backward_end',index=index)
        assert scene.geometry_oracle.queries==query_count_before_backward,'Backward repeated collision detection'
        assert all(torch.equal(value,current.history[key]) for key,value in history_before_backward.items()),'Backward mutated accepted history'
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert gradients and all(bool(torch.isfinite(value).all()) for value in gradients)
        norm = sum(float(p.grad.norm()) for name,p in model.named_parameters() if name.startswith(HEAD) and p.grad is not None)
        assert norm > 1e-8
        if args.contact_family!='none':
            family_loaded=active_ground>0 if args.contact_family=='particle_shape' else all(value>0 for value in active_self.values())
            if not family_loaded:
                failure={'status':'REQUESTED_CONTACT_FAMILY_NOT_EXERCISED','device':args.device,
                    'demo':scene.metadata['official_demo'],'index':index,'requested_contact_family':args.contact_family,
                    'active_particle_shape_rows':active_ground,'active_self_rows_by_kind':active_self,
                    'two_hop_accepted':True,'finite_nonzero_head_gradient_norm_sum':norm,
                    'effective_model_config':config,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'new_optimizer_updates':optimizer_updates,
                    'new_training_admissions':0,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'scope':'The rollout/backward completed but the requested physical family was not loaded. This is insufficient coverage, not a qualified family proof or an inferred solver failure.'}
                args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(failure,indent=2)+'\n')
                raise AssertionError('Requested contact family was not exercised; failure evidence saved')
        if args.contact_family=='soft_cloth':assert active_soft_cloth>0
        typed_gradients={}
        backbone_gradients={}
        if args.train_shared_backbone:
            for prefix in ('hierarchy.encoder','hierarchy.decoder','hierarchy.material'):
                backbone_gradients[prefix]=sum(float(p.grad.norm()) for name,p in model.protected_response.named_parameters() if name.startswith(prefix) and p.grad is not None)
            assert all(value>0 for value in backbone_gradients.values()),backbone_gradients
            parameter=dict(model.named_parameters())[EMBEDDING]
            typed_gradients={str(k):float(parameter.grad[k].norm()) if parameter.grad is not None else 0. for k in (9,10)}
            if args.contact_family in ('self','soft_cloth'):
                assert all(value>0 for value in typed_gradients.values()),typed_gradients
        if args.typed_self_learning:
            parameter=dict(model.named_parameters())[EMBEDDING]
            typed_gradients={str(k):float(parameter.grad[k].norm()) for k in (9,10)}
            assert all(value>0 for value in typed_gradients.values())
            keep=[k for k in range(16) if k not in (9,10)]
            assert torch.count_nonzero(parameter.grad[keep])==0
        if args.profile_optimizer_step:
            from wp_vbd.mixed_experiment import clip_gradient_norm_fp64
            clip_gradient_norm_fp64([p for p in model.parameters() if p.requires_grad],1.)
            optimizer.step();optimizer_updates+=1
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        results.append({'index': index, 'two_hop_loss': float(objective.detach()),
                        'loss_scale':loss_scale,'requested_contact_family':args.contact_family,
                        'active_particle_shape_rows': active_ground, 'active_self_rows_by_kind': active_self,
                        'active_dynamic_particle_body_rows':active_dynamic_particle_body,
                        'active_prescribed_particle_body_rows_by_body':active_prescribed_by_body,
                        'active_soft_cloth_self_rows':active_soft_cloth,
                        'minimum_geometric_proposal_scale':minimum_geometry_scale,
                        'contact_metric_ray_scales':ray_scales,
                        'shared_head_gradient_norm_sum': norm, 'two_hop_accepted': args.horizon==2,'all_requested_steps_accepted':True,'prediction_horizon':args.horizon,'maximum_prescribed_pin_motion_m':pin_motion,
                        'backbone_gradient_norms':backbone_gradients,
                        'seconds':time.perf_counter()-begin,'optimizer_step_executed':args.profile_optimizer_step,
                        'self_relation_embedding_gradient_norms':typed_gradients})
        results[-1]['contact_activation_ray_scales']=activation_scales
        results[-1]['contact_motion_ray_scales']=motion_scales
        results[-1]['backward_geometry_queries']=scene.geometry_oracle.queries-query_count_before_backward
        results[-1]['accepted_history_unchanged_by_backward']=True
        if args.fingerprint_gradients:
            results[-1]['parameter_gradient_fingerprints']={name:tensor_fingerprint(p.grad) for name,p in model.named_parameters()}
            results[-1]['prediction_fingerprints']={key:tensor_fingerprint(getattr(current,key)) for key in ('x','q','v','omega')}
            results[-1]['history_fingerprints']={key:tensor_fingerprint(value) for key,value in current.history.items()}
        if args.device.startswith('cuda'):
            results[-1].update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                               peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                               observed_process_gpu_mib=budget.observe(force=True))
        print(json.dumps(results[-1]),flush=True)
        del current,predicted,target,objective,diagnostic,gradients
        model.zero_grad(set_to_none=True)
        # Non-reentrant encoder checkpoints can leave Python reference cycles
        # after backward. Match the production trainer's per-window release;
        # empty_cache alone cannot release still-referenced CUDA tensors.
        gc.collect()
        if args.device.startswith('cuda'):
            torch.cuda.empty_cache()
            remaining=(time.perf_counter()-begin)*(1/args.duty_cycle-1)
            phase('cuda_idle_begin',index=index,seconds=remaining)
            while remaining>0:
                duration=min(5.,remaining);time.sleep(duration);remaining-=duration
    result = {'status': 'PASS', 'device': args.device, 'demo': scene.metadata['official_demo'],
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'effective_model_config':config,
              'model_configuration_overrides':{k:config[k] for k in config if config[k]!=base_config.get(k)},
              'data_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'cases': results,
              'all_other_model_tensors_loaded_unchanged': optimizer_updates==0, 'fixed_dof_exact': True,
              'new_optimizer_updates': optimizer_updates, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'adam_moments_resident_during_forward_backward':optimizer is not None,
              'host_self_trajectories':args.host_self_trajectories,
              'host_encoder_checkpoint_inputs':args.host_encoder_inputs,
              'checkpoint_relation_ffn_rows':config.get('checkpoint_relation_ffn_rows',0),
              'checkpoint_attention_blocks':config.get('checkpoint_attention_blocks',False),
              'host_step_saved_tensors':args.host_step_saved_tensors,
              'reference_state_device':str(reference_states['x'].device),
              'reference_trajectory_logical_bytes':sum(t.numel()*t.element_size() for t in reference_states.values()),
              'reference_storage':scene.reference_storage,
              'host_allocator_trimming_enabled':args.trim_host_allocator,
              'host_allocator_trim_observations':host_trims,
              'current_window_logical_bytes':sum(t.numel()*t.element_size() for t in states.values()),
              'gpu_resource_budget':budget.report(),
              'gpu_compute_window_duty_cycle':args.duty_cycle if args.device.startswith('cuda') else None,
              'nonzero_self_contact_learning_claimed': False,'broad_phase':args.broad_phase,
              'responsive_self_pairs_only':bool(scene.metadata.get('self_contact_responsive_pairs_only',False)),
              'self_contact_motion_budget_m':scene.metadata['self_contact_motion_budget'],
              'self_candidate_capacity':scene.geometry_oracle.self_query.max_rows,
              'self_contact_pair_scope':'at_least_one_responsive_primitive_vertex' if scene.metadata.get('self_contact_responsive_pairs_only',False) else 'all_authored_topology_pairs',
              'effective_trainable_parameters':effective_parameters,'typed_self_learning_enabled':args.typed_self_learning,
              'full_shared_backbone_gradients_enabled':args.train_shared_backbone,
              'compact_neural_relations':bool(config.get('compact_neural_relations',False)),
              'compact_neural_relations_cli_override_requested':args.compact_neural_relations,
              'encoder_recomputation_enabled':bool(config.get('neural_encoder_checkpointing',False)) and model.training,
              'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': f'Actual source-state horizon{args.horizon} contact windows with finite nonzero shared-head gradients. Optional optimizer probes={optimizer_updates}; no complete rollout or selected admission. Self loads and backbone gradients are separate from ground contact.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'implementation_sha256'}, indent=2))


if __name__ == '__main__':
    main()
