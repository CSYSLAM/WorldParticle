"""Real two-step supervised rod/contact gradients with loaded-row evidence."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def file_sha256(path):
    # A qualified full authored trajectory can exceed 2 GB. Provenance must
    # still be reportable after an allocation failure, without reading it
    # into another contiguous bytes object.
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True);parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--device', default='cpu');parser.add_argument('--indices', type=int, nargs='+', default=[100,400,900,1500])
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_surface_joint_v39/shared_strict.pt')
    parser.add_argument('--force-shaped-material-ports',action='store_true')
    parser.add_argument('--fresh-rod-inputs',action='store_true')
    parser.add_argument('--bundle-release-events',action='store_true')
    parser.add_argument('--dahl-history-features',action='store_true')
    parser.add_argument('--full-backbone',action='store_true')
    parser.add_argument('--resident-adam',action='store_true')
    parser.add_argument('--host-rod-trajectories',action='store_true')
    parser.add_argument('--host-encoder-inputs',action='store_true')
    parser.add_argument('--host-step-saved-tensors',action='store_true',help='Offload saved step tensors to host without changing computation or dtype')
    parser.add_argument('--checkpoint-contact-rows',action='store_true',help='Recompute pure physical contact rows in backward; keep all candidates and history')
    parser.add_argument('--contact-activation-ray-step',action='store_true')
    parser.add_argument('--contact-motion-ray-step',action='store_true')
    parser.add_argument('--contact-structural-support',action='store_true')
    parser.add_argument('--caller-pose-history',action='store_true')
    parser.add_argument('--checkpoint-relation-ffn-rows',type=int,default=0)
    parser.add_argument('--checkpoint-attention-blocks',action='store_true')
    parser.add_argument('--gradient-fingerprints',action='store_true',help='Record complete parameter gradient and two-hop output hashes for execution comparisons')
    parser.add_argument('--gpu-memory-gib',type=float,default=12.)
    parser.add_argument('--duty-cycle',type=float,default=.25)
    parser.add_argument('--trace-phases',action='store_true',help='Flush CPU-memory phase records and allow SIGUSR1 stack diagnostics')
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    if not 0<args.duty_cycle<=1:parser.error('Duty cycle must be in (0,1]')
    if args.checkpoint_relation_ffn_rows<0:parser.error('Nonnegative relation checkpoint bound required')
    if (args.resident_adam or args.host_encoder_inputs or args.host_step_saved_tensors) and not args.full_backbone:
        parser.error('Resident Adam and host encoder inputs require the full shared backbone')
    def phase(name,**values):
        if not args.trace_phases:return
        import resource
        print(json.dumps({'phase':name,'host_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**values}),flush=True)
    if args.trace_phases:
        import faulthandler,signal
        faulthandler.register(signal.SIGUSR1,all_threads=True)
    phase('imports_begin')
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.rod_contact_data import load_reference,query,apply_prescribed_input
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select,loss,external_inputs
    from wp_vbd.training_window import transfer_window
    from wp_vbd.rod_caller_window import enabled as caller_enabled,step as caller_step
    from wp_vbd.gpu_budget import GpuBudget
    budget=GpuBudget(args.device,args.gpu_memory_gib)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    phase('reference_load_begin')
    scene,reference_states=load_reference(args.data,wp,newton,args.device,state_device='cpu' if args.host_rod_trajectories else None)
    phase('reference_load_complete')
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD forbidden in rod/contact predictions')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    checkpoint=args.checkpoint
    stored=torch.load(checkpoint,weights_only=True,map_location='cpu')
    configuration=dict(stored['config']['model'])
    if args.checkpoint_contact_rows:configuration['contact_row_checkpointing']=True
    if args.contact_activation_ray_step:configuration['contact_activation_ray_step']=True
    if args.contact_motion_ray_step:configuration['contact_motion_ray_step']=True
    if args.contact_structural_support:configuration['contact_structural_support']=True
    if args.caller_pose_history:configuration['rod_caller_pose_history']=True
    if args.checkpoint_relation_ffn_rows:configuration['checkpoint_relation_ffn_rows']=args.checkpoint_relation_ffn_rows
    if args.checkpoint_attention_blocks:configuration['checkpoint_attention_blocks']=True
    if args.force_shaped_material_ports:configuration['rod_contact_force_ports']=True
    if args.fresh_rod_inputs:configuration['rod_prescribed_fresh_inputs']=True
    if args.bundle_release_events:configuration['rod_prescribed_removal_events']=True
    if args.dahl_history_features:configuration['rod_dahl_history_features']=True
    model=MixedSolver(configuration).to(args.device).eval();model.load_state_dict(stored['model'])
    if args.host_encoder_inputs and not configuration.get('neural_encoder_checkpointing'):
        parser.error('Host inputs require the existing encoder recomputation policy')
    model.protected_response.checkpoint_inputs_on_cpu=args.host_encoder_inputs
    model.step_saved_tensors_on_cpu=args.host_step_saved_tensors
    if args.full_backbone:model.train()
    for name,value in model.named_parameters():value.requires_grad_(name.startswith('protected_response.' if args.full_backbone else 'protected_response.coarse_response.'))
    optimizer=None
    if args.resident_adam:
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-6,eps=1e-12,weight_decay=0.,foreach=False)
        for group in optimizer.param_groups:
            for parameter in group['params']:
                optimizer.state[parameter]={'step':torch.tensor(0.),'exp_avg':torch.zeros_like(parameter),'exp_avg_sq':torch.zeros_like(parameter)}
    versions={name:value._version for name,value in model.named_parameters()}
    phase('model_and_optimizer_ready')
    results=[];failure=None;failure_traceback=None
    try:
        for index in args.indices:
            phase('window_begin',index=index)
            if not 0<=index<len(reference_states['x'])-2:raise ValueError('Complete two-hop source window required')
            if args.device.startswith('cuda'):torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter()
            states=transfer_window(reference_states,index,2,args.device) if args.host_rod_trajectories else reference_states
            physical_index=0 if args.host_rod_trajectories else index
            model.zero_grad(set_to_none=True);current=select(states,slice(physical_index,physical_index+1));objective=current.x.new_zeros(())
            rows=[];history_stress=[];events=[]
            for offset in range(2):
                phase('hop_begin',index=index,offset=offset)
                history_stress.append(float(current.history['rod_stress'].detach().abs().max()))
                events.append(int(states['input_geometry_removal_mask'][physical_index+offset].sum()) if 'input_geometry_removal_mask' in states else 0)
                if caller_enabled(scene):
                    current,diagnostic=caller_step(model,scene,current,states,physical_index+offset,wp,
                        before_model=lambda:phase('caller_geometry_query_complete',index=index,offset=offset,candidates=len(scene.candidates.owners)))
                else:
                    current=apply_prescribed_input(scene,current,states,physical_index+offset)
                    query(scene,current,wp)
                    phase('geometry_query_complete',index=index,offset=offset,candidates=len(scene.candidates.owners))
                    if scene.metadata.get('cross_step_contact_history'):
                        events[-1]=int((scene.candidates.match_index>=0).sum())
                    phase('model_forward_begin',index=index,offset=offset)
                    current,diagnostic=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(physical_index+offset,physical_index+offset+1)))
                phase('model_forward_complete',index=index,offset=offset)
                if not bool(diagnostic['accepted'].all()):raise RuntimeError(f'Prediction rejected at {index+offset}')
                objective=objective+loss(scene,current,select(states,slice(physical_index+offset+1,physical_index+offset+2)))/2
                names=('active_rigid_contact_rows','rod_rows_with_nonzero_wrench')
                if scene.metadata.get('finite_rod_training_schema'):names+=('finite_joint_rows_with_nonzero_wrench',)
                rows.append({key:diagnostic[key] for key in names})
            queries_before_backward=scene.geometry_oracle.queries
            history_versions={key:value._version for key,value in (current.history or {}).items()}
            phase('backward_begin',index=index)
            objective.backward();phase('backward_complete',index=index)
            if scene.geometry_oracle.queries!=queries_before_backward:
                raise RuntimeError('Backward recomputation performed another geometry query')
            if history_versions!={key:value._version for key,value in (current.history or {}).items()}:
                raise RuntimeError('Backward recomputation mutated accepted physical history')
            available=[value.grad for value in model.parameters() if value.requires_grad and value.grad is not None]
            norm=torch.stack([gradient.double().square().sum() for gradient in available]).sum().sqrt()
            nonfinite=sum(int((~torch.isfinite(gradient)).sum()) for gradient in available);finite=nonfinite==0
            results.append({'index':index,'two_step_loss':float(objective.detach()),'shared_head_gradient_norm':float(norm) if finite else None,
                            'nonfinite_gradient_entries':nonfinite,'actual_evaluated_rows':rows,
                            'causal_input_Dahl_stress_max':history_stress,
                            ('matched_rigid_contact_rows' if scene.metadata.get('cross_step_contact_history') else 'explicit_geometry_removals'):events})
            results[-1].update(backward_geometry_queries=0,accepted_history_versions_unchanged_by_backward=True)
            if args.full_backbone:
                results[-1]['backbone_gradient_norms']={prefix:sum(float(value.grad.double().norm()) for name,value in model.named_parameters()
                    if name.startswith('protected_response.'+prefix) and value.grad is not None)
                    for prefix in ('hierarchy.encoder','hierarchy.decoder','hierarchy.material')}
            if args.gradient_fingerprints:
                def tensor_sha(value):
                    array=value.detach().cpu().contiguous().numpy()
                    return hashlib.sha256(memoryview(array).cast('B') if array.size else b'').hexdigest()
                results[-1]['parameter_gradient_sha256']={name:tensor_sha(value.grad) if value.grad is not None else None
                    for name,value in model.named_parameters() if value.requires_grad}
                results[-1]['two_hop_output_sha256']={key:tensor_sha(getattr(current,key)) for key in ('x','q','v','omega')}
                results[-1]['two_hop_history_sha256']={key:tensor_sha(value) for key,value in (current.history or {}).items()}
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
                results[-1].update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                                   observed_process_gpu_mib=budget.observe(force=True))
            results[-1].update(seconds=time.perf_counter()-begin,two_hop_accepted=True,optimizer_step_executed=False)
            print(json.dumps(results[-1]),flush=True)
            if not finite or float(norm)<=0:raise RuntimeError('Finite nonzero shared gradient required')
            if args.full_backbone and not all(value>0 for value in results[-1]['backbone_gradient_norms'].values()):
                raise RuntimeError('Nonzero shared encoder/decoder/material gradients required')
            del current,objective,available,norm,diagnostic;model.zero_grad(set_to_none=True);gc.collect()
            if args.device.startswith('cuda'):
                torch.cuda.empty_cache()
                remaining=(time.perf_counter()-begin)*(1/args.duty_cycle-1)
                while remaining>0:
                    duration=min(5.,remaining);time.sleep(duration);remaining-=duration
    except Exception as error:
        failure=repr(error)
        if args.trace_phases:
            import traceback
            failure_traceback=traceback.format_exc();print(failure_traceback,flush=True)
    unchanged=versions=={name:value._version for name,value in model.named_parameters()}
    if not unchanged and failure is None:failure='Shared parameter versions changed during zero-update checks'
    gpu_report=budget.report()
    if args.device.startswith('cuda') and results:
        for target,source in [('peak_torch_allocated_bytes','peak_cuda_allocated_bytes'),('peak_torch_reserved_bytes','peak_cuda_reserved_bytes')]:
            gpu_report[target]=max(gpu_report[target],max(row.get(source,0) for row in results))
    report={'status':'PASS' if failure is None else 'FAIL','failure':failure,'device':args.device,'results':results,
            'full_backbone':args.full_backbone,'effective_trainable_parameters':sum(value.numel() for value in model.parameters() if value.requires_grad),
            'effective_model_config':configuration,'cross_step_contact_history':scene.metadata.get('cross_step_contact_history',False),
            'rigid_caller_training_schema':scene.metadata.get('rigid_caller_training_schema'),
            'contact_matching_policy':scene.metadata.get('contact_matching_policy'),
            'full_shared_backbone_gradients_enabled':args.full_backbone,'adam_moments_resident_during_forward_backward':optimizer is not None,
            'host_rod_trajectories':args.host_rod_trajectories,'reference_state_device':str(reference_states['x'].device),
            'host_encoder_checkpoint_inputs':args.host_encoder_inputs,'encoder_recomputation_enabled':configuration.get('neural_encoder_checkpointing',False),
            'host_step_saved_tensors':args.host_step_saved_tensors,
            'parameter_versions_unchanged':unchanged,
            'gpu_resource_budget':gpu_report,'duty_cycle':args.duty_cycle,
            'model_configuration_overrides':{key:value for key,value in configuration.items() if stored['config']['model'].get(key)!=value},
            'runtime_model_config_overrides':{**({'rod_contact_force_ports':True} if args.force_shaped_material_ports else {}),
                                             **({'rod_prescribed_fresh_inputs':True} if args.fresh_rod_inputs else {})},
            'explicit_geometry_removal_contract':args.bundle_release_events,'Dahl_history_features':args.dahl_history_features,
            'data_sha256':file_sha256(args.data),'checkpoint_sha256':file_sha256(checkpoint),
            'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Full authored asset, causal current/past history and actual two-step backpropagation. Row counts are from the already evaluated final constitutive rows. No selected training, complete autonomous task or realtime claim.'}
    if failure_traceback is not None:report['failure_traceback']=failure_traceback
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    if failure:raise SystemExit(failure)


if __name__ == '__main__':main()
