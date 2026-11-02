"""Compare absolute trajectory indexing with a transferred causal window."""
import argparse
import functools
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'.local/mixed_contact_v33/soft_rigid_authored.npz')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v84/shared_strict.pt')
    parser.add_argument('--index',type=int,default=600)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--loader',choices=('mixed','self'),default='mixed')
    parser.add_argument('--self-broad-phase',choices=('chunked','kdtree'),default='kdtree')
    parser.add_argument('--measure-only',action='store_true',help='Record differences without claiming exact equivalence')
    parser.add_argument('--comparison',choices=('window','repeat_full'),default='window',help='Use a repeated full-device trajectory as a numerical repeatability control')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_contact_data import load_reference,apply_pin_input,query
    if args.loader=='self':
        from wp_vbd.self_contact_data import load_reference
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.training_window import transfer_window
    from wp_vbd.gpu_budget import GpuBudget
    budget=GpuBudget(args.device)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):raise AssertionError('Complete VBD forbidden in training-window verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    raw=args.checkpoint.read_bytes();checkpoint_sha=hashlib.sha256(raw).hexdigest()
    stored=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');del raw
    model=MixedSolver(stored['config']['model']).to(args.device).train();model.load_state_dict(stored['model']);del stored
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    scene,states=load_reference(args.data,wp,newton,args.device,state_device='cpu')
    if args.loader=='self' and args.self_broad_phase!='chunked':
        from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
        scene.metadata['self_contact_broad_phase']=args.self_broad_phase
        scene.geometry_oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
    window=transfer_window(states,args.index,2,'cpu')
    assert set(window)==set(states)
    assert all(torch.equal(window[key],value[args.index:args.index+3]) for key,value in states.items())
    failures=[]
    for label,values,start,horizon in [('negative_start',states,-1,2),('zero_horizon',states,0,0),
                                      ('missing_endpoint',states,len(states['x'])-2,2),
                                      ('short_history',{**states,'history__pin_x_prev':states['history__pin_x_prev'][:1]},args.index,2)]:
        try:transfer_window(values,start,horizon,'cpu')
        except ValueError:failures.append(label)
        else:raise AssertionError(label)
    outputs=[];objectives=[];accepted=[];gradient_reference={};maximum_gradient_difference=0.;memory=[]
    gradient_differences=[];input_reference=None;candidate_reference=[];candidate_exact=True
    candidate_differences=[]
    physical_candidate_exact=True
    for run in range(2):
        model.zero_grad(set_to_none=True);gc.collect()
        if args.device.startswith('cuda'):
            torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        window_run=run==1 and args.comparison=='window'
        source={key:value.to(args.device) for key,value in (window if window_run else states).items()}
        start=0 if window_run else args.index
        input_snapshot={key:value[start:start+3].detach().cpu().clone() for key,value in source.items()}
        if input_reference is None:input_reference=input_snapshot
        else:
            assert set(input_reference)==set(input_snapshot)
            assert all(torch.equal(input_reference[key],value) for key,value in input_snapshot.items()),'Device inputs changed'
        current=select(source,slice(start,start+1));objective=current.x.new_zeros(())
        flags=[]
        for offset in range(2):
            if args.loader=='self':set_controls(scene,source,start+offset)
            current=apply_pin_input(scene,current,source,start+offset);query(scene,current,wp)
            candidates={key:value.detach().cpu().clone() for key,value in vars(scene.candidates).items() if isinstance(value,torch.Tensor)}
            if run==0:candidate_reference.append(candidates)
            else:
                same=set(candidates)==set(candidate_reference[offset]) and all(torch.equal(value,candidate_reference[offset][key]) for key,value in candidates.items())
                candidate_exact=candidate_exact and same
                physical_candidate_exact=physical_candidate_exact and set(candidates)==set(candidate_reference[offset]) and all(torch.equal(value,candidate_reference[offset][key]) for key,value in candidates.items() if key!='source_slots')
                for key,value in candidates.items():
                    previous=candidate_reference[offset].get(key)
                    if previous is not None and not torch.equal(previous,value):
                        detail={'step_offset':offset,'field':key,'reference_shape':list(previous.shape),'actual_shape':list(value.shape)}
                        if previous.shape==value.shape:
                            detail.update(different_values=int((previous!=value).sum()),maximum_absolute_difference=float((previous.double()-value.double()).abs().max()) if value.numel() else 0.)
                        candidate_differences.append(detail)
            current,d=model(scene,current,scene.metadata['dt'],**external_inputs(source,slice(start+offset,start+offset+1)))
            assert bool(d['accepted'].all());flags.append(d['accepted'].cpu().clone())
            objective=objective+loss(scene,current,select(source,slice(start+offset+1,start+offset+2)))*((1/120/scene.metadata['dt'])**4)/2
        objective.backward();objectives.append(float(objective.detach()));accepted.append(flags)
        outputs.append({**{name:getattr(current,name).detach().cpu().clone() for name in ('x','q','v','omega')},
                        **{'history__'+name:value.detach().cpu().clone() for name,value in (current.history or {}).items()}})
        for name,p in model.named_parameters():
            if not p.requires_grad:continue
            if run==0:gradient_reference[name]=p.grad.detach().cpu().clone() if p.grad is not None else None
            else:
                reference=gradient_reference.pop(name)
                assert (reference is None)==(p.grad is None),name
                if reference is not None:
                    actual=p.grad.detach().cpu()
                    difference=float((reference-actual).abs().max())
                    maximum_gradient_difference=max(maximum_gradient_difference,difference)
                    if difference:
                        scale=max(float(reference.abs().max()),float(actual.abs().max()))
                        gradient_differences.append({'parameter':name,'maximum_absolute_difference':difference,
                                                     'relative_to_parameter_maximum':difference/scale if scale else 0.})
                    if not args.measure_only:assert torch.equal(reference,actual),name
        assert all(torch.equal(value[start:start+3].detach().cpu(),input_snapshot[key]) for key,value in source.items()),'Prediction mutated teacher inputs'
        process_mib=budget.observe(force=True)
        if args.device.startswith('cuda'):
            memory.append({'mode':'host_trajectory_current_window' if window_run else 'full_trajectory_device_resident',
                           'peak_torch_allocated_bytes':torch.cuda.max_memory_allocated(),
                           'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved(),
                           'observed_process_gpu_mib':process_mib})
        del source,current,objective,d
    assert not gradient_reference
    if not args.measure_only:assert objectives[0]==objectives[1]
    assert outputs[0].keys()==outputs[1].keys()
    output_differences={name:float((outputs[0][name].double()-outputs[1][name].double()).abs().max()) if outputs[0][name].numel() else 0. for name in outputs[0]}
    if not args.measure_only:
        for name in outputs[0]:assert torch.equal(outputs[0][name],outputs[1][name]),name
    assert all(torch.equal(a,b) for a,b in zip(*accepted))
    result={'status':args.device.split(':')[0].upper()+'_CAUSAL_TRAINING_WINDOW_OUTPUT_AND_FULL_GRADIENT_EXACT','index':args.index,'device':args.device,
            'loader':args.loader,'self_broad_phase':args.self_broad_phase if args.loader=='self' else None,
            'comparison':args.comparison,
            'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'checkpoint_sha256':checkpoint_sha,
            'all_state_input_history_keys_retained':sorted(window),'two_step_loss_scaled':objectives[0],
            'maximum_full_backbone_gradient_difference':maximum_gradient_difference,
            'output_maximum_differences':output_differences,'loss_absolute_difference':abs(objectives[0]-objectives[1]),
            'input_values_exact_and_unmodified':True,'per_step_collision_candidates_exact':candidate_exact,
            'per_step_physical_candidate_fields_exact':physical_candidate_exact,
            'collision_candidate_differences':candidate_differences,
            'different_gradient_parameters':sorted(gradient_differences,key=lambda r:r['maximum_absolute_difference'],reverse=True),
            'rejected_invalid_windows':failures,'full_trajectory_logical_bytes':sum(t.numel()*t.element_size() for t in states.values()),
            'window_logical_bytes':sum(t.numel()*t.element_size() for t in window.values()),
            'memory_by_execution':memory,'gpu_resource_budget':budget.report(),
            'new_optimizer_updates':0,'full_vbd_prediction_calls':0,'new_training_admissions':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Actual complete asset, two accepted steps per path, exact outputs/history/loss and every shared parameter gradient. CUDA memory measurements, when present, include identical physics and complete supervised windows; CPU does not prove CUDA savings. No optimization or full native task claim.'}
    if args.measure_only and (maximum_gradient_difference or any(output_differences.values()) or objectives[0]!=objectives[1] or not candidate_exact):
        result['status']=args.device.split(':')[0].upper()+'_CAUSAL_TRAINING_WINDOW_DIFFERENCES_MEASURED'
        result['scope']='Diagnostic only: exact and unmodified input values, measured outputs/history/loss/gradient and collision candidate differences. No exact or approximate equivalence, optimization, training admission or full native claim.'
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
