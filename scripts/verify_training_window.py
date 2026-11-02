"""Compare absolute trajectory indexing with a transferred causal window."""
import argparse
import functools
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'.local/mixed_contact_v33/soft_rigid_authored.npz')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v84/shared_strict.pt')
    parser.add_argument('--index',type=int,default=600)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_contact_data import load_reference,apply_pin_input,query
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.training_window import transfer_window
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    original=newton.solvers.SolverVBD.__init__
    @functools.wraps(original)
    def forbidden(*unused,**kwargs):raise AssertionError('Complete VBD forbidden in training-window verification')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    raw=args.checkpoint.read_bytes();checkpoint_sha=hashlib.sha256(raw).hexdigest()
    stored=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');del raw
    model=MixedSolver(stored['config']['model']).train();model.load_state_dict(stored['model']);del stored
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    scene,states=load_reference(args.data,wp,newton,'cpu',state_device='cpu')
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
    outputs=[];objectives=[];accepted=[];gradient_reference={};maximum_gradient_difference=0.
    for run,(source,start) in enumerate(((states,args.index),(window,0))):
        model.zero_grad(set_to_none=True);current=select(source,slice(start,start+1));objective=current.x.new_zeros(())
        flags=[]
        for offset in range(2):
            current=apply_pin_input(scene,current,source,start+offset);query(scene,current,wp)
            current,d=model(scene,current,scene.metadata['dt'],**external_inputs(source,slice(start+offset,start+offset+1)))
            assert bool(d['accepted'].all());flags.append(d['accepted'].clone())
            objective=objective+loss(scene,current,select(source,slice(start+offset+1,start+offset+2)))*((1/120/scene.metadata['dt'])**4)/2
        objective.backward();objectives.append(float(objective.detach()));outputs.append(current.detach());accepted.append(flags)
        for name,p in model.named_parameters():
            if not p.requires_grad:continue
            if run==0:gradient_reference[name]=p.grad.clone() if p.grad is not None else None
            else:
                reference=gradient_reference.pop(name)
                assert (reference is None)==(p.grad is None),name
                if reference is not None:
                    difference=float((reference-p.grad).abs().max())
                    maximum_gradient_difference=max(maximum_gradient_difference,difference)
                    assert torch.equal(reference,p.grad),name
    assert not gradient_reference and objectives[0]==objectives[1]
    for name in ('x','q','v','omega'):assert torch.equal(getattr(outputs[0],name),getattr(outputs[1],name)),name
    assert outputs[0].history.keys()==outputs[1].history.keys()
    for name in outputs[0].history:assert torch.equal(outputs[0].history[name],outputs[1].history[name]),name
    assert all(torch.equal(a,b) for a,b in zip(*accepted))
    result={'status':'CPU_CAUSAL_TRAINING_WINDOW_OUTPUT_AND_FULL_GRADIENT_EXACT','index':args.index,
            'data_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'checkpoint_sha256':checkpoint_sha,
            'all_state_input_history_keys_retained':sorted(window),'two_step_loss_scaled':objectives[0],
            'maximum_full_backbone_gradient_difference':maximum_gradient_difference,
            'rejected_invalid_windows':failures,'full_trajectory_logical_bytes':sum(t.numel()*t.element_size() for t in states.values()),
            'window_logical_bytes':sum(t.numel()*t.element_size() for t in window.values()),
            'new_optimizer_updates':0,'full_vbd_prediction_calls':0,'new_training_admissions':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Actual complete mixed asset, two accepted steps, exact outputs/history/loss and every shared parameter gradient on CPU. No CUDA residency, memory savings, optimization or full native task claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
