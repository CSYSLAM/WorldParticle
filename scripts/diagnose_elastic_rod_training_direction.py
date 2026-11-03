"""Measure true CPU loss changes along surrogate gradients and Adam proposals."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--configuration-report',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--residual-backward',choices=('detached','differentiated'),required=True)
    parser.add_argument('--epsilons',type=float,nargs='+',default=[1e-4,1e-5])
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    if any(not 0<e<1 for e in args.epsilons):parser.error('Small finite positive parameter displacements required')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.elastic_rod_data import load_reference,step
    from wp_vbd.elastic_rod_runtime import ElasticRodCollisionOracle
    from wp_vbd.mixed_experiment import select,loss,clip_gradient_norm_fp64
    from wp_vbd.training_window import transfer_window
    torch.set_num_threads(1);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0}
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('Complete VBD forbidden in derivative audit')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('Complete VBD step forbidden in derivative audit')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    checkpoint_sha=digest(args.checkpoint);stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    configuration=json.loads(args.configuration_report.read_text())['configuration']
    configuration={**configuration,'frozen_residual_backward':True,
                   'elastic_rod_differentiated_residual_backward':args.residual_backward=='differentiated'}
    model=MixedSolver(configuration).train();model.load_state_dict(stored['model'])
    model.protected_response.checkpoint_inputs_on_cpu=True;model.step_saved_tensors_on_cpu=True
    named=[]
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith('protected_response.'))
        if p.requires_grad:named.append((name,p))
    parameters=[p for _,p in named];assert sum(p.numel() for p in parameters)==46882811
    original=stored['model'];cases=[];failure=None;optimizer_calls=0;began=time.perf_counter()
    def restore():
        with torch.no_grad():
            for name,p in named:p.copy_(original[name])
    def evaluate(gradient=False):
        scene,reference=load_reference(args.data,wp,newton,'cpu',state_device='cpu')
        if not scene.metadata['eligible_normal_course']:raise ValueError('Qualified full reference required')
        if not 0<=args.index<len(reference['x'])-2:raise ValueError('Complete window required')
        scene.metadata['self_contact_broad_phase']='kdtree'
        scene.geometry_oracle=ElasticRodCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
        states=transfer_window(reference,args.index,2,'cpu');current=select(states,slice(0,1));objective=current.x.new_zeros(());alphas=[]
        with torch.set_grad_enabled(gradient):
            for offset in range(2):
                current,diagnostic=step(model,scene,current,states,offset,wp)
                if not bool(diagnostic['accepted'].all()):raise RuntimeError('Derivative-audit prediction rejected')
                objective=objective+loss(scene,current,select(states,slice(offset+1,offset+2)))*(1/120/scene.metadata['dt'])**4/2
                alphas.append(diagnostic['min_alpha'].tolist())
        if not bool(torch.isfinite(objective)):raise RuntimeError('Nonfinite derivative-audit objective')
        if gradient:
            queries=scene.geometry_oracle.queries
            objective.backward();assert scene.geometry_oracle.queries==queries==2
        return float(objective.detach()),alphas
    def displacement_statistics(gradients):
        linear=0.;norm2=0.;changed=0
        for (name,p),g in zip(named,gradients):
            delta=p.detach().double()-original[name].double()
            linear+=float((delta*g.double()).sum());norm2+=float(delta.square().sum());changed+=int((delta!=0).sum())
        return {'linearized_loss_change_from_autograd':linear,'actual_parameter_displacement_norm':norm2**.5,
                'actual_changed_parameter_elements':changed}
    try:
        model.zero_grad(set_to_none=True);baseline,baseline_alpha=evaluate(True)
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters)
        gradients=[p.grad.detach().clone() for p in parameters]
        norm=float(torch.stack([g.double().square().sum() for g in gradients]).sum().sqrt())
        assert norm>0
        check_no_grad,alpha=evaluate(False);assert check_no_grad==baseline and alpha==baseline_alpha
        for epsilon in args.epsilons:
            sides={}
            for sign in (-1,1):
                restore()
                with torch.no_grad():
                    for p,g in zip(parameters,gradients):p.add_(g,alpha=sign*epsilon/norm)
                value,alphas=evaluate(False)
                sides[str(sign)]={'loss':value,'actual_loss_change':value-baseline,
                    'minimum_alpha_per_hop':alphas,**displacement_statistics(gradients)}
            denominator=sides['1']['linearized_loss_change_from_autograd']-sides['-1']['linearized_loss_change_from_autograd']
            row={'kind':'full_parameter_gradient_direction','epsilon':epsilon,'sides':sides,
                'observed_to_linearized_central_difference_ratio':(sides['1']['loss']-sides['-1']['loss'])/denominator if denominator else None}
            cases.append(row);print(json.dumps(row),flush=True)
        # Actual isolated optimizer proposals, restored immediately afterward.
        # Both calls are recorded even though this script retains no new model.
        for mode in ('inherited_adam','fresh_adam_counterfactual'):
            restore()
            for p,g in zip(parameters,gradients):p.grad=g.clone()
            optimizer=torch.optim.AdamW(parameters,lr=1e-7,eps=1e-12,weight_decay=0.,foreach=False)
            if mode=='inherited_adam':optimizer.load_state_dict(stored['optimizer'])
            clip_gradient_norm_fp64(parameters,1.)
            optimizer.step();optimizer_calls+=1
            value,alphas=evaluate(False)
            row={'kind':mode,'loss':value,'actual_loss_change':value-baseline,
                'minimum_alpha_per_hop':alphas,**displacement_statistics(gradients)}
            cases.append(row);print(json.dumps(row),flush=True)
            del optimizer;model.zero_grad(set_to_none=True);gc.collect()
    except Exception:failure=traceback.format_exc()
    finally:restore()
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in original.items()) and digest(args.checkpoint)==checkpoint_sha
    result={'status':'CPU_TRAINING_DIRECTION_DIAGNOSED' if failure is None else 'CPU_TRAINING_DIRECTION_EXCEPTION',
        'failure':failure,'device':'cpu','index':args.index,'residual_backward':args.residual_backward,
        'configuration':configuration,'baseline_loss':locals().get('baseline'),'gradient_norm':locals().get('norm'),
        'parameter_elements_with_grad':sum(p.numel() for p in parameters if p.grad is not None) if failure else 46882811,
        'cases':cases,'all_weights_restored_bitexact':True,'source_checkpoint_unchanged':True,
        'new_optimizer_updates':optimizer_calls,'all_probe_optimizer_weight_changes_rolled_back':True,
        'new_training_admissions':0,'full_vbd_prediction_calls':calls,'seconds':time.perf_counter()-began,
        'checkpoint_sha256':checkpoint_sha,'data_sha256':digest(args.data),'script_sha256':digest(Path(__file__)),
        'implementation_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
        'scope':'Actual finite parameter displacements and actual CPU Adam proposals on a fixed two-hop loss. Differentiated residual mode still freezes physical metrics and branch choices; it is not a full exact-gradient certificate. Proposals are rolled back and never selected, promoted or admitted to the normal course. No native trajectory quality, GPU or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if failure:raise SystemExit(failure)


if __name__=='__main__':main()
