"""Compare energy-only acceptance with immutable full-Jacobian merits."""
import argparse
from contextlib import contextmanager
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def reference_module(commit,name):
    source=subprocess.check_output(['git','show',f'{commit}:src/wp_vbd/{name}.py'],cwd=ROOT,text=True)
    module=ModuleType('wp_vbd._reference_'+name);module.__package__='wp_vbd'
    exec(compile(source,f'git:{commit}/src/wp_vbd/{name}.py','exec'),module.__dict__)
    return module,hashlib.sha256(source.encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v88/shared_strict.pt')
    parser.add_argument('--reference-commit',default='555231a')
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd import rigid_contact_system as rigid,general_joint_system as joint,surface_joint_system as surface
    from wp_vbd.general_joint_data import load_reference as load_joint,set_controls,apply_prescribed_input
    from wp_vbd.surface_joint_data import load_reference as load_surface
    from wp_vbd.rigid_contact_data import query as query_rigid
    from wp_vbd.mixed_contact_data import apply_pin_input,query as query_surface
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.gpu_budget import GpuBudget
    budget=GpuBudget(args.device)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    old_rigid,hash_rigid=reference_module(args.reference_commit,'rigid_contact_system')
    old_joint,hash_joint=reference_module(args.reference_commit,'general_joint_system')
    old_surface,hash_surface=reference_module(args.reference_commit,'surface_joint_system')
    old_joint.contact=old_rigid;old_surface.rigid=old_rigid
    raw=args.checkpoint.read_bytes();checkpoint_sha=hashlib.sha256(raw).hexdigest()
    stored=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');del raw
    model=MixedSolver(stored['config']['model']).to(args.device).train();model.load_state_dict(stored['model']);del stored
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    rows=json.loads((ROOT/'reports/shared_normal_648_v90/data_manifest.json').read_text())['scenes']
    cases=[('basic_joints_train_default',160),('mimic_default.npz_train_default',90),
           ('conveyor_train_default',160),('gripper_triangle_train_default',600)]
    loaded=[]
    for label,index in cases:
        row=next(row for row in rows if row['dataset_id']==label);path=ROOT/row['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        scene,states=(load_surface if row['loader']=='surface' else load_joint)(path,wp,newton,args.device)
        loaded.append((row,index,scene,states))
    original_init=newton.solvers.SolverVBD.__init__
    @functools.wraps(original_init)
    def forbidden(*unused,**kwargs):raise AssertionError('Complete VBD forbidden in energy-path comparison')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    @contextmanager
    def reference(enabled):
        saved=(rigid.merit,joint.merit,surface.merit)
        if enabled:rigid.merit,joint.merit,surface.merit=old_rigid.merit,old_joint.merit,old_surface.merit
        try:yield
        finally:rigid.merit,joint.merit,surface.merit=saved
    results=[]
    for row,index,scene,states in loaded:
        saved={};outputs=[];objectives=[];decisions=[];times=[];maximum_gradient_difference=0.
        for run in range(2):
            model.zero_grad(set_to_none=True);current=select(states,slice(index,index+1));objective=current.x.new_zeros(())
            events=[];begin=time.perf_counter()
            with reference(run==0):
                for offset in range(2):
                    step=index+offset;set_controls(scene,states,step)
                    if row['loader']=='surface':current=apply_pin_input(scene,current,states,step);query_surface(scene,current,wp)
                    else:current=apply_prescribed_input(scene,current,states,step);query_rigid(scene,current,wp)
                    current,d=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(step,step+1)))
                    assert bool(d['accepted'].all()),(row['demo'],run,offset)
                    events.append([entry['selected'] for entry in d['iterations']])
                    objective=objective+loss(scene,current,select(states,slice(step+1,step+2)))*((1/120/scene.metadata['dt'])**4)/2
                objective.backward()
            if args.device.startswith('cuda'):torch.cuda.synchronize()
            times.append(time.perf_counter()-begin);objectives.append(float(objective.detach()));decisions.append(events)
            outputs.append({**{key:getattr(current,key).detach().cpu().clone() for key in ('x','q','v','omega')},
                            **{'history__'+key:value.detach().cpu().clone() for key,value in (current.history or {}).items()}})
            for name,p in model.named_parameters():
                if not p.requires_grad:continue
                if run==0:saved[name]=p.grad.detach().cpu().clone() if p.grad is not None else None
                else:
                    prior=saved.pop(name);assert (prior is None)==(p.grad is None),name
                    if prior is not None:
                        actual=p.grad.detach().cpu();assert bool(torch.isfinite(actual).all())
                        maximum_gradient_difference=max(maximum_gradient_difference,float((prior-actual).abs().max()))
                        assert torch.equal(prior,actual),(row['demo'],name,maximum_gradient_difference)
        assert not saved and objectives[0]==objectives[1] and decisions[0]==decisions[1]
        assert outputs[0].keys()==outputs[1].keys() and all(torch.equal(value,outputs[1][key]) for key,value in outputs[0].items())
        results.append({'demo':row['demo'],'dataset_sha256':row['sha256'],'index':index,'horizon':2,
                        'loss_scaled':objectives[0],'complete_state_history_and_acceptance_decisions_exact':True,
                        'all_shared_parameter_gradients_exact':True,'maximum_gradient_difference':maximum_gradient_difference,
                        'reference_seconds':times[0],'energy_only_seconds':times[1]})
        print(json.dumps(results[-1]),flush=True)
    budget.observe(force=True)
    report={'status':'JOINT_ENERGY_ONLY_REAL_TWO_STEP_AND_FULL_GRADIENT_EXACT','device':args.device,
            'checkpoint_sha256':checkpoint_sha,'reference_commit':args.reference_commit,
            'reference_source_sha256':{'rigid_contact_system.py':hash_rigid,'general_joint_system.py':hash_joint,'surface_joint_system.py':hash_surface},
            'cases':results,'active_shared_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'gpu_resource_budget':budget.report(),'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'implementation_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Actual general joints, ideal mimic, prescribed rigid motion and mixed surface joints. Same two physical steps, all selected line-search decisions, outputs/history/loss and every shared gradient. CPU timings include backward/query and are not a native CUDA speedup or realtime claim.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:value for key,value in report.items() if key!='implementation_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
