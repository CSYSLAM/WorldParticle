"""Compare typed particle ports with full rotations through real shared training."""
import argparse
from contextlib import contextmanager
import gc
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(8*1024**2),b''):h.update(part)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_normal_648_v92/shared_step_000468.pt')
    parser.add_argument('--reference-commit',default='9da96a1')
    parser.add_argument('--reference-contact-step',action='store_true',help='Also compare the complete contact step against the same immutable source')
    parser.add_argument('--reference-normal-jacobian-only',action='store_true',help='Compare only the self-contact normal Jacobian with the immutable source; retain current geometry and metric policies in both runs')
    parser.add_argument('--reference-anticipation-metric-only',action='store_true',help='Compare only contact anticipation with the immutable source; retain current port geometry and constitutive metric policies')
    parser.add_argument('--reference-particle-rows-only',action='store_true',help='Compare only dense self-contact rows with the immutable source; retain the current normal and anticipation calculations')
    parser.add_argument('--reference-contact-algebra',action='store_true',help='Compare port geometry, dense self rows, normal rows and anticipation together; reference must support the existing compact metric keyword')
    parser.add_argument('--compact-frozen-contact-metric',action='store_true')
    parser.add_argument('--elastic-prestress-metric',action='store_true')
    parser.add_argument('--host-self-trajectories',action='store_true')
    parser.add_argument('--floating-point-tolerance',type=float,default=0.,help='Explicit state/loss absolute+relative and per-tensor gradient-relative roundoff bound; default exact')
    parser.add_argument('--cases',nargs='+',choices=('soft_cloth','gift','gripper','dat'),default=['soft_cloth','gift','gripper'])
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if sum((args.reference_normal_jacobian_only,args.reference_anticipation_metric_only,args.reference_particle_rows_only,args.reference_contact_algebra,args.reference_contact_step))>1:parser.error('Choose only one specific reference replacement')
    if not 0<=args.floating_point_tolerance<=1e-10:parser.error('Roundoff tolerance must lie in [0,1e-10]')
    if args.report.exists():raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton,newton.viewer
    from wp_vbd.contact_ports import PointPorts
    from wp_vbd.self_surface_collision import SelfSurfaceContacts
    from wp_vbd import rigid_contact_solver
    from wp_vbd import surface_contact_anticipation
    from wp_vbd import self_contact_rows
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.self_contact_data import load_reference as load_self
    from wp_vbd.surface_joint_data import load_reference as load_surface
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.mixed_contact_data import apply_pin_input,query
    from wp_vbd.mixed_experiment import select,external_inputs,loss
    from wp_vbd.gpu_budget import GpuBudget
    from wp_vbd.training_window import transfer_window
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(args.device);wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    raw=subprocess.check_output(['git','show',f'{args.reference_commit}:src/wp_vbd/contact_ports.py'],cwd=ROOT,text=True)
    old=ModuleType('wp_vbd._old_particle_port_training');old.__package__='wp_vbd'
    exec(compile(raw,'git:'+args.reference_commit+'/contact_ports.py','exec'),old.__dict__)
    old_step=None;step_source=None;current_step=rigid_contact_solver.step
    if args.reference_contact_step:
        step_source=subprocess.check_output(['git','show',f'{args.reference_commit}:src/wp_vbd/rigid_contact_solver.py'],cwd=ROOT,text=True)
        old_step=ModuleType('wp_vbd._old_contact_step');old_step.__package__='wp_vbd'
        exec(compile(step_source,'git:'+args.reference_commit+'/rigid_contact_solver.py','exec'),old_step.__dict__)
    current_geometry=PointPorts.geometry
    current_metric=PointPorts.metric_term
    current_relative=PointPorts.relative_jacobian
    current_normal=SelfSurfaceContacts.normal_jacobian
    current_anticipation=surface_contact_anticipation.metric
    current_rows=self_contact_rows.rows
    rows_source=None;old_rows=None
    if args.reference_particle_rows_only or args.reference_contact_algebra:
        rows_source=subprocess.check_output(['git','show',f'{args.reference_commit}:src/wp_vbd/self_contact_rows.py'],cwd=ROOT,text=True)
        old_rows=ModuleType('wp_vbd._old_particle_contact_rows');old_rows.__package__='wp_vbd'
        exec(compile(rows_source,'git:'+args.reference_commit+'/self_contact_rows.py','exec'),old_rows.__dict__)
    anticipation_source=None;old_anticipation=None
    if args.reference_anticipation_metric_only or args.reference_contact_algebra:
        anticipation_source=subprocess.check_output(['git','show',f'{args.reference_commit}:src/wp_vbd/surface_contact_anticipation.py'],cwd=ROOT,text=True)
        old_anticipation=ModuleType('wp_vbd._old_contact_anticipation');old_anticipation.__package__='wp_vbd'
        exec(compile(anticipation_source,'git:'+args.reference_commit+'/surface_contact_anticipation.py','exec'),old_anticipation.__dict__)
    normal_source=None;old_normal=None
    if args.reference_normal_jacobian_only or args.reference_contact_algebra:
        normal_source=subprocess.check_output(['git','show',f'{args.reference_commit}:src/wp_vbd/self_surface_collision.py'],cwd=ROOT,text=True)
        old_normal=ModuleType('wp_vbd._old_self_normal_jacobian');old_normal.__package__='wp_vbd'
        exec(compile(normal_source,'git:'+args.reference_commit+'/self_surface_collision.py','exec'),old_normal.__dict__)
    def full_geometry(self,state,com,*,jacobian=True):
        if args.reference_contact_algebra:return old.PointPorts.geometry(self,state,com,jacobian=jacobian)
        point,j=old.PointPorts.geometry(self,state,com)
        return point,j if jacobian else None
    def full_metric(self,jac,metric,*,compact=False):
        if args.reference_contact_algebra:return old.PointPorts.metric_term(self,jac,metric,compact=compact)
        return old.PointPorts.metric_term(self,jac,metric)
    @contextmanager
    def reference(enabled):
        replace_ports=enabled and not (args.reference_normal_jacobian_only or args.reference_anticipation_metric_only or args.reference_particle_rows_only)
        PointPorts.geometry=full_geometry if replace_ports else current_geometry
        PointPorts.metric_term=full_metric if replace_ports else current_metric
        PointPorts.relative_jacobian=old.PointPorts.relative_jacobian if replace_ports else current_relative
        SelfSurfaceContacts.normal_jacobian=old_normal.SelfSurfaceContacts.normal_jacobian if enabled and old_normal is not None else current_normal
        surface_contact_anticipation.metric=old_anticipation.metric if enabled and old_anticipation is not None else current_anticipation
        self_contact_rows.rows=old_rows.rows if enabled and old_rows is not None else current_rows
        rigid_contact_solver.step=old_step.step if enabled and old_step is not None else current_step
        try:yield
        finally:
            PointPorts.geometry=current_geometry;PointPorts.metric_term=current_metric
            PointPorts.relative_jacobian=current_relative
            SelfSurfaceContacts.normal_jacobian=current_normal
            surface_contact_anticipation.metric=current_anticipation
            self_contact_rows.rows=current_rows
            rigid_contact_solver.step=current_step
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    config=dict(stored['config']['model'])
    if args.compact_frozen_contact_metric:config['compact_frozen_contact_metric']=True
    if args.elastic_prestress_metric:config['elastic_prestress_metric']=True
    model=MixedSolver(config).to(args.device).train();model.load_state_dict(stored['model']);del stored
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,eps=1e-12,weight_decay=0.,foreach=False)
    for group in optimizer.param_groups:
        for p in group['params']:optimizer.state[p]={'step':torch.tensor(0.),'exp_avg':torch.zeros_like(p),'exp_avg_sq':torch.zeros_like(p)}
    manifest=json.loads((ROOT/'reports/shared_normal_648_v92/data_manifest.json').read_text())['scenes']
    soft=next(r for r in manifest if r['dataset_id']=='soft_cloth_train_default')
    gripper=next(r for r in manifest if r['dataset_id']=='gripper_triangle_train_default')
    gift=json.loads((ROOT/'reports/softbody_gift_v93/data_qualification.json').read_text())
    plans={'soft_cloth':(soft['path'],soft['sha256'],400,False),'gift':(gift['path'],gift['sha256'],1800,False),
           'gripper':(gripper['path'],gripper['sha256'],600,True)}
    if 'dat' in args.cases:
        dat=json.loads((ROOT/'reports/rigid_soft_self_v94/data_qualification.json').read_text())
        assert dat['status']=='SELF_CONTACT_TEACHER_DATA_QUALIFIED'
        plans['dat']=(dat['path'],dat['sha256'],100,False)
    @functools.wraps(newton.solvers.SolverVBD.__init__)
    def forbidden(*unused,**kwargs):raise AssertionError('Complete VBD forbidden in port training comparison')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    cases=[]
    for label in args.cases:
        path,sha,index,surface=plans[label];path=ROOT/path;assert digest(path)==sha
        scene,reference_states=(load_surface(path,wp,newton,args.device) if surface else
                                load_self(path,wp,newton,args.device,state_device='cpu' if args.host_self_trajectories else None))
        if not surface:
            from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
            scene.metadata['self_contact_broad_phase']='kdtree'
            if label=='dat':scene.metadata['self_contact_max_rows']=1000000
            scene.geometry_oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
        saved={};observations=[];reference_output=None;reference_loss=None;reference_decisions=None;state_difference=0.;loss_difference=0.
        for use_reference in (True,False):
            model.zero_grad(set_to_none=True);gc.collect()
            if args.device.startswith('cuda'):torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            windowed=args.host_self_trajectories and not surface
            states=transfer_window(reference_states,index,2,args.device) if windowed else reference_states
            physical_index=0 if windowed else index
            current=select(states,slice(physical_index,physical_index+1));objective=current.x.new_zeros(());decisions=[];contacts=[]
            begin=time.perf_counter()
            with reference(use_reference):
                for offset in range(2):
                    step=physical_index+offset;set_controls(scene,states,step);current=apply_pin_input(scene,current,states,step);query(scene,current,wp)
                    contacts.append(len(scene.candidates.owners))
                    current,d=model(scene,current,scene.metadata['dt'],**external_inputs(states,slice(step,step+1)))
                    assert bool(d['accepted'].all()),(label,offset)
                    decisions.append([row['selected'] for row in d['iterations']])
                    objective=objective+loss(scene,current,select(states,slice(step+1,step+2)))*((1/120/scene.metadata['dt'])**4)/2
                objective.backward()
            output={**{k:getattr(current,k).detach().cpu().clone() for k in ('x','q','v','omega')},
                    **{'history__'+k:v.detach().cpu().clone() for k,v in current.history.items()}}
            if use_reference:reference_output=output;reference_loss=float(objective.detach());reference_decisions=decisions
            else:
                assert output.keys()==reference_output.keys(),label
                for key,value in output.items():
                    old_value=reference_output[key]
                    if value.is_floating_point() and value.numel():
                        state_difference=max(state_difference,float((value-old_value).abs().max()))
                        if args.floating_point_tolerance:assert torch.allclose(value,old_value,atol=args.floating_point_tolerance,rtol=args.floating_point_tolerance),(label,key,state_difference)
                        else:assert torch.equal(value,old_value),(label,key,state_difference)
                    else:assert torch.equal(value,old_value),(label,key)
                loss_difference=abs(reference_loss-float(objective.detach()))
                assert loss_difference<=args.floating_point_tolerance*(1+abs(reference_loss)),(label,loss_difference)
                assert reference_decisions==decisions,label
            maximum=0.
            for name,p in model.named_parameters():
                if not p.requires_grad:continue
                if use_reference:saved[name]=None if p.grad is None else p.grad.detach().cpu().clone()
                else:
                    old_grad=saved.pop(name);assert (old_grad is None)==(p.grad is None),name
                    if old_grad is not None:
                        g=p.grad.detach().cpu();assert bool(torch.isfinite(g).all())
                        difference=float((old_grad-g).abs().max());maximum=max(maximum,difference)
                        bound=args.floating_point_tolerance*float(old_grad.abs().max())+(1e-25 if args.floating_point_tolerance else 0.)
                        assert difference<=bound,(label,name,difference,bound)
            mode=('full_self_normal_jacobian_reference' if use_reference else 'direct_particle_normal_jacobian') if args.reference_normal_jacobian_only else ('full_rotation_reference' if use_reference else 'typed_particle_geometry')
            if args.reference_anticipation_metric_only:mode='full_anticipation_metric_reference' if use_reference else 'compact_frozen_anticipation_metric'
            if args.reference_particle_rows_only:mode='dense_particle_contact_rows_reference' if use_reference else 'factorized_particle_contact_rows'
            if args.reference_contact_algebra:mode='original_contact_algebra_reference' if use_reference else 'factorized_compact_contact_algebra'
            row={'mode':mode,'seconds':time.perf_counter()-begin,'candidate_rows':contacts}
            if args.device.startswith('cuda'):
                row.update(observed_process_gpu_mib=budget.observe(force=True),peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),peak_torch_reserved_bytes=torch.cuda.max_memory_reserved())
            observations.append(row);del current,objective,d,output;gc.collect()
        assert not saved
        case={'case':label,'dataset_sha256':sha,'index':index,'horizon':2,'loss_scaled':reference_loss,
              'all_states_history_decisions_and_shared_gradients_exact':state_difference==loss_difference==maximum==0.,
              'all_compared_values_within_declared_roundoff_tolerance':True,'floating_point_tolerance':args.floating_point_tolerance,
              'maximum_state_absolute_difference':state_difference,'absolute_loss_difference':loss_difference,
              'acceptance_decisions_identical':True,'maximum_gradient_difference':maximum,'observations':observations}
        cases.append(case);print(json.dumps(case),flush=True)
        del scene,states,reference_states;model.zero_grad(set_to_none=True);gc.collect()
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    result={'status':'PARTICLE_PORT_REAL_TWO_STEP_FULL_BACKBONE_EXACT' if all(c['all_states_history_decisions_and_shared_gradients_exact'] for c in cases) else 'PARTICLE_PORT_REAL_TWO_STEP_FULL_BACKBONE_ROUNDOFF_EQUIVALENCE','device':args.device,'checkpoint_sha256':digest(args.checkpoint),
            'effective_model_config':config,'compact_frozen_contact_metric':args.compact_frozen_contact_metric,
            'reference_commit':args.reference_commit,'reference_geometry_sha256':hashlib.sha256(raw.encode()).hexdigest(),
            'complete_contact_algebra_compared':args.reference_contact_algebra,
            'normal_jacobian_only_comparison':args.reference_normal_jacobian_only,
            'reference_normal_jacobian_sha256':None if normal_source is None else hashlib.sha256(normal_source.encode()).hexdigest(),
            'anticipation_metric_only_comparison':args.reference_anticipation_metric_only,
            'reference_anticipation_sha256':None if anticipation_source is None else hashlib.sha256(anticipation_source.encode()).hexdigest(),
            'particle_rows_only_comparison':args.reference_particle_rows_only,
            'reference_particle_rows_sha256':None if rows_source is None else hashlib.sha256(rows_source.encode()).hexdigest(),
            'host_self_trajectories':args.host_self_trajectories,
            'complete_contact_step_compared':args.reference_contact_step,
            'reference_contact_step_sha256':None if step_source is None else hashlib.sha256(step_source.encode()).hexdigest(),
            'cases':cases,'active_neural_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'resident_adam_moments':True,'new_optimizer_updates':0,'new_training_admissions':0,'full_vbd_prediction_calls':0,
            'gpu_resource_budget':budget.report(),'implementation_sha256':{p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'scope':'Same trained648 weights, two real physical steps, every state/history/loss/acceptance decision and shared gradient against immutable point-port geometry/coalescing and optionally the complete contact step. Reference source is restored only during its forward/backward; physics and all candidates remain active. No optimizer calls, native inference or realtime certification.'}
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','implementation_sha256')},indent=2))


if __name__=='__main__':main()
