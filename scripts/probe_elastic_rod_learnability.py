"""Isolated CPU learnability measurement; never a normal-course admission."""
import argparse
import functools
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ['CUDA_VISIBLE_DEVICES']=''


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True,help='Immutable selected raw shared648 checkpoint with Adam')
    parser.add_argument('--parent-report',type=Path,required=True,help='Immutable report that proves this selected prefix')
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--updates',type=int,default=16)
    parser.add_argument('--learning-rate',type=float,default=1e-7)
    parser.add_argument('--train-indices',type=int,nargs='+',default=[0,1])
    parser.add_argument('--holdout-indices',type=int,nargs='+',default=[4,16,2800])
    parser.add_argument('--residual-backward',choices=('detached','differentiated'),default='detached')
    parser.add_argument('--learned-contact-repair',action='store_true')
    parser.add_argument('--allow-diagnostic-rate-change',action='store_true',help='Change only lr in this isolated CPU copy; main training and inherited moments remain unchanged')
    args=parser.parse_args()
    if args.report.exists() or args.report.with_suffix('.pt').exists():raise FileExistsError(args.report)
    if args.updates<1 or not math.isfinite(args.learning_rate) or args.learning_rate<=0:parser.error('Finite positive budgets required')
    if len(set(args.train_indices))!=len(args.train_indices) or len(set(args.holdout_indices))!=len(args.holdout_indices):parser.error('Distinct physical start indices required')
    if any(abs(a-b)<2 for a in args.train_indices for b in args.holdout_indices):
        parser.error('Probe training and holdout transitions must not overlap')
    # This diagnostic is deliberately CPU-only, including Warp initialization.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.elastic_rod_data import load_reference,step
    from wp_vbd.elastic_rod_runtime import ElasticRodCollisionOracle
    from wp_vbd.mixed_experiment import select,loss,clip_gradient_norm_fp64
    from wp_vbd.training_window import transfer_window
    from wp_vbd.training_scope import changed_weight_coverage,load_scope
    from wp_vbd import math3d as so3
    torch.set_num_threads(1);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cpu')
    calls={'construct':0,'step':0}
    original_constructor=newton.solvers.SolverVBD.__init__
    @functools.wraps(original_constructor)
    def forbidden(*unused,**kwargs):calls['construct']+=1;raise AssertionError('Complete VBD forbidden during CPU probe')
    def forbidden_step(*unused,**kwargs):calls['step']+=1;raise AssertionError('Complete VBD step forbidden during CPU probe')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden_step
    checkpoint_sha=digest(args.checkpoint);report_sha=digest(args.parent_report)
    parent=json.loads(args.parent_report.read_text())
    stored=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    if stored['step']!=parent['selected_step'] or stored['model_config']!=parent['config']:
        raise ValueError('One exact immutable eligible selected parent is required')
    if not any(v['update']==stored['step'] and v['eligible'] and all(o['within_cap'] for row in v['metrics'] for o in row['objects']) for v in parent['validation_history']):
        raise ValueError('Parent prefix lacks an actual eligible development record')
    inherited=changed_weight_coverage(parent['optimization_samples'],load_scope(ROOT),selected_step=stored['step'])
    config={**stored['model_config'],'elastic_rod_self_contact':True,'elastic_rod_refresh_self_geometry':True,
        'contact_activation_ray_step':True,'contact_motion_ray_step':True,'contact_structural_support':True,
        'contact_row_checkpointing':True,'checkpoint_relation_ffn_rows':8192,'checkpoint_attention_blocks':True}
    config['elastic_rod_differentiated_residual_backward']=args.residual_backward=='differentiated'
    if args.learned_contact_repair:config['learned_contact_repair']=True
    network=MixedSolver(config).train();network.load_state_dict(stored['model'])
    network.protected_response.checkpoint_inputs_on_cpu=True;network.step_saved_tensors_on_cpu=True
    for name,p in network.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    parameters=[p for p in network.parameters() if p.requires_grad]
    assert sum(p.numel() for p in parameters)==46882811
    optimizer=torch.optim.AdamW(parameters,lr=args.learning_rate,eps=1e-12,weight_decay=0.,foreach=False)
    optimizer.load_state_dict(stored.pop('optimizer'))
    inherited_rates=[group['lr'] for group in optimizer.param_groups]
    if any(rate!=args.learning_rate for rate in inherited_rates) and not args.allow_diagnostic_rate_change:
        raise ValueError('Probe must preserve the selected parent learning rate and Adam moments')
    if args.allow_diagnostic_rate_change:
        for group in optimizer.param_groups:group['lr']=args.learning_rate
    if len(optimizer.state)!=len(parameters):raise ValueError('Complete selected resident Adam state required')
    initial_adam_steps=[float(optimizer.state[p]['step']) for p in parameters]
    original=stored['model'];samples=[];evaluations=[];failure=None;began=time.perf_counter()
    result={'status':'ISOLATED_CPU_MIXED_LEARNABILITY_RUNNING','device':'cpu',
        'source_checkpoint_sha256':checkpoint_sha,'source_parent_report_sha256':report_sha,
        'source_selected_step':stored['step'],'source_selected_official_demo_count':len(inherited['official_demos']),
        'data_sha256':digest(args.data),'configuration':config,
        'explicit_configuration_overrides':{k:v for k,v in config.items() if stored['model_config'].get(k)!=v},
        'train_indices':args.train_indices,'holdout_indices':args.holdout_indices,
        'optimizer':'inherited selected AdamW; only lr may change in an explicitly declared isolated diagnostic',
        'inherited_learning_rates':inherited_rates,'diagnostic_rate_change_allowed':args.allow_diagnostic_rate_change,
        'learning_rate':args.learning_rate,'initial_adam_step_range':[min(initial_adam_steps),max(initial_adam_steps)],
        'samples':samples,'evaluations':evaluations,'new_optimizer_updates':0,'new_training_admissions':0,
        'scope':'Isolated CPU probe on an immutable selected shared model. Actual probe updates are recorded but never admitted to the normal42-demo course, selected, promoted or counted as current main-model coverage. Complete native quality and held-out assets/materials remain separate.'}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    def persist(status):
        result.update(status=status,new_optimizer_updates=len(samples),seconds=time.perf_counter()-began,
                      failure=failure,full_vbd_prediction_calls=calls)
        temporary=args.report.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temporary.replace(args.report)
    def window(index):
        scene,reference=load_reference(args.data,wp,newton,'cpu',state_device='cpu')
        if not scene.metadata['eligible_normal_course']:raise ValueError('Qualified full reference required')
        if not 0<=index<len(reference['x'])-2:raise ValueError('Complete two-hop window required')
        scene.metadata['self_contact_broad_phase']='kdtree'
        scene.geometry_oracle=ElasticRodCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
        return scene,transfer_window(reference,index,2,'cpu')
    def forward(scene,states):
        current=select(states,slice(0,1));objective=current.x.new_zeros(());rows=[]
        queries=scene.geometry_oracle.queries
        for offset in range(2):
            current,diagnostic=step(network,scene,current,states,offset,wp)
            if not bool(diagnostic['accepted'].all()):raise RuntimeError('Probe prediction rejected')
            objective=objective+(loss(scene,current,select(states,slice(offset+1,offset+2)))+diagnostic.get('contact_repair_supervision',0.))*(1/120/scene.metadata['dt'])**4/2
            rows.append({k:diagnostic[k] for k in ('active_soft_cloth_self_rows','active_dynamic_particle_body_rows',
                                                 'rod_rows_with_nonzero_wrench','finite_joint_rows_with_nonzero_wrench')})
            if 'contact_repair_calls' in diagnostic:
                rows[-1].update(contact_repair_calls=diagnostic['contact_repair_calls'],
                    contact_repair_supervision=float(diagnostic['contact_repair_supervision'].detach()))
        assert scene.geometry_oracle.queries==queries+2
        if not bool(torch.isfinite(objective)):raise RuntimeError('Nonfinite probe objective')
        return current,objective,rows
    def evaluate(update):
        network.eval();cases=[]
        with torch.no_grad():
            for index in [*args.train_indices,*args.holdout_indices]:
                scene,states=window(index);current,objective,rows=forward(scene,states)
                target=select(states,slice(2,3));objects=[]
                for obj in torch.unique(scene.object_id[scene.movable]).tolist():
                    mask=(scene.object_id==obj)&scene.movable
                    dx=current.x[:,mask]-target.x[:,mask]
                    dq=so3.log(so3.multiply(current.q[:,mask],so3.conjugate(target.q[:,mask])))*scene.body[mask][None,:,None]
                    objects.append({'object':obj,'family':scene.metadata['groups'][obj]['family'],
                        'rms_position_m':float(dx.square().sum(-1).mean().sqrt()),
                        'rms_rotation_degrees':float(dq.square().sum(-1).mean().sqrt()*180/math.pi)})
                cases.append({'index':index,'split':'probe_train' if index in args.train_indices else 'probe_holdout',
                    'two_hop_loss_scaled':float(objective),'objects':objects,'physical_rows':rows})
                del scene,states,current,objective,target
        evaluations.append({'probe_update':update,'cases':cases});network.train();persist(result['status'])
        print(json.dumps({'probe_evaluation':evaluations[-1]}),flush=True)
    persist(result['status'])
    try:
        evaluate(0)
        for update in range(1,args.updates+1):
            optimizer.zero_grad(set_to_none=True);index=args.train_indices[(update-1)%len(args.train_indices)]
            scene,states=window(index);current,objective,rows=forward(scene,states)
            query_count=scene.geometry_oracle.queries;history_versions={k:v._version for k,v in current.history.items()}
            objective.backward()
            assert query_count==scene.geometry_oracle.queries==2 and history_versions=={k:v._version for k,v in current.history.items()}
            if sum(p.numel() for p in parameters if p.grad is not None)!=46882811:raise RuntimeError('Incomplete shared gradient graph')
            norm=clip_gradient_norm_fp64(parameters,1.)
            selected=max(parameters,key=lambda p:float(p.grad.abs().max()))
            scalar=int(selected.grad.abs().reshape(-1).argmax());before=float(selected.detach().reshape(-1)[scalar])
            value=float(objective.detach());optimizer.step()
            changed=before!=float(selected.detach().reshape(-1)[scalar])
            samples.append({'probe_update':update,'index':index,'two_hop_loss_scaled_before_update':value,
                'gradient_norm_before_clip':float(norm),'actual_max_gradient_scalar_changed':changed,
                'parameter_elements_with_grad':46882811,'backward_geometry_queries':0,
                'accepted_history_unchanged_by_backward':True,'physical_rows':rows})
            persist(result['status']);print(json.dumps({'probe_sample':samples[-1]}),flush=True)
            del scene,states,current,objective,selected;optimizer.zero_grad(set_to_none=True);gc.collect()
            if update in (4,8,args.updates):evaluate(update)
    except Exception:
        failure=traceback.format_exc()
    unused_unchanged=all(torch.equal(original[k],v) for k,v in network.state_dict().items() if not k.startswith('protected_response.'))
    assert unused_unchanged and digest(args.checkpoint)==checkpoint_sha and digest(args.parent_report)==report_sha
    assert calls=={'construct':0,'step':0}
    final_steps=[float(optimizer.state[p]['step']) for p in parameters]
    result.update(unused_legacy_weights_bitexact=unused_unchanged,source_checkpoint_and_report_unchanged=True,
        final_adam_step_range=[min(final_steps),max(final_steps)],
        optimizer_calls_reflected_in_all_inherited_adam_steps=all(b==a+len(samples) for a,b in zip(initial_adam_steps,final_steps)),
        script_sha256=digest(Path(__file__)),
        implementation_sha256={p.name:digest(p) for p in (ROOT/'src/wp_vbd').glob('*.py')})
    artifact=args.report.with_suffix('.pt')
    torch.save({'architecture':stored['architecture'],'model':network.state_dict(),'config':{'model':config},
        'probe_only':True,'probe_optimizer_updates':len(samples),'source_selected_step':stored['step'],
        'source_checkpoint_sha256':checkpoint_sha,'normal_course_admissions':0,
        'scope':result['scope']},artifact)
    result.update(probe_artifact=str(artifact),probe_artifact_sha256=digest(artifact))
    persist('ISOLATED_CPU_MIXED_LEARNABILITY_FAILED' if failure else 'ISOLATED_CPU_MIXED_LEARNABILITY_COMPLETED')
    if failure:raise SystemExit(failure)


if __name__=='__main__':main()
