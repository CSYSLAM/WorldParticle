"""Short real student rollouts: joint contact/deformation supervision."""
import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('WP_VBD_NEWTON_ROOT',str(ROOT/'.local/newton_pinned_25298'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--training-continuation',type=Path,required=True)
    p.add_argument('--validation-continuation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=24)
    p.add_argument('--horizon',type=int,default=6,help='Optimizer segment length; also the state-gradient horizon unless overridden')
    p.add_argument('--state-gradient-horizon',type=int,help='Truncate state derivatives within each optimizer segment; forward states and commands are unchanged')
    p.add_argument('--motion-target-radius',type=int,default=0,help='Training-only local quadratic velocity observations; raw positions, initial states and runtime inputs stay unchanged')
    p.add_argument('--warmup',type=int,default=16)
    p.add_argument('--validation-interval',type=int,default=6)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--learning-rate',type=float,default=1e-5)
    p.add_argument('--endpoint-learning-rate',type=float,default=1e-4)
    p.add_argument('--endpoint-only',action='store_true')
    p.add_argument('--normal-bending-only',action='store_true',help='Update only the new normal-bending head; all validated legacy tensors remain frozen')
    p.add_argument('--material-readouts-only',action='store_true',help='Train endpoint/defect/normal readouts, freezing all material features, shared/base and learned contact tensors')
    p.add_argument('--material-residual-only',action='store_true',help='Train material residual features and endpoint/defect/normal readouts; preserve shared/base and the contact mapping on legacy features')
    p.add_argument('--held-only',action='store_true',help='Train/select on independent long held-cloth continuations, retaining native twist replay')
    p.add_argument('--full-network',action='store_true',help='Jointly train original shared, temporal, rigid and material responses along actual student rollouts')
    p.add_argument('--backbone-learning-rate',type=float,default=2e-7)
    p.add_argument('--temporal-learning-rate',type=float,default=1e-6)
    p.add_argument('--resume',action='store_true',help='Restore optimizer/RNG and continue global update numbers')
    p.add_argument('--residual-contact-authority',action='store_true')
    p.add_argument('--material-endpoint-filter',action='store_true')
    p.add_argument('--integrated-residual',action='store_true')
    p.add_argument('--residual-trunk',action='store_true')
    p.add_argument('--residual-geometry',action='store_true')
    p.add_argument('--batch-windows',type=int,default=1,choices=(1,2,3))
    p.add_argument('--train-warmup',action='store_true',help='Supervise all student warm-up steps with truncated state gradients')
    p.add_argument('--cold-start-course',action='store_true',help='Include actual frame-zero acquisition, not only later teacher starts')
    p.add_argument('--material-objective',action='store_true',help='Report frozen robot/world errors without optimizing them through the cloth residual')
    p.add_argument('--held-steps',type=int,default=0,help='Supervised actual steps for a held-material continuation; 0 retains the ordinary window length')
    p.add_argument('--held-material-objective',action='store_true')
    p.add_argument('--held-surface-gradients',action='store_true',help='Held correction updates only cloth readouts; ordinary trajectories still train the declared network')
    p.add_argument('--held-start-zero',action='store_true')
    p.add_argument('--held-validation-weight',type=float,default=0.,help='Separate held/native selection weighting; 0 retains the ordinary mean')
    p.add_argument('--step-per-chunk',action='store_true',help='Apply each truncated segment before continuing its actual student state; no teacher resets')
    p.add_argument('--device',default='cuda:0');a=p.parse_args()
    if not 1<=a.horizon<=12 or a.updates<1 or a.warmup<16:p.error('Use 1..12 gradient steps and at least 16 accepted warmup steps')
    if a.state_gradient_horizon is None:a.state_gradient_horizon=a.horizon
    if not 1<=a.state_gradient_horizon<=a.horizon or a.horizon%a.state_gradient_horizon:
        p.error('State-gradient horizon must divide the optimizer segment length')
    if a.state_gradient_horizon!=a.horizon and not a.train_warmup:
        p.error('Separate state-gradient truncation requires --train-warmup')
    if a.full_network and (a.endpoint_only or a.material_objective):p.error('Full-network course requires joint material/robot objectives and cannot be endpoint-only')
    if a.normal_bending_only and (a.full_network or a.endpoint_only):p.error('Normal-bending-only has its own frozen-parent parameter scope')
    if a.material_readouts_only and (a.full_network or a.endpoint_only or a.normal_bending_only):p.error('Select one material parameter scope')
    if a.material_residual_only and (a.full_network or a.endpoint_only or a.normal_bending_only or a.material_readouts_only):p.error('Select one material parameter scope')
    frozen_parent_scope=a.normal_bending_only or a.material_readouts_only or a.material_residual_only
    if not 0<=a.motion_target_radius<=6:p.error('Motion target radius must be 0..6 saved intervals')
    if a.held_only and a.batch_windows!=1:p.error('Held-only uses one continuous student window per update')
    if a.held_steps<0 or (a.held_steps or a.step_per_chunk) and not a.train_warmup:p.error('Long held/online segments require --train-warmup')
    if not 0<=a.held_validation_weight<=1:p.error('Held selection weight must be in [0,1]')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership=claim_cuda(a.device,ROOT)
    from wp_vbd.newton_source import activate_newton_source,source_record
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow,window_objective
    from wp_vbd.cached_dynamics import cpu
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.direct_objective import DirectObjective
    from wp_vbd.gpu_budget import GpuBudget
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    a.output.mkdir(parents=True,exist_ok=False)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if a.normal_bending_only and not saved['model_config'].get('direct_surface_normal_bending',False):
        p.error('Normal-only rollout training needs an initialized normal-bending checkpoint')
    if a.material_residual_only and (not saved['model_config'].get('direct_surface_residual_trunk',False) or not saved['model_config'].get('direct_surface_contact_response',False) or saved['model_config'].get('direct_surface_contact_feature_source')!='legacy'):
        p.error('Material feature training requires an initialized residual trunk and an independent contact mapping on frozen legacy features')
    if frozen_parent_scope:
        for option,key in (('residual_contact_authority','direct_surface_residual_contact_authority'),
            ('material_endpoint_filter','direct_surface_material_endpoint_filter'),('integrated_residual','direct_surface_integrated_residual'),
            ('residual_trunk','direct_surface_residual_trunk'),('residual_geometry','direct_surface_residual_geometry')):
            if getattr(a,option) and not saved['model_config'].get(key,False):
                p.error('Frozen-parent training preserves the parent forward policy: '+key)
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
        'frozen_residual_backward':False,'contact_row_checkpointing':False,
        'mimic_metric_tangent':True,'contact_aware_warm_start':True,'periodic_bending':True},'assembly')
    if frozen_parent_scope:
        changed=[key for key,value in saved['model_config'].items()
            if key.startswith('direct_') and config.get(key)!=value]
        if changed:raise ValueError('Frozen-parent forward configuration changed: '+str(changed))
    model=MixedSolver(config).to(a.device).eval();missing,unexpected=model.load_state_dict(saved['model'],strict=False)
    assert not unexpected and all(k.startswith(('direct_response.surface_direction_head.endpoint_delta.','direct_response.surface_direction_head.residual_defect.','direct_response.surface_direction_head.residual_geometry.')) for k in missing)
    selected=[];groups={'surface':[],'endpoint':[],'shared':[],'temporal':[]}
    prefixes=('direct_response.surface_position.','direct_response.surface_velocity.','direct_response.surface_expert.',
              'direct_response.surface_material_adapter.','direct_response.surface_direction_head.')
    for name,parameter in model.named_parameters():
        endpoint=name.startswith('direct_response.surface_direction_head.endpoint_delta.')
        defect=name.startswith('direct_response.surface_direction_head.residual_defect.')
        residual=a.residual_trunk and name.startswith(('direct_response.surface_direction_head.residual_input.',
            'direct_response.surface_direction_head.residual_messages.','direct_response.surface_direction_head.residual_updates.'))
        residual=residual or a.residual_trunk and name.startswith('direct_response.surface_direction_head.residual_geometry.')
        train=endpoint or defect or residual or not a.endpoint_only and name.startswith(prefixes)
        if a.full_network:train=name.startswith(('protected_response.hierarchy.','direct_response.'))
        if a.normal_bending_only:train=name.startswith('direct_response.surface_direction_head.normal_bending.')
        if a.material_readouts_only:train=name.startswith(tuple('direct_response.surface_direction_head.'+part for part in ('endpoint_delta.','residual_defect.','normal_bending.')))
        if a.material_residual_only:train=name.startswith(tuple('direct_response.surface_direction_head.'+part for part in ('residual_','endpoint_delta.','normal_bending.')))
        parameter.requires_grad_(train)
        if train:
            group='endpoint' if endpoint or defect else 'surface'
            if a.normal_bending_only or a.material_readouts_only:group='endpoint'
            if a.full_network:
                if name.startswith('direct_response.temporal.'):group='temporal'
                elif name.startswith(('protected_response.hierarchy.','direct_response.adapter.','direct_response.strain_node_adapter.','direct_response.volume_node_adapter.','direct_response.volume_relation_adapter.')) or name=='direct_response.strain_relation_gain':group='shared'
            selected.append(name);groups[group].append(parameter)
    parameters=[p for group in groups.values() for p in group]
    rates={'surface':a.learning_rate,'endpoint':a.endpoint_learning_rate,'shared':a.backbone_learning_rate,'temporal':a.temporal_learning_rate}
    optimizer=torch.optim.AdamW([dict(params=v,lr=rates[k],name=k)
        for k,v in groups.items() if v],weight_decay=.001)
    first_update=0
    if a.resume:
        if 'optimizer' not in saved or saved.get('report',{}).get('trainable_names')!=selected:
            raise ValueError('Resume needs matching trainable parameters and an optimizer checkpoint')
        if any(bool(saved.get('report',{}).get(k,False))!=getattr(a,k) for k in ('train_warmup','cold_start_course','material_objective','full_network','held_material_objective','held_surface_gradients','held_start_zero','step_per_chunk','normal_bending_only','held_only')):
            raise ValueError('Resume must preserve the supervised-window contract')
        if bool(saved.get('report',{}).get('material_readouts_only',False))!=a.material_readouts_only:raise ValueError('Resume material parameter scope changed')
        if bool(saved.get('report',{}).get('material_residual_only',False))!=a.material_residual_only:raise ValueError('Resume material feature scope changed')
        if saved.get('report',{}).get('motion_target_radius',0)!=a.motion_target_radius:raise ValueError('Changed observation labels require an explicit new course')
        if any(saved.get('report',{}).get(k,0)!=getattr(a,k) for k in ('held_steps','held_validation_weight')):
            raise ValueError('Resume must preserve held trajectory length and selection weights')
        if a.train_warmup and saved.get('report',{}).get('state_gradient_truncation_steps',a.horizon)!=a.state_gradient_horizon:
            raise ValueError('Changed state-gradient horizon requires an explicit new course')
        if (a.material_objective or a.held_material_objective) and saved.get('report',{}).get('material_objective_version')!=3:
            raise ValueError('Changed material COM objective requires an explicit new fine-tuning course, not exact resume')
        optimizer.load_state_dict(saved['optimizer']);first_update=int(saved['step'])
        torch.set_rng_state(saved['rng_cpu'])
        if a.device.startswith('cuda') and saved.get('rng_cuda'):torch.cuda.set_rng_state_all(saved['rng_cuda'])
    source_hashes={}
    for source in [*sorted((ROOT/'src/wp_vbd').rglob('*.py')),Path(__file__).resolve()]:
        relative=source.relative_to(ROOT);destination=a.output/'implementation_snapshot'/relative
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
        source_hashes[str(relative)]=hashlib.sha256(source.read_bytes()).hexdigest()
    (a.output/'implementation_snapshot_manifest.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
    forbidden=dict(vbd_construct=0,vbd_step=0,featherstone_construct=0,featherstone_step=0)
    for cls,name in [(newton.solvers.SolverVBD,'vbd'),(newton.solvers.SolverFeatherstone,'featherstone')]:
        def forbid(*args,_name=name,**kwargs):forbidden[_name+'_step']+=1;raise AssertionError('No native dynamics during student training')
        cls.__init__=forbid;cls.step=forbid
    manifest=json.loads(a.manifest.read_text());cloth=[r for r in manifest['items'] if r['case']=='cloth']
    train_rows=[r for r in cloth if r['split']=='training'];val_rows=[r for r in cloth if r['split']=='validation']
    audit=json.loads((a.training_continuation/'continuation_audit.json').read_text())
    if audit['status']!='PASS' or audit['split']!='training' or audit['source_material_id'] not in {r['id'] for r in train_rows}:
        raise ValueError('Training continuation must be audited and belong to a training material')
    validation_audit=json.loads((a.validation_continuation/'continuation_audit.json').read_text())
    if validation_audit['status']!='PASS' or validation_audit['split']!='validation' or validation_audit['source_material_id'] not in {r['id'] for r in val_rows}:
        raise ValueError('Validation continuation must be audited and belong to a held-out material')
    if audit['source_material_id']==validation_audit['source_material_id']:
        raise ValueError('Continuation materials must remain disjoint')
    for r in train_rows+val_rows:
        if r.get('native_audit')!='PASS':raise ValueError('Native source audit required')
    environments={}
    def environment(path):
        path=str(Path(path).resolve())
        if path not in environments:environments[path]=ClothReferenceWindow(path,model,wp,newton,a.device,motion_target_radius=a.motion_target_radius)
        return environments[path]
    # Phase coverage includes closure, lifting and free drape. Whole
    # trajectories/materials remain disjoint from validation.
    train=[]
    for i,r in enumerate(train_rows):
        for t in (((0. if a.cold_start_course else .12),.55,1.5) if i%2==0 else ((0. if a.cold_start_course else .2),.85,2.5)):
            train.append(dict(source=r['reference'],index=round(t*180),id=r['id']))
    train.extend(dict(source=str(a.training_continuation),index=round(t*180),id='own_held_training',held_correction=True) for t in (0.,.35,.9))
    val=[dict(source=val_rows[0]['reference'],index=round(t*180),id=val_rows[0]['id']) for t in ((0.,.12,.8) if a.cold_start_course else (.12,.8))]
    val.append(dict(source=str(a.validation_continuation),index=0,id='heldout_own_held',held_correction=True))
    if a.held_only:
        train=[row for row in train if row.get('held_correction')]
        val=[row for row in val if row.get('held_correction')]
    if {str(Path(r['source']).resolve()) for r in train}&{str(Path(r['source']).resolve()) for r in val}:raise ValueError('Source leakage')
    replay_rows=[r for r in manifest['items'] if r['case']=='twist' and r['split']=='training']
    replays={}
    def replay(row,index):
        path=row['cache']
        if path not in replays:
            data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            # All cached encoder/temporal tensors must identify the same
            # frozen upstream as this starting checkpoint.
            source=torch.load(data['parent_checkpoint'],map_location='cpu',weights_only=True)
            if hashlib.file_digest(Path(data['parent_checkpoint']).open('rb'),'sha256').hexdigest()!=data['parent_checkpoint_sha256']:
                raise ValueError('Replay parent changed')
            if not (a.full_network or frozen_parent_scope):
                for key,value in source['model'].items():
                    if key.startswith(prefixes):continue
                    if key not in saved['model'] or not torch.equal(value,saved['model'][key]):raise ValueError('Replay upstream mismatch: '+key)
            elif any(sample.get('context_frames') is None for sample in data['samples']):
                raise ValueError('Full-network replay requires raw causal query histories')
            replays[path]=data
        data=replays[path];return supervised_loss(model,data['samples'][index%len(data['samples'])],a.device,current_encoding=a.full_network or frozen_parent_scope)[0]
    budget=GpuBudget(a.device,12.)
    report=dict(status='INITIALIZING',schema='actual_student_cloth_windows_v47',checkpoint=str(a.checkpoint),
        checkpoint_sha256=hashlib.file_digest(a.checkpoint.open('rb'),'sha256').hexdigest(),newton_source=source_record(),
        train_windows=train,validation_windows=val,trainable_names=selected,trainable_parameters=sum(p.numel() for p in parameters),
        updates=first_update,selected_update=first_update,start_update=first_update,additional_update_limit=a.updates,
        resumed_optimizer=a.resume,device=a.device,implementation_snapshot='implementation_snapshot_manifest.json',
        full_network=a.full_network,replay_current_encoding=a.full_network or frozen_parent_scope,
        residual_contact_hops=config['direct_surface_residual_contact_hops'],
        normal_bending_only=a.normal_bending_only,held_only=a.held_only,
        material_readouts_only=a.material_readouts_only,
        material_residual_only=a.material_residual_only,
        motion_target_radius=a.motion_target_radius,
        observation_velocity='Local quadratic derivative of exact native positions / SO3 poses' if a.motion_target_radius else 'Raw native microstep-end velocity',
        observation_positions_unchanged=True,initial_native_states_unchanged=True,
        direct_forward_configuration_preserved=all(config.get(k)==v for k,v in saved['model_config'].items() if k.startswith('direct_')),
        optimizer_steps=saved.get('report',{}).get('optimizer_steps',first_update) if a.resume else 0,held_steps=a.held_steps,held_material_objective=a.held_material_objective,
        held_surface_gradients=a.held_surface_gradients,held_start_zero=a.held_start_zero,
        held_validation_weight=a.held_validation_weight,step_per_chunk=a.step_per_chunk,
        horizon=a.horizon,warmup=a.warmup,batch_windows=a.batch_windows,
        train_warmup=a.train_warmup,cold_start_course=a.cold_start_course,
        material_objective=a.material_objective,
        material_objective_version=3 if a.material_objective or a.held_material_objective else None,
        supervised_steps_per_window=a.horizon+a.warmup if a.train_warmup else a.horizon,
        state_gradient_truncation_steps=a.state_gradient_horizon if a.train_warmup else None,
        optimizer_segment_steps=a.horizon if a.step_per_chunk else None,
        position_tolerance='Accumulated student interval, 0.5 mm floor',
        hinge_quadrature='Separate previous student/reference states with differentiable student previous',
        validation=[],steps=[],native_solver_calls=forbidden,
        student_state_used_between_all_steps=True,teacher_reads='Window initialization, known motor commands, loss targets only',
        backward='Differentiated residual, frozen metric/active set/history, STE native FP32 boundary; not an exact all-physics adjoint',
        runtime_budget='Unchanged nominal A1+N1 at 1/180 seconds',scope='Short closed-loop development; full autonomous grasp/twist required before adoption')
    def write():
        report['gpu']=budget.report();tmp=a.output/'training.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(a.output/'training.json')
    def checkpoint(name):
        state=cpu(model.state_dict())
        if a.normal_bending_only:
            for key,value in saved['model'].items():
                if key.startswith('direct_response.surface_direction_head.normal_bending.'):continue
                if not torch.equal(value,state[key]):raise AssertionError('Frozen legacy tensor changed: '+key)
            report['legacy_tensors_bit_identical']=True
        if a.material_readouts_only or a.material_residual_only:
            for key,value in saved['model'].items():
                if key not in selected and not torch.equal(value,state[key]):raise AssertionError('Frozen shared/base/contact/material-feature tensor changed: '+key)
            report['all_other_tensors_bit_identical']=True
        atomic_save(dict(model=state,model_config=config,optimizer=cpu(optimizer.state_dict()),step=report['updates'],
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else [],
            report=report,source_checkpoint=str(a.checkpoint),source_checkpoint_sha256=report['checkpoint_sha256']),a.output/name)
    def accumulate(value,weight,*,surface_only=False):
        active=[p for name,p in model.named_parameters() if p.requires_grad and (not surface_only or name.startswith(prefixes))]
        gradients=torch.autograd.grad(value,active,allow_unused=True)
        norm=sum(float(g.detach().double().square().sum()) for g in gradients if g is not None)**.5
        if not math.isfinite(norm):raise ValueError('Nonfinite cross-step window gradient')
        with torch.no_grad():
            for parameter,g in zip(active,gradients):
                if g is None:continue
                g=weight*g/max(1.,norm)
                if parameter.grad is None:parameter.grad=g.clone()
                else:parameter.grad.add_(g)
        return norm
    def rollout(row,gradient,gradient_weight=1.):
        env=environment(row['source']);env.reset(row['index'])
        if not a.train_warmup:
            with torch.no_grad():
                for _ in range(a.warmup):env.step()
        count=a.held_steps if row.get('held_correction') and a.held_steps else (a.warmup+a.horizon if a.train_warmup else a.horizon)
        states=[env.state];targets=[env.target(env.index)];loss=0.;values={};chunk=0.;chunk_count=0;norms=[];detached_loss=0.
        with torch.set_grad_enabled(gradient):
            for k in range(count):
                previous=env.state;prediction,_=env.step();target=env.target(env.index)
                elapsed=(k+1 if a.train_warmup else a.warmup+k+1)/180
                term,terms=window_objective(env,prediction,target,previous,elapsed=elapsed,
                    material_only=a.material_objective or a.held_material_objective and row.get('held_correction',False))
                states.append(prediction);targets.append(target)
                if len(states)>=3:
                    curvature=DirectObjective(env.scene).surface_curvature(states[-3:],targets[-3:],(1/180,1/180))
                    term=term+.1*curvature;terms['surface_multistep_curvature']=curvature
                for key,value in terms.items():values[key]=values.get(key,0.)+float(value.detach())/count
                if gradient and a.train_warmup:
                    detached_loss+=float(term.detach())/count;chunk=chunk+term;chunk_count+=1
                    if chunk_count==a.horizon or k+1==count:
                        if a.step_per_chunk:optimizer.zero_grad(set_to_none=True)
                        norms.append(accumulate(chunk/chunk_count,1. if a.step_per_chunk else gradient_weight*chunk_count/count,
                            surface_only=a.held_surface_gradients and row.get('held_correction',False)))
                        if a.step_per_chunk:
                            torch.nn.utils.clip_grad_norm_(parameters,1.)
                            optimizer.step();model.direct_response.project_parameters()
                            report['optimizer_steps']+=1;budget.observe()
                        env.state=env.state.detach()
                        states=[s.detach() for s in states[-2:]]
                        targets=targets[-2:];chunk=0.;chunk_count=0
                    elif (k+1)%a.state_gradient_horizon==0:
                        # Keep the accepted student values, fresh contacts and
                        # causal history. Only their derivative is truncated;
                        # optimizer cadence and teacher access stay unchanged.
                        env.state=env.state.detach()
                        states=[s.detach() for s in states[-2:]]
                        targets=targets[-2:]
                else:loss=loss+term/count
        env.assert_reference_unchanged()
        if gradient and a.train_warmup:loss=env.state.x.new_tensor(detached_loss)
        return loss,values,norms
    def validate():
        rows=[]
        for row in val:
            value,terms,_=rollout(row,False);rows.append(dict(**row,loss=float(value),terms=terms))
        if a.held_validation_weight:
            held=[r['loss'] for r in rows if r.get('held_correction')]
            ordinary=[r['loss'] for r in rows if not r.get('held_correction')]
            if ordinary and held:
                return a.held_validation_weight*sum(held)/len(held)+(1-a.held_validation_weight)*sum(ordinary)/len(ordinary),rows
        return sum(r['loss'] for r in rows)/len(rows),rows
    write();baseline,rows=validate();best=baseline
    report['validation'].append(dict(update=first_update,loss=baseline,windows=rows));report['status']='TRAINING';checkpoint('best.pt');write()
    stale=0;began=time.perf_counter()
    # Start at the own-held correction window, then cycle every native
    # material before revisiting a phase.
    order=[train[-3],*train[::3],train[-2],*train[1::3],train[-1],*train[2::3]]
    if a.held_only:order=[train[0]] if a.held_start_zero else train
    for local_update in range(a.updates):
        update=first_update+local_update
        optimizer.zero_grad(set_to_none=True);row=order[update%len(order)]
        batch=[row]
        if a.batch_windows>=2:
            # Balance a native closure/lift trajectory with recovery from
            # a real stiff student-held state, within EACH update.
            row=train[(update%len(train_rows))*3+(update//len(train_rows))%3]
            batch=[row,train[-3 if a.held_start_zero else -3+update%3]]
        if a.batch_windows>=3:batch.append(train[((update+1)%len(train_rows))*3+1])
        batch_records=[];values=[]
        for entry in batch:
            item_loss,item_terms,norms=rollout(entry,True,gradient_weight=1/len(batch))
            if not a.train_warmup:norms=[accumulate(item_loss,1/len(batch))]
            values.append(float(item_loss.detach()));batch_records.append(dict(**entry,loss=values[-1],gradient_norm=max(norms),segment_gradient_norms=norms,terms=item_terms))
        value=sum(values)/len(values);terms=batch_records[0]['terms']
        if a.step_per_chunk:optimizer.zero_grad(set_to_none=True)
        replay_value=replay(replay_rows[update%len(replay_rows)],update)
        if not all(math.isfinite(v) for v in values) or not torch.isfinite(replay_value):raise ValueError('Nonfinite closed-loop objective')
        replay_gradients=torch.autograd.grad(replay_value,parameters,allow_unused=True)
        replay_norm=sum(float(g.detach().double().square().sum()) for g in replay_gradients if g is not None)**.5
        if not math.isfinite(replay_norm):raise ValueError('Nonfinite replay gradient')
        with torch.no_grad():
            for parameter,g in zip(parameters,replay_gradients):
                if g is None:continue
                g=.25*g/max(1.,replay_norm)
                if parameter.grad is None:parameter.grad=g.clone()
                else:parameter.grad.add_(g)
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite cross-step gradient')
        optimizer.step();model.direct_response.project_parameters();budget.observe();report['optimizer_steps']+=1
        report['updates']=update+1
        step=dict(update=update+1,source=row['id'],index=row['index'],loss=value,twist_replay=float(replay_value.detach()),batch=batch_records,
            gradient_norm=float(norm),replay_gradient_norm=replay_norm,
            grasp_position=terms['tool_relative_corner_position'],grasp_velocity=terms['tool_relative_corner_velocity'])
        report['steps'].append(step);report['wall_seconds']=time.perf_counter()-began;print(json.dumps(step),flush=True)
        if (local_update+1)%a.validation_interval==0 or local_update+1==a.updates:
            metric,rows=validate();report['validation'].append(dict(update=update+1,loss=metric,windows=rows))
            if metric<best*(1-1e-3):best=metric;stale=0;report['selected_update']=update+1;checkpoint('best.pt')
            else:stale+=1
            checkpoint('recovery.pt');write();print('VALIDATE',update+1,metric,'best',best,flush=True)
            if stale>=a.patience:break
        write()
    report['status']='STOPPED_EARLY' if report['updates']<first_update+a.updates else 'COMPLETED';checkpoint('recovery.pt');write()


if __name__=='__main__':main()
