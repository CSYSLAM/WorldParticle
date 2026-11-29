"""Offline VBD coefficient supervision with a frozen original solver/model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--base-checkpoint',type=Path,help='Frozen original readout when fine-tuning an existing residual model')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--training-own',type=Path,nargs='+',default=[])
    p.add_argument('--validation-own',type=Path,nargs='+',default=[])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=200)
    p.add_argument('--batch-size',type=int,default=1,help='Accumulate independently sampled native queries before each residual optimizer update')
    p.add_argument('--validation-interval',type=int,default=25)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--contact-weight',type=float,default=0.)
    p.add_argument('--anchor-weight',type=float,default=.02)
    p.add_argument('--object-scale',action='store_true',help='Use each cloth rest radius for residual geometry')
    p.add_argument('--reencode-context',action='store_true',help='Recompute causal features with the unchanged original encoder instead of reusing another checkpoint tokens')
    p.add_argument('--contact-hops',type=int,choices=range(-1,5),help='Explicit residual contact-policy override; omitted preserves the checkpoint setting')
    p.add_argument('--trunk-learning-rate',type=float,default=.0005)
    p.add_argument('--head-learning-rate',type=float,default=.001)
    p.add_argument('--body-retarget',action=argparse.BooleanOptionalAction,default=True,help='Align native cloth targets by the mean active driven-body endpoint difference; disable for unmodified same-start world-space labels')
    p.add_argument('--dynamics-weight',type=float,default=0.,help='Native-relative membrane strain, hinge-rate and integration-defect supervision; training only')
    p.add_argument('--dynamics-free-only',action='store_true',help='Exclude actuated contact rings from intrinsic losses that a frozen robot/readout cannot repair')
    p.add_argument('--normal-bending-only',action='store_true',help='Freeze the entire validated model and train only an added geometric normal-bending head')
    p.add_argument('--own-every',type=int,default=0,help='Reserve every Nth update for explicitly listed own-state training sources (0 disables)')
    p.add_argument('--device',default='cuda:0');a=p.parse_args()
    if not 0<a.trunk_learning_rate<=.001 or not 0<a.head_learning_rate<=.001:
        p.error('Residual learning rates must be in (0, .001]')
    if not 1<=a.batch_size<=16:p.error('Batch size must be in 1..16')
    if a.dynamics_weight<0:p.error('Native dynamics supervision weight must be nonnegative')
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import pack_graphs,predict,device_values,cpu
    from wp_vbd.contact_correction_cache import restore,supervised_loss,conditioning
    from wp_vbd.material_coefficient_targets import inverse_targets
    from wp_vbd.native_endpoint_audit import audit_cloth_rigid_endpoints
    from wp_vbd.gpu_budget import GpuBudget
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(20261124);torch.use_deterministic_algorithms(True)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    original=torch.load(a.base_checkpoint,map_location='cpu',weights_only=True) if a.base_checkpoint else saved
    if original['model_config'].get('direct_surface_residual_endpoint',False) and not a.normal_bending_only:raise ValueError('Provide the unchanged original readout as --base-checkpoint')
    if a.normal_bending_only and original['model_config'].get('direct_surface_normal_bending',False):
        raise ValueError('Provide the frozen model before adding normal bending as --base-checkpoint')
    for key,tensor in original['model'].items():
        if key not in saved['model'] or not torch.equal(tensor,saved['model'][key]):raise ValueError('Original response changed: '+key)
    parent=MixedSolver(original['model_config']).to(a.device).eval();parent.load_state_dict(original['model']);parent.requires_grad_(False)
    config={**saved['model_config'],'direct_surface_residual_endpoint':True,'direct_surface_residual_contact_authority':True,
        'direct_surface_integrated_residual':True,'direct_surface_residual_trunk':True,'direct_surface_residual_geometry':True,
        'direct_surface_material_endpoint_filter':False,'direct_surface_learned_slip_correction':False,'direct_surface_normal_correction':False}
    if a.object_scale:config['direct_surface_residual_object_scale']=True
    if a.contact_hops is None:a.contact_hops=saved['model_config'].get('direct_surface_residual_contact_hops',-1)
    config['direct_surface_residual_contact_hops']=a.contact_hops
    if a.dynamics_weight and not config.get('direct_surface_dynamics_weight',0.):
        config['direct_surface_dynamics_weight']=a.dynamics_weight
    if a.dynamics_free_only:
        if not a.dynamics_weight:p.error('Free-only dynamics requires a positive dynamics weight')
        config['direct_surface_dynamics_free_only']=True
    if a.normal_bending_only:
        config.update(direct_surface_normal_bending=True,direct_surface_coefficient_weight=0.)
        if not config.get('direct_surface_increment_weight',0.):config['direct_surface_increment_weight']=1.
    model=MixedSolver(config).to(a.device).eval();missing,extra=model.load_state_dict(saved['model'],strict=False)
    allowed=('direct_response.surface_direction_head.endpoint_delta.','direct_response.surface_direction_head.residual_defect.','direct_response.surface_direction_head.residual_geometry.','direct_response.surface_direction_head.normal_bending.')
    if extra or not all(k.startswith(allowed) for k in missing):raise ValueError('Unexpected model migration')
    names=[];parameters=[];groups={'trunk':[],'head':[]}
    for name,parameter in model.named_parameters():
        train=name.startswith(('direct_response.surface_direction_head.residual_','direct_response.surface_direction_head.endpoint_delta.'))
        if a.normal_bending_only:train=name.startswith('direct_response.surface_direction_head.normal_bending.')
        parameter.requires_grad_(train)
        if train:
            names.append(name);parameters.append(parameter)
            groups['head' if a.normal_bending_only or any(part in name for part in ('endpoint_delta.','residual_defect.')) else 'trunk'].append(parameter)
    optimizer=torch.optim.AdamW([dict(params=groups['trunk'],lr=a.trunk_learning_rate),dict(params=groups['head'],lr=a.head_learning_rate)],weight_decay=.001)
    manifest=json.loads(a.manifest.read_text());sources=[]
    for row in manifest['items']:
        if row.get('native_audit')!='PASS':raise ValueError('Audited native source required')
        sources.append(dict(path=row['cache'],split=row['split'],family=row['case'],id=row['id']))
    for split,paths in [('training',a.training_own),('validation',a.validation_own)]:
        sources.extend(dict(path=str(path),split=split,family='cloth',id=path.stem) for path in paths)
    if {str(Path(r['path']).resolve()) for r in sources if r['split']=='training'}&{str(Path(r['path']).resolve()) for r in sources if r['split']=='validation'}:
        raise ValueError('Training/validation source overlap')
    data={};source_proofs={};rigid_audits={}
    def source(row):
        path=row['path']
        if path not in data:
            value=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            if value.get('valid_for_training') is False:raise ValueError('Diagnostic-only data prohibited')
            rigid_audits[path]=audit_cloth_rigid_endpoints(value)
            origin=value['parent_checkpoint']
            if origin not in source_proofs:
                checkpoint=torch.load(origin,map_location='cpu',weights_only=True,mmap=True)
                if digest(origin)!=value['parent_checkpoint_sha256']:raise ValueError('Cached parent changed')
                if a.reencode_context:
                    differences=[key for key in set(checkpoint['model_config'])|set(original['model_config'])
                        if checkpoint['model_config'].get(key)!=original['model_config'].get(key)]
                    if any(not key.startswith('direct_surface_') for key in differences):
                        raise ValueError('A1/input configuration mismatch: '+str(differences))
                    if any('context_frames' not in sample for sample in value['samples']):
                        raise ValueError('Raw causal context required for source migration')
                else:
                    for key,tensor in checkpoint['model'].items():
                        if key.startswith(('direct_response.surface_','direct_response.material_','direct_response.local.','direct_response.velocity.','direct_response.step_scale.','direct_response.global_gain')):continue
                        if key not in saved['model'] or not torch.equal(tensor,saved['model'][key]):raise ValueError('Frozen upstream mismatch: '+key)
                source_proofs[origin]=value['parent_checkpoint_sha256']
            elif source_proofs[origin]!=value['parent_checkpoint_sha256']:raise ValueError('Conflicting cache-parent identities')
            data[path]=value
        return data[path]
    training=[r for r in sources if r['split']=='training'];validation=[r for r in sources if r['split']=='validation']
    cloth=[r for r in training if r['family']=='cloth'];twist=[r for r in training if r['family']=='twist']
    own_paths={str(path) for path in a.training_own}
    own=[r for r in training if r['path'] in own_paths]
    if a.own_every and (a.own_every<2 or not own):raise ValueError('Own-state scheduling requires N >= 2 and training-own data')
    visits={r['path']:0 for r in training};sample_orders={};distinct_samples={r['path']:set() for r in training}
    def sample_index(row):
        path=row['path'];count=len(source(row)['samples'])
        if path not in sample_orders:
            seed=int(hashlib.sha256(path.encode()).hexdigest()[:12],16)
            generator=torch.Generator().manual_seed(seed)
            sample_orders[path]=torch.randperm(count,generator=generator).tolist()
        return sample_orders[path][visits[path]%count]
    a.output.mkdir(parents=True,exist_ok=False);hashes={}
    for path in [*sorted((ROOT/'src/wp_vbd').rglob('*.py')),Path(__file__).resolve()]:
        rel=path.relative_to(ROOT);dest=a.output/'implementation_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest);hashes[str(rel)]=digest(path)
    (a.output/'implementation_snapshot_manifest.json').write_text(json.dumps(hashes,indent=2)+'\n')
    target_cache={};coverage={};encoding_cache={}
    def evaluate(row,index,gradient):
        dataset=source(row);index=index%len(dataset['samples']);sample=dataset['samples'][index]
        if sample['frame']['provenance']['label_kind'] not in ('PURE_NATIVE_VBD_SAME_OWN_START','PURE_NATIVE_VBD_CONTINUOUS_ENDPOINT'):raise ValueError('Independent VBD label required')
        key=(row['path'],index)
        if a.reencode_context:
            if key not in encoding_cache:
                from wp_vbd.cached_dynamics import encode
                with torch.no_grad():
                    batch,_,history=conditioning(parent,sample,a.device,current_encoding=True)
                    encoding_cache[key]=cpu(dict(latent=encode(parent,batch),history=history))
            batch=pack_graphs([sample['frame']],a.device)
            kw=device_values(encoding_cache[key],a.device)
        else:
            batch=pack_graphs([sample['frame']],a.device)
            kw=dict(latent=sample['spatial_latent'].to(a.device),history=device_values(sample['history'],a.device))
        contact,_,_=restore(batch.scene,sample['contact_packet']);kw['readout_contact']=contact
        if a.normal_bending_only:
            # The upstream model is bit-identical to parent. Reuse the
            # freshly identified frozen encoding, not another source's tokens.
            encoded={**sample,'spatial_latent':kw['latent'],'history':kw['history']}
            with torch.set_grad_enabled(gradient):
                _,terms,_=supervised_loss(model,encoded,a.device,current_encoding=False)
                shape=.5*(terms['surface_deformation_increment']+terms['surface_deformation_velocity'])
                keys=('surface_metric_rate','surface_worst_metric','surface_hinge_rate','surface_hinge_quadrature')
                dynamics=torch.stack([terms[k] for k in keys]).mean()
                chosen=('contact_retention','contact_slip','contact_tangent_velocity','raw_contact_tangent_position',
                    'raw_contact_tangent_velocity','raw_surface_contact_normal_position','raw_surface_contact_normal_velocity','self_contact_teacher_distance')
                contact_value=sum((terms[k] for k in chosen if k in terms),shape*0)
                value=shape+a.dynamics_weight*dynamics+a.contact_weight*contact_value
            return value,dict(shape=float(shape.detach()),dynamics=float(dynamics.detach()),
                contact=float(contact_value.detach()),normal_bending_only=True,
                dynamics_terms={k:float(terms[k].detach()) for k in keys})
        if key not in target_cache:
            with torch.no_grad():
                batch.parent_prediction,_,_=predict(parent,batch,**kw)
                target=inverse_targets(parent,batch,contact,retarget_body=a.body_retarget,history=kw['history'],residual_contact_hops=a.contact_hops)
            target_cache[key]=cpu(target);coverage[str(key)]=target['report']
        target=device_values(target_cache[key],a.device)
        if not bool(target['valid'].any()) and not (a.contact_weight or a.dynamics_weight):return None,None
        captured=[];hook=model.direct_response.surface_direction_head.register_forward_hook(lambda module,args,result:captured.append(result[...,16:]))
        try:
            with torch.set_grad_enabled(gradient):
                prediction,_,_=predict(model,batch,**kw);logits=captured[0];valid=target['valid'];anchor=target['anchor'];ids=target['ids']
                error=torch.nn.functional.smooth_l1_loss(logits,target['logits'],reduction='none',beta=.05).mean(-1)
                coefficient=error[valid].sum()/valid.sum().clamp_min(1)
                retain=logits[anchor].square().mean() if bool(anchor.any()) else logits.sum()*0
                vx=target['velocity_mse_scale'];px=target['position_mse_scale']
                ve=(prediction.v[:,ids]-target['target_velocity']).square().mean(-1)[valid].sum()/valid.sum().clamp_min(1)/vx
                xe=(prediction.x[:,ids]-target['target_position']).square().mean(-1)[valid].sum()/valid.sum().clamp_min(1)/px
                value=coefficient+a.anchor_weight*retain+.05*(ve+xe)
                contact_value=value*0
                dynamics_value=value*0;dynamics_terms={}
                if a.contact_weight or a.dynamics_weight:
                    _,contact_terms,_=supervised_loss(model,sample,a.device,current_encoding=a.reencode_context)
                    chosen=('contact_retention','contact_slip','contact_tangent_velocity','raw_contact_tangent_position',
                        'raw_contact_tangent_velocity','raw_surface_contact_normal_position','raw_surface_contact_normal_velocity',
                        'self_contact_teacher_distance')
                    contact_value=sum((contact_terms[name] for name in chosen if name in contact_terms),value*0)
                    value=value+a.contact_weight*contact_value
                    if a.dynamics_weight:
                        keys=('surface_metric_rate','surface_worst_metric','surface_hinge_rate','surface_hinge_quadrature')
                        dynamics_terms={k:contact_terms[k] for k in keys if k in contact_terms}
                        if len(dynamics_terms)!=len(keys):raise ValueError('Complete native-relative surface dynamics terms required')
                        dynamics_value=torch.stack(list(dynamics_terms.values())).mean()
                        value=value+a.dynamics_weight*dynamics_value
            return value,dict(coefficient=float(coefficient.detach()),anchor=float(retain.detach()),contact=float(contact_value.detach()),velocity=float(ve.detach()),position=float(xe.detach()),dynamics=float(dynamics_value.detach()),dynamics_terms={k:float(v.detach()) for k,v in dynamics_terms.items()},valid_nodes=int(valid.sum()))
        finally:hook.remove()
    # Entire source/material holdouts; fixed sampled queries identify the
    # same selection metric at every validation, not shuffled mini-batches.
    selection=[(r,i) for r in validation for i in (0, max(0,len(source(r)['samples'])//2))]
    budget=GpuBudget(a.device,12.);report=dict(status='INITIALIZING',
        schema='native_normal_bending_supervision_v47' if a.normal_bending_only else 'inverse_native_material_coefficients_v47',
        checkpoint=str(a.checkpoint),checkpoint_sha256=digest(a.checkpoint),sources=sources,source_proofs=source_proofs,
        rigid_reference_audits=rigid_audits,
        base_checkpoint=str(a.base_checkpoint or a.checkpoint),base_checkpoint_sha256=digest(a.base_checkpoint or a.checkpoint),
        contact_weight=a.contact_weight,anchor_weight=a.anchor_weight,
        object_rest_scale=config.get('direct_surface_residual_object_scale',False),causal_context_reencoded=a.reencode_context,
        residual_contact_hops=a.contact_hops,
        source_residual_contact_hops=saved['model_config'].get('direct_surface_residual_contact_hops',-1),
        contact_policy_explicitly_changed=a.contact_hops!=saved['model_config'].get('direct_surface_residual_contact_hops',-1),
        trunk_learning_rate=a.trunk_learning_rate,head_learning_rate=a.head_learning_rate,
        native_body_retarget=a.body_retarget,
        native_dynamics_weight=a.dynamics_weight,
        native_dynamics_free_only=a.dynamics_free_only,
        normal_bending_only=a.normal_bending_only,
        own_every=a.own_every,
        batch_size=a.batch_size,training_queries=0,sampling_policy='Seeded complete per-source permutations; no stride aliasing',
        trainable_parameters=sum(p.numel() for p in parameters),trainable_names=names,updates=0,selected_update=0,
        validation=[],steps=[],target_coverage=coverage,scope='Cached independent native endpoints; frozen encoder/history/old readout, no updated-policy physical rollout; full GPU tasks required before adoption',
        native_solver_calls=0,extra_inference_solvers=0)
    def write():
        report['source_visits']=dict(visits)
        report['distinct_training_samples']={path:len(indices) for path,indices in distinct_samples.items()}
        report['gpu']=budget.report();tmp=a.output/'training.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(a.output/'training.json')
    def save(name):
        report['source_visits']=dict(visits)
        report['distinct_training_samples']={path:len(indices) for path,indices in distinct_samples.items()}
        atomic_save(dict(model=cpu(model.state_dict()),model_config=config,optimizer=cpu(optimizer.state_dict()),step=report['updates'],report=report,
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else []),a.output/name)
    def validate():
        values=[]
        for row,index in selection:
            value,terms=evaluate(row,index,False)
            if value is not None:values.append(dict(source=row['id'],sample=index,loss=float(value),terms=terms))
        if not values:raise ValueError('No valid held-out native targets')
        return sum(r['loss'] for r in values)/len(values),values
    baseline,rows=validate();best=baseline;report['validation'].append(dict(update=0,loss=baseline,queries=rows));save('best.pt');write();stale=0;began=time.perf_counter()
    for update in range(a.updates):
        optimizer.zero_grad(set_to_none=True);used=0
        for item in range(a.batch_size):
            query=update*a.batch_size+item
            row=(twist[(query//4)%len(twist)] if query%4==3 else cloth[(query-query//4)%len(cloth)])
            if a.own_every and query%a.own_every==0:row=own[(query//a.own_every)%len(own)]
            index=sample_index(row);visits[row['path']]+=1;distinct_samples[row['path']].add(index)
            value,terms=evaluate(row,index,True)
            if value is None:report.setdefault('skipped',[]).append(dict(source=row['id'],sample=index));continue
            if not torch.isfinite(value):raise ValueError('Nonfinite material regression')
            (value/a.batch_size).backward();used+=1;report['training_queries']+=1
            report['steps'].append(dict(update=update+1,query=query+1,source=row['id'],sample=index,loss=float(value.detach()),terms=terms))
        if not used:continue
        norm=torch.nn.utils.clip_grad_norm_(parameters,5.)
        if not torch.isfinite(norm):raise ValueError('Nonfinite material gradient')
        optimizer.step();budget.observe();report['updates']=update+1
        if (update+1)%10==0:print(json.dumps(report['steps'][-1]),flush=True)
        if (update+1)%a.validation_interval==0 or update+1==a.updates:
            metric,rows=validate();report['validation'].append(dict(update=update+1,loss=metric,queries=rows))
            if metric<best*(1-1e-3):best=metric;stale=0;report['selected_update']=update+1;save('best.pt')
            else:stale+=1
            save('recovery.pt');write();print('VALIDATE',update+1,metric,'best',best,flush=True)
            if stale>=a.patience:break
        report['wall_seconds']=time.perf_counter()-began;report['status']='TRAINING';write()
    final_state=model.state_dict()
    for key,tensor in original['model'].items():
        if not torch.equal(tensor,final_state[key].detach().cpu()):
            raise AssertionError('Frozen original tensor changed: '+key)
    report['original_tensors_bit_identical']=True
    report['status']='STOPPED_EARLY' if report['updates']<a.updates else 'COMPLETED';save('recovery.pt');write()
    if 'newton' in sys.modules:raise AssertionError('Native solver must never be imported during cached coefficient training')


if __name__=='__main__':main()
