"""Fit bounded material fields from convergence-checked same-h Native pairs.

Only the optional material adapter learns. Shared features, physical bases,
body/contact readouts and the Native target tensors stay frozen. All
physical preparation happens once; Adam steps evaluate the small adapter
and bounded vector maps, not an encoder, solver or geometry repair.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','plan','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--extra-verified',type=Path,nargs='*',default=[])
    p.add_argument('--updates',type=int,default=200)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--validation-interval',type=int,default=20)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--bag-output-projection',action='store_true',
                   help='Project only the new zero-parent output layer into the bag field budget; retain full conditioning-feature updates')
    a=p.parse_args()
    if a.updates<1 or a.validation_interval<1 or a.patience<1 or not 0<a.learning_rate<=.001:
        p.error('Positive bounded training budgets required')
    a.output.mkdir(parents=True,exist_ok=False)
    sys.modules['newton']=sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.contact_correction_cache import supervised_loss
    from wp_vbd.surface_dynamics_decoder import SurfaceDynamicsDecoder as Decoder
    from wp_vbd.cached_dynamics import cpu
    from train_surface_consolidation import Files,digest
    from verify_coupled_inverse_targets import install_observer,inverse_targets
    from audit_surface_teacher_convergence import query_key,same_input
    from append_surface_native_cache import verify_convergence
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(20261128)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(saved['model_config']).eval().requires_grad_(False)
    model.load_state_dict(saved['model'],strict=True)
    adapter=model.direct_response.surface_additive.coupled_free_adapter
    if adapter is None or adapter.global_context is None or any(bool(v.ne(0).any()) for v in adapter.output.parameters()):
        raise ValueError('An explicitly zero-output shared-context initialization is required')
    manifest=json.loads(a.manifest.read_text());files=Files()
    frozen=files.get(manifest['checkpoint'],manifest['checkpoint_sha256'])
    for name,value in frozen['model'].items():
        if not name.startswith(('direct_response.surface_additive.','direct_response.surface_position.',
                                'direct_response.surface_velocity.')) and not torch.equal(value,saved['model'][name]):
            raise ValueError('Cached encoder/temporal upstream changed: '+name)
    def forbid(*args,**kwargs):raise AssertionError('Encoder forbidden in calibrated readout fitting')
    model.protected_response.hierarchy.forward=forbid
    context,handles=install_observer(model);observed={}
    def observe(module,args,kwargs):
        observed.update(args=tuple(v.detach().clone() for v in args),
                        latent=kwargs['global_latent'].detach().clone())
    handles.append(adapter.register_forward_pre_hook(observe,with_kwargs=True))
    def inject_observer(module,args,kwargs):
        def bounded(first,excluded,vector,limit):
            observed[(first,excluded)]=vector.detach().clone()
        return args,dict(kwargs,field_observer=bounded)
    handles.append(model.direct_response.surface_additive.register_forward_pre_hook(inject_observer,with_kwargs=True))
    def prepare(sample,z,*,native):
        with torch.no_grad():
            _,_,audit=supervised_loss(model,sample,'cpu',final_latent=z,return_proposal=True)
            target=inverse_targets(context,audit['target'])
            scene,seed,_,_,_,_,contact,ids,_=context['args']
            branch=context['module']
            protected,outer=Decoder.contact_neighborhood(scene,seed,contact,ids,2,outer_ring=True,
                minimum_depth=-branch.free_candidate_distance if branch.free_candidate_distance else 1e-7)
            gain=(~outer).to(seed.x)+.5*(outer&~protected).to(seed.x)
            result={k:target[k].detach().clone() if isinstance(target[k],torch.Tensor) else target[k]
                    for k in ('basis','limit','base_coefficients','base_defect','coupled_logits','defect_factor')}
            result.update(args=observed['args'],latent=observed['latent'],gain=gain,
                          mask=target['valid'] if native else gain>0)
            result.update(old_vector_i=observed[(0,False)],old_vector_d=observed[(10,False)],
                          base_vector_d=observed[(10,True)],raw_coupled_logits=context['coupled_logits'].detach().clone())
            result['base_defect']=result['limit']*result['base_vector_d']/(1+result['base_vector_d'].norm(dim=-1,keepdim=True))
            if not bool(result['mask'].any()):raise ValueError('No active representable material nodes')
            result['wanted_i']=target['target_impulse'].detach() if native else None
            result['wanted_d']=target['target_defect'].detach() if native else None
            with torch.no_grad():
                impulse,position=fields(result)
                actual_position,actual_velocity=context['output']
                result['initial_forward_error']=max(float((impulse-actual_velocity[:,ids,:3]).abs().max()),
                    float((position-actual_position[:,ids,:3]/sample['frame']['dt']).abs().max()))
                if result['initial_forward_error']>2e-6:
                    raise ValueError('Cached bounded material field differs from actual readout')
            return result
    def fields(entry):
        delta=adapter(*entry['args'],global_latent=entry['latent'])
        raw=entry['raw_coupled_logits'];logits=raw+delta.to(raw)
        difference=(logits[...,:20].tanh().to(entry['basis'])-raw[...,:20].tanh().to(entry['basis']))*entry['gain'][...,None]
        def radial(vector):
            return entry['limit']*vector/(1+vector.norm(dim=-1,keepdim=True))
        impulse=radial(entry['old_vector_i']+(difference[...,:10,None]*entry['basis']).sum(-2))
        defect=radial(entry['old_vector_d']+(difference[...,10:,None]*entry['basis']).sum(-2))
        factor=entry['defect_factor']
        position_rate=.5*impulse+factor*defect-(factor-.25)*entry['base_defect']
        return impulse,position_rate
    native=[];bags=[];sources=[];probes=[];field_checks=[]
    plan=json.loads(a.plan.read_text())
    progress=json.loads((a.plan.parent/'calibration_progress.json').read_text())
    if progress['status']!='COMPLETE':raise ValueError('Finish the bounded calibration before fitting')
    for spec in plan['cases']:
        result=next(c for c in progress['cases'] if c['id']==spec['id'])
        role=next(r for r in result['roles'] if r['refinement']==1)
        if role['status']=='PASS_DECLARED_TOLERANCE':sources.append((Path(role['verified_labels']),spec['original_source']))
    for path in a.extra_verified:
        data=torch.load(path,weights_only=True,mmap=True)
        matching=[s for s in manifest['sources'] if s['source_id']=='held01_native']
        if len(matching)!=1:raise ValueError('Explicit extra-reference source is ambiguous')
        sources.append((path,matching[0]['path']))
    if not sources:raise ValueError('No whole-state-converged same-h labels')
    source_reports=[]
    try:
        for path,original in sources:
            data=torch.load(path,weights_only=True,mmap=True);verify_convergence(data)
            if data['label_role']!='same_step_endpoint' or data['reference_refinement']!=1:
                raise ValueError('Never mix fine-flow labels into the same-h solve target')
            source=next(s for s in manifest['sources'] if Path(s['path']).resolve()==Path(original).resolve())
            raw=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
            lookup={query_key(s):i for i,s in enumerate(raw['samples'])}
            records={r['locator']['sample_index']:r for r in encoded['records']}
            for index,label in enumerate(data['samples']):
                old_index=lookup[query_key(label)];record=records[old_index]
                if record['split']!='training':raise ValueError('Held-out queries cannot become training labels')
                old=raw['samples'][old_index]
                for field in ('dt','start','seed','scene'):same_input(old['frame'][field],label['frame'][field],field)
                sample=copy.copy(old);sample['frame']=copy.copy(old['frame']);sample['frame']['target']=label['frame']['target']
                entry=prepare(sample,record['final_latent'],native=True)
                entry.update(split='training' if index%2==0 else 'development',source=path.stem,time=sample['frame']['provenance']['time_start'])
                native.append(entry)
                if not probes:probes.append((sample,record['final_latent'],entry,'native'))
            source_reports.append(dict(path=str(path),sha256=digest(path),queries=len(data['samples'])))
        for source in (s for s in manifest['sources'] if s['group']=='bag'):
            raw=files.get(source['path'],source['sha256']);encoded=files.get(source['encoded_path'],source['encoded_sha256'])
            records=[r for r in encoded['records'] if r['split']=='training']
            # Three time locations per bag source, no held-out targets.
            for index in sorted({0,len(records)//2,len(records)-1}):
                record=records[index];sample=raw['samples'][record['locator']['sample_index']]
                # Preservation does not require a Native inverse or confidence
                # target; choose only fully observed causal training queries.
                try:entry=prepare(sample,record['final_latent'],native=False)
                except ValueError as error:
                    if 'fully observed causal' in str(error):continue
                    raise
                with torch.no_grad():entry['reference']=tuple(v.detach().clone() for v in fields(entry))
                bags.append(entry)
                if not any(p[3]=='bag' for p in probes):probes.append((sample,record['final_latent'],entry,'bag'))
        with torch.no_grad():
            saved_output={k:v.detach().clone() for k,v in adapter.output.state_dict().items()}
            try:
                adapter.output.weight[:20].add_(1e-4*torch.randn_like(adapter.output.weight[:20]))
                for sample,z,entry,tag in probes:
                    supervised_loss(model,sample,'cpu',final_latent=z)
                    position,velocity=context['output'];ids=context['args'][7]
                    impulse,rate=fields(entry)
                    error=max(float((impulse-velocity[:,ids,:3]).abs().max()),
                              float((rate-position[:,ids,:3]/sample['frame']['dt']).abs().max()))
                    if error>2e-6:raise ValueError('Perturbed cached field differs from actual '+tag+' readout')
                    field_checks.append(dict(group=tag,nonzero_adapter_forward_error=error))
            finally:adapter.output.load_state_dict(saved_output)
    finally:
        for handle in handles:handle.remove()
    if len(bags)<3 or not {e['split'] for e in native}=={'training','development'}:
        raise ValueError('Independent time-query validation and bag preservation are required')
    for entry in native:
        with torch.no_grad():
            entry['wanted_p']=.5*entry['wanted_i']+entry['defect_factor']*entry['wanted_d']-(entry['defect_factor']-.25)*entry['base_defect']
    def native_loss(split):
        losses=[]
        for entry in native:
            if entry['split']!=split:continue
            impulse,position=fields(entry);mask=entry['mask']
            losses.append(.5*(((impulse-entry['wanted_i'])[mask]/.02).square().mean()+
                              ((position-entry['wanted_p'])[mask]/.02).square().mean()))
        return torch.stack(losses).mean()
    def bag_loss():
        losses=[]
        for entry in bags:
            impulse,position=fields(entry);mask=entry['mask'];gain=entry['gain'][...,None]
            losses.append(.5*((((impulse-entry['reference'][0])*gain)[mask]/.002).square().mean()+
                              (((position-entry['reference'][1])*gain)[mask]/.002).square().mean()))
        return torch.stack(losses).mean()
    adapter.requires_grad_(True)
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=a.learning_rate,weight_decay=1e-4)
    initial={k:v.detach().clone() for k,v in adapter.state_dict().items()}
    with torch.no_grad():baseline=float(native_loss('development'));baseline_training=float(native_loss('training'))
    best=baseline;best_state=initial;best_optimizer=None;best_rng=None;best_step=0;plateau=0;began=time.perf_counter()
    report=dict(status='RUNNING',sources=source_reports,source_checkpoint_sha256=digest(a.checkpoint),
        unique_queries=len(native),training_queries=sum(e['split']=='training' for e in native),
        validation_queries=sum(e['split']=='development' for e in native),bag_training_queries=len(bags),
        baseline_validation=baseline,baseline_training=baseline_training,validation=[],selected_update=0,optimizer_updates=0,
        encoder_calls_in_optimizer=0,native_calls=0,physics_calls_in_optimizer=0,
        trainable_parameters=sum(v.numel() for v in adapter.parameters()),qualified=False,scope=__doc__)
    report.update(field_checks=field_checks,initial_field_max_error=max(e['initial_forward_error'] for e in native+bags),
                  bag_output_projection=a.bag_output_projection,projection_budget=.2 if a.bag_output_projection else None,
                  projection_factors=[],
                  manifest=str(a.manifest.resolve()),manifest_sha256=digest(a.manifest),
                  plan=str(a.plan.resolve()),plan_sha256=digest(a.plan),
                  scripts={str(path.relative_to(ROOT)):digest(path) for path in
                           (Path(__file__).resolve(),ROOT/'src/wp_vbd/surface_additive_response.py',
                            ROOT/'scripts/verify_coupled_inverse_targets.py')})
    def write():
        report['wall_seconds']=time.perf_counter()-began
        (a.output/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    write()
    for step in range(1,a.updates+1):
        optimizer.zero_grad(set_to_none=True)
        loss=native_loss('training')+bag_loss();loss.backward()
        if not bool(torch.isfinite(loss)):raise ValueError('Non-finite material training loss')
        if any(v.grad is not None and not bool(torch.isfinite(v.grad).all()) for v in adapter.parameters()):
            raise ValueError('Non-finite material training gradient')
        torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.);optimizer.step()
        if a.bag_output_projection:
            with torch.no_grad():
                proposal={k:v.detach().clone() for k,v in adapter.output.state_dict().items()}
                scale=1.
                for attempt in range(22):
                    for name,value in adapter.output.named_parameters():value.copy_(proposal[name]*scale)
                    if float(bag_loss())<=.2:break
                    scale=.5**(attempt+1) if attempt<20 else 0.
                else:raise ValueError('Zero-output preservation projection failed')
                report['projection_factors'].append(scale)
        report['optimizer_updates']=step
        if step%a.validation_interval and step!=a.updates:continue
        with torch.no_grad():validation=float(native_loss('development'));anchor=float(bag_loss())
        passed=anchor<=.25
        improved=passed and validation<best*(1-1e-3)
        if improved:
            best=validation;best_step=step;best_state={k:v.detach().clone() for k,v in adapter.state_dict().items()};plateau=0
            best_optimizer=copy.deepcopy(optimizer.state_dict());best_rng=torch.get_rng_state().clone()
        else:plateau+=1
        row=dict(update=step,training_loss=float(loss.detach()),validation=validation,
                 validation_ratio=validation/max(baseline,1e-30),bag_raw_field_anchor=anchor,guard=passed)
        report['validation'].append(row);report['selected_update']=best_step;write();print(json.dumps(row),flush=True)
        if plateau>=a.patience:report['stop_reason']='Guarded validation plateau';break
    adapter.load_state_dict(best_state)
    assert not bool(adapter.output.weight[20].ne(0).any()) and float(adapter.output.bias[20])==0
    prefix='direct_response.surface_additive.coupled_free_adapter.'
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in saved['model'].items() if not k.startswith(prefix))
    report.update(status='COMPLETE',selected_update=best_step,selected_validation=best)
    if best_step:
        destination=a.output/'candidate.pt'
        atomic_save(dict(model=cpu(model.state_dict()),model_config=saved['model_config'],step=best_step,
            parent_sha256=digest(a.checkpoint),qualified=False,stage='CALIBRATED_SAMEH_MATERIAL_READOUT',
            training_sources=source_reports,optimizer=cpu(best_optimizer),torch_rng=best_rng,
            training_report=report),destination)
        report.update(checkpoint=str(destination),checkpoint_sha256=digest(destination))
    write();print(json.dumps(dict(status=report['status'],selected_update=best_step,report=str(a.output/'training.json'))),flush=True)


if __name__=='__main__':main()
