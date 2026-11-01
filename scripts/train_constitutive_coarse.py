"""Shared coarse-head calibration with previous cross-type replay and rigid contacts."""
import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--updates',type=int,default=108);p.add_argument('--learning-rate',type=float,default=3e-4);p.add_argument('--validation-interval',type=int,default=54)
    p.add_argument('--initial',type=Path,default=ROOT/'checkpoints/shared_constitutive_v21/architecture_probe.pt');p.add_argument('--report-dir',type=Path,default=ROOT/'reports/shared_constitutive_v21');p.add_argument('--checkpoint-dir',type=Path,default=ROOT/'checkpoints/shared_constitutive_v21')
    p.add_argument('--contact-data',type=Path,nargs='+',default=[ROOT/'.local/rigid_contact_v21/rigid_contact_128.npz']);p.add_argument('--fast-contact',action='store_true')
    p.add_argument('--coverage-first',action='store_true',help='Require all training datasets to be sampled, then select the best trained candidate within the unchanged per-object caps; improvement over the untrained initializer is optional')
    p.add_argument('--extra-manifest',type=Path,help='Additional legacy-contract episodes; never includes test splits')
    p.add_argument('--trainable-prefix',nargs='+',default=['protected_response.coarse_response.'])
    p.add_argument('--eager-legacy',action='store_true',help='Execute legacy samples sequentially without retaining one CUDA graph memory pool per layout')
    args=p.parse_args()
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_experiment import load_sample,select,controlled_start,external_inputs,loss,TrainingGraph,training_layout_signature,scene_config,clip_gradient_norm_fp64
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_state import MixedScene
    from wp_vbd.rigid_contact_data import load_reference,query
    torch.set_num_threads(2);torch.manual_seed(20261101);torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device('cuda:0')
    directory=args.report_dir.resolve();directory.mkdir(parents=True,exist_ok=True);(directory/'.gitignore').write_text('*.log\n*.npz\n')
    if (directory/'training.json').exists():raise FileExistsError('Archive a previous calibration before changing the protocol')
    initial=args.initial;raw=initial.read_bytes();stored=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
    config=copy.deepcopy(stored['config']);config['training'].update(steps=args.updates,learning_rate=args.learning_rate,validation_interval=args.validation_interval,batch_size=1,horizon=2)
    config['training']['trainable_prefixes']=args.trainable_prefix;config['seed']=20261101
    config['name']=directory.name;config['initialize_from']=str(initial.resolve())
    config['report_dir']=str(directory);config['checkpoint_dir']=str(args.checkpoint_dir.resolve());Path(config['checkpoint_dir']).mkdir(parents=True,exist_ok=True)
    if args.fast_contact:config['model']['rigid_contact_singleton_fast_path']=True
    parent_sha=stored.get('parent_checkpoint_sha256') if stored.get('new_optimizer_updates')==0 else hashlib.sha256(raw).hexdigest()
    model=MixedSolver(config['model']).cuda();model.load_state_dict(stored['model'])
    for prefix in args.trainable_prefix:
        if not any(name.startswith(prefix) for name,_ in model.named_parameters()):raise ValueError(f'No parameters match {prefix}')
    for name,parameter in model.named_parameters():parameter.requires_grad_(name.startswith(tuple(args.trainable_prefix)))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.learning_rate,weight_decay=1e-4)
    manifest=json.loads((ROOT/'reports/shared_hierarchy_v20/data_manifest.json').read_text());old_train=[];old_val=[];data_rows=[]
    if args.extra_manifest:
        extra=json.loads(args.extra_manifest.read_text());assert extra['status']=='PASS'
        assert all(row['split']!='test' for row in extra['scenes'])
        manifest['scenes'].extend(extra['scenes'])
    seen=set()
    for row in manifest['scenes']:
        if row['split']=='test':continue
        path=ROOT/row['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        scene,states=load_sample(path);scene.dataset_label=row.get('dataset_id',str(row.get('index')))
        if scene.dataset_label in seen:raise ValueError(f'Duplicate dataset {scene.dataset_label}')
        seen.add(scene.dataset_label)
        item=(scene,states,False)
        if row['split']=='train_temporal_prefix_and_validation_suffix':
            scene.calibration_train_range=tuple(row['training_index_range']);scene.calibration_validation_starts=row['validation_starts']
            old_train.append(item);old_val.append(item)
        else:(old_train if row['split']=='train' else old_val).append(item)
        data_rows.append(row)
    contacts=[]
    for contact_path in args.contact_data:
        contact_path=contact_path.resolve();contact_scene,contact_states=load_reference(contact_path,wp,newton)
        contact_scene.dataset_label='rigid_contact_train_default' if contact_path.name=='rigid_contact_128.npz' else contact_path.stem.removesuffix('_authored')+'_train_default'
        size=len(contact_states['x'])-1
        contact_scene.calibration_train_range=(100,min(900,int(.6*size)))
        contact_scene.calibration_validation_starts=[950,1070,1190,1310,1430] if contact_path.name=='rigid_contact_128.npz' else np.linspace(int(.64*size),size-3,5,dtype=int).tolist()
        contacts.append((contact_scene,contact_states,True))
        data_rows.append({'dataset_id':contact_scene.dataset_label,'path':str(contact_path.relative_to(ROOT)),'sha256':hashlib.sha256(contact_path.read_bytes()).hexdigest(),'split':'train_temporal_prefix_and_validation_suffix','demo':contact_scene.metadata['official_demo'],'train_start_range':list(contact_scene.calibration_train_range),'validation_starts':contact_scene.calibration_validation_starts,'teacher_iterations':contact_scene.metadata['teacher_iterations'],'teacher_terminal_check':'PASS','teacher_accuracy_claim':'Finite-budget offline teacher; full-trajectory refinement is diagnostic. User requests comparable physical behavior, not matching every pose.'})
    def forbidden(*unused,**kwargs):raise AssertionError('Full VBD constructor/step forbidden during shared training prediction')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    protocol={'status':'PASS','scenes':data_rows,'old_training_episodes':len(old_train),'old_validation_episodes':len(old_val),'contact_episode_count':len(contacts),'contact_validation':'Later times of the same authored default-material episode; development only, no held-out asset/material claim.','horizon':2,'initial_checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'new_trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'selection':'Mean per-object relative two-step loss, with 5% caps and absolute loss floor 1e-4. No trajectory matching acceptance gate.','full_vbd_prediction_calls':0,'training_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'command_line':sys.argv,'config':config}
    (directory/'data_manifest.json').write_text(json.dumps(protocol,indent=2)+'\n')
    if args.coverage_first:
        protocol['selection']='Coverage-first trained candidate after every required dataset is sampled, within the same 5% per-object caps and 1e-4 loss floor. Then minimize mean relative loss among eligible trained candidates; improvement over the initializer is optional.'
        (directory/'data_manifest.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def advance(scene,state,states,index,is_contact):
        if is_contact:query(scene,state,wp)
        state=controlled_start(scene,state,states,index)
        return model(scene,state,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
    def indices_for(scene,states):
        if scene.metadata.get('data_layout')=='teacher_queried_windows_v1':
            return scene.qualified_starts[torch.linspace(0,len(scene.qualified_starts)-1,6,device='cuda').long()].tolist()
        return torch.linspace(0,len(states['x'])-3,6,device='cuda').long().tolist()
    def validate():
        model.eval();metrics={}
        with torch.no_grad():
            for scene,states,is_contact in [*old_val,*contacts]:
                indices=scene.calibration_validation_starts if hasattr(scene,'calibration_validation_starts') else indices_for(scene,states)
                by_object={}
                for index in indices:
                    state=select(states,slice(index,index+1))
                    for offset in range(2):
                        state,d=advance(scene,state,states,index+offset,is_contact)
                        if not bool(d['accepted'].all()):raise RuntimeError(f'Validation proposal rejected: {scene.dataset_label} {index+offset}')
                    target=select(states,slice(index+2,index+3))
                    from wp_vbd import math3d as so3
                    position=(state.x-target.x)/scene.length
                    angle=so3.log(so3.multiply(state.q,so3.conjugate(target.q)))*scene.body[None,:,None]
                    for obj in torch.unique(scene.object_id[scene.movable]).tolist():
                        mask=(scene.object_id==obj)&scene.movable
                        value=float((1e4*position[:,mask].square()+100*angle[:,mask].square()).mean())
                        by_object.setdefault(str(obj),[]).append(value)
                for obj,values in by_object.items():metrics[scene.dataset_label+'/'+obj]=sum(values)/len(values)
        model.train();return metrics
    begin=time.perf_counter();reference=validate();best=1.;selected_step=0
    counts={s.dataset_label:0 for s,_,_ in [*old_train,*contacts]};selected_counts=counts.copy();history=[];samples=[]
    frozen={name:value.detach().clone() for name,value in model.named_parameters() if not value.requires_grad}
    implementation={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')}
    def checkpoint(step,name):
        path=ROOT/config['checkpoint_dir']/name
        torch.save({'architecture':model.architecture_id,'config':config,'model':model.state_dict(),'step':step,'parent_checkpoint_sha256':parent_sha,'initial_checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'sampled_updates':counts.copy(),'data_manifest_sha256':hashlib.sha256((directory/'data_manifest.json').read_bytes()).hexdigest()},path)
    checkpoint(0,'shared.pt')
    report={'status':'RUNNING','newton_full_solver_prediction_calls':0,'initial_checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'selected_step':0,'reference_validation':reference,'optimization_samples':samples,'history':history,'trainable_parameter_names':[n for n,p in model.named_parameters() if p.requires_grad],'implementation_sha256':implementation,'config':config}
    def progress(status,completed):
        report.update(status=status,completed_updates=completed,selected_step=selected_step,sampled_updates=counts.copy(),selected_checkpoint_sampled_updates=selected_counts.copy(),seconds=time.perf_counter()-begin,best_relative_validation_score=best)
        (directory/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    graphs={};gradient_pointers=None
    for scene,states,_ in ([] if args.eager_legacy else old_train):
        signature=training_layout_signature(scene);scene.training_signature=signature
        if signature not in graphs:
            carrier=MixedScene({key:value.clone() for key,value in scene.values.items()},scene.metadata)
            graphs[signature]=TrainingGraph(model,carrier,states,scene_config(config,scene),optimizer)
            pointers=tuple(None if p.grad is None else p.grad.data_ptr() for p in model.parameters() if p.requires_grad)
            if gradient_pointers is not None and pointers!=gradient_pointers:raise RuntimeError('Captured replay layouts do not share stable gradient storage')
            gradient_pointers=pointers
    report['captured_replay_layouts']=len(graphs);report['legacy_execution']='sequential_eager' if args.eager_legacy else 'cuda_graph_per_layout';report['shared_gradient_storage_verified']=True
    progress('RUNNING',0);rng=random.Random(20261101);index_rng=torch.Generator(device='cuda').manual_seed(20261101)
    try:
        for update in range(1,args.updates+1):
            if update<=len(old_train)+len(contacts):scene,states,is_contact=[*old_train,*contacts][update-1]
            elif (update-len(old_train)-len(contacts)-1)%3==0:scene,states,is_contact=contacts[rng.randrange(len(contacts))]
            else:scene,states,is_contact=old_train[rng.randrange(len(old_train))]
            if is_contact:
                index=rng.randrange(*scene.calibration_train_range);optimizer.zero_grad(set_to_none=False)
                state=select(states,slice(index,index+1));objective=state.x.new_zeros(());accepted=True
                for offset in range(2):
                    state,d=advance(scene,state,states,index+offset,True)
                    objective=objective+loss(scene,state,select(states,slice(index+offset+1,index+offset+2)))/2*(config.get('loss_reference_dt',scene.metadata['dt'])/scene.metadata['dt'])**4
                    accepted=accepted and bool(d['accepted'].all())
                objective.backward();chosen=[index]
            else:
                if scene.metadata.get('data_layout')=='teacher_queried_windows_v1':indices=scene.qualified_starts[torch.randint(len(scene.qualified_starts),(1,),device='cuda',generator=index_rng)]
                else:
                    lo,hi=getattr(scene,'calibration_train_range',(0,len(states['x'])-2))
                    indices=torch.randint(lo,hi,(1,),device='cuda',generator=index_rng)
                if args.eager_legacy:
                    index=int(indices[0]);optimizer.zero_grad(set_to_none=False)
                    state=select(states,slice(index,index+1));objective=state.x.new_zeros(());accepted=True
                    scale=(config.get('loss_reference_dt',scene.metadata['dt'])/scene.metadata['dt'])**4 if config['training'].get('normalize_acceleration_loss',False) else 1.
                    for offset in range(2):
                        state,d=advance(scene,state,states,index+offset,False)
                        objective=objective+loss(scene,state,select(states,slice(index+offset+1,index+offset+2)))*scale/2
                        accepted=accepted and bool(d['accepted'].all())
                    objective.backward()
                else:
                    objective,accepted=graphs[scene.training_signature].run(scene,states,indices);accepted=bool(accepted.all())
                chosen=indices.tolist()
            if not accepted or not bool(torch.isfinite(objective)):raise RuntimeError(f'Training failed at {update}: {scene.dataset_label} {chosen}')
            pointers=tuple(None if p.grad is None else p.grad.data_ptr() for p in model.parameters() if p.requires_grad)
            if gradient_pointers is None:gradient_pointers=pointers
            if pointers!=gradient_pointers:raise RuntimeError('Backward replaced shared optimizer gradient storage')
            gradient_by_prefix={prefix:sum(float(p.grad.double().square().sum()) for n,p in model.named_parameters() if p.requires_grad and n.startswith(prefix) and p.grad is not None)**.5 for prefix in args.trainable_prefix}
            gradient=clip_gradient_norm_fp64([p for p in model.parameters() if p.requires_grad],1.)
            optimizer.step();counts[scene.dataset_label]+=1
            samples.append({'update':update,'dataset':scene.dataset_label,'indices':chosen,'loss':float(objective),'gradient_norm':float(gradient),'gradient_by_prefix':gradient_by_prefix})
            if update%10==0:progress('RUNNING',update);print(f'update {update}/{args.updates}, loss {float(objective):.6g}, grad {float(gradient):.6g}',flush=True)
            if update%args.validation_interval==0 or update==args.updates:
                metrics=validate();ratios={k:metrics[k]/max(reference[k],1e-4) for k in metrics}
                eligible=all(metrics[k]<=reference[k]+.05*max(reference[k],1e-4) for k in metrics)
                score=sum(1+(metrics[k]-reference[k])/max(reference[k],1e-4) for k in metrics)/len(metrics)
                history.append({'update':update,'metrics':metrics,'ratios':ratios,'score':score,'eligible':eligible})
                covered=all(v>0 for v in counts.values())
                if eligible and (not args.coverage_first or covered) and (score<best or args.coverage_first and selected_step==0):
                    best=score;selected_step=update;selected_counts=counts.copy();checkpoint(update,'shared.pt')
                print(f'validation {update}: score={score:.9g} eligible={eligible} selected={selected_step}',flush=True)
                progress('RUNNING',update)
        assert all(torch.equal(value,dict(model.named_parameters())[name]) for name,value in frozen.items()),'Inherited frozen parameters changed'
        checkpoint(args.updates,'last.pt');report['inherited_parameters_unchanged']=True
        progress('TRAINING_COMPLETED',args.updates)
        print(json.dumps({k:report[k] for k in ('status','completed_updates','selected_step','best_relative_validation_score','seconds')},indent=2),flush=True)
    except Exception as error:
        report['failure']=repr(error);progress('FAILED',len(samples));checkpoint(len(samples),'rejected.pt');raise


if __name__=='__main__':main()
