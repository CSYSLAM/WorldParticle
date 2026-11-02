"""Train one full648-wide response on qualified ordinary VBD demo data.

The first course follows the user's shared-GPU budget. All51 targets remain;
training coverage comes from changed parameters in selected real updates.
"""
import argparse
import copy
import functools
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),'/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def write(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'reports/shared_normal_648_v81/data_manifest.json')
    parser.add_argument('--device',choices=('cpu','cuda:0'),default='cuda:0')
    parser.add_argument('--updates',type=int,default=200)
    parser.add_argument('--validation-interval',type=int,default=50)
    parser.add_argument('--learning-rate',type=float,default=1e-5)
    parser.add_argument('--gpu-memory-gib',type=float,default=12.)
    parser.add_argument('--duty-cycle',type=float,default=.25)
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--resume-report',type=Path)
    parser.add_argument('--extend-from',type=Path,help='Continue a completed selected648 course with the same model/Adam and additional qualified datasets')
    parser.add_argument('--extend-report',type=Path)
    parser.add_argument('--checkpoint-neural-encoder',action='store_true')
    parser.add_argument('--host-mixed-trajectories',action='store_true',help='Keep complete mixed reference trajectories on CPU and transfer only the supervised two-step window')
    parser.add_argument('--host-self-trajectories',action='store_true',help='Keep complete self-contact trajectories on CPU and transfer all states, inputs and accepted history for the supervised two-step window')
    parser.add_argument('--self-broad-phase',choices=('chunked','kdtree'),help='Complete self-contact candidate query; default kdtree on CPU and chunked on CUDA')
    args=parser.parse_args()
    if args.updates<1 or args.validation_interval<1 or not 0<args.duty_cycle<=1:parser.error('Positive update budgets and duty cycle in (0,1] required')
    if args.gpu_memory_gib<=2:parser.error('Reserve two GiB for native geometry and device libraries')
    if bool(args.resume_from)!=bool(args.resume_report):parser.error('Resume checkpoint and producer report are required together')
    if bool(args.extend_from)!=bool(args.extend_report):parser.error('Extension checkpoint and completed producer report are required together')
    if args.resume_from and args.extend_from:parser.error('Choose failed-course recovery or completed-course extension')
    directory=args.manifest.parent;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'training.json').exists():raise FileExistsError('Keep earlier trial evidence immutable')
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import load_sample,select,external_inputs,controlled_start,loss,clip_gradient_norm_fp64
    from wp_vbd.rigid_contact_data import load_reference as load_rigid,query as query_rigid
    from wp_vbd.general_joint_data import load_reference as load_joint,set_controls,apply_prescribed_input
    from wp_vbd.surface_joint_data import load_reference as load_surface
    from wp_vbd.self_contact_data import load_reference as load_self
    from wp_vbd.mixed_contact_data import load_reference as load_mixed,apply_pin_input,query as query_mixed
    from wp_vbd.rod_contact_data import load_reference as load_rod,query as query_rod,apply_prescribed_input as apply_rod
    from wp_vbd.training_window import transfer_window
    torch.set_num_threads(1);torch.manual_seed(20261102);torch.use_deterministic_algorithms(True)
    if args.device.startswith('cuda'):
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min((args.gpu_memory_gib-2)*2**30/total,1.))
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    manifest=json.loads(args.manifest.read_text());rows=manifest['scenes']
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/oem/code/engine/newton',text=True).strip()==manifest['newton_sha']
    assert len({r['dataset_id'] for r in rows})==len(rows),'Dataset IDs must be unique'
    initial=ROOT/manifest['initial_checkpoint'];assert sha(initial)==manifest['initial_checkpoint_sha256']
    stored=torch.load(initial,weights_only=True,map_location='cpu')
    config={**stored['model_config'],'constitutive_coarse_scope':'all','compact_neural_relations':True,
            'self_retain_accepted_primal_iterate':True,'self_geometric_step_cap':True}
    if args.checkpoint_neural_encoder:config['neural_encoder_checkpointing']=True
    model=MixedSolver(config).to(args.device);model.load_state_dict(stored['model'])
    assert model.protected_response.width==648
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('protected_response.'))
    parameters=[p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in parameters)==46882811
    relation_parameter=dict(model.named_parameters())['protected_response.hierarchy.relation_kind.weight']
    optimizer=torch.optim.AdamW(parameters,lr=args.learning_rate,eps=1e-12,weight_decay=0.,foreach=False)
    baseline_path=ROOT/'checkpoints/shared_particle_hanging_v63/shared_strict.pt'
    baseline_stored=torch.load(baseline_path,weights_only=True,map_location='cpu')
    baseline=MixedSolver(baseline_stored['config']['model']).to(args.device).eval();baseline.load_state_dict(baseline_stored['model'])
    original_init=newton.solvers.SolverVBD.__init__
    @functools.wraps(original_init)
    def forbidden(*unused,**kwargs):raise AssertionError('Complete SolverVBD is forbidden in training predictions')
    newton.solvers.SolverVBD.__init__=forbidden;newton.solvers.SolverVBD.step=forbidden
    checkpoints=ROOT/'checkpoints'/directory.name;checkpoints.mkdir(parents=True,exist_ok=True)
    counts={r['dataset_id']:0 for r in rows};samples=[];history=[];selected=0;best=None
    begin=time.perf_counter();rng=random.Random(20261102)
    resumed_steps=0;resume_evidence=None
    if args.resume_from:
        prior=json.loads(args.resume_report.read_text())
        recovered=torch.load(args.resume_from,weights_only=True,map_location='cpu')
        assert prior['selected_step']==0 and 'OutOfMemoryError' in prior.get('failure','')
        assert recovered['initial_checkpoint_sha256']==manifest['initial_checkpoint_sha256']
        assert recovered['data_manifest_sha256']==sha(args.manifest)
        resumed_steps=recovered['step'];assert 0<resumed_steps<=prior['completed_updates']<args.updates
        changed=[k for k in config.keys()|recovered['model_config'].keys() if config.get(k)!=recovered['model_config'].get(k)]
        assert changed==['neural_encoder_checkpointing'],changed
        model.load_state_dict(recovered['model']);optimizer.load_state_dict(recovered['optimizer'])
        assert all(g['lr']==args.learning_rate and g['eps']==1e-12 for g in optimizer.param_groups)
        counts=recovered['sampled_updates'];assert set(counts)=={r['dataset_id'] for r in rows}
        samples=copy.deepcopy([s for s in prior['optimization_samples'] if s['update']<=resumed_steps])
        assert len(samples)==sum(counts.values())==resumed_steps
        rng.setstate(recovered['rng_state'])
        resume_evidence={'checkpoint':str(args.resume_from),'checkpoint_sha256':sha(args.resume_from),
                         'report':str(args.resume_report),'report_sha256':sha(args.resume_report),
                         'producer_commit':prior['source_git_commit'],'valid_updates_recovered':resumed_steps,
                         'model_and_optimizer_loaded_strictly':True,'allowed_config_changes':changed,
                         'failed_next_sample_will_be_retried_without_skipping':True}
        del recovered,prior
    course_offset=0
    if args.extend_from:
        prior_raw=args.extend_report.read_bytes();prior=json.loads(prior_raw)
        recovered_raw=args.extend_from.read_bytes()
        import io
        recovered=torch.load(io.BytesIO(recovered_raw),weights_only=True,map_location='cpu')
        prior_manifest_path=args.extend_report.parent/'data_manifest.json'
        prior_manifest=json.loads(prior_manifest_path.read_text())
        assert prior['status']=='TRAINING_COMPLETED'
        resumed_steps=recovered['step']
        assert resumed_steps==prior['selected_step']<=prior['completed_updates'] and resumed_steps<args.updates
        assert any(v['update']==resumed_steps and v['eligible'] for v in prior['validation_history'])
        assert recovered['model_config']==config and recovered['initial_checkpoint_sha256']==manifest['initial_checkpoint_sha256']
        assert recovered['data_manifest_sha256']==sha(prior_manifest_path)
        assert prior_manifest['newton_sha']==manifest['newton_sha']
        by_id={r['dataset_id']:r for r in rows}
        assert all(by_id.get(r['dataset_id'])==r for r in prior_manifest['scenes']),'Old replay datasets must remain unchanged'
        parent=manifest['selected_parent']
        assert sha(args.extend_from)==parent['checkpoint_sha256'] and sha(args.extend_report)==parent['report_sha256']
        counts.update(recovered['sampled_updates'])
        samples=copy.deepcopy([s for s in prior['optimization_samples'] if s['update']<=resumed_steps])
        assert len(samples)==sum(counts.values())==resumed_steps
        assert [s['update'] for s in samples]==list(range(1,resumed_steps+1))
        assert all(sum(s['dataset']==label for s in samples)==count for label,count in counts.items())
        model.load_state_dict(recovered['model']);optimizer.load_state_dict(recovered['optimizer'])
        assert all(g['lr']==args.learning_rate and g['eps']==1e-12 for g in optimizer.param_groups)
        rng.setstate(recovered['rng_state']);course_offset=resumed_steps
        resume_evidence={'mode':'completed_selected_course_extension','checkpoint':str(args.extend_from),
                         'checkpoint_sha256':sha(args.extend_from),'report':str(args.extend_report),
                         'report_sha256':sha(args.extend_report),'producer_commit':prior['source_git_commit'],
                         'valid_updates_recovered':resumed_steps,'model_and_optimizer_loaded_strictly':True,
                         'allowed_config_changes':[],'unchanged_replay_datasets':len(prior_manifest['scenes']),
                         'parent_completed_optimizer_calls':prior['completed_updates'],
                         'unselected_parent_calls_not_inherited':prior['completed_updates']-resumed_steps,
                         'new_dataset_ids':sorted(set(by_id)-set(recovered['sampled_updates'])),
                         'new_course_selection_requires_all_added_demos':True}
        del recovered,prior,recovered_raw,prior_raw
    report={'status':'RUNNING','device':args.device,'completed_updates':0,'selected_step':0,
            'active_neural_parameters':46882811,'initial_checkpoint_sha256':manifest['initial_checkpoint_sha256'],
            'inherited_selected_official_demos':manifest.get('inherited_selected_official_demos',0),'old32_demo_coverage_inherited':0,'newton_sha':manifest['newton_sha'],'full_vbd_prediction_calls':0,
            'config':config,'optimizer':{'learning_rate':args.learning_rate,'epsilon':1e-12,'weight_decay':0.,'foreach':False},
            'resource_budget':{'process_gpu_gib':args.gpu_memory_gib,'torch_allocator_gib':args.gpu_memory_gib-2,'duty_cycle':args.duty_cycle,'batch_size':1,'horizon':2,'host_mixed_trajectories':args.host_mixed_trajectories,'host_self_trajectories':args.host_self_trajectories,'self_contact_broad_phase':args.self_broad_phase or ('kdtree' if args.device=='cpu' else 'chunked')},
            'source_git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'script_sha256':sha(Path(__file__)),'module_sha256':{p.name:sha(p) for p in (ROOT/'src/wp_vbd').glob('*.py')},
            'optimization_samples':samples,'validation_history':history,
            'resume_evidence':resume_evidence,'resumed_valid_updates':resumed_steps,
            'selection_policy':'Every scheduled official demo needs a nonzero-gradient optimizer sample with an actually changed scalar. Every mobile object in development must stay within old32 error +20%*max(old32 error,0.1). Among eligible epochs minimize equal-dataset relative error. Native task and realtime certification remain separate.',
            'scope':'New648-wide full-backbone training, no inherited official counts from the old32-wide model. Ordinary-demo first course; all51 targets remain. Development is not held-out material/topology or complete native acceptance.'}
    def persist(status=None):
        report.update(completed_updates=len(samples),current_trial_optimizer_updates=len(samples)-resumed_steps,selected_step=selected,seconds=time.perf_counter()-begin,sampled_updates=counts.copy())
        if status:report['status']=status
        write(directory/'training.json',report)
    def save(name,step):
        target=checkpoints/name;temporary=target.with_suffix('.tmp')
        torch.save({'architecture':model.architecture_id,'model':model.state_dict(),'model_config':config,
                    'optimizer':optimizer.state_dict(),'step':step,'sampled_updates':counts.copy(),
                    'initial_checkpoint_sha256':manifest['initial_checkpoint_sha256'],'data_manifest_sha256':sha(args.manifest),
                    'rng_state':rng.getstate()},temporary);temporary.replace(target)
    def idle(work_seconds):
        if args.device.startswith('cuda'):
            remaining=work_seconds*(1/args.duty_cycle-1)
            while remaining>0:
                duration=min(remaining,5.);time.sleep(duration);remaining-=duration
    def release():
        optimizer.zero_grad(set_to_none=True);gc.collect()
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    def load(row,validation=False):
        path=ROOT/(row['validation_path'] if validation and row.get('validation_path') else row['path'])
        expected=row.get('validation_sha256') if validation and row.get('validation_path') else row['sha256']
        assert sha(path)==expected,path
        loader=row['loader']
        scene,states=(load_sample(path,args.device) if loader=='legacy' else
                      load_mixed(path,wp,newton,args.device,state_device='cpu') if loader=='mixed' and args.host_mixed_trajectories else
                      load_self(path,wp,newton,args.device,state_device='cpu') if loader=='self' and args.host_self_trajectories else
                      {'rigid':load_rigid,'joint':load_joint,'rod':load_rod,'surface':load_surface,'self':load_self,'mixed':load_mixed}[loader](path,wp,newton,args.device))
        self_query=args.self_broad_phase or ('kdtree' if args.device=='cpu' else 'chunked')
        if loader=='self' and self_query!='chunked':
            from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
            scene.metadata['self_contact_broad_phase']=self_query
            scene.geometry_oracle=SelfContactCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
        return scene,states
    def advance(network,row,scene,states,current,index):
        loader=row['loader']
        if loader=='legacy':current=controlled_start(scene,current,states,index)
        elif loader=='rod':current=apply_rod(scene,current,states,index);query_rod(scene,current,wp)
        elif loader in ('surface','self'):
            set_controls(scene,states,index);current=apply_pin_input(scene,current,states,index);query_mixed(scene,current,wp)
        elif loader=='mixed':current=apply_pin_input(scene,current,states,index);query_mixed(scene,current,wp)
        else:
            if loader=='joint':set_controls(scene,states,index);current=apply_prescribed_input(scene,current,states,index)
            query_rigid(scene,current,wp)
        return network(scene,current,scene.metadata['dt'],**external_inputs(states,slice(index,index+1)))
    def start_index(row,scene,states,validation=False):
        length=len(states['x'])-1;label=row['dataset_id'];visits=counts[label]
        if scene.metadata.get('data_layout')=='teacher_queried_windows_v1':return int(scene.qualified_starts[0 if validation else rng.randrange(len(scene.qualified_starts))])
        if validation:return row.get('validation_starts',[min(int(.8*length),length-3)])[0]
        if row.get('qualified_train_starts'):
            starts=row['qualified_train_starts']
            if not all(isinstance(i,int) and 0<=i<length-1 for i in starts):raise ValueError('Complete two-step qualified windows required')
            if set(starts)&set(row.get('validation_starts',[])):raise ValueError('Training and development windows must be distinct')
            return starts[visits%len(starts)]
        if label=='cable_bundle_hysteresis_train_default':return (rng.randrange(100,599),rng.randrange(601,1199),1200,rng.randrange(1202,int(.6*length)))[visits%4]
        if row['loader']=='surface':return 20*rng.randrange(5,60) if visits%2==0 else rng.randrange(1400,int(.6*length))
        lo,hi=row.get('train_start_range',[min(20,length-3),max(21,int(.6*length))])
        if hi<=lo:lo,hi=0,length-2
        return rng.randrange(lo,hi)
    def validate():
        model.eval();metrics=[];seen=set()
        with torch.no_grad():
            for row in rows:
                key=row.get('demo') or 'coupled_replay'
                if key in seen:continue
                seen.add(key);case_begin=time.perf_counter();scene,states=load(row,True)
                index=start_index(row,scene,states,True);physical_index=index;outputs=[]
                if (row['loader']=='mixed' and args.host_mixed_trajectories) or (row['loader']=='self' and args.host_self_trajectories):
                    states=transfer_window(states,index,2,args.device);physical_index=0
                for network in (baseline,model):
                    current=select(states,slice(physical_index,physical_index+1))
                    for offset in range(2):
                        current,d=advance(network,row,scene,states,current,physical_index+offset)
                        if not bool(d['accepted'].all()):raise RuntimeError(f'Development prediction rejected {key} {index+offset}')
                    outputs.append(current)
                from wp_vbd import math3d as so3
                target=select(states,slice(physical_index+2,physical_index+3));by_object=[]
                for obj in torch.unique(scene.object_id[scene.movable]).tolist():
                    mask=(scene.object_id==obj)&scene.movable;values=[]
                    for current in outputs:
                        dx=(current.x[:,mask]-target.x[:,mask])/scene.length
                        dq=so3.log(so3.multiply(current.q[:,mask],so3.conjugate(target.q[:,mask])))*scene.body[mask][None,:,None]
                        values.append(float((1e4*dx.square()+100*dq.square()).mean()))
                    by_object.append({'object':obj,'old32':values[0],'new648':values[1],'within_cap':values[1]<=values[0]+.2*max(values[0],.1)})
                metrics.append({'demo':key,'index':index,'objects':by_object})
                print(json.dumps({'development':metrics[-1]}),flush=True)
                del scene,states,current,outputs,target,d;release();idle(time.perf_counter()-case_begin)
        model.train();return metrics
    persist()
    try:
        for update in range(resumed_steps+1,args.updates+1):
            work_begin=time.perf_counter();row=rows[(update-course_offset-1)%len(rows)];label=row['dataset_id']
            if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
            scene,states=load(row);index=start_index(row,scene,states)
            physical_index=index
            if (row['loader']=='mixed' and args.host_mixed_trajectories) or (row['loader']=='self' and args.host_self_trajectories):
                states=transfer_window(states,index,2,args.device);physical_index=0
            model.train();optimizer.zero_grad(set_to_none=True);current=select(states,slice(physical_index,physical_index+1));objective=current.x.new_zeros(())
            diagnostic=[];scale=(1/120/scene.metadata['dt'])**4
            for offset in range(2):
                current,d=advance(model,row,scene,states,current,physical_index+offset)
                if not bool(d['accepted'].all()):raise RuntimeError(f'Training prediction rejected {label} {index+offset}')
                objective=objective+loss(scene,current,select(states,slice(physical_index+offset+1,physical_index+offset+2)))*scale/2
                diagnostic.append({k:d[k] for k in ('active_rigid_contact_rows','active_particle_shape_rows','active_dynamic_particle_body_rows','active_self_rows_by_kind','active_soft_cloth_self_rows','rod_rows_with_nonzero_wrench') if k in d})
            if not bool(torch.isfinite(objective)):raise RuntimeError('Nonfinite training loss')
            objective.backward();norm=clip_gradient_norm_fp64(parameters,1.)
            available=[p for p in parameters if p.grad is not None]
            norms=torch.stack([p.grad.abs().amax() for p in available]);chosen=available[int(norms.argmax())]
            scalar_index=int(chosen.grad.abs().reshape(-1).argmax());before=float(chosen.reshape(-1)[scalar_index])
            relation_before=relation_parameter.detach().clone()
            relation_gradient=(relation_parameter.grad.norm(dim=-1) if relation_parameter.grad is not None else relation_parameter.new_zeros(len(relation_parameter))).detach().cpu().tolist()
            optimizer.step();changed=before!=float(chosen.reshape(-1)[scalar_index])
            relation_changed=(relation_before!=relation_parameter.detach()).any(-1).cpu().tolist()
            counts[label]+=1
            sample={'update':update,'dataset':label,'demo':row.get('demo'),'index':index,'two_hop_loss_scaled':float(objective.detach()),
                    'gradient_norm_before_clip':float(norm),'actual_max_gradient_scalar_changed':changed,'physical_rows':diagnostic,
                    'relation_embedding_gradient_norm_after_clip':relation_gradient,'relation_embedding_rows_changed':relation_changed}
            if args.device.startswith('cuda'):
                torch.cuda.synchronize();sample.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
                output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
                used=[int(line.split(',')[1]) for line in output.splitlines() if int(line.split(',')[0])==os.getpid()]
                sample['observed_process_gpu_mib']=max(used,default=0)
            samples.append(sample);persist();print(json.dumps(sample),flush=True)
            if args.device.startswith('cuda') and sample['observed_process_gpu_mib']>args.gpu_memory_gib*1024:raise MemoryError('Shared-GPU process budget exceeded')
            del scene,states,current,objective,d,available,norms,chosen,relation_before;release()
            if update%10==0:save('last.pt',update)
            idle(time.perf_counter()-work_begin)
            if (update-course_offset)%args.validation_interval==0 or update==args.updates:
                metrics=validate();caps=all(o['within_cap'] for r in metrics for o in r['objects'])
                learned={s['demo'] for s in samples if s.get('demo') and s['gradient_norm_before_clip']>0 and s['actual_max_gradient_scalar_changed']}
                covered=set(manifest['current_course_official_demos'])<=learned
                score=sum(sum(1+(o['new648']-o['old32'])/max(o['old32'],.1) for o in r['objects'])/len(r['objects']) for r in metrics)/len(metrics)
                eligible=caps and covered
                history.append({'update':update,'score':score,'eligible':eligible,'actually_learned_official_demos':sorted(learned),'metrics':metrics})
                if eligible and (best is None or score<best):best=score;selected=update;save('shared_candidate.pt',update)
                save('last.pt',update);persist()
        persist('TRAINING_COMPLETED')
        if selected:
            chosen=torch.load(checkpoints/'shared_candidate.pt',weights_only=True,map_location='cpu')
            demos=sorted({s['demo'] for s in samples if s['update']<=selected and s.get('demo') and s['gradient_norm_before_clip']>0 and s['actual_max_gradient_scalar_changed']})
            write(directory/'checkpoint.json',{'status':'TRAINED_CANDIDATE_REQUIRES_NATIVE_TASK_CHECKS','checkpoint':str((checkpoints/'shared_candidate.pt').relative_to(ROOT)),
                  'checkpoint_sha256':sha(checkpoints/'shared_candidate.pt'),'selected_updates':selected,'trained_official_demos':demos,'trained_official_demo_count':len(demos),
                  'active_neural_parameters':46882811,'inherited_selected_official_demos':manifest.get('inherited_selected_official_demos',0),'old32_demo_coverage_inherited':0,'full_vbd_prediction_calls':0,'scope':'Actual changed-weight optimizer samples in the selected prefix; ordinary-demo development caps passed. Full native quality, remaining targets and realtime are not certified.'})
    except Exception as error:
        report['failure']=repr(error);save('interrupted_or_rejected.pt',len(samples));persist('FAILED_WITH_RETAINED_WEIGHTS');raise


if __name__=='__main__':main()
