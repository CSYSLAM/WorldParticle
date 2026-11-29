"""Train the current shared encoder and causal dynamics on raw native caches.

One epoch visits every training trajectory once, rotating its cached phase/h.
No Newton/Warp import, A1 recomputation or persistent stale latent is allowed.
"""
import argparse,collections,fcntl,hashlib,json,math,os,random,shutil,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
OUTPUT=None
OUTPUT_LOCK=None


def atomic_json(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


class Shards:
    def __init__(self,maximum_bytes):
        self.maximum_bytes=maximum_bytes;self.entries=collections.OrderedDict();self.bytes=0;self.loads=0;self.verified={}
    def get(self,row):
        import torch
        key=row['path']
        stat=Path(key).stat();identity=(stat.st_ino,stat.st_ctime_ns,stat.st_mtime_ns,stat.st_size,row['sha256'])
        if key in self.entries and self.verified.get(key)==identity:
            self.entries.move_to_end(key);return self.entries[key][0]
        if key in self.entries:
            _,size=self.entries.pop(key);self.bytes-=size
        if self.verified.get(key)!=identity:
            with Path(key).open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            if digest!=row['sha256']:raise ValueError('Cache shard changed: '+key)
            self.verified[key]=identity
        data=torch.load(key,map_location='cpu',weights_only=True,mmap=True);self.loads+=1
        # File size is a conservative practical budget plus tensor metadata.
        size=2*Path(key).stat().st_size
        while self.entries and self.bytes+size>self.maximum_bytes:
            _,(_,old)=self.entries.popitem(last=False);self.bytes-=old
        if size<=self.maximum_bytes:self.entries[key]=(data,size);self.bytes+=size
        return data
    def sequence(self,row,index):
        data=self.get(row);seq=data['sequences'][index]
        return dict(frames=[data['frames'][i] for i in seq['frames']],context=seq['context'])


def phase_offset(row):return int(hashlib.sha256(row['dataset'].encode()).hexdigest()[:8],16)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--batch-trajectories',type=int,default=4)
    p.add_argument('--learning-rate',type=float,default=1e-6);p.add_argument('--head-learning-rate',type=float,default=1e-5)
    p.add_argument('--temporal-learning-rate',type=float,default=1e-4)
    p.add_argument('--validation-epochs',type=int,default=5);p.add_argument('--checkpoint-epochs',type=int,default=5)
    p.add_argument('--gpu-memory-gib',type=float,default=12.);p.add_argument('--cpu-cache-gib',type=float,default=6.)
    p.add_argument('--seed',type=int,default=20261122);p.add_argument('--resume',type=Path)
    p.add_argument('--skip-initial-validation',action='store_true');p.add_argument('--allow-pilot',action='store_true')
    p.add_argument('--maximum-updates-this-run',type=int,default=0,help='Save at a completed-update boundary without changing the requested full course')
    p.add_argument('--patience',type=int,default=0,help='Optional validation plateau stop; 0 retains the full-course schedule')
    p.add_argument('--minimum-early-stop-updates',type=int,default=0)
    p.add_argument('--validation-all-windows',action='store_true',help='Evaluate every reserved sequence instead of one fixed sequence per data shard')
    p.add_argument('--maximum-packed-nodes',type=int,default=8192,help='Independent graph packing budget; a single large graph remains complete')
    p.add_argument('--maximum-packed-relations',type=int,default=40000)
    p.add_argument('--self-clearance-weight',type=float,default=0.,help='Optional teacher-relative VF/EE clearance supervision; no extra inference computation')
    a=p.parse_args()
    if min(a.epochs,a.batch_trajectories,a.validation_epochs,a.checkpoint_epochs)<1:p.error('Positive training budgets required')
    if min(a.patience,a.minimum_early_stop_updates)<0:p.error('Nonnegative plateau budgets required')
    if min(a.maximum_packed_nodes,a.maximum_packed_relations)<1:p.error('Positive independent packing budgets required')
    if not math.isfinite(a.self_clearance_weight) or a.self_clearance_weight<0:p.error('Finite nonnegative self-clearance weight required')
    a.output.mkdir(parents=True,exist_ok=bool(a.resume))
    global OUTPUT,OUTPUT_LOCK
    lock=(a.output/'training.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    OUTPUT,OUTPUT_LOCK=a.output,lock
    snapshot=a.output/'implementation_snapshot'
    if not snapshot.exists():
        hashes={}
        for source in [Path(__file__),ROOT/'scripts/checkpoint_storage.py',ROOT/'scripts/summarize_cached_training.py',*(ROOT/'src/wp_vbd').glob('*.py')]:
            target=snapshot/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target);hashes[str(source.relative_to(ROOT))]=hashlib.sha256(target.read_bytes()).hexdigest()
        atomic_json(a.output/'implementation_snapshot_manifest.json',hashes)
    if a.device.startswith('cuda'):
        from wp_vbd.gpu_ownership import claim_cuda
        ownership=claim_cuda(a.device,ROOT)
    sys.modules['newton']=None;sys.modules['warp']=None
    import torch
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.cached_dynamics import sequence_loss,loss_breakdown,corpus_digest,cpu,SCHEMA
    from wp_vbd.multirate_objective import WEIGHTS
    from wp_vbd.epoch_course import cosine_scale
    from wp_vbd.gpu_budget import GpuBudget
    from checkpoint_storage import atomic_save
    torch.set_num_threads(1);torch.manual_seed(a.seed);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(a.device,a.gpu_memory_gib);budget.trim_unused_cache=True
    manifest=json.loads(a.manifest.read_text())
    if manifest['status']!='COMPLETED' or manifest['schema']!=SCHEMA:raise ValueError('Completed matching cache manifest required')
    rows=[r for r in manifest['items'] if r['split']=='training'];development=[r for r in manifest['items'] if r['split']=='development']
    ids=[r['dataset'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate training trajectory')
    if not a.allow_pilot:
        if len(rows)!=342 or len(development)!=72:raise ValueError('Full course requires 300+42 training and 30+42 development rows')
        if collections.Counter(r.get('source') for r in rows)!={'augmentation':300,'official':42}:raise ValueError('Native source coverage differs')
        if collections.Counter(r.get('source') for r in development)!={'augmentation':30,'official':42}:raise ValueError('Development source coverage differs')
        expected={tuple(item) for item in manifest['settings']['selection']}
        actual={(r['dataset'],r['split'],r['source']) for r in manifest['items']}
        if actual!=expected or len(actual)!=len(manifest['items']):raise ValueError('Missing, duplicated or foreign cached trajectory/split')
        if len({r['family'] for r in rows if r.get('source')=='augmentation'})!=10:raise ValueError('Missing augmentation types')
        atomic_json(a.output/'data_audit.json',dict(status='PASS',selected_trajectory_splits=len(actual),
            training_sources=dict(collections.Counter(r['source'] for r in rows)),
            development_sources=dict(collections.Counter(r['source'] for r in development)),
            augmentation_training_families=dict(collections.Counter(r['family'] for r in rows if r['source']=='augmentation')),
            native_solver_calls_in_cache=manifest['native_solver_calls'],
            scope='Complete selected native trajectory/split index. Shard SHA256 is checked on loading; this audit is not a full autonomous-task acceptance.'))
    shard=Shards(int(a.cpu_cache_gib*2**30));steps=math.ceil(len(rows)/a.batch_trajectories);total=steps*a.epochs
    digest=corpus_digest(manifest);manifest_file_digest=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    config_source=torch.load(a.resume or a.checkpoint,map_location='cpu',weights_only=True)
    model=MixedSolver(config_source['model_config']).to(a.device);model.load_state_dict(config_source['model'],strict=True)
    groups=collections.defaultdict(list)
    for name,param in model.named_parameters():
        active=name.startswith(('protected_response.hierarchy.','direct_response.'));param.requires_grad_(active)
        if active:
            key='temporal' if name.startswith('direct_response.temporal.') else 'head' if name.startswith('direct_response.') else 'shared'
            groups[key].append(param)
    rates=dict(shared=a.learning_rate,head=a.head_learning_rate,temporal=a.temporal_learning_rate)
    # Keep the previously calibrated positive-volume amplitude conservative.
    if model.direct_response.volume_gain is not None:
        param=model.direct_response.volume_gain
        groups['head']=[p for p in groups['head'] if p is not param];groups['volume_gate']=[param];rates['volume_gate']=a.learning_rate
    optimizer=torch.optim.AdamW([dict(params=params,lr=rates[key],base_lr=rates[key],name=key) for key,params in groups.items()],weight_decay=.01)
    parameters=[p for p in model.parameters() if p.requires_grad]
    loss_options={'self_clearance_weight':a.self_clearance_weight} if a.self_clearance_weight else {}
    report=dict(status='RUNNING',schema='cached_native_training_v42',model_config=model.config,
        manifest_sha256=manifest_file_digest,corpus_sha256=digest,
        requested_epochs=a.epochs,completed_epochs=0,completed_updates=0,training_trajectories=len(rows),development_trajectories=len(development),
        batches_per_epoch=steps,total_updates=total,epoch_unit='Each training trajectory once; rotate causal cached phase and actual timestep each epoch',
        native_calls_in_optimizer_loop=0,training_data='Native VBD labels only; no old-model robot behavioral replay',
        gradient_balance_scale=1.,gradient_balance='Per-group detached 1/(1+loss); logs and development report raw losses',
        raw_loss_weights={**WEIGHTS,'volume_worst_deficit':1.,'tets_local_tail':.15,'triangles_local_tail':.15,
            'endpoint_quadrature_defect':model.config.get('direct_temporal_consistency_weight',.25),'structural_relative_position':.1},
        source_checkpoint=str(a.checkpoint),epoch_audits=[],validation=[],best_development_loss=None,selected_update=None,
        scope='Teacher-conditioned pre-contact supervision; autonomous dynamics/contact/task quality require fresh closed-loop evaluation.')
    if a.self_clearance_weight:
        report['raw_loss_weights']['self_clearance']=a.self_clearance_weight
    update=0;current_epoch=[];best=float('inf');last_save=time.monotonic();stopping=False;start=time.monotonic()
    contract=dict(corpus_sha256=digest,epochs=a.epochs,batch_trajectories=a.batch_trajectories,seed=a.seed,rates=rates)
    if a.self_clearance_weight:contract.update(self_clearance_weight=a.self_clearance_weight)
    if a.maximum_packed_nodes!=8192 or a.maximum_packed_relations!=40000:
        contract.update(maximum_packed_nodes=a.maximum_packed_nodes,maximum_packed_relations=a.maximum_packed_relations)
    if a.patience or a.minimum_early_stop_updates or a.validation_all_windows:
        contract.update(patience=a.patience,minimum_early_stop_updates=a.minimum_early_stop_updates,
            validation_all_windows=a.validation_all_windows)
    if a.resume:
        if config_source['course_contract']!=contract:raise ValueError('Resume schedule or sources changed')
        optimizer.load_state_dict(config_source['optimizer']);update=config_source['step'];report=config_source['report'];report['status']='RUNNING'
        current_epoch=config_source['current_epoch'];best=config_source['best_development_loss']
        torch.set_rng_state(config_source['rng_cpu'])
        if a.device.startswith('cuda'):torch.cuda.set_rng_state_all(config_source['rng_cuda'])
    def stop(signum,frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    def write():
        report['gpu']=budget.report();report['cpu_cache_bytes']=shard.bytes;report['shards_loaded']=shard.loads
        atomic_json(a.output/'training.json',report)
        atomic_json(a.output/'heartbeat.json',dict(status=report['status'],update=update,completed_epochs=report['completed_epochs'],
            requested_epochs=a.epochs,total_updates=total,updated_unix=time.time(),last_update=report.get('last_update')))
    def checkpoint(target,full=True):
        payload=dict(model=cpu(model.state_dict()),model_config=model.config,step=update,
            source_checkpoint=str(a.checkpoint),training_manifest_sha256=manifest_file_digest,training_corpus_sha256=digest,training_scope=report['scope'])
        if a.self_clearance_weight:payload['training_loss_contract']=loss_options
        if full:payload.update(optimizer=cpu(optimizer.state_dict()),rng_cpu=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else [],course_contract=contract,
            report=report,current_epoch=current_epoch,best_development_loss=best)
        atomic_save(payload,target)
    stale=int(report.get('early_stop_stale',0));early_stopped=False
    report.update(early_stop_patience=a.patience,minimum_early_stop_updates=a.minimum_early_stop_updates,
        validation_all_windows=a.validation_all_windows,maximum_packed_nodes=a.maximum_packed_nodes,
        maximum_packed_relations=a.maximum_packed_relations)
    report['self_clearance_weight']=a.self_clearance_weight
    def validate():
        if not development:return None
        model.eval();values=[];families=collections.defaultdict(list);began=time.monotonic();terms=collections.defaultdict(float);dataset_losses={}
        with torch.no_grad():
            for row in development:
                indices=list(range(row['sequences'])) if a.validation_all_windows else [phase_offset(row)%row['sequences']]
                numbers=[]
                for index in indices:
                    item=shard.sequence(row,index)
                    value,detail=sequence_loss(model,[item],a.device,bucketed=True,
                        maximum_nodes=a.maximum_packed_nodes,maximum_relations=a.maximum_packed_relations,**loss_options)
                    number=float(value)
                    if not math.isfinite(number):raise ValueError('Nonfinite development objective')
                    numbers.append(number);budget.observe()
                    for key,number in loss_breakdown(detail).items():terms[key]+=number/(len(development)*len(indices))
                number=sum(numbers)/len(numbers);values.append(number);families[row['family']].append(number)
                dataset_losses[row['dataset']]=number
        record=dict(update=update,completed_epochs=report['completed_epochs'],loss=sum(values)/len(values),
            trajectories=len(values),family_losses={k:sum(v)/len(v) for k,v in families.items()},seconds=time.monotonic()-began,
            raw_loss_terms_trajectory_mean=dict(terms),
            dataset_losses=dataset_losses,
            scope='Fixed held-out augmentation trajectories and disjoint official development intervals; teacher-conditioned pre-contact proposals')
        report['validation'].append(record);model.train();return record
    checkpoint(a.output/'recovery.pt');write()
    if update==0 and not a.skip_initial_validation:
        validation=validate()
        if validation is not None:
            best=validation['loss'];report['best_development_loss']=best;report['selected_update']=0
        checkpoint(a.output/'best.pt',False);checkpoint(a.output/'best_recovery.pt');write()
    elif not (a.output/'best.pt').exists():checkpoint(a.output/'best.pt',False)
    model.train()
    initial_update=update
    with (a.output/'updates.jsonl').open('a') as log:
        try:
            while update<total and not stopping and not (a.output/'STOP').exists():
                epoch,batch=divmod(update,steps);order=list(rows);random.Random(a.seed+epoch).shuffle(order)
                selected=order[batch*a.batch_trajectories:(batch+1)*a.batch_trajectories];items=[];visits=[]
                for row in selected:
                    index=(phase_offset(row)+epoch)%row['sequences'];items.append(shard.sequence(row,index));visits.append(dict(dataset=row['dataset'],window=index))
                began=time.monotonic();optimizer.zero_grad(set_to_none=True)
                scale=cosine_scale(update+1,total,warmup=min(steps,total-1))
                for group in optimizer.param_groups:group['lr']=group['base_lr']*scale
                value,detail=sequence_loss(model,items,a.device,backward=True,balance=1.,
                    maximum_nodes=a.maximum_packed_nodes,maximum_relations=a.maximum_packed_relations,**loss_options)
                norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
                if not torch.isfinite(norm) or not torch.isfinite(value):raise ValueError('Nonfinite cached loss/gradient')
                optimizer.step();model.direct_response.project_parameters()
                if a.device.startswith('cuda'):torch.cuda.synchronize()
                update+=1;record=dict(update=update,epoch=epoch+1,batch=batch+1,loss=float(value),gradient_norm=float(norm),
                    seconds=time.monotonic()-began,supervised_frames=detail['supervised_frames'],context_frames=detail['reference_context_frames'],visits=visits)
                if update%10==0:record['raw_loss_terms_frame_weighted']=loss_breakdown(detail)
                current_epoch.append(record);report['last_update']=record;report['completed_updates']=update
                log.write(json.dumps(record)+'\n');log.flush();budget.observe()
                if batch+1==steps:
                    visits_flat=[v['dataset'] for r in current_epoch for v in r['visits']]
                    if collections.Counter(visits_flat)!=collections.Counter(ids):raise ValueError('Incomplete or duplicated epoch coverage')
                    audit=dict(epoch=epoch+1,status='PASS',unique_trajectories=len(ids),optimizer_updates=len(current_epoch),
                        mean_loss=sum(r['loss'] for r in current_epoch)/len(current_epoch),seconds=sum(r['seconds'] for r in current_epoch))
                    report['epoch_audits'].append(audit);report['completed_epochs']=epoch+1;current_epoch=[]
                    print(json.dumps(audit),flush=True)
                    if (epoch+1)%a.validation_epochs==0 or update==total:
                        validation=validate()
                        significant=validation is not None and validation['loss']<best*(1-1e-3)
                        if a.patience and validation is not None:
                            stale=0 if significant else stale+1;report['early_stop_stale']=stale
                        if validation is not None and validation['loss']<best:
                            best=validation['loss'];report['best_development_loss']=best;report['selected_update']=update
                            checkpoint(a.output/'best.pt',False);checkpoint(a.output/'best_recovery.pt')
                        elif validation is None:
                            report['selected_update']=update;checkpoint(a.output/'best.pt',False)
                        if a.patience and validation is not None:
                            if update>=a.minimum_early_stop_updates and stale>=a.patience:
                                stopping=True;early_stopped=True
                    if (epoch+1)%a.checkpoint_epochs==0:checkpoint(a.output/'recovery.pt');last_save=time.monotonic()
                if time.monotonic()-last_save>600:checkpoint(a.output/'recovery.pt');last_save=time.monotonic()
                if update%10==0 or batch+1==steps:write()
                if a.maximum_updates_this_run and update-initial_update>=a.maximum_updates_this_run:stopping=True
            report['status']='STOPPED_EARLY' if early_stopped else 'COMPLETED' if update==total else 'STOPPED_AT_COMPLETED_UPDATE'
            report['elapsed_seconds']=time.monotonic()-start;report['next_stage']='Fresh native own-state calibration and GPU cloth/Piper/W1 acceptance, before promoting experimental weights'
            checkpoint(a.output/'recovery.pt');checkpoint(a.output/'final.pt',False);write()
            if report['status']=='COMPLETED' and not a.allow_pilot:
                subprocess.run([sys.executable,str(ROOT/'scripts/summarize_cached_training.py'),'--training',str(a.output),
                    '--output',str(a.output/'summary')],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
        except BaseException as exc:
            report.update(status='FAILED',failure=repr(exc));write();raise
    print(json.dumps(dict(status=report['status'],completed_epochs=report['completed_epochs'],completed_updates=update)),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        # Include initialization/development failures, before the optimizer
        # loop's handler, so a dead worker cannot leave a RUNNING heartbeat.
        if OUTPUT is not None and OUTPUT.exists():
            path=OUTPUT/'training.json'
            data=json.loads(path.read_text()) if path.exists() else {}
            data.update(status='FAILED',failure=repr(error),failed_unix=time.time())
            atomic_json(path,data)
            heartbeat=OUTPUT/'heartbeat.json'
            info=json.loads(heartbeat.read_text()) if heartbeat.exists() else {}
            info.update(status='FAILED',failure=repr(error),updated_unix=time.time())
            atomic_json(heartbeat,info)
        raise
