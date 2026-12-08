"""Cache weight-independent A1 inputs from qualified native VBD references."""
import argparse,functools,gc,hashlib,json,os,sys,time
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def official_sequences(row,split,context,windows_per_duration=0):
    """Sample authored phases with causal same-split past."""
    groups=defaultdict(list)
    for plan in row['multirate'][split]['windows']:
        groups[(plan['segment'],plan['phase_bin'])].append(plan)
    result=[]
    for number,(phase,plans) in enumerate(sorted(groups.items())):
        by_duration=defaultdict(list)
        for plan in plans:by_duration[round(plan['durations'][0],10)].append(plan)
        durations=sorted(by_duration)
        if windows_per_duration:
            selected=[]
            for duration in durations:
                options=sorted(by_duration[duration],key=lambda p:p['start'])
                count=min(windows_per_duration,len(options))
                if count==1:selected.append(options[len(options)//2]);continue
                selected.extend(options[round(i*(len(options)-1)/(count-1))] for i in range(count))
        else:
            options=sorted(by_duration[durations[number%len(durations)]],key=lambda p:p['start'])
            selected=[options[0 if number==0 else -1 if number==len(groups)-1 else len(options)//2]]
        def transitions(plan):
            edges=[plan['start'],*plan['endpoint_indices']];times=[plan['start_time'],*plan['endpoint_times']]
            cursor=0;out=[]
            for i,(first,last) in enumerate(zip(edges,edges[1:])):
                span=last-first;native=plan['teacher_durations'][cursor:cursor+span];cursor+=span
                out.append(dict(index=first,stride=span,dt=plan['durations'][i],time_start=times[i],time_end=times[i+1],native=native))
            return out
        candidates={}
        for plan in plans:
            for transition in transitions(plan):candidates[(transition['index'],transition['stride'])]=transition
        for chosen in selected:
            queries=transitions(chosen);past=[];cursor=queries[0]['time_start']
            for _ in range(context):
                eligible=[t for t in candidates.values() if t['time_end']<=cursor+1e-10]
                if not eligible:break
                found=max(eligible,key=lambda t:(t['time_end'],t['time_start']))
                past.append(found);cursor=found['time_start']
            result.append(dict(transitions=list(reversed(past))+queries,context=len(past),phase=list(phase)))
    return result


def augmentation_sequences(count,dt,context,supervised,windows,strides,include_initial=False,align=False):
    out=[]
    fractions=[.5] if windows==1 else [.2+i*.6/(windows-1) for i in range(windows)]
    if include_initial:fractions.insert(0,0.)
    for number,fraction in enumerate(fractions):
        interior_phase=max(0,number-int(include_initial))
        for stride in strides or (1+interior_phase%3,):
            if count<=supervised*stride:raise ValueError('Native trajectory is too short for the requested stride')
            query=min(count-supervised*stride-1,int((count-1)*fraction))
            if align:query-=query%stride
            # Align the oldest interval so every stored past endpoint is causal.
            first=query-min(context,query//stride)*stride
            indices=range(first,query+supervised*stride,stride)
            out.append(dict(context=(query-first)//stride,phase=[0,number],transitions=[dict(index=i,stride=stride,dt=dt*stride,
                time_start=i*dt,time_end=(i+stride)*dt,native=[dt]*stride) for i in indices]))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--official-manifest',type=Path);p.add_argument('--official-limit',type=int,default=0)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--cpu-threads',type=int,default=1)
    p.add_argument('--families',nargs='+',default=['rigid','soft','cloth','rigid_soft'])
    p.add_argument('--items-per-family',type=int,default=1)
    p.add_argument('--context',type=int,default=16);p.add_argument('--supervised',type=int,default=4)
    p.add_argument('--windows-per-trajectory',type=int,default=1)
    p.add_argument('--augmentation-strides',type=int,nargs='+',
        help='Sample each requested stride at each augmentation phase, in native sampling intervals')
    p.add_argument('--augmentation-include-initial',action='store_true',
        help='Supervise the initial recovery interval as well as the interior augmentation phases')
    p.add_argument('--split',choices=('training','development','both'),default='training')
    p.add_argument('--capture-seed-stages',action='store_true',
        help='Save pre-A1 warm state, inertial target and held inputs beside the A1 and VBD endpoints')
    p.add_argument('--inertial-inputs',action='store_true',help='Cache the learned step inputs before any analytic solve')
    p.add_argument('--joint-coordinate-readout',action='store_true',help='Cache the driven joint carrier and native joint observations')
    p.add_argument('--contact-port-labels',action='store_true',
        help='Cache VBD gap and slip at moving material ports with the incremental joint carrier')
    p.add_argument('--contact-response-labels',action='store_true',
        help='Include the causal moving-port set and VBD tangential displacement for the explicit response head')
    p.add_argument('--analytic-targets',type=Path,help='Optional same-span native cache containing auxiliary A1 poses')
    p.add_argument('--official-dense-windows',type=int,default=0,help='Official cloth_twist continuous windows per phase; 0 retains the legacy sparse sampler')
    p.add_argument('--official-dense-step-strides',nargs='+',
        help='Optional cyclic native stride patterns, for example 3,3,4 5 for exact 60 Hz frames at nominal 3 or 2 substeps')
    p.add_argument('--native-windows-per-duration',type=int,default=0,
        help='Sample this many native windows for each duration in every phase')
    p.add_argument('--official-dense-queries',type=int,default=10)
    p.add_argument('--official-development-windows',type=int,default=2)
    p.add_argument('--official-development-queries',type=int,default=5)
    p.add_argument('--resume',action='store_true');p.add_argument('--cache-limit-gib',type=float,default=48.)
    p.add_argument('--maximum-self-contact-rows',type=int,default=4000000,
        help='Allow a complete query to grow its storage capacity; no geometry/filter/radius changes or candidate truncation')
    a=p.parse_args()
    if a.cpu_threads<1:p.error('Positive CPU thread count required')
    from official_twist_dense import DEFAULT_STRIDES
    dense_patterns=DEFAULT_STRIDES
    if a.official_dense_step_strides:
        if not a.official_dense_windows:p.error('Custom dense stride patterns require --official-dense-windows')
        try:
            dense_patterns=tuple(tuple(int(value) for value in pattern.split(','))
                                 for pattern in a.official_dense_step_strides)
        except ValueError:
            p.error('Use comma-separated positive integer native strides')
        if any(not pattern or min(pattern)<1 for pattern in dense_patterns):
            p.error('Dense stride patterns require positive native strides')
    if a.augmentation_strides and (min(a.augmentation_strides)<1 or len(set(a.augmentation_strides))!=len(a.augmentation_strides)):
        p.error('Unique positive augmentation strides required')
    if a.inertial_inputs and a.capture_seed_stages or a.analytic_targets and not a.inertial_inputs:
        p.error('A1 stage capture and inertial input capture use separate passes')
    if a.joint_coordinate_readout and not a.inertial_inputs:p.error('Joint coordinates require inertial inputs')
    if a.contact_port_labels and not a.joint_coordinate_readout:
        p.error('Contact port labels require the inertial joint-coordinate cache')
    if a.contact_response_labels and not a.contact_port_labels:
        p.error('Contact response labels require --contact-port-labels')
    if a.native_windows_per_duration<0 or (a.native_windows_per_duration and a.official_dense_windows):
        p.error('Use one positive dense native sampling mode')
    a.output.mkdir(parents=True,exist_ok=a.resume)
    from wp_vbd.newton_source import activate_newton_source,newton_revision
    activate_newton_source()
    from wp_vbd.gpu_ownership import claim_cuda
    owner=claim_cuda(a.device,ROOT)
    import torch,warp as wp,newton
    from wp_vbd.augmentation_data import load_reference as aug_load,advance as aug_advance
    from wp_vbd.multirate_data import load_reference as official_load,advance as official_advance
    from wp_vbd.mixed_experiment import select
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.full_demo_course import device_window
    from wp_vbd.multirate_window import inputs_for_span
    from wp_vbd.cached_dynamics import capture_prefix,SCHEMA
    from wp_vbd.gpu_budget import GpuBudget
    from checkpoint_storage import atomic_save
    torch.set_num_threads(a.cpu_threads);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    budget=GpuBudget(a.device,12.);budget.trim_unused_cache=True
    wp.config.kernel_cache_dir=str(ROOT/'.local/p0/warp-cache');wp.init();wp.set_device(a.device)
    if a.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbid(*args,**kwargs):raise AssertionError('No native solver construction/step or neural layers during cache extraction')
    for cls in (newton.solvers.SolverVBD,newton.solvers.SolverFeatherstone):
        old=cls.__init__
        @functools.wraps(old)
        def guarded(*args,**kw):return forbid()
        cls.__init__=guarded;cls.step=forbid
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config=dict(saved['model_config'])
    if a.inertial_inputs:config['direct_inertial_prediction']=True
    elif config.get('direct_inertial_prediction'):raise ValueError('Inertial checkpoint requires --inertial-inputs')
    if a.joint_coordinate_readout:config.update(inertial_joint_coordinates=True,inertial_coupled_readout=True)
    if config.get('inertial_joint_coordinates') and not a.joint_coordinate_readout:
        raise ValueError('Joint-coordinate checkpoint requires its corresponding cache contract')
    from wp_vbd.joint_drive_readout import load_checkpoint
    model=MixedSolver(config).to(a.device).eval();load_checkpoint(model,saved['model'])
    if a.analytic_targets:
        from train_cached_dynamics import Shards
        teacher=json.loads(a.analytic_targets.read_text())
        if teacher['status']!='COMPLETED' or teacher['newton_sha']!=newton_revision() or teacher['settings'].get('inertial_inputs'):
            raise ValueError('A complete analytic A1 cache from the same native revision is required')
        analytic_rows={(row['dataset'],row['split']):row for row in teacher['items']}
        analytic_shards=Shards(128*2**20)
    # Raw A1 feature extraction is forbidden from consulting trainable layers.
    hooks=[module.register_forward_pre_hook(forbid) for module in model.modules() if isinstance(module,(torch.nn.Linear,torch.nn.LayerNorm))]
    source=json.loads(a.collection.read_text())
    if source['newton_sha']!=newton_revision():raise ValueError('Native reference revision changed')
    recovery=source.get('schema')=='franka_native_recovery_v1'
    if recovery and source.get('status')!='COMPLETE':raise ValueError('Complete recovery collection required')
    splits=['training','development'] if a.split=='both' else [a.split];rows=[]
    for split in splits:
        for family in a.families:
            options=[r for r in source['scenes'] if r['family']==family and r['split']==split]
            rows.extend((r,split,'recovery' if recovery else 'augmentation')
                        for r in (options if a.items_per_family==0 else options[:a.items_per_family]))
    if a.official_manifest:
        official=json.loads(a.official_manifest.read_text())
        if official['newton_sha']!=newton_revision():raise ValueError('Official reference revision changed')
        for split in splits:
            options=[row for row in official['scenes'] if row.get('cache_split',split)==split]
            options=options[:a.official_limit] if a.official_limit else options
            rows.extend((r,split,'official') for r in options)
    if not rows:raise ValueError('No native source rows selected')
    native_port_loaders = ('piper_vbd_tape', 'piper_grasp_vbd_tape', 'w1_vbd_tape', 'w1_dual_vbd_tape', 'franka_rigid_cloth_tape',
                           'robot_cloth', 'w1_bag_distillation_tape')
    if a.contact_port_labels and any(
            not (kind == 'recovery' or row['loader'] in native_port_loaders) for row, _, kind in rows):
        p.error('Contact port labels require qualified recovery clips or audited robot tapes')
    settings=dict(context=a.context,supervised=a.supervised,windows_per_trajectory=a.windows_per_trajectory,
        collection_sha256=hashlib.sha256(a.collection.read_bytes()).hexdigest(),
        official_sha256=hashlib.sha256(a.official_manifest.read_bytes()).hexdigest() if a.official_manifest else None,
        checkpoint_config=saved['model_config'],selection=[(r['dataset_id'],s,kind) for r,s,kind in rows])
    if a.official_dense_windows:
        settings.update(official_dense_windows=a.official_dense_windows,official_dense_queries=a.official_dense_queries,
            official_development_windows=a.official_development_windows,official_development_queries=a.official_development_queries,
            official_dense_sampler_sha256=hashlib.sha256((ROOT/'scripts/official_twist_dense.py').read_bytes()).hexdigest())
    if a.official_dense_step_strides:
        settings['official_dense_step_strides']=dense_patterns
    if a.capture_seed_stages:settings['analytic_seed_stages']='warm_forecast_held_inputs_v1'
    if a.inertial_inputs:settings['inertial_inputs']=True
    if a.native_windows_per_duration:settings['native_windows_per_duration']=a.native_windows_per_duration
    if a.joint_coordinate_readout:settings['inertial_joint_coordinates']=True
    if a.contact_port_labels:
        chart = ('surface_joint_incremental_carrier_v1' if any(row['loader'] in native_port_loaders
                 for row, _, _ in rows) else 'franka_incremental_carrier_v1')
        settings.update(contact_port_labels=chart,port_motion_budget_m=.012)
    if a.contact_response_labels:settings['contact_response_labels']='causal_tangent_transport_v1'
    if a.analytic_targets:settings['analytic_targets_sha256']=hashlib.sha256(a.analytic_targets.read_bytes()).hexdigest()
    if a.augmentation_strides:settings['augmentation_strides']=a.augmentation_strides
    if a.augmentation_include_initial:settings['augmentation_include_initial']=True
    # JSON canonicalization makes tuple/list roundtrips comparable on resume.
    settings=json.loads(json.dumps(settings))
    manifest=dict(schema=SCHEMA,status='RUNNING',newton_sha=newton_revision(),settings=settings,
        native_solver_calls=0,network_calls_in_extraction=0,items=[],
        feature_source_hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT/'src/wp_vbd').glob('*.py'))},
        scope='Native pre-contact proposal pretraining, all selected trajectories and authored phases; not every overlapping frame or autonomous rollout.')
    existing=a.output/'manifest.json'
    if a.resume and existing.exists():
        previous=json.loads(existing.read_text())
        if previous['settings']!=settings:raise ValueError('Cannot resume a different cache contract or source selection')
        previous_status=previous['status'];manifest=previous;manifest['status']='RUNNING'
        manifest.pop('failure',None)
        manifest['resume_count']=manifest.get('resume_count',0)+1
        manifest['previous_attempt_status']=previous_status
    def write():
        temporary=a.output/'manifest.tmp';temporary.write_text(json.dumps(manifest,indent=2)+'\n');temporary.replace(existing)
    done={(r['dataset'],r['split']) for r in manifest['items']};write();began=time.perf_counter()
    manifest['runtime_limits']=dict(maximum_self_contact_rows=a.maximum_self_contact_rows,gpu_memory_gib=12.,
        policy='Only retry a rejected complete query after increasing its storage capacity; keep the same source state, controls, radius and filters')
    try:
        # Probe the complete official scope before spending the remaining
        # one-time work on small augmentations. Sampling/math are unchanged.
        for row,split,kind in sorted(rows,key=lambda item:(item[2]!='official',item[1]!='training')):
            if (row['dataset_id'],split) in done:continue
            if (a.output/'STOP').exists():
                manifest['status']='STOPPED_AT_TRAJECTORY_BOUNDARY';write();return
            start=time.perf_counter();manifest['current']=dict(dataset=row['dataset_id'],split=split);write()
            with Path(row['path']).open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            if row.get('sha256') and digest!=row['sha256']:raise ValueError('Native source changed')
            scene,states=(aug_load(row['path'],wp,newton,a.device,state_device='cpu') if kind=='augmentation'
                else official_load(row,wp,newton,a.device))
            if a.contact_port_labels:
                from wp_vbd.surface_joint_runtime import SurfaceJointCollisionOracle
                scene.metadata['detection_motion_budget']=settings['port_motion_budget_m']
                if hasattr(scene.geometry_oracle, 'self_query'):
                    if scene.geometry_oracle.motion_budget != settings['port_motion_budget_m']:
                        raise ValueError('Self-contact and contact label motion envelopes must match')
                else:
                    scene.geometry_oracle=SurfaceJointCollisionOracle(scene.geometry_oracle.source_model,scene,wp,newton)
                scene.capture_incremental_joint_carrier=True
                scene.capture_port_response=a.contact_response_labels
            if kind=='official' and a.official_dense_windows:
                from official_twist_dense import dense_sequences
                sequences=dense_sequences(row,split,a.context,
                    a.official_dense_windows if split=='training' else a.official_development_windows,
                    a.official_dense_queries if split=='training' else a.official_development_queries,
                    patterns=dense_patterns)
                scene.metadata.update(bounded_motion_forecast_target_only=True,force_aware_material_anticipation=True,
                    compact_numerical_diagnostics=True)
            else:
                sequences=(augmentation_sequences(len(states['x']),row['reference_dt'],a.context,a.supervised,
                            a.windows_per_trajectory,a.augmentation_strides,a.augmentation_include_initial,
                            align=kind=='recovery')
                            if kind in ('augmentation','recovery') else official_sequences(row,split,a.context,a.native_windows_per_duration))
            frames=[];stored=[];lookup={}
            analytic={}
            if a.analytic_targets:
                shard=analytic_shards.get(analytic_rows[row['dataset_id'],split])
                analytic={(f['provenance']['index'],f['provenance']['stride'],round(f['dt'],12)):f for f in shard['frames']}
            for seq in sequences:
                ids=[]
                for transition in seq['transitions']:
                    index,stride,dt=transition['index'],transition['stride'],transition['dt'];key=(index,stride,round(dt,12))
                    if key not in lookup:
                        window=device_window(states,index,stride,a.device);initial=select(window,slice(0,1)).clone();target=select(window,slice(stride,stride+1))
                        actions=inputs_for_span(window,0,stride,durations=transition['native'])
                        proof=dict(dataset=row['dataset_id'],family=row.get('family',row['loader']),split=split,source=kind,source_sha256=digest,
                            index=index,stride=stride,time_start=transition['time_start'],time_end=transition['time_end'],label='native_VBD_endpoint')
                        if kind=='recovery':
                            proof.update(source_model_frame=row['source_model_frame'],authored_phase=row['phase'])
                        with torch.no_grad():
                            call=(lambda:aug_advance(model,scene,initial.clone(),actions,dt,wp)) if kind=='augmentation' else (lambda:official_advance(model,row,scene,initial.clone(),actions,dt,wp))
                            while True:
                                try:
                                    record=capture_prefix(model,call,target,proof,
                                        stage_inputs=actions if a.capture_seed_stages else None);break
                                except ValueError as error:
                                    query=getattr(getattr(scene,'geometry_oracle',None),'self_query',None)
                                    if (str(error)!='Self-contact candidate capacity exceeded; no partial snapshot is admissible'
                                            or query is None or query.max_rows>=a.maximum_self_contact_rows):raise
                                    old=query.max_rows;query.max_rows=min(a.maximum_self_contact_rows,2*old)
                                    scene.metadata['self_contact_max_rows']=query.max_rows
                                    event=dict(dataset=row['dataset_id'],split=split,index=index,old_capacity=old,new_capacity=query.max_rows,
                                        query_radius=query.query_radius,source_state_and_controls_unchanged=True)
                                    manifest.setdefault('capacity_expansions',[]).append(event);write()
                                    print(json.dumps(dict(capacity_expansion=event)),flush=True)
                        if a.analytic_targets:
                            paired=analytic[key]
                            if (paired['provenance']['source_sha256']!=digest
                                    or any(not torch.equal(v,paired[field][k]) for field in ('start','target')
                                           for k,v in record[field].items())):
                                raise ValueError('Auxiliary A1 pose does not share the exact input and VBD endpoint')
                            record['analytic_seed_target']={k:paired['seed'][k] for k in ('x','q')}
                        lookup[key]=len(frames);frames.append(record);budget.observe()
                        if len(frames)%8==0:
                            manifest['current'].update(cached_frames=len(frames),window=len(stored)+1,
                                phase=seq['phase'],elapsed_seconds=time.perf_counter()-start)
                            write()
                    ids.append(lookup[key])
                stored.append(dict(frames=ids,context=seq['context'],supervised=len(ids)-seq['context'],phase=seq['phase']))
            safe=hashlib.sha256(row['dataset_id'].encode()).hexdigest()[:12];path=a.output/(safe+'_'+split+'.pt')
            atomic_save(dict(schema=SCHEMA,frames=frames,sequences=stored),path)
            used=sum(r['cache_bytes'] for r in manifest['items'])+path.stat().st_size
            if used>a.cache_limit_gib*2**30:raise RuntimeError('Cache size budget exceeded; resize or change cache organization explicitly')
            with path.open('rb') as stream:cache_digest=hashlib.file_digest(stream,'sha256').hexdigest()
            item=dict(dataset=row['dataset_id'],family=row.get('family',row['loader']),source=kind,split=split,path=str(path.resolve()),
                sha256=cache_digest,frames=len(frames),sequences=len(stored),cache_bytes=path.stat().st_size,
                seconds=time.perf_counter()-start,nodes=scene.n,length=scene.length,
                relation_max=max(len(f['scene']['layout']['incidence']) for f in frames),phases=[s['phase'] for s in stored])
            item['raw_relation_max']=max(f['raw_relation_count'] for f in frames)
            if row['loader'] == 'w1_bag_distillation_tape':
                item['label_backend'] = 'audited_model_rollout'
            if 'offline_label_backend' in scene.metadata:
                item['label_backend'] = scene.metadata['offline_label_backend']
            item['neural_active_only']=bool(model.config.get('compact_neural_relations',False))
            query=getattr(getattr(scene,'geometry_oracle',None),'self_query',None)
            item['self_contact_capacity']=query.max_rows if query is not None else None
            manifest['items'].append(item);manifest['cache_build_seconds']=sum(i['seconds'] for i in manifest['items'])
            manifest['total_cache_bytes']=used;manifest['completed_trajectory_splits']=len(manifest['items']);write();print(json.dumps(item),flush=True)
            del scene,states,frames,window,initial,target,actions,record;gc.collect()
        manifest.update(status='COMPLETED',source_trajectories=len({r['dataset'] for r in manifest['items']}),gpu=budget.report())
        manifest.pop('current',None);write()
    except BaseException as exc:
        manifest.update(status='FAILED',failure=repr(exc),gpu=budget.report());write();raise
    finally:
        for hook in hooks:hook.remove()


if __name__=='__main__':main()
