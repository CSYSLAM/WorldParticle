"""Weight-independent A1 samples and disjoint GPU graphs for supervision.

This is teacher-conditioned pretraining, before the online contact filter.
It does not replace fresh collision detection in autonomous inference.
"""
from dataclasses import asdict
import hashlib
import json
from types import SimpleNamespace as NS

import torch

from .data import State
from . import math3d as so3
from .geometric_response import GeometricPlan,prepare
from .force_features import inputs,physical_displacement

SCHEMA='native_a1_input_cache_v42'
RELATION_FIELDS=('relation','material','mask','active','strain_relation','volume_relation')
STATIC=('rest_x','rest_q','mass','inertia','dof','kind','movable','body','body_com',
        'body_radius','object_id','interaction_id','gravity','tets','tet_Dm','triangles','tri_Dm',
        'bend_edges','bending_indices')


def corpus_digest(manifest):
    """Bind resume to ordered data, not mutable cache-run telemetry."""
    keys=('dataset','family','source','split','path','sha256','frames','sequences','nodes','length')
    identity=dict(schema=manifest['schema'],newton_sha=manifest['newton_sha'],settings=manifest.get('settings'),
        items=[{key:row[key] for key in keys if key in row} for row in manifest['items']])
    return hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(cpu(v) for v in value)
    return value


def pack_state(state):
    return {key:cpu(getattr(state,key)) for key in ('x','q','v','omega')}


def state(values,device):
    return State(*(values[k].to(device) for k in ('x','q','v','omega')))


def snapshot_scene(scene,layout=None):
    # Static tensors/geometric modes are immutable within this asset version.
    # Sharing their CPU storage across frames avoids redundant transfers/SVD
    # and lets torch.save serialize each storage once per trajectory shard.
    names=tuple(key for key in STATIC if key!='interaction_id' and hasattr(scene,key))
    sources=tuple(getattr(scene,key) for key in names)
    version=(scene.n,scene.length,scene.metadata.get('contract'),int(getattr(scene,'static_geometry_generation',0)),
             tuple((key,id(value),value._version) for key,value in zip(names,sources)))
    cached=getattr(scene,'_native_input_cache_static',None)
    if cached is None or cached[0]!=version:
        base={key:cpu(value) for key,value in zip(names,sources)}
        plans=[cpu(asdict(plan)) for plan in prepare(scene)]
        cached=(version,sources,base,plans);scene._native_input_cache_static=cached
    values={**cached[2],'interaction_id':cpu(scene.interaction_id)};layout=scene.layout if layout is None else layout
    return dict(n=scene.n,length=scene.length,metadata={'contract':scene.metadata.get('contract')},values=values,
                layout=dict(incidence=cpu(layout.incidence),relation_kind=cpu(layout.relation_kind),slots=cpu(layout.slots)),
                plans=cached[3])


def snapshot_motion(scene,seed):
    """Export the actual backend proposal geometry, not its acceptance rule.

    Native contact states advance in Cartesian/COM coordinates. Legacy rods
    use origin coordinates; legacy cloth can use finite geometric retraction.
    Only fixed-seed geometric fitting inverses are cached, never a physical H.
    """
    if scene.metadata.get('history_contract')=='rod_compliant_alm_v1':
        return dict(mode='legacy_origin_rod',quaternion_mask=cpu(scene.movable),collective=[],bending=[])
    if hasattr(scene,'geometry_oracle'):return dict(mode='cartesian',collective=[],bending=[])
    result=dict(mode='legacy_cartesian',quaternion_mask=cpu(scene.movable&scene.body),collective=[],bending=[])
    if not getattr(scene,'use_collective_retraction',False):return result
    bending=getattr(scene,'use_bending_retraction',False)
    ids_list=scene.non_bending_cloth_components if bending else scene.cloth_retraction_components
    for ids in ids_list:
        mass=scene.mass[ids];position=seed.x[:,ids]
        center=(position*mass[None,:,None]).sum(1,keepdim=True)/mass.sum();lever=position-center
        eye=torch.eye(3,device=position.device,dtype=position.dtype)
        inertia=(mass[None,:,None,None]*(lever.square().sum(-1)[...,None,None]*eye-lever[...,None]*lever[...,None,:])).sum(1)
        inverse=torch.linalg.inv_ex(inertia.double(),check_errors=False).inverse
        result['collective'].append(cpu(dict(ids=ids,lever=lever,inverse=inverse)))
    if bending:
        for plan in scene.bending_plans:
            axis,spans,basis=plan.geometry(seed);mass=scene.mass[plan.mobile].double();b=basis.double()
            gram=torch.einsum('bnip,n,bniq->bpq',b,mass,b)
            result['bending'].append(cpu(dict(ids=plan.mobile,axis=axis,spans=spans,basis=basis,
                inverse=torch.linalg.inv_ex(gram,check_errors=False).inverse,functions=plan.functions,section=plan.mobile_section)))
    return result


def move_proposal(scene,seed,delta,motion):
    """Differentiable geometric readout with fixed cached fits; no solve."""
    delta=delta*scene.dof[None]
    q=so3.normalize(so3.multiply(so3.exp(delta[...,3:]),seed.q));x=seed.x+delta[...,:3]
    if 'quaternion_mask' in motion:q=torch.where(motion['quaternion_mask'][None,:,None],q,seed.q)
    if motion['mode']=='legacy_origin_rod':
        x=x+so3.rotate(seed.q,scene.body_com)-so3.rotate(q,scene.body_com)
    if motion['collective']:
        from .collective_retraction import twist_translation
        for plan in motion['collective']:
            ids=plan['ids'];mass=scene.mass[ids];lever=plan['lever'];value=delta[:,ids,:3]
            translation=(value*mass[None,:,None]).sum(1,keepdim=True)/mass.sum()
            rhs=(mass[None,:,None]*torch.linalg.cross(lever,value-translation)).sum(1)
            rotation=(plan['inverse']@rhs.double()[...,None])[...,0].to(value)
            remainder=value-translation-torch.linalg.cross(rotation[:,None].expand_as(lever),lever)
            rotated=so3.rotate(so3.exp(rotation)[:,None],lever)-lever
            shift=twist_translation(rotation,translation[:,0])[:,None]
            x=x.index_copy(1,ids,seed.x[:,ids]+rotated+shift+remainder)
    for plan in motion['bending']:
        ids=plan['ids'];basis=plan['basis'];mass=scene.mass[ids].double();value=delta[:,ids,:3]
        rhs=torch.einsum('bnip,n,bni->bp',basis.double(),mass,value.double())
        coefficients=(plan['inverse']@rhs[...,None])[...,0].to(value)
        angles=coefficients@plan['functions'].T
        remainder=value-torch.einsum('bnip,bp->bni',basis,coefficients)
        spans=plan['spans'];rotated=so3.rotate(so3.exp(plan['axis'][:,None]*angles[...,None]),spans)-spans
        shift=torch.cat((rotated.new_zeros(rotated.shape[0],1,3),rotated.cumsum(1)),1)[:,plan['section']]
        x=x.index_copy(1,ids,seed.x[:,ids]+shift+remainder)
    return x,q


def device_values(value,device):
    if isinstance(value,torch.Tensor):return value.to(device)
    if isinstance(value,dict):return {k:device_values(v,device) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(device_values(v,device) for v in value)
    return value


def scene_from_record(record,device='cpu',*,bucketed=False):
    scene=NS(n=record['n'],length=record['length'],metadata=record['metadata'],device=torch.device(device),
             topology_generation=0,static_geometry_generation=0,component_batch=bucketed,
             **{k:v.to(device) for k,v in record['values'].items()})
    layout=record['layout'];scene.layout=NS(incidence=layout['incidence'].to(device),relation_kind=layout['relation_kind'].to(device),
        slots=tuple((a.to(device),b.to(device)) for a,b in layout['slots']))
    plans=[GeometricPlan(**{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in plan.items()}) for plan in record['plans']]
    return scene,plans


def cache_frame(backbone,scene,seed,start,dt,target,provenance,kwargs,config):
    if config.get('learned_contact_tangent_seed',False):raise ValueError('Cache prefix must not depend on a changing learned contact initializer')
    if config.get('direct_actuator_trust',False) or config.get('direct_material_contact_boundary',False):
        raise ValueError('This cache contract has not exported actuator/boundary filter inputs')
    if config.get('direct_seed_preconditioned',False) and kwargs.get('seed_inverse') is None:
        raise ValueError('The live A1 boundary did not export its required local inverse')
    features=inputs(scene,seed,start,dt,seed_residual=kwargs.get('residual'),contact=kwargs.get('contact'),
        seed_inverse=kwargs.get('seed_inverse'),incremental_motion=config.get('direct_incremental_motion_basis',False),
        material_strain=config.get('direct_material_strain_basis',False),volume_strain=config.get('direct_volume_strain_basis',False),
        volume_deficit_floor=config.get('direct_volume_deficit_floor'))
    layout=scene.layout;raw_count=len(layout.incidence);raw_ids=torch.arange(raw_count,device=features.active.device)
    if config.get('compact_neural_relations',False):
        from .neural_relations import active_layout
        layout,raw_ids=active_layout(layout,features.active)
        features=NS(**{k:(v[:,raw_ids] if k in RELATION_FIELDS else v) for k,v in vars(features).items()})
    record=dict(schema=SCHEMA,provenance=provenance,dt=float(dt),scene=snapshot_scene(scene,layout),motion=snapshot_motion(scene,seed),features=cpu(vars(features)),
                raw_relation_count=raw_count,raw_relation_ids=cpu(raw_ids),
                seed=pack_state(seed),start=pack_state(start),target=pack_state(target))
    for values in (record['features'],record['seed'],record['start'],record['target']):
        if any(not bool(torch.isfinite(v).all()) for v in values.values()):raise ValueError('Nonfinite native cache sample')
    def finite(value):
        if isinstance(value,torch.Tensor):return bool(torch.isfinite(value).all())
        if isinstance(value,dict):return all(finite(v) for v in value.values())
        if isinstance(value,(tuple,list)):return all(finite(v) for v in value)
        return True
    if not finite(record['motion']):raise ValueError('Nonfinite fixed-seed proposal geometry')
    return record


def compact_frame(record):
    """Apply the backbone's existing exact active-message selection on CPU.

    Keep precomputed node features and full interaction partitions unchanged.
    Thus inactive potential rows still influenced the original physical/node
    feature computation; only messages the compact backbone never reads go.
    """
    from .neural_relations import active_layout
    source=record['scene']['layout'];layout=NS(**source)
    packed,selected=active_layout(layout,record['features']['active'])
    features={k:(v[:,selected] if k in RELATION_FIELDS else v) for k,v in record['features'].items()}
    old_ids=record.get('raw_relation_ids',torch.arange(len(source['incidence'])))
    return {**record,'features':features,'scene':{**record['scene'],'layout':dict(incidence=packed.incidence,
        relation_kind=packed.relation_kind,slots=packed.slots)},'raw_relation_count':record.get('raw_relation_count',len(source['incidence'])),
        'raw_relation_ids':old_ids[selected]}


class CapturedPrefix(Exception):
    pass


def capture_prefix(model,advance,target,provenance):
    """Stop immediately before the neural stage, without consulting its weights."""
    response=model.direct_response;original=response.forward;captured=[]
    def capture(backbone,scene,seed,start,dt,**kwargs):
        captured.append(cache_frame(backbone,scene,seed,start,dt,target,provenance,kwargs,model.config))
        raise CapturedPrefix()
    response.forward=capture
    try:
        try:advance()
        except CapturedPrefix:pass
        else:raise RuntimeError('The native sample did not reach its A1/direct-response boundary')
    finally:response.forward=original
    if len(captured)!=1:raise RuntimeError('Exactly one physical prefix per cached transition required')
    return captured[0]


def frame_group_key(frame):
    s=frame['scene']
    # Exact teacher timestamps can differ by a few ulps after subtraction.
    # Retain each actual h in the record; co-batch only within 1 ps.
    gravity=s['values']['gravity']
    # Exporters use [3], [1,3], or per-node [N,3] gravity. Retain per-node
    # values/shape while making the discrete grouping key fully hashable.
    return (s['metadata']['contract'],s['length'],round(frame['dt'],12),
            tuple(gravity.shape[:-1]) if gravity.numel()!=3 else (),tuple(gravity.reshape(-1).tolist()))


def pack_graphs(frames,device='cpu',*,bucketed=False):
    """Offset topology/partition IDs so frames can never attend to each other."""
    if not frames:raise ValueError('Nonempty cache batch required')
    if len({frame_group_key(f) for f in frames})!=1:raise ValueError('Readout batch must share contract, scale, gravity and dt')
    if max(f['dt'] for f in frames)-min(f['dt'] for f in frames)>1e-12:raise ValueError('Actual interval mismatch')
    records=[f['scene'] for f in frames];counts=[r['n'] for r in records]
    offsets=[0]
    for n in counts:offsets.append(offsets[-1]+n)
    common=set.intersection(*(set(r['values']) for r in records))
    optional={'tets','tet_Dm','triangles','tri_Dm','bend_edges'}
    common|=set.union(*(set(r['values']) for r in records))&optional
    values={}
    element_fields={'tets','triangles','bend_edges'}
    for key in common-{'gravity','object_id','interaction_id','bending_indices'}:
        prototype=next(r['values'][key] for r in records if key in r['values'])
        parts=[]
        for i,r in enumerate(records):
            value=r['values'].get(key,prototype.new_empty((0,*prototype.shape[1:])))
            parts.append(value+offsets[i] if key in element_fields else value)
        values[key]=torch.cat(parts)
    # Each decoded node needs its own physical acceleration magnitude.
    values['gravity']=torch.cat([r['values']['gravity'].reshape(-1,3).expand(r['n'],3) for r in records])
    for key in ('object_id','interaction_id'):
        parts=[];shift=0
        for r in records:
            _,ids=torch.unique(r['values'][key],sorted=True,return_inverse=True)
            parts.append(ids+shift);shift+=int(ids.max())+1
        values[key]=torch.cat(parts)
    width=max(r['layout']['incidence'].shape[1] for r in records);incidence=[];kinds=[];row_offset=0;slots=[([],[]) for _ in range(width)]
    for i,r in enumerate(records):
        layout=r['layout'];raw=layout['incidence'];padded=torch.full((len(raw),width),-1,dtype=torch.long)
        padded[:,:raw.shape[1]]=torch.where(raw>=0,raw+offsets[i],raw);incidence.append(padded);kinds.append(layout['relation_kind'])
        for j,(rows,nodes) in enumerate(layout['slots']):slots[j][0].append(rows+row_offset);slots[j][1].append(nodes+offsets[i])
        row_offset+=len(raw)
    packed=dict(n=offsets[-1],length=records[0]['length'],metadata=records[0]['metadata'],values=values,
        layout=dict(incidence=torch.cat(incidence),relation_kind=torch.cat(kinds),
                    slots=tuple((torch.cat(a) if a else torch.empty(0,dtype=torch.long),torch.cat(b) if b else torch.empty(0,dtype=torch.long)) for a,b in slots)),plans=[])
    for offset,r in zip(offsets,records):
        for raw in r['plans']:
            plan=dict(raw);plan['ids']=plan['ids']+offset
            if plan['frame_ids'] is not None:plan['frame_ids']=tuple(i+offset for i in plan['frame_ids'])
            if plan['body_root'] is not None:plan['body_root']+=offset
            packed['plans'].append(plan)
    # The objective's material fields require complete topology per batch.
    if 'bend_edges' in values:
        parts=[];base=0
        for r in records:
            if 'bend_edges' in r['values']:
                parts.append(r['values'].get('bending_indices',torch.arange(len(r['values']['bend_edges'])))+base)
                base+=len(r['values']['bend_edges'])
        values['bending_indices']=torch.cat(parts)
    scene,plans=scene_from_record(packed,device,bucketed=bucketed)
    features=NS(**{k:torch.cat([f['features'][k] for f in frames],1).to(device) for k in frames[0]['features']})
    states={key:State(*(torch.cat([f[key][field] for f in frames],1).to(device) for field in ('x','q','v','omega'))) for key in ('seed','start','target')}
    motions=[]
    for frame in frames:
        motion=frame.get('motion')
        if motion is None:
            if frame['provenance'].get('family')=='legacy':
                raise ValueError('Legacy caches must export their backend proposal geometry; regenerate this shard')
            motion=dict(mode='cartesian',collective=[],bending=[])
        motions.append(device_values(motion,device))
    return NS(scene=scene,plans=plans,features=features,offsets=offsets,frames=frames,motions=motions,**states)


def encode(model,batch):
    return model.direct_response.encode_features(model.protected_response.hierarchy,batch.scene,batch.features)


def predict(model,batch,*,latent=None,history=None,readout_contact=None,final_latent=None):
    response=model.direct_response;response.temporal_input=history or {}
    try:
        delta=response(model.protected_response.hierarchy,batch.scene,batch.seed,batch.start,batch.frames[0]['dt'],
            prepared_features=batch.features,prepared_latent=latent,prepared_final_latent=final_latent,geometric_plans=batch.plans,apply_contact=False,
            contact=readout_contact)
        pieces=[]
        for i,motion in enumerate(batch.motions):
            first,last=batch.offsets[i:i+2]
            sc=NS(mass=batch.scene.mass[first:last],body_com=batch.scene.body_com[first:last],dof=batch.scene.dof[first:last])
            seed=State(*(getattr(batch.seed,k)[:,first:last] for k in ('x','q','v','omega')))
            pieces.append(move_proposal(sc,seed,delta[:,first:last],motion))
        x=torch.cat([p[0] for p in pieces],1);q=torch.cat([p[1] for p in pieces],1)
        base=response.last_seed_velocity
        if base is None:raise ValueError('Cached endpoint supervision requires independent A1 endpoint velocity')
        old=torch.cat((batch.seed.v,batch.seed.omega),-1)
        velocity=torch.where(batch.scene.dof[None].bool(),base+response.last_velocity,old)
        return State(x,q,velocity[...,:3],velocity[...,3:]),delta,response.last_velocity
    finally:response.temporal_input={};response.temporal_pending=None


def loss(model,batch,*,latent=None,history=None,self_clearance_weight=0.,final_latent=None,surface_dynamics_weight=0.):
    from .direct_objective import DirectObjective
    from .multirate_objective import robust
    predicted,delta,velocity=predict(model,batch,latent=latent,history=history,final_latent=final_latent)
    # Cached pre-contact proposal supervision, not a fresh collision merit.
    objective=DirectObjective(batch.scene,volume_worst_weight=1.)
    value,terms,metrics=objective(predicted,batch.target,{})
    rotating=batch.scene.body&batch.scene.movable
    if bool(rotating.any()) and 'angular_velocity' not in terms:
        value=value+.25*robust(predicted.omega[:,rotating]-batch.target.omega[:,rotating],.5).mean()
    consistency=objective.temporal_consistency(predicted,batch.target,batch.start,batch.start,batch.frames[0]['dt'])
    value=value+model.config.get('direct_temporal_consistency_weight',.25)*consistency
    terms['endpoint_quadrature_defect']=consistency
    if surface_dynamics_weight:
        dynamics,dynamics_terms=objective.surface_dynamics(predicted,batch.target,batch.start,batch.frames[0]['dt'],
            relative_membrane_rate=True)
        value=value+surface_dynamics_weight*dynamics
        terms.update(dynamics_terms)
    # A generic relative-pose target also covers rod/joint connections in
    # minimal cached scenes. This is not the backend's constitutive strain.
    ids=batch.scene.layout.incidence
    structural=batch.scene.layout.relation_kind<=6
    if ids.shape[1]>=2:
        pairs=ids[structural,:2];pairs=pairs[(pairs>=0).all(-1)]
        if len(pairs):
            pairs=torch.unique(pairs,dim=0)
            a,b=pairs.unbind(-1)
            scale=(batch.scene.rest_x[a]-batch.scene.rest_x[b]).norm(dim=-1).clamp_min(.025)
            own=predicted.x[:,b]-predicted.x[:,a];reference=batch.target.x[:,b]-batch.target.x[:,a]
            relation=robust(own-reference,.02*scale[None,:,None]).mean()
            value=value+.1*relation;terms['structural_relative_position']=relation
    if self_clearance_weight:
        from .self_contact_objective import clearance_loss
        clearance,extra=clearance_loss(batch.scene,predicted,batch.target,batch.start)
        value=value+self_clearance_weight*clearance
        terms.update(extra)
    return value,dict(terms=terms,metrics=metrics,delta=delta,velocity=velocity)


def sequence_queries(items,slots):
    queries=[]
    for item in items:
        frames=item['frames'];begin=item['context']
        for index in range(begin,len(frames)):
            current=frames[index];past=frames[max(0,index-slots):index]
            ages=tuple(round(max(0.,current['provenance']['time_start']-p['provenance']['time_end']),12) for p in past)
            if any(p['provenance']['time_end']>current['provenance']['time_start']+1e-10 for p in past):
                raise ValueError('Future reference frame leaked into temporal context')
            queries.append((current,past,ages))
    return queries


def frame_chunks(frames,maximum_nodes=8192,maximum_relations=40000):
    chunk=[];nodes=relations=0
    for frame in frames:
        n=frame['scene']['n'];r=len(frame['scene']['layout']['incidence'])
        if chunk and (nodes+n>maximum_nodes or relations+r>maximum_relations):
            yield chunk;chunk=[];nodes=relations=0
        chunk.append(frame);nodes+=n;relations+=r
    if chunk:yield chunk


def sequence_loss(model,items,device,*,backward=False,bucketed=True,balance=0.,maximum_nodes=8192,maximum_relations=40000,self_clearance_weight=0.):
    """Encode causal teacher contexts in batches; never advance online physics.

    Spatial latents are recomputed with the CURRENT trainable weights.
    Temporal memory retains the same detached-past derivative as deployment.
    """
    from .temporal_dynamics import PREFIX
    temporal=model.direct_response.temporal
    if temporal is None:raise ValueError('Sequence cache training requires causal dynamics')
    queries=sequence_queries(items,temporal.slots)
    all_frames={id(f):f for _,past,_ in queries for f in past}
    encoding_groups={}
    for frame in all_frames.values():encoding_groups.setdefault(frame_group_key(frame),[]).append(frame)
    representations={}
    with torch.no_grad():
        for candidates in encoding_groups.values():
            for frames in frame_chunks(candidates,maximum_nodes=maximum_nodes,maximum_relations=maximum_relations):
                batch=pack_graphs(frames,device,bucketed=bucketed)
                tokens=temporal.project(encode(model,batch))
                for i,frame in enumerate(frames):representations[id(frame)]=tokens[:,batch.offsets[i]:batch.offsets[i+1]].clone()
    groups={}
    for frame,past,ages in queries:groups.setdefault((frame_group_key(frame),ages),[]).append((frame,past,ages))
    result=[];weighted=[]
    chunks=[]
    for members in groups.values():
        by_id={id(q[0]):q for q in members}
        for frames in frame_chunks([q[0] for q in members],maximum_nodes=maximum_nodes,maximum_relations=maximum_relations):chunks.append([by_id[id(f)] for f in frames])
    for members in chunks:
        frames=[q[0] for q in members];batch=pack_graphs(frames,device,bucketed=bucketed)
        current=encode(model,batch);age=members[0][2];padding=temporal.slots-len(age)
        with torch.no_grad():
            raw=[]
            for frame,past,_ in members:
                template=current.new_zeros(1,frame['scene']['n'],temporal.hidden)
                values=[torch.zeros_like(template)]*padding+[representations[id(p)] for p in past]
                raw.append(torch.stack(values,2))
            tokens=torch.cat(raw,1)
            ages=tokens.new_tensor([[0.]*padding+list(age)])
            valid=torch.tensor([[False]*padding+[True]*len(age)],device=device)
        history={PREFIX+'tokens':tokens,PREFIX+'age':ages,PREFIX+'valid':valid}
        value,detail=loss(model,batch,latent=current,history=history,self_clearance_weight=self_clearance_weight)
        weight=len(members)/len(queries)
        if backward:
            gradient_weight=1/(1+value.detach()/balance) if balance else 1.
            (value*weight*gradient_weight).backward()
            weighted.append(value.detach()*weight)
        else:weighted.append(value*weight)
        result.append(dict(frames=len(members),nodes=batch.scene.n,loss=value.detach(),
            terms={key:value.detach() for key,value in detail['terms'].items()}))
    return sum(weighted),dict(groups=result,supervised_frames=len(queries),
        reference_context_frames=len(all_frames),physical_steps_in_optimizer_loop=0)


def loss_breakdown(detail):
    """One small transfer for normalized raw terms, not physical acceptance."""
    names=sorted({name for group in detail['groups'] for name in group['terms']})
    values=[sum(group['terms'][name]*group['frames']/detail['supervised_frames']
                for group in detail['groups'] if name in group['terms']) for name in names]
    return dict(zip(names,torch.stack(values).detach().cpu().tolist()))
