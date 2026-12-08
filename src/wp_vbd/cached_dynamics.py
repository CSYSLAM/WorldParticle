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
    keys=('dataset','family','source','split','path','sha256','frames','sequences','nodes','length','seed_stage')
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
        volume_deficit_floor=config.get('direct_volume_deficit_floor'),
        boundary_acceleration=config.get('direct_boundary_acceleration_basis',False))
    layout=scene.layout;raw_count=len(layout.incidence);raw_ids=torch.arange(raw_count,device=features.active.device)
    if config.get('compact_neural_relations',False):
        from .neural_relations import active_layout
        layout,raw_ids=active_layout(layout,features.active)
        features=NS(**{k:(v[:,raw_ids] if k in RELATION_FIELDS else v) for k,v in vars(features).items()})
    record=dict(schema=SCHEMA,provenance=provenance,dt=float(dt),scene=snapshot_scene(scene,layout),motion=snapshot_motion(scene,seed),features=cpu(vars(features)),
                raw_relation_count=raw_count,raw_relation_ids=cpu(raw_ids),
                seed=pack_state(seed),start=pack_state(start),target=pack_state(target))
    if getattr(scene,'capture_incremental_joint_carrier',False):
        from .contact_port_supervision import capture
        record['contact_ports']=cpu(capture(scene,start,target,response=getattr(scene,'capture_port_response',False)))
    packet=(kwargs.get('contact') or {}).get('direct_drive_packet')
    if packet is not None:
        from .joint_drive_readout import coordinates
        position,rate,_=coordinates(scene,target,start.history['joint_angle_prev'],packet['plan'])
        impulse=dt*(packet['stiffness']*(packet['target']-position)
                     +packet['damping']*(packet['target_rate']-rate)+packet['effort'])
        if not all(bool(torch.isfinite(value).all()) for value in (position,rate,impulse,packet['features'])):
            raise ValueError('Nonfinite native joint supervision')
        record['joint_drive']={'inputs':cpu(packet),'native_position':cpu(position),
                               'native_rate':cpu(rate),'native_drive_impulse_proxy':cpu(impulse)}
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


def capture_prefix(model,advance,target,provenance,*,stage_inputs=None):
    """Stop before the network and optionally retain the input to analytic A1."""
    response=model.direct_response;original=response.forward;captured=[]
    stages=[]
    def observe(warm,target_x,target_q):
        values=dict(warm=pack_state(warm),inertial_x=cpu(target_x),inertial_q=cpu(target_q),
                    exogenous=cpu(stage_inputs))
        if any(not bool(torch.isfinite(value).all()) for value in (
                *values['warm'].values(),values['inertial_x'],values['inertial_q'],*values['exogenous'].values())):
            raise ValueError('Nonfinite analytic seed-stage label')
        stages.append(values)
    def capture(backbone,scene,seed,start,dt,**kwargs):
        frame=cache_frame(backbone,scene,seed,start,dt,target,provenance,kwargs,model.config)
        if stage_inputs is not None:
            if len(stages)!=1:raise RuntimeError('Exactly one pre-A1 stage required per target')
            frame['analytic_seed_stages']=stages[0]
        captured.append(frame)
        raise CapturedPrefix()
    if stage_inputs is not None:
        if hasattr(model,'_seed_stage_observer'):raise ValueError('Analytic seed-stage observer is already active')
        if model.config.get('analytic_predictor_rounds')!=1:raise ValueError('Paired stages require one analytic predictor round')
        model._seed_stage_observer=observe
    response.forward=capture
    try:
        try:advance()
        except CapturedPrefix:pass
        else:raise RuntimeError('The native sample did not reach its A1/direct-response boundary')
    finally:
        response.forward=original
        if stage_inputs is not None:del model._seed_stage_observer
    if len(captured)!=1:raise RuntimeError('Exactly one physical prefix per cached transition required')
    return captured[0]


def frame_group_key(frame):
    s=frame['scene']
    # Exact teacher timestamps can differ by a few ulps after subtraction.
    # Retain each actual h in the record; co-batch only within 1 ps.
    gravity=s['values']['gravity']
    # Exporters use [3], [1,3], or per-node [N,3] gravity. Retain per-node
    # values/shape while making the discrete grouping key fully hashable.
    return (s['metadata']['contract'],frame.get('seed_stage'),s['length'],round(frame['dt'],12),
            tuple(gravity.shape[:-1]) if gravity.numel()!=3 else (),tuple(gravity.reshape(-1).tolist()))


def pack_graphs(frames,device='cpu',*,bucketed=False):
    """Offset topology/partition IDs so frames can never attend to each other."""
    if not frames:raise ValueError('Nonempty cache batch required')
    if len({frame_group_key(f) for f in frames})!=1:raise ValueError('Readout batch must share contract, seed stage, scale, gravity and dt')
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
    scene.cached_seed_stage=frames[0].get('seed_stage')
    scene.inertial_response_features=scene.cached_seed_stage=='inertial'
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
    if batch.scene.cached_seed_stage is None:
        batch.scene.inertial_response_features=model.config.get('direct_inertial_prediction',False)
    return model.direct_response.encode_features(model.protected_response.hierarchy,batch.scene,batch.features)


def predict(model,batch,*,latent=None,history=None,readout_contact=None,final_latent=None,contact_rollout=None):
    response=model.direct_response;response.temporal_input=history or {}
    stage=batch.scene.cached_seed_stage
    batch.scene.inertial_response_features=(stage=='inertial' if stage is not None else
                                            model.config.get('direct_inertial_prediction',False))
    batch.scene.inertial_coupled_readout=batch.scene.inertial_response_features and model.config.get('inertial_coupled_readout',False)
    batch.drive_loss=[]
    batch.volumetric_proposal_loss = None
    try:
        delta=response(model.protected_response.hierarchy,batch.scene,batch.seed,batch.start,batch.frames[0]['dt'],
            prepared_features=batch.features,prepared_latent=latent,prepared_final_latent=final_latent,geometric_plans=batch.plans,apply_contact=False,
            contact=readout_contact)
        pieces=[];joint_parts=[]
        for i,motion in enumerate(batch.motions):
            first,last=batch.offsets[i:i+2]
            sc=NS(mass=batch.scene.mass[first:last],body_com=batch.scene.body_com[first:last],dof=batch.scene.dof[first:last])
            seed=State(*(getattr(batch.seed,k)[:,first:last] for k in ('x','q','v','omega')))
            x,q=move_proposal(sc,seed,delta[:,first:last],motion)
            drive=batch.frames[i].get('joint_drive')
            if drive is not None and hasattr(response,'joint_drive'):
                from .joint_drive_readout import apply
                from .multirate_objective import robust
                drive=device_values(drive,x.device)
                packet=drive['inputs'];plan=packet['plan'];dt=batch.frames[i]['dt']
                coordinate,rate,impulse=response.joint_drive(packet,response.last_latent[:,first:last],dt)
                carrier=None
                if packet.get('incremental_carrier',False):
                    incoming=State(*(getattr(batch.start,k)[:,first:last] for k in ('x','q','v','omega')))
                    carrier=(apply(plan,packet['position'],incoming),incoming)
                predicted=apply(plan,coordinate,State(x,q,seed.v,seed.omega),carrier=carrier)
                x,q=predicted.x,predicted.q
                bodies=plan['owners'][:,1]
                begin=batch.start.x[:,first:last][:,bodies];rotation=batch.start.q[:,first:last][:,bodies]
                actual=torch.cat(((x[:,bodies]-begin)/dt,
                    so3.log(so3.multiply(q[:,bodies],so3.conjugate(rotation)))/dt),-1)
                joint_parts.append((first+bodies,actual))
                mask=plan['driven'];speed=packet['speed'][mask]
                dx=robust(coordinate[:,mask]-drive['native_position'][:,mask],.1*dt*speed)
                dv=robust(rate[:,mask]-drive['native_rate'][:,mask],.1*speed)
                scale=(dt*(dt*packet['stiffness'][mask]+packet['damping'][mask])*.1*speed).clamp_min(1e-5)
                di=robust(impulse[:,mask]-drive['native_drive_impulse_proxy'][:,mask],scale)
                batch.drive_loss.append((dx.mean(),dv.mean(),di.mean()))
            pieces.append((x,q))
        x=torch.cat([p[0] for p in pieces],1);q=torch.cat([p[1] for p in pieces],1)
        base=response.last_seed_velocity
        if base is None:raise ValueError('Cached endpoint supervision requires independent A1 endpoint velocity')
        old=torch.cat((batch.seed.v,batch.seed.omega),-1)
        velocity=torch.where(batch.scene.dof[None].bool(),base+response.last_velocity,old)
        for ids,actual in joint_parts:
            velocity=velocity.index_copy(1,ids,actual)
        port_head=getattr(response,'contact_port_readout',None)
        if port_head is not None:
            positions=[];rates=[]
            for i,(first,last) in enumerate(zip(batch.offsets,batch.offsets[1:])):
                sl=slice(first,last)
                frame=batch.frames[i]
                packet=frame.get('contact_ports') or {}
                px,pv=x[:,sl],velocity[:,sl,:3]
                packet=(device_values({key:value[packet['causal']] for key,value in packet.items()},x.device)
                        if packet and bool(packet['causal'].any()) else {})
                if packet or contact_rollout is not None:
                    incoming=State(*(getattr(batch.start,k)[:,sl] for k in ('x','q','v','omega')))
                    candidate=State(px,q[:,sl],pv,velocity[:,sl,3:])
                    latent_slice=response.last_latent[:,sl]
                    if contact_rollout is not None:
                        contact_rollout[id(frame)]=(incoming.detach(),candidate.detach(),latent_slice.detach(),packet)
                if packet:
                    shift,rate=port_head(incoming,candidate,latent_slice,batch.scene.movable[sl],packet,frame['dt'])
                    px,pv=px+shift,pv+rate
                positions.append(px);rates.append(pv)
            x=torch.cat(positions,1)
            velocity=torch.cat((torch.cat(rates,1),velocity[...,3:]),-1)
        predicted = State(x,q,velocity[...,:3],velocity[...,3:])
        if getattr(response, 'volumetric', None) is not None and batch.scene.inertial_coupled_readout:
            from .volumetric_response import bound_deformation, material_groups
            plan = material_groups(batch.scene)
            if plan is not None:
                predicted, velocity, _, batch.volumetric_proposal_loss = bound_deformation(
                    batch.scene, batch.start, predicted, velocity, plan, supervise=True)
                predicted = State(predicted.x, predicted.q, velocity[...,:3], velocity[...,3:])
        return predicted,delta,response.last_velocity
    finally:response.temporal_input={};response.temporal_pending=None


def recovery_volume_loss(predicted,batch):
    from .multirate_objective import robust
    values=[]
    for offset,frame in zip(batch.offsets,batch.frames):
        if frame['provenance'].get('source')!='recovery':continue
        material=frame['scene']['values']
        tets=material['tets'].to(predicted.x.device)+offset
        inverse=material['tet_Dm'].to(predicted.x)

        def gradient(value):
            points=value[:,tets]
            return (points[:,:,1:]-points[:,:,:1]).transpose(-1,-2)@inverse

        def volume_rate(position,velocity):
            a,b,c=position.unbind(-1)
            cofactor=torch.stack((torch.linalg.cross(b,c),torch.linalg.cross(c,a),torch.linalg.cross(a,b)),-1)
            return (cofactor*velocity).sum((-1,-2))

        own=gradient(predicted.x)
        target=gradient(batch.target.x)
        initial=torch.linalg.det(gradient(batch.start.x))
        # Emphasize the elements that actually entered this native recovery
        # interval compressed. The target remains the signed VBD response.
        weights=(1.-initial).clamp(0.,.8)+.05
        weights=weights/weights.sum()
        volume=robust(torch.linalg.det(own)-torch.linalg.det(target),.04)
        own_rate=volume_rate(own,gradient(predicted.v))
        native_rate=volume_rate(target,gradient(batch.target.v))
        rate=robust((own_rate-native_rate)*frame['dt'],.04)
        values.append(torch.stack(((weights*volume).sum(),(weights*rate).sum())))
    return torch.stack(values).mean(0) if values else None


def _driven_links(batch):
    scene = batch.scene
    driven_links = torch.zeros(scene.n, dtype=torch.bool, device=scene.device)
    for offset, frame in zip(batch.offsets, batch.frames):
        drive = frame.get('joint_drive')
        if drive is not None:
            links = drive['inputs']['plan']['owners'][:, 1].to(scene.device) + offset
            driven_links[links] = True
    return driven_links


def rigid_relative_motion_loss(predicted, batch, *, grasp, include_pair_yaw=False, include_pair_tilt=False):
    """Match native relative poses and rates at active rigid contact pairs."""
    from .multirate_objective import robust

    scene = batch.scene
    relations = scene.layout.relation_kind == 7
    pairs = scene.layout.incidence[relations, :2]
    if not len(pairs):
        return None
    valid = (pairs >= 0).all(-1) & scene.movable[pairs.clamp_min(0)].all(-1)
    driven = _driven_links(batch)[pairs.clamp_min(0)]
    valid = valid & ((driven.sum(-1) == 1) if grasp else ~driven.any(-1))
    pairs = pairs[valid]
    if not len(pairs):
        return None
    if grasp:
        pairs = torch.where(driven[valid, :1], pairs, pairs.flip(-1))
    else:
        pairs = pairs.sort(dim=-1).values
    pairs, inverse = torch.unique(pairs, dim=0, return_inverse=True)
    active = batch.features.active[:, relations][:, valid].to(predicted.x)
    weights = active.new_zeros(len(active), len(pairs)).scatter_reduce(
        1, inverse[None].expand_as(active), active, reduce='amax')
    driver, payload = pairs.unbind(-1)

    def relative(state):
        orientation = so3.conjugate(state.q[:, driver])
        offset = state.x[:, payload] - state.x[:, driver]
        rate = state.v[:, payload] - state.v[:, driver] - torch.linalg.cross(state.omega[:, driver], offset)
        spin = state.omega[:, payload] - state.omega[:, driver]
        return (so3.rotate(orientation, offset), so3.rotate(orientation, rate),
                so3.multiply(orientation, state.q[:, payload]), so3.rotate(orientation, spin))

    x, v, q, omega = relative(predicted)
    ref_x, ref_v, ref_q, ref_omega = relative(batch.target)
    angle = so3.log(so3.multiply(q, so3.conjugate(ref_q)))
    errors = (robust(x - ref_x, .001), robust(v - ref_v, .035),
              robust(angle, .04), robust(omega - ref_omega, .4))
    if include_pair_yaw or include_pair_tilt:
        gravity = scene.gravity.reshape(-1, 3).expand(scene.n, 3)
        up = torch.nn.functional.normalize(-gravity[pairs], dim=-1)
        world_error = so3.log(so3.multiply(predicted.q[:, pairs], so3.conjugate(batch.target.q[:, pairs])))
        spin_error = predicted.omega[:, pairs] - batch.target.omega[:, pairs]
    if include_pair_yaw:
        # Pair-relative orientation alone cannot observe a shared rotation.
        errors += (robust((world_error * up).sum(-1), .04),
                   robust((spin_error * up).sum(-1), .4))
    if include_pair_tilt:
        # Tipping toward the next body is measured around the axis
        # perpendicular to gravity and to the incoming pair direction.
        offset = batch.start.x[:, payload] - batch.start.x[:, driver]
        axes = torch.linalg.cross(up[None].expand_as(world_error), offset[:, :, None].expand_as(world_error))
        direction = torch.nn.functional.normalize(axes, dim=-1)
        tilt = (world_error * direction).sum(-1)
        tilt_rate = (spin_error * direction).sum(-1)
        errors += (robust(tilt + .05 * tilt_rate, .04), robust(tilt_rate, .4))
    return torch.stack([(error.mean(-1) * weights).sum() / weights.sum().clamp_min(1.) for error in errors])


def rigid_grasp_motion_loss(predicted, batch):
    return rigid_relative_motion_loss(predicted, batch, grasp=True)


def rigid_shell_motion_loss(predicted, batch):
    """Match free rigid-body transport, tilt and rates near shell contacts."""
    from .multirate_objective import robust

    scene = batch.scene
    surface = scene.layout.relation_kind == 8
    rows = scene.layout.incidence[surface]
    owner = rows[:, 0].clamp_min(0)
    material = rows[:, 1:]
    shell = ((scene.kind[material.clamp_min(0)] == 1) & (material >= 0)).any(-1)
    selected = (rows[:, 0] >= 0) & shell & scene.body[owner] & scene.movable[owner] & ~_driven_links(batch)[owner]
    if not bool(selected.any()):
        return None
    bodies, inverse = torch.unique(owner[selected], return_inverse=True)
    active = batch.features.active[:, surface][:, selected].to(predicted.x)
    weights = active.new_zeros((len(active), len(bodies))).scatter_reduce(
        1, inverse[None].expand_as(active), active, reduce='amax')
    target = batch.target
    angle = so3.log(so3.multiply(predicted.q[:, bodies], so3.conjugate(target.q[:, bodies])))
    errors = (robust(predicted.x[:, bodies] - target.x[:, bodies], .0005),
              robust(predicted.v[:, bodies] - target.v[:, bodies], .025),
              robust(angle, .017),
              robust(predicted.omega[:, bodies] - target.omega[:, bodies], .20))
    return torch.stack([(error.mean(-1) * weights).sum() / weights.sum().clamp_min(1.) for error in errors])


def loss(model,batch,*,latent=None,history=None,self_clearance_weight=0.,final_latent=None,surface_dynamics_weight=0.,contact_rollout=None):
    from .direct_objective import DirectObjective
    from .multirate_objective import robust
    predicted,delta,velocity=predict(model,batch,latent=latent,history=history,final_latent=final_latent,
                                    contact_rollout=contact_rollout)
    # Cached pre-contact proposal supervision, not a fresh collision merit.
    objective=DirectObjective(batch.scene,volume_worst_weight=1.)
    value,terms,metrics=objective(predicted,batch.target,{})
    if batch.volumetric_proposal_loss is not None:
        terms['volumetric_proposal_deficit'] = batch.volumetric_proposal_loss
        value = value + .25 * batch.volumetric_proposal_loss
    rotating=batch.scene.body&batch.scene.movable
    if bool(rotating.any()) and 'angular_velocity' not in terms:
        value=value+.25*robust(predicted.omega[:,rotating]-batch.target.omega[:,rotating],.5).mean()
    consistency=objective.temporal_consistency(predicted,batch.target,batch.start,batch.start,batch.frames[0]['dt'])
    value=value+model.config.get('direct_temporal_consistency_weight',.25)*consistency
    terms['endpoint_quadrature_defect']=consistency
    angular_weight=model.config.get('material_angular_supervision_weight',0.)
    if angular_weight:
        transport,momentum=objective.material_angular_motion(predicted,batch.target,batch.start,batch.frames[0]['dt'])
        terms.update(material_angular_transport=transport,material_angular_momentum=momentum)
        value=value+angular_weight*(transport+momentum)
    contact_weight=model.config.get('moving_contact_supervision_weight',0.)
    if contact_weight:
        position,speed=objective.moving_contact_motion(predicted,batch.target,batch.features.active)
        terms.update(moving_contact_relative_position=position,moving_contact_relative_velocity=speed)
        value=value+contact_weight*(position+speed)
    rigid_grasp_weight = model.config.get('rigid_grasp_supervision_weight', 0.)
    rigid_grasp = rigid_grasp_motion_loss(predicted,batch) if rigid_grasp_weight else None
    if rigid_grasp is not None:
        position, speed, rotation, spin = rigid_grasp.unbind()
        terms.update(rigid_grasp_relative_position=position, rigid_grasp_relative_velocity=speed,
                     rigid_grasp_relative_rotation=rotation, rigid_grasp_relative_spin=spin)
        value = value + rigid_grasp_weight * (position + .5 * speed + .5 * rotation + .25 * spin)
    rigid_pair_weight = model.config.get('rigid_pair_supervision_weight', 0.)
    rigid_pair_yaw_weight = model.config.get('rigid_pair_yaw_supervision_weight', 0.)
    rigid_pair_tilt_weight = model.config.get('rigid_pair_tilt_supervision_weight', 0.)
    rigid_pair = (rigid_relative_motion_loss(predicted, batch, grasp=False,
                                           include_pair_yaw=bool(rigid_pair_yaw_weight),
                                           include_pair_tilt=bool(rigid_pair_tilt_weight))
                  if rigid_pair_weight or rigid_pair_yaw_weight or rigid_pair_tilt_weight else None)
    if rigid_pair is not None:
        if rigid_pair_weight:
            position, speed, rotation, spin = rigid_pair[:4].unbind()
            terms.update(rigid_pair_relative_position=position, rigid_pair_relative_velocity=speed,
                         rigid_pair_relative_rotation=rotation, rigid_pair_relative_spin=spin)
            value = value + rigid_pair_weight * (position + .5 * speed + .5 * rotation + .5 * spin)
        if rigid_pair_yaw_weight:
            yaw, yaw_rate = rigid_pair[4:6].unbind()
            terms.update(rigid_pair_yaw=yaw, rigid_pair_yaw_rate=yaw_rate)
            value = value + rigid_pair_yaw_weight * (yaw + .5 * yaw_rate)
        if rigid_pair_tilt_weight:
            tilt, tilt_rate = rigid_pair[-2:].unbind()
            terms.update(rigid_pair_tilt=tilt, rigid_pair_tilt_rate=tilt_rate)
            value = value + rigid_pair_tilt_weight * (tilt + .5 * tilt_rate)
    rigid_shell_weight = model.config.get('rigid_shell_supervision_weight', 0.)
    rigid_shell = rigid_shell_motion_loss(predicted, batch) if rigid_shell_weight else None
    if rigid_shell is not None:
        position, speed, rotation, spin = rigid_shell.unbind()
        terms.update(rigid_shell_position=position, rigid_shell_velocity=speed,
                     rigid_shell_rotation=rotation, rigid_shell_spin=spin)
        value = value + rigid_shell_weight * (position + .5 * speed + .5 * rotation + .25 * spin)
    recovery_weight=model.config.get('recovery_volume_supervision_weight',0.)
    recovery=recovery_volume_loss(predicted,batch) if recovery_weight else None
    if recovery is not None:
        volume,rate=recovery.unbind()
        terms.update(recovery_volume_ratio=volume,recovery_volume_rate=rate)
        value=value+recovery_weight*(volume+.25*rate)
    port_weight=model.config.get('contact_port_supervision_weight',0.)
    if port_weight:
        from .contact_port_supervision import loss as contact_port_loss
        ports=contact_port_loss(predicted,batch)
        if ports is not None:
            gap,slip=ports.unbind()
            terms.update(contact_port_gap=gap,contact_port_slip=slip)
            value=value+port_weight*(gap+slip)
    response_weight=model.config.get('contact_port_response_weight',0.)
    if response_weight:
        from .contact_port_supervision import response_loss
        correction=response_loss(predicted,batch)
        if correction is not None:
            gap,transport,slip=correction.unbind()
            terms.update(contact_response_gap=gap,contact_response_transport=transport,contact_response_slip=slip)
            value=value+response_weight*(gap+transport+.5*slip)
    if batch.drive_loss:
        joint_terms=torch.stack([torch.stack(row) for row in batch.drive_loss]).mean(0)
        for name,term in zip(('driven_joint_position','driven_joint_rate','drive_impulse_proxy'),joint_terms):
            terms[name]=term
        value=value+.35*joint_terms[0]+.20*joint_terms[1]+.05*joint_terms[2]
    auxiliary=model.config.get('inertial_analytic_target_weight',0.)
    if auxiliary:
        x,q=(torch.cat([f['analytic_seed_target'][k] for f in batch.frames],1).to(predicted.x) for k in ('x','q'))
        errors=[robust(predicted.x[:,ids]-x[:,ids],.02*length).mean() for ids,length in objective.groups]
        errors.extend(robust(so3.log(so3.multiply(predicted.q[:,ids],so3.conjugate(q[:,ids]))),.1).mean()
                      for ids,_ in objective.rotating)
        terms['auxiliary_a1_pose_training_only']=torch.stack(errors).mean()
        if torch.is_grad_enabled():
            value=value+auxiliary*terms['auxiliary_a1_pose_training_only']
    if surface_dynamics_weight:
        dynamics,dynamics_terms=objective.surface_dynamics(predicted,batch.target,batch.start,batch.frames[0]['dt'],
            relative_membrane_rate=True)
        value=value+surface_dynamics_weight*dynamics
        terms.update(dynamics_terms)
    surface_increment_weight = model.config.get('cached_surface_increment_weight', 0.)
    if surface_increment_weight:
        increment, motion_terms = objective.surface_increment(
            predicted, batch.target, batch.start, batch.frames[0]['dt'], position_floor=.000075)
        value = value + surface_increment_weight * increment
        terms.update(motion_terms)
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
    Optional contact rollout supervision reuses detached carrier increments
    and propagates only local material position and velocity errors.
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
    rollout_weight=model.config.get('contact_rollout_supervision_weight',0.)
    contact_rollout={} if rollout_weight else None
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
        value,detail=loss(model,batch,latent=current,history=history,self_clearance_weight=self_clearance_weight,
                          contact_rollout=contact_rollout)
        weight=len(members)/len(queries)
        if backward:
            gradient_weight=1/(1+value.detach()/balance) if balance else 1.
            # A typed head has no gradient on windows outside its domain.
            specialized=(model.config.get('inertial_contact_port_readout',False)
                         or model.config.get('inertial_rigid_contact_readout',False))
            if value.requires_grad or not specialized:
                (value*weight*gradient_weight).backward()
            weighted.append(value.detach()*weight)
        else:weighted.append(value*weight)
        result.append(dict(frames=len(members),nodes=batch.scene.n,loss=value.detach(),
            terms={key:value.detach() for key,value in detail['terms'].items()}))
    extra_terms={}
    if contact_rollout:
        from .contact_port_supervision import rollout_loss
        extra=rollout_loss(model.direct_response.contact_port_readout,items,contact_rollout,device)
        if extra is not None:
            motion,volume,handoff=extra.unbind()
            value=rollout_weight*(motion+volume+handoff)
            if backward and value.requires_grad:
                gradient_weight=1/(1+value.detach()/balance) if balance else 1.
                (value*gradient_weight).backward()
            weighted.append(value.detach() if backward else value)
            extra_terms=dict(contact_rollout_motion=motion.detach(),contact_rollout_volume=volume.detach(),
                             contact_handoff_volume=handoff.detach())
    return sum(weighted),dict(groups=result,supervised_frames=len(queries),
        reference_context_frames=len(all_frames),physical_steps_in_optimizer_loop=0,extra_terms=extra_terms)


def loss_breakdown(detail):
    """One small transfer for normalized raw terms, not physical acceptance."""
    names=sorted({name for group in detail['groups'] for name in group['terms']})
    values=[sum(group['terms'][name]*group['frames']/detail['supervised_frames']
                for group in detail['groups'] if name in group['terms']) for name in names]
    extras=detail.get('extra_terms',{})
    names.extend(extras)
    values.extend(extras.values())
    return dict(zip(names,torch.stack(values).detach().cpu().tolist()))
