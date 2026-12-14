"""Owned collision snapshots and COM geometry; no dynamics-solver imports."""
from dataclasses import dataclass, field
from typing import NamedTuple
import torch
from . import math3d as so3
from .native_array import native_tensor


class CollisionSnapshotHeader(NamedTuple):
    rigid_count: int
    generation: int
    matching: str
    match_generation: int
    overflow: bool
    soft_count: int | None


def snapshot_header(contacts, wp, *, include_soft=False):
    matching = getattr(contacts, 'contact_matching_mode', 'disabled')
    counters = [wp.to_torch(contacts.rigid_contact_count)[0], wp.to_torch(contacts.contact_generation)[0]]
    for name in ('_reduction_overflow', '_soft_contact_source_overflow'):
        value = getattr(contacts, name, None)
        if value is not None:
            counters.append(wp.to_torch(value).any())
    if matching != 'disabled':
        counters.append(native_tensor(wp, contacts.rigid_contact_match_generation)[0])
    if include_soft:
        counters.append(wp.to_torch(contacts.soft_contact_count)[0])
    count, generation, *flags = torch.stack(counters).tolist()
    soft_count = flags.pop() if include_soft else None
    match_generation = flags.pop() if matching != 'disabled' else -1
    return CollisionSnapshotHeader(count, generation, matching, match_generation, any(flags), soft_count)


def supports_collision_replay(pipeline, model):
    # Keep the native host-side rescale guard for unit-scale texture SDFs.
    unit_scale_sdf = getattr(pipeline, '_shape_unit_scale_sdf', None)
    return model.device.is_cuda and unit_scale_sdf is not None and not len(unit_scale_sdf)


def replay_collision(oracle):
    if not oracle.capture_collision or not oracle.queries:
        oracle.pipeline.collide(oracle.query_state, oracle.contacts)
        return
    if oracle.collision_graph is None:
        # One eager query loads the kernels. Capture needs a non-default
        # stream, while replay uses the same stream as the inputs and snapshot.
        wp = oracle.wp
        stream = wp.Stream(oracle.query_model.device)
        with wp.ScopedStream(stream):
            with wp.ScopedCapture(stream=stream) as capture:
                oracle.pipeline.collide(oracle.query_state, oracle.contacts)
        oracle.collision_graph = capture.graph
    oracle.wp.capture_launch(oracle.collision_graph)


@dataclass
class RigidContacts:
    owners:torch.Tensor
    shapes:torch.Tensor
    points:torch.Tensor
    offsets:torch.Tensor
    normal:torch.Tensor
    margins:torch.Tensor
    surface_velocity:torch.Tensor
    material:torch.Tensor
    damping:torch.Tensor
    mu:torch.Tensor
    physical_margin:torch.Tensor
    source_slots:torch.Tensor
    point_ids:torch.Tensor
    generation:int
    source_count:int
    capacity:int
    # Optional history metadata must not occupy positional arguments before
    # required row fields added by derived packets such as MixedContacts.
    matching_mode:str=field(default='disabled',kw_only=True)
    match_index:torch.Tensor|None=field(default=None,kw_only=True)
    match_generation:int=field(default=-1,kw_only=True)
    stream_id:int=field(default=0,kw_only=True)

    @classmethod
    def snapshot(cls,model,contacts,wp,*,dtype=torch.float64,header=None):
        count,generation,matching,match_generation,overflow,_ = (
            snapshot_header(contacts,wp) if header is None else header)
        capacity=len(contacts.rigid_contact_shape0)
        if count<0 or count>capacity:raise ValueError(f'Rigid collision overflow: {count}/{capacity}')
        if overflow:raise ValueError('Collision reduction/source overflow')
        if not count:
            device = native_tensor(wp, contacts.rigid_contact_shape0).device

            def empty(*shape, field_dtype=dtype):
                return torch.empty((0, *shape), device=device, dtype=field_dtype)

            return cls(
                owners=empty(2, field_dtype=torch.long), shapes=empty(2, field_dtype=torch.long),
                points=empty(2, 3), offsets=empty(2, 3), normal=empty(3), margins=empty(2),
                surface_velocity=empty(3), material=empty(), damping=empty(), mu=empty(),
                physical_margin=empty(), source_slots=empty(field_dtype=torch.long),
                point_ids=empty(field_dtype=torch.long), generation=generation, source_count=0, capacity=capacity,
                matching_mode=matching, match_index=None if matching == 'disabled' else empty(field_dtype=torch.long),
                match_generation=match_generation, stream_id=id(contacts))
        pair=torch.stack((native_tensor(wp,contacts.rigid_contact_shape0)[:count],native_tensor(wp,contacts.rigid_contact_shape1)[:count]),-1).long()
        present=(pair>=0).all(-1)
        def take(name,destination_dtype=dtype):
            return native_tensor(wp,getattr(contacts,name))[:count].to(dtype=destination_dtype,copy=True)
        # Use safe gather indices while computing all validation flags on
        # the device. Only occupied rows participate in ownership checks.
        if model.shape_count:
            safe=pair.clamp(0,model.shape_count-1)
            owner=native_tensor(wp,model.shape_body).long()[safe]
            material_table = torch.stack((
                native_tensor(wp, model.shape_material_ke),
                native_tensor(wp, model.shape_material_kd),
                native_tensor(wp, model.shape_material_mu),
                native_tensor(wp, model.shape_margin),
            ), -1)
            stiffness, damping, friction, margin = material_table[safe].to(dtype).unbind(-1)
        else:
            owner=pair.new_full(pair.shape,-1)
            stiffness = damping = friction = margin = torch.zeros_like(pair, dtype=dtype)
        geometry = torch.stack((
            native_tensor(wp, contacts.rigid_contact_point0)[:count],
            native_tensor(wp, contacts.rigid_contact_point1)[:count],
            native_tensor(wp, contacts.rigid_contact_offset0)[:count],
            native_tensor(wp, contacts.rigid_contact_offset1)[:count],
            native_tensor(wp, contacts.rigid_contact_normal)[:count],
        ), 1).to(dtype)
        valid_points = torch.isfinite(geometry).all(dim=(1, 2))
        normal = geometry[:, 4].contiguous()
        valid_normals=(normal.square().sum(-1)-1).abs()<1e-5
        ke = stiffness.mean(-1)
        kd = damping.mean(-1)
        mu = friction.prod(-1).sqrt()
        valid_material=torch.stack([torch.isfinite(value)&(value>=0) for value in (ke,kd,mu)]).all(0)
        invalid,complete,bad_owner,valid_points,valid_normals,valid_material=torch.stack((
            ((pair>=model.shape_count)|(pair < -1)).any(), present.all(),
            (((owner < -1)|(owner>model.body_count)).any(-1)&present).any(),
            (valid_points|~present).all(), (valid_normals|~present).all(), (valid_material|~present).all(),
        )).tolist()
        if invalid:raise ValueError('Invalid collision shape index')
        if bad_owner:raise ValueError('Invalid collision body owner')
        if not valid_points:raise ValueError('Nonfinite collision geometry')
        if not valid_normals:raise ValueError('Invalid collision normal')
        if not valid_material:raise ValueError('Invalid contact materials')
        margins = torch.stack((
            native_tensor(wp, contacts.rigid_contact_margin0)[:count],
            native_tensor(wp, contacts.rigid_contact_margin1)[:count],
        ), -1).to(dtype)
        gap = margin.sum(-1)
        velocity=take('rigid_contact_surface_velocity') if contacts.rigid_contact_surface_velocity is not None else torch.zeros_like(normal)
        point_ids=take('rigid_contact_point_id',torch.long)
        match_index=take('rigid_contact_match_index',torch.long) if matching!='disabled' else None
        if complete:
            slots=torch.arange(count,device=pair.device)
        else:
            slots=torch.where(present)[0]
            pair,owner,normal,ke,kd,mu,margins,gap,velocity,point_ids = (
                value[slots] for value in (pair,owner,normal,ke,kd,mu,margins,gap,velocity,point_ids))
            geometry = geometry[slots]
            if match_index is not None:match_index=match_index[slots]
        owner=torch.where(owner<0,model.body_count,owner)
        # Source normals are float32. Re-establish unit length after promotion
        # so a parallel displacement cannot create spurious tangential C0.
        normal=normal/normal.norm(dim=-1,keepdim=True)
        return cls(owner,pair,geometry[:, :2].contiguous(),geometry[:, 2:4].contiguous(),normal,
            margins,velocity,ke,kd,mu,gap,slots,point_ids,
            generation,count,capacity,
            matching_mode=matching,match_index=match_index,match_generation=match_generation,stream_id=id(contacts))

    def geometry(self,scene,state):
        from .inference_kinematics import memoize
        return memoize('rigid_geometry',self,
            (state.x,state.q,scene.body_com,self.owners,self.points,self.offsets,self.normal,self.margins),(),
            lambda:self._geometry_uncached(scene,state))

    def _geometry_uncached(self,scene,state):
        metadata = getattr(scene, 'metadata', {})
        if ((metadata.get('articulated_pose_cpu_kernel', False) or metadata.get('rigid_witness_cpu_kernel', False))
                and not torch.is_grad_enabled()
                and state.x.device.type == 'cpu' and state.x.dtype == torch.float64
                and len(state.x) and len(self.owners)):
            from .rigid_geometry_cpu import evaluate
            return evaluate(state, scene.body_com, self)
        if (not torch.is_grad_enabled() and state.x.is_cuda and state.x.dtype == torch.float64 and len(state.x) and len(self.owners)):
            from .rigid_repair_warp import evaluate_geometry_cuda, warp_repair_enabled
            if warp_repair_enabled():
                return evaluate_geometry_cuda(state, scene.body_com, self)
        q = state.q[:, self.owners]
        if torch.is_grad_enabled():
            origin = state.x - so3.rotate(state.q, scene.body_com)
            x = origin[:, self.owners]
        else:
            x = state.x[:, self.owners] - so3.rotate(q, scene.body_com[self.owners])
        skeleton=x+so3.rotate(q,self.points)
        surface=x+so3.rotate(q,self.points+self.offsets)
        depth=self.margins.sum(-1)[None]-((skeleton[:,:,1]-skeleton[:,:,0])*self.normal).sum(-1)
        return x,q,skeleton,surface,depth


def largest_tangent_eigenvalue(delassus, normal):
    """Largest eigenvalue of a positive operator restricted to the tangent plane."""
    axis = torch.eye(3, device=normal.device, dtype=normal.dtype)[normal.abs().argmin(-1)]
    first = torch.linalg.cross(normal, axis)
    first = first / first.norm(dim=-1, keepdim=True)
    second = torch.linalg.cross(normal, first)
    u = (delassus @ first[..., None])[..., 0]
    v = (delassus @ second[..., None])[..., 0]
    a = (first * u).sum(-1)
    b = (second * u).sum(-1)
    d = (second * v).sum(-1)
    return .5 * ((a + d) + torch.hypot(a - d, 2 * b))


def supports(scene,start,contacts,dt):
    """Inertial supports, with explicit optional structural conditioning."""
    ids=contacts.owners;q=start.q[:,ids];n=contacts.normal[None,:,None].expand(len(start.x),-1,2,-1)
    inverse=scene.inverse_inertia[ids];mobile=scene.movable[ids]
    structural=bool(getattr(scene,'contact_structural_support',False))
    if structural:inverse=torch.where(mobile[...,None,None],inverse,0.)
    inv_mass=torch.where(mobile,scene.mass[ids].clamp_min(1e-30).reciprocal(),0.)
    normal_local=so3.rotate(so3.conjugate(q),n)
    lever=contacts.points-scene.body_com[ids]
    cross=torch.linalg.cross(lever[None],normal_local)
    w=inv_mass[None]+(cross*(inverse[None]@cross[...,None])[...,0]).sum(-1)
    total=w.sum(-1)
    rho_n=torch.where((contacts.material[None]>0)&(total>0),1/(dt**2*total.clamp_min(1e-30)),0.)
    tangent_head=getattr(scene,'rigid_tangent_readout',None)
    if tangent_head is not None and not torch.is_grad_enabled():
        from .rigid_tangent_readout import tangent_inputs
        surface_lever=contacts.points+contacts.offsets-scene.body_com[ids]
        features,mass,trace=tangent_inputs(inverse,inv_mass,surface_lever,normal_local)
        maximum=mass+trace*tangent_head(features).to(trace)
    else:
        rotation=so3.matrix(q);world_inverse=rotation@inverse[None]@rotation.transpose(-1,-2)
        r=so3.rotate(q,contacts.points+contacts.offsets-scene.body_com[ids])
        from .response_operator import skew
        cross_r=skew(r)
        eye=torch.eye(3,device=r.device,dtype=r.dtype)
        delassus=(inv_mass[None,:,:,None,None]*eye-cross_r@world_inverse@cross_r).sum(2)
        nn=contacts.normal
        if (scene.metadata.get('closed_form_rigid_tangent_support',False) or torch.cuda.is_current_stream_capturing()) and not torch.is_grad_enabled():
            maximum=largest_tangent_eigenvalue(delassus,nn)
        else:
            projector=eye-nn[:,:,None]*nn[:,None,:]
            tangent=projector[None]@delassus@projector[None]
            maximum=torch.linalg.eigvalsh(tangent)[...,-1]
    rho_t=torch.where(maximum>0,1/(dt**2*maximum.clamp_min(1e-30)),0.)
    if structural:
        from .contact_conditioning import conditioned_supports
        return conditioned_supports(scene,contacts,w,rho_t,dt)
    return rho_n,rho_t
