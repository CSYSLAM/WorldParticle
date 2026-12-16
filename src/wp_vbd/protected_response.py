"""Protected Galerkin space and a shared invariant learned factor response.

Physical columns are orthogonalized in a sparse positive energy embedding.
The neural branch changes only the complementary local inverse through
S (I + Z T Z^T)^2 S^T. T=0 gives an exact physical initialization with a
nonzero gate gradient. No global dynamics matrix or convergence loop exists.
"""
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
import torch
from torch import nn
from . import math3d as so3
from .rod_rows import rotate_pinned
from .response_operator import skew


def metric_terms(scene, metric):
    if hasattr(metric, 'terms'):
        return metric.terms
    return [SimpleNamespace(ids=scene.joints, jacobian=metric.jacobian, weight=metric.weights)]


def metric_action(metric, value):
    # Both interfaces expose the same sparse operator; rod accepts vectors.
    if hasattr(metric, 'terms'):
        return metric(value[..., None])[..., 0] if value.ndim == 3 else metric(value)
    if value.ndim == 3:
        return metric(value)
    return torch.stack([metric(value[..., i]) for i in range(value.shape[-1])], -1)


@dataclass
class ComponentTopology:
    ids: torch.Tensor
    blocks: list
    terms: list
    diagonal_exact: bool = True


def topology(scene, metric, blocks):
    """Freeze index maps during eager warmup; never copy CUDA data in capture."""
    terms = metric_terms(scene, metric)
    if (getattr(scene,'compiled_response_kernels',False) and getattr(scene,'response_topology_cache',True)
            and not torch.is_grad_enabled()):
        from .response_topology import build
        return build(scene,terms,blocks)
    signature = (tuple((tuple(p.ids.shape), z.shape[-1]) for p, z, *_ in blocks),
                 tuple(tuple(t.ids.shape) for t in terms),
                 tuple(getattr(t,'topology_key',None) for t in terms))
    cache = getattr(scene, '_protected_topology', None)
    if cache is not None and cache[0] == signature:
        return cache[1]
    dev = scene.device
    rep_mask = torch.zeros(scene.n, dtype=torch.bool, device=dev)
    for t in terms:
        ids_t = t.ids
        if ids_t.ndim == 2 and ids_t.shape[0] > 0 and ids_t.shape[1] > 1:
            k = ids_t.shape[1]
            for c1 in range(k):
                col1 = ids_t[:, c1]
                for c2 in range(c1 + 1, k):
                    dup = col1 == ids_t[:, c2]
                    rep_mask.scatter_(0, col1, rep_mask.gather(0, col1) | dup)
    groups = []
    lookup = torch.empty(scene.n, dtype=torch.long, device=dev)
    for entities in scene.interaction_entities:
        lookup.fill_(-1)
        lookup[entities] = torch.arange(entities.numel(), dtype=torch.long, device=dev)
        selected = []
        for index, (p, *_) in enumerate(blocks):
            b_slots = lookup[p.ids]
            if b_slots.numel() == 0 or bool((b_slots >= 0).all()):
                selected.append((index, b_slots))
        mapped = []
        for index, t in enumerate(terms):
            ids_t = t.ids
            if ids_t.shape[0] == 0:
                continue
            slots = lookup[ids_t]
            mask = slots >= 0
            hit = mask.any(dim=-1) if slots.ndim > 1 else mask
            retained = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            if retained.numel():
                mapped.append((index, retained, slots[retained].clamp_min(0), mask[retained]))
        diag_exact = not bool(rep_mask[entities].any())
        groups.append(ComponentTopology(entities, selected, mapped, diag_exact))
    scene._protected_topology = signature, groups
    return groups

class ProtectedCoarse:
    """Q Q^T with Q^T H Q=I on retained physical directions.

    Two fixed modified Gram--Schmidt passes use scalar normalizations. The
    total retained component space is explicit (up to 12 in this prototype),
    rather than pretending the union of small overlapping blocks is a projector.
    Redundant columns are masked; there is no enlarged dense reduced solve.
    The legacy policy freezes H and Q. Residual iterations can differentiate
    the retained columns and the metric on their current rank branch.
    """
    def __init__(self, scene, metric, blocks, *, maximum_columns=12, rank_relative=1e-12,
                 exact_rigid_singletons=False, differentiable=False):
        self.scene, self.metric = scene, metric
        self.compiled=bool(getattr(scene,'compiled_response_kernels',False)) and not torch.is_grad_enabled() and metric.local.is_cuda
        self.topology = topology(scene, metric, blocks)
        self.groups = []
        self.ranks = []
        batch = len(metric.local)
        self.valid = torch.ones(batch, device=scene.device, dtype=torch.bool)
        terms = metric_terms(scene, metric)
        self.singleton_group_mask=[];self.singleton_ids=None;self.all_mobile_singletons=False
        if exact_rigid_singletons and scene.metadata.get('contract') not in ('rigid_contact_primal_dual_v21','rigid_joint_contact_finite_v26'):raise ValueError('Exact singleton factorization requires a six-DOF rigid contract')
        with nullcontext() if differentiable else torch.no_grad():
            local = metric.local.double()
            ghost = torch.diag_embed((~scene.dof).double())[None]
            root, info = torch.linalg.cholesky_ex(local + ghost, check_errors=False)
            self.valid &= (info == 0).all(-1) & torch.isfinite(root).flatten(1).all(-1)
            if exact_rigid_singletons:
                for term in terms:
                    self.valid&=torch.isfinite(term.weight).flatten(1).all(-1)&(term.weight>=0).flatten(1).all(-1)&torch.isfinite(term.jacobian).flatten(1).all(-1)
                diagonal=metric.diagonal.double()+ghost
                diagonal_root,diagonal_info=torch.linalg.cholesky_ex(diagonal,check_errors=False)
                identity=torch.eye(6,device=scene.device,dtype=torch.float64).expand_as(diagonal_root)
                singleton_q=torch.linalg.solve_triangular(diagonal_root.transpose(-1,-2),identity,upper=True)
                self.valid&=(diagonal_info==0).all(-1)&torch.isfinite(singleton_q).flatten(1).all(-1)
            singleton_ids=[]
            for group in self.topology:
                exact=exact_rigid_singletons and group.diagonal_exact and len(group.ids)==1 and len(group.blocks)==1 and blocks[group.blocks[0][0]][1].shape[-1]==6
                self.singleton_group_mask.append(exact)
                if not group.blocks:
                    self.groups.append((group.ids, local.new_zeros(batch, len(group.ids), 6, 0)))
                    self.ranks.append(torch.zeros(batch, device=scene.device, dtype=torch.long))
                    continue
                if exact:
                    self.groups.append((group.ids,singleton_q[:,group.ids]))
                    self.ranks.append(torch.full((batch,),6,device=scene.device,dtype=torch.long))
                    singleton_ids.append(group.ids)
                    continue
                raw = []
                for index, mapped in group.blocks:
                    z = blocks[index][1].double()
                    raw.append(z.new_zeros(batch, len(group.ids), 6, z.shape[-1]).index_copy(1, mapped, z))
                z = torch.cat(raw, -1) * scene.dof[group.ids][None, :, :, None]
                if z.shape[-1] > maximum_columns:
                    raise ValueError(f'Protected component has {z.shape[-1]} columns, budget {maximum_columns}')
                embedding = [(root[:, group.ids].transpose(-1, -2) @ z).flatten(1, 2)]
                for index, rows, ids, valid in group.terms:
                    term = terms[index]
                    jacobian = term.jacobian[:, rows].double() * valid[None, :, None, :, None]
                    image = torch.einsum('brcsi,brsip->brcp', jacobian, z[:, ids])
                    weight = term.weight[:, rows].double()
                    self.valid &= torch.isfinite(weight).flatten(1).all(-1) & (weight >= 0).flatten(1).all(-1)
                    if differentiable and torch.is_grad_enabled():
                        positive = weight > 0
                        root_weight = torch.where(positive, torch.where(positive, weight, 1.).sqrt(), 0.)
                    else:
                        root_weight = weight.clamp_min(0).sqrt()
                    embedding.append((image * root_weight[..., None]).flatten(1, 2))
                energy = torch.cat(embedding, 1)
                self.valid &= torch.isfinite(z).flatten(1).all(-1) & torch.isfinite(energy).flatten(1).all(-1)
                import os
                if self.compiled and os.environ.get("WP_VBD_SOFT_GRAPH", "1") != "1":
                    from .compiled_contact import evaluate as compiled
                    basis,rank=compiled(_orthogonalize_tensor,z,energy,rank_relative)
                else:basis,rank=_orthogonalize_tensor(z,energy,rank_relative)
                self.groups.append((group.ids,basis));self.ranks.append(rank)
            if singleton_ids:
                self.singleton_ids=torch.cat(singleton_ids);self.singleton_q=singleton_q[:,self.singleton_ids]
            self.all_mobile_singletons=exact_rigid_singletons and all(exact or not group.blocks for exact,group in zip(self.singleton_group_mask,self.topology))

    def __call__(self, value):
        args=(value,self.groups,self.singleton_ids,getattr(self,'singleton_q',None),self.singleton_group_mask)
        if self.compiled and not torch.is_grad_enabled():
            from .compiled_contact import evaluate as compiled
            return compiled(_apply_coarse_tensor,*args)
        return _apply_coarse_tensor(*args)


def _orthogonalize_tensor(z,energy,rank_relative):
    from .soft_cloth_graphs import orthogonalize_graph
    return orthogonalize_graph(z,energy,rank_relative,_orthogonalize_tensor_raw)
def _orthogonalize_tensor_raw(z,energy,rank_relative):
    """The original ordered two-pass modified Gram--Schmidt, including masks."""
    basis,images,retained=[],[],[]
    for column in range(z.shape[-1]):
        value,image=z[...,column],energy[...,column]
        original=image.square().sum(-1)
        if basis:
            q,e=torch.stack(basis,-1),torch.stack(images,-1)
            for _ in range(2):
                coefficient=torch.einsum('bdp,bd->bp',e,image)
                value=value-torch.einsum('bnip,bp->bni',q,coefficient)
                image=image-torch.einsum('bdp,bp->bd',e,coefficient)
        norm=image.square().sum(-1)
        keep=(norm>rank_relative*original)&(original>0)&torch.isfinite(norm)
        scale=torch.where(keep,torch.where(keep,norm.clamp_min(1e-300),1.).rsqrt(),0.)
        basis.append(value*scale[:,None,None]);images.append(image*scale[:,None]);retained.append(keep)
    return torch.stack(basis,-1),torch.stack(retained,-1).sum(-1)


def _apply_coarse_tensor(value,groups,singleton_ids,singleton_q,singleton_group_mask):
    vector=value.ndim==3
    source=value.double()[...,None] if vector else value.double()
    result=torch.zeros_like(source)
    if singleton_ids is not None:
        q=singleton_q
        value=q@(q.transpose(-1,-2)@source[:,singleton_ids])
        result=result.index_copy(1,singleton_ids,value)
    for index,(ids,q) in enumerate(groups):
        if singleton_group_mask[index] or not q.shape[-1]:continue
        coefficient=torch.einsum('bnip,bniq->bpq',q,source[:,ids])
        result=result.index_add(1,ids,torch.einsum('bnip,bpq->bniq',q,coefficient))
    return (result[...,0] if vector else result).to(value.dtype)


def centers(scene, state):
    position = state.x
    if scene.metadata.get('body_position_representation') == 'origin':
        position = position + rotate_pinned(state.q, scene.body_com)
    return position


class InvariantPortResponse(nn.Module):
    """One node/relation network shared by particle, cloth, body and rod.

    Scalars encode invariant geometry/physics; two nodal shape fields modulate
    translation/rotation ports. A bounded isotropic 2x2 block T (Kronecker I3)
    preserves the arbitrary world-axis gauge. Fixed nodes cannot relay incoming
    conditioning. This is a frozen-feature SPD response, not a claim about
    symmetry of the full nonlinear neural Jacobian.
    """
    def __init__(self, width=32, bound=.4):
        super().__init__()
        if not 0 < bound < 1:
            raise ValueError('Factor modulation bound must lie in (0,1)')
        self.bound = bound
        self.encoder = nn.Sequential(nn.Linear(28, width), nn.SiLU(), nn.Linear(width, width))
        self.message = nn.Sequential(nn.Linear(width + 19, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.LayerNorm(width))
        self.shape = nn.Linear(width, 2)
        self.factor = nn.Linear(width, 3)
        nn.init.zeros_(self.factor.weight)
        nn.init.zeros_(self.factor.bias)

    def stream_local_messages(self,h,row_features,active,slot_counts,positions):
        """Complete the local relation MLP in bounded checkpointed chunks."""
        from contextlib import nullcontext
        from torch.utils.checkpoint import checkpoint
        from .heterogeneous_backbone import relation_members,relation_messages
        bound=getattr(self,'relation_chunk_rows',0)
        if bound<=0:raise ValueError('Positive complete local relation chunk bound required')
        host=bool(getattr(self,'checkpoint_inputs_on_cpu',False));device=h.device
        node=h.to('cpu') if host else h
        gathered=torch.zeros_like(h);count=row_features.shape[1]
        for begin in tuple(range(0,count,bound)) or (0,):
            end=min(begin+bound,count);local=[]
            for rows,ids in positions:
                selected=(rows>=begin)&(rows<end)
                local.append((rows[selected]-begin,ids[selected]))
            def evaluate(value,features,enabled,denominator,*,slots=tuple(local)):
                value=value.to(device)
                pooled=relation_members(value,slots,features.shape[1],chunk_rows=bound)
                message=self.message(torch.cat((pooled/denominator.clamp_min(1)[None,:,None],features),-1))
                message=message*enabled[...,None]
                return relation_messages(message,slots,value.shape[1],torch.ones_like(enabled,dtype=torch.bool),chunk_rows=bound)
            storage=torch.autograd.graph.save_on_cpu(pin_memory=False) if host else nullcontext()
            with storage:
                partial=checkpoint(evaluate,node,row_features[:,begin:end].contiguous(),
                    active[:,begin:end].to(h.dtype).contiguous(),slot_counts[begin:end].to(h.dtype).contiguous(),
                    use_reentrant=False,preserve_rng_state=False)
            gathered=gathered+partial
        return gathered

    def encode(self, scene, state, physical, baseline, relation, dt):
        layout = scene.layout
        if getattr(self,'compact_relations',False):
            from .neural_relations import active_layout
            layout,selected=active_layout(layout,relation[...,27])
            relation=relation[:,selected]
        position = centers(scene, state)
        batch = len(position)
        mobile = scene.movable
        active = relation[..., 27]
        degree = position.new_zeros(batch, scene.n)
        material = position.new_zeros(batch, scene.n, 9)
        row_center = position.new_zeros(batch, len(layout.incidence), 3)
        rest = scene.rest_x
        if scene.metadata.get('body_position_representation') == 'origin':
            rest = rest + rotate_pinned(scene.rest_q, scene.body_com)
        rest_center = torch.zeros_like(row_center)
        slots = position.new_zeros(len(layout.incidence))
        for rows, ids in layout.slots:
            row_center = row_center.index_add(1, rows, position[:, ids])
            rest_center = rest_center.index_add(1, rows, rest[ids][None].expand(batch, -1, -1))
            slots = slots.index_add(0, rows, torch.ones_like(rows, dtype=position.dtype))
            degree = degree.index_add(1, ids, active[:, rows])
            material = material.index_add(1, ids, relation[:, rows, 9:18] * active[:, rows, None])
        row_center = row_center / slots.clamp_min(1)[None, :, None]
        rest_center = rest_center / slots.clamp_min(1)[None, :, None]
        geometry = []
        for points, middle in ((position, row_center), (rest[None].expand(batch, -1, -1), rest_center)):
            average = torch.zeros_like(position)
            square = position.new_zeros(batch, scene.n, 1)
            for rows, ids in layout.slots:
                arm = (middle[:, rows] - points[:, ids]) / scene.length
                average = average.index_add(1, ids, arm * active[:, rows, None])
                square = square.index_add(1, ids, arm.square().sum(-1, keepdim=True) * active[:, rows, None])
            geometry.extend((average.norm(dim=-1, keepdim=True) / degree.clamp_min(1)[..., None], square / degree.clamp_min(1)[..., None]))
        radius, mass_ratio = position.new_zeros(batch, scene.n, 1), position.new_zeros(batch, scene.n, 1)
        batched=bool(getattr(scene,'component_batch',False))
        if batched:
            from .component_batch import layout as component_layout
            groups=component_layout(scene);center=groups.centers(position)
            radius=(position-center[:,groups.labels]).norm(dim=-1,keepdim=True)/scene.length
            reference=groups.mass_total/groups.mobile_count.clamp_min(1)
            mass_ratio=torch.log1p(scene.mass/reference[groups.labels].clamp_min(1e-30))[None,:,None].expand(batch,-1,-1)
        for ids in (() if batched else scene.interaction_entities):
            mass = scene.mass[ids] * mobile[ids]
            center = (position[:, ids] * mass[None, :, None]).sum(1, keepdim=True) / mass.sum().clamp_min(1e-30)
            radius[:, ids] = (position[:, ids] - center).norm(dim=-1, keepdim=True) / scene.length
            reference = mass.sum() / mobile[ids].sum().clamp_min(1)
            mass_ratio[:, ids] = torch.log1p(scene.mass[ids] / reference.clamp_min(1e-30))[None, :, None].expand(batch,-1,-1)
        tags = torch.nn.functional.one_hot(scene.kind, 4).to(position.dtype)[None].expand(batch, -1, -1)
        trace = scene.inertia.diagonal(dim1=-2, dim2=-1).sum(-1) / (scene.mass.clamp_min(1e-30) * scene.length**2)
        features = torch.cat((tags, scene.dof.float().mean(-1)[None, :, None].expand(batch, -1, -1), mass_ratio,
            torch.log1p(trace)[None, :, None].expand(batch, -1, -1), radius,
            state.v.norm(dim=-1, keepdim=True) * dt / scene.length, state.omega.norm(dim=-1, keepdim=True) * dt,
            physical[..., :3].norm(dim=-1, keepdim=True) / scene.length, physical[..., 3:].norm(dim=-1, keepdim=True),
            baseline.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).to(position.dtype),
            baseline.square().sum((-1, -2)).sqrt()[..., None].to(position.dtype),
            material / degree.clamp_min(1)[..., None], degree.log1p()[..., None], *geometry), -1)
        features = torch.where(mobile[None, :, None], features, 0.)
        dtype = self.factor.weight.dtype
        h = self.encoder(features.to(dtype))
        initial = h
        kind = torch.nn.functional.one_hot(getattr(layout,'legacy_kind',layout.relation_kind), 7).to(dtype)[None].expand(batch, -1, -1)
        extent = row_center.new_zeros(batch, len(layout.incidence), 1)
        for rows, ids in layout.slots:
            extent = extent.index_add(1, rows, (position[:, ids] - row_center[:, rows]).norm(dim=-1, keepdim=True) / scene.length)
        extent = extent / slots.clamp_min(1)[None, :, None]
        row_features = torch.cat((relation[..., 9:18], kind, relation[..., :9].norm(dim=-1, keepdim=True), relation[..., 18:27].norm(dim=-1, keepdim=True), extent), -1).to(dtype)
        for _ in range(2):
            if getattr(self,'relation_chunk_rows',0) and self.training and torch.is_grad_enabled():
                gathered=self.stream_local_messages(h,row_features,active,slots,layout.slots)
            else:
                pooled = h.new_zeros(batch, len(layout.incidence), h.shape[-1])
                for rows, ids in layout.slots:
                    pooled = pooled.index_add(1, rows, h[:, ids])
                message = self.message(torch.cat((pooled / slots.clamp_min(1).to(dtype)[None, :, None], row_features), -1))
                message = message * active.to(dtype)[..., None]
                gathered = torch.zeros_like(h)
                for rows, ids in layout.slots:
                    gathered = gathered.index_add(1, ids, message[:, rows])
            updated = h + self.update(torch.cat((h, gathered / degree.clamp_min(1).to(dtype)[..., None]), -1))
            h = torch.where(mobile[None, :, None], updated, initial)
        return h, features

    def forward(self, scene, state, residual, whitening, baseline, relation, physical, coarse, metric, dt):
        h, _ = self.encode(scene, state, physical, baseline, relation, dt)
        position = centers(scene, state).double()
        dof = scene.dof
        w = whitening.double()
        safe_w = w + torch.diag_embed((~dof).double())[None]
        root, info = torch.linalg.cholesky_ex(baseline.double(), check_errors=False)
        valid = (info == 0).all(-1) & torch.isfinite(root).flatten(1).all(-1)
        result = -(w @ baseline.double() @ (w @ residual.double()[..., None]))[..., 0]
        for ids in scene.interaction_entities:
            mask = scene.movable[ids]
            mass = scene.mass[ids].double() * mask
            center = (position[:, ids] * mass[None, :, None]).sum(1, keepdim=True) / mass.sum().clamp_min(1e-30)
            shape = 1 + .5 * self.shape(h[:, ids]).tanh().double()
            eye = torch.eye(3, device=position.device, dtype=torch.float64)
            raw = position.new_zeros(len(position), len(ids), 6, 6)
            raw[..., :3, :3] = scene.length * shape[..., :1, None] * eye
            raw[..., :3, 3:] = -shape[..., 1:, None] * skew(position[:, ids] - center)
            raw[..., 3:, 3:] = shape[..., 1:, None] * eye
            raw = raw * dof[ids][None, :, :, None]
            full = raw.new_zeros(len(position), scene.n, 6, 6).index_copy(1, ids, raw)
            full = full - coarse(metric_action(metric, full))
            local = full[:, ids]
            transformed = torch.linalg.solve_ex(safe_w[:, ids], local, check_errors=False)
            z = torch.linalg.solve_triangular(root[:, ids], transformed.result, upper=False)
            z = z / z.square().sum((1, 2, 3), keepdim=True).clamp_min(1e-24).sqrt()
            pooled = (h[:, ids] * mask[None, :, None]).sum(1) / mask.sum().clamp_min(1)
            a, b, c = (.5 * self.bound * self.factor(pooled).tanh().double()).unbind(-1)
            two = torch.stack((torch.stack((a, b), -1), torch.stack((b, c), -1)), -2)
            t = torch.einsum('bij,uv->biujv', two, eye).reshape(len(position), 6, 6)
            s = safe_w[:, ids] @ root[:, ids]
            y = (s.transpose(-1, -2) @ residual[:, ids].double()[..., None])[..., 0]
            def modulation(value):
                coefficient = torch.einsum('bnip,bni->bp', z, value)
                return torch.einsum('bnip,bp->bni', z, (t @ coefficient[..., None])[..., 0])
            first = modulation(y)
            delta = (s @ (first + modulation(y + first))[..., None])[..., 0]
            result = result.index_add(1, ids, -delta)
            valid &= (transformed.info == 0).all(-1) & torch.isfinite(z).flatten(1).all(-1) & torch.isfinite(delta).flatten(1).all(-1)
        return result * dof, valid


def protected_update(model, scene, state, metric, raw_coarse, residual, whitening, baseline, relation, physical, dt, learned, *, return_parts=False):
    independent=bool(scene.metadata.get('independent_object_motion_modes'))
    if independent and (scene.metadata.get('contract') not in ('elastic_surface_joint_contact_v38','elastic_surface_joint_self_contact_v58') or not scene.metadata.get('joint_tree_coarse_modes')):
        raise ValueError('Independent object modes require the surface/joint tree contract')
    # The packed six-column factor cannot represent two independent objects
    # plus tree columns. Use the declared 18-column energy embedding even
    # when the surrounding sparse operations are batched by component.
    if getattr(scene,'component_batch',False) and not independent:
        from .component_batch import BatchedRigidCoarse
        coarse=BatchedRigidCoarse(scene,metric,raw_coarse.blocks,
            maximum_columns=int(model.config.get('maximum_protected_columns',12)))
    else:
        maximum=18 if scene.metadata.get('contract') in ('rod_shape_contact_com_v40','elastic_rod_surface_joint_self_contact_v222') and model.config.get('rod_gravity_material_ports',False) else 12
        if independent:maximum=18
        maximum=int(model.config.get('maximum_protected_columns',maximum))
        if not 6<=maximum<=64:raise ValueError('Bounded protected column budget required')
        coarse = ProtectedCoarse(scene, metric, raw_coarse.blocks,maximum_columns=maximum,
                                exact_rigid_singletons=bool(getattr(scene,'fast_rigid_contact',False)) and not independent)
    source = residual.double()
    coarse_r = coarse(source)
    complement = source - metric_action(metric, coarse_r)
    w = whitening.double()
    gain=1.
    if learned:
        if model.config.get('shared_constitutive_coarse'):
            local,valid,gain=model.protected_response(scene,state,complement,w,baseline,relation,physical,coarse,metric,dt,return_coarse_gain=True)
            gain=gain[...,None]
        else:
            local, valid = model.protected_response(scene, state, complement, w, baseline, relation, physical, coarse, metric, dt)
    else:
        local = -(w @ baseline.double() @ (w @ complement[..., None]))[..., 0]
        valid = torch.ones(len(source), device=source.device, dtype=torch.bool)
    protected_part = -gain*coarse_r
    complementary_part = local - coarse(metric_action(metric, local))
    shape_head=getattr(model,'elastic_shape_head',None) if learned else None
    capture_recorder=scene.metadata.get('elastic_shape_dataset_recorder')
    capture_only=shape_head is None and capture_recorder is not None
    if capture_only:shape_head=getattr(model,'elastic_shape_head',None)
    if shape_head is not None:
        multi_column=False
        multi_column_losses=[]
        supervise=getattr(model,'training',False) and torch.is_grad_enabled()
        # Freeze the residual BEFORE applying the learned ray. Taking it
        # afterwards erases the ray's work by Galerkin orthogonality.
        if supervise:
            with torch.no_grad():
                shape_target=source+metric_action(metric,complementary_part.detach())
        if capture_only and hasattr(capture_recorder,'begin_call'):capture_recorder.begin_call()
        proposed=shape_head.propose(scene,state,complement,dt,
            response_hints=(physical,local),return_details=True)
        if len(proposed)==3:
            direction,shape_details,column_directions=proposed
        else:
            direction,shape_details=proposed
            column_directions=None
        if capture_only:image=None
        else:
            direction=direction.double()
            direction=direction-coarse(metric_action(metric,direction))
            image=metric_action(metric,direction)
            multi_column=column_directions is not None and column_directions.shape[-1]>0
            if multi_column:
                # Solve one tiny coupled Galerkin system per physical
                # interaction.  Columns are local material patches; only
                # their H actions are evaluated, so no global dense inverse
                # is introduced by the learned branch.
                projected_columns=column_directions.double()
                projected_columns=projected_columns-coarse(metric_action(metric,projected_columns))
                column_images=metric_action(metric,projected_columns)
                for ids in scene.interaction_entities:
                    d=projected_columns[:,ids]
                    h=column_images[:,ids]
                    gram=torch.einsum('bnic,bnid->bcd',d,h)
                    rhs=(torch.einsum('bnic,bni->bc',d,source[:,ids].double())
                         +torch.einsum('bnic,bni->bc',h,complementary_part[:,ids].double()))
                    gram=(gram+gram.transpose(-1,-2))*.5
                    scale=gram.diagonal(dim1=-2,dim2=-1).abs().sum(-1).clamp_min(1e-30)
                    regularized=gram+torch.diag_embed(scale[:,None].expand(-1,gram.shape[-1])*1e-10)
                    coeff=torch.linalg.solve(regularized,-rhs[...,None])[...,0]
                    valid=torch.isfinite(coeff).all(-1)
                    coeff=torch.where(valid[:,None],coeff,torch.zeros_like(coeff))
                    combined=(d*coeff[:,None,None,:]).sum(-1)
                    combined_image=(h*coeff[:,None,None,:]).sum(-1)
                    complementary_part=complementary_part.index_add(1,ids,combined)
                    direction=direction.index_copy(1,ids,combined)
                    image=image.index_copy(1,ids,combined_image)
        if not capture_only and not multi_column:
            for ids in scene.interaction_entities:
                d=direction[:,ids];hd=image[:,ids]
                curvature=(d*hd).sum((1,2))
                rhs=(d*source[:,ids]).sum((1,2))
                represented=(hd*complementary_part[:,ids]).sum((1,2))
                active=(curvature>1e-24)&torch.isfinite(curvature)
                coefficient=torch.where(active,(-rhs-represented)/curvature.clamp_min(1e-24),0.)
                complementary_part=complementary_part.index_add(1,ids,d*coefficient[:,None,None])
        elif capture_only:
            from .elastic_shape_objective import projected_modal_systems
            target=(source+metric_action(metric,complementary_part)).detach()
            systems=projected_modal_systems(scene,metric,coarse,target,shape_details,joint=False)
            capture_recorder.record(shape_details,systems)
        if supervise:
            # Supervise the quantity used by the deployed scalar Galerkin
            # update. Coefficient cosine is not a physical target: a column
            # and its negative, or any rescaling, produce the same optimal
            # scalar step. Build the frozen 24-D attainable system for each
            # interaction, then measure the predicted column's scale/sign
            # invariant quadratic energy recovery.
            from .elastic_shape_objective import projected_modal_systems,ray_energy_recovery
            systems=projected_modal_systems(scene,metric,coarse,shape_target,shape_details,joint=True)
            losses=[]
            for system in systems:
                ids=scene.interaction_entities[system['component']]
                recovery,active=ray_energy_recovery(direction[:,ids],image[:,ids],
                    shape_target[:,ids],system['optimal_work'])
                if bool(active.any()):losses.append((1-recovery).masked_select(active).mean())
            losses.extend(multi_column_losses)
            if losses:
                if not hasattr(model,'_elastic_shape_supervision_terms'):
                    model._elastic_shape_supervision_terms=[]
                model._elastic_shape_supervision_terms.extend(losses)
    if scene.metadata.get('independent_object_motion_modes'):
        # A complete coarse basis leaves an exactly empty complement.
        # Forming B r - Q H B r numerically leaves signed roundoff that
        # can spuriously fail the strict descent test on a FREE singleton.
        for index,ids in enumerate(scene.interaction_entities):
            if not coarse.groups[index][1].shape[-1]:continue
            complete=coarse.ranks[index]>=scene.dof[ids].sum()
            complementary_part=complementary_part.index_copy(1,ids,
                torch.where(complete[:,None,None],0.,complementary_part[:,ids]))
    update = protected_part + complementary_part
    if model.config.get('analytic_elastic_postsolve',False):
        head=getattr(model,'shared_material_head',None)
        scoped_analytic=(head is not None and model.config.get('shared_material_analytic_other_contracts',False)
            and scene.metadata.get('contract')!='elastic_surface_joint_contact_v38')
        if learned and model.config.get('omit_final_material_correction',False):
            material_valid=torch.ones_like(valid)
            model._omitted_material_calls=getattr(model,'_omitted_material_calls',0)+1
        elif learned and head is not None and not scoped_analytic and model.config.get('shared_material_use_learned',True):
            proposal=update
            update,material_valid=head.correct(scene,state,metric,coarse,source,update,w,baseline,
                model.protected_response.last_latent,dt)
            model._shared_material_calls=getattr(model,'_shared_material_calls',0)+1
            if model.training and torch.is_grad_enabled() and model.config.get('shared_material_supervision_weight',0)>0:
                from .shared_material_correction import teacher_loss
                model._shared_material_supervision_terms.append(teacher_loss(
                    model,scene,state,metric,coarse,source,proposal,update))
        else:
            if learned and scoped_analytic:
                model._scoped_analytic_material_calls=getattr(model,'_scoped_analytic_material_calls',0)+1
            from .analytic_material_response import correct
            recorder=getattr(model,'material_correction_recorder',None) if learned else None
            observer=None if recorder is None else recorder.observer(model,scene,state,metric,coarse,source,update,w,baseline,dt)
            update,material_valid=correct(scene,state,metric,coarse,source,update,
                maximum_columns=int(model.config.get('analytic_material_maximum_columns',96)),
                maximum_nodes=int(model.config.get('analytic_material_maximum_nodes',4096)),
                blocked=bool(model.config.get('analytic_material_block_solve',False)),observer=observer)
            model._analytic_material_total_solves=getattr(model,'_analytic_material_total_solves',0)+scene._analytic_material_last_solves
        valid=valid&material_valid
    if return_parts:
        return update.to(residual.dtype), coarse_r.to(residual.dtype), coarse.valid & valid, protected_part.to(residual.dtype)
    return update.to(residual.dtype), coarse_r.to(residual.dtype), coarse.valid & valid
