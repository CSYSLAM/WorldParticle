"""Sparse real-owner point ports for weighted surface and self contact.

Endpoint interpolation introduces no independent virtual-particle DOF.
"""
import torch

from . import math3d as so3
from .mixed_metric import MetricTerm
from .response_operator import skew


class PointPorts:
    """Two contact points mapped to at most four real physical owners.

    owners: [rows, slots], -1 for padding; weights: [rows, 2, slots].
    A rigid endpoint is one real body-local point. A material endpoint is
    a nonnegative affine combination of particle positions. Geometry and
    barycentric weights are frozen by default. Particle self-contact may
    explicitly retain derivatives of the current closest-point weights;
    its positive metric uses a separate frozen port set.
    """
    def __init__(self, owners, weights, rigid, local_points, body_mask, *,
                 differentiable_weights=False, surface_layout=False):
        if type(differentiable_weights) is not bool:
            raise ValueError('Differentiable weights require explicit particle-only ports')
        if owners.dtype != torch.long or owners.ndim != 2 or not 1 <= owners.shape[1] <= 4:
            raise ValueError('One to four integer physical owner slots required')
        rows, slots = owners.shape
        if weights.shape != (rows, 2, slots) or weights.dtype not in (torch.float32, torch.float64):
            raise ValueError('Two affine endpoint weight vectors required')
        if rigid.shape != (rows, 2) or rigid.dtype != torch.bool:
            raise ValueError('Explicit rigid endpoint types required')
        if local_points.shape != (rows, 2, 3) or not local_points.is_floating_point():
            raise ValueError('Body-local point coordinates required')
        if body_mask.ndim != 1 or body_mask.dtype != torch.bool or not len(body_mask):
            raise ValueError('Physical node ownership mask required')
        if any(value.device != owners.device for value in (weights, rigid, local_points, body_mask)):
            raise ValueError('Port arrays must share a device')
        if surface_layout and slots != 4:
            raise ValueError('A surface witness needs a rigid owner and three material slots')
        total = weights.double().sum(-1, keepdim=True)
        tolerance = max(1e-12, 8*torch.finfo(weights.dtype).eps)
        # Clamp for the ownership query only. The original index is checked
        # independently before any physical state can use it.
        ids = owners.clamp(0, len(body_mask)-1)
        if (owners.is_cuda and slots == 4 and rows >= 4096 and not torch.is_grad_enabled()
                and weights.dtype == local_points.dtype == torch.float64
                and all(value.is_contiguous() for value in (owners, weights, rigid, local_points, body_mask))):
            from .particle_port_gpu import inspect_four_slot_ports

            checks = inspect_four_slot_ports(owners, weights, total, rigid, local_points, body_mask,
                                             surface=surface_layout)
        else:
            active = weights > 0
            same = (owners[:, :, None] == owners[:, None, :]) & (owners[:, :, None] >= 0)
            bad_layout = ((~rigid[:, 0] | rigid[:, 1] | (weights[:, 0, 0] != 1.)
                           | (weights[:, 0, 1:] != 0.).any(-1) | (weights[:, 1, 0] != 0.)).any()
                          if surface_layout else owners.new_zeros((), dtype=torch.bool))
            checks = torch.stack((
                ((owners < -1) | (owners >= len(body_mask))).any(),
                ~(torch.isfinite(weights).all() & torch.isfinite(local_points).all()),
                (weights < 0).any() | ((total-1).abs() > tolerance).any(),
                ((owners[:, None] < 0) & (weights != 0)).any(),
                (active & (body_mask[ids][:, None] != rigid[..., None])).any(),
                (rigid & (active.sum(-1) != 1)).any(),
                bad_layout,
                rigid.any(),
                torch.tril(same, diagonal=-1).any(),
            )).tolist()
        has_rigid, has_repeated_owners = checks[-2:]
        if differentiable_weights and has_rigid:
            raise ValueError('Differentiable weights require explicit particle-only ports')
        errors = (
            'Contact owner is outside the physical scene',
            'Nonfinite contact port data',
            'Nonnegative endpoint weights must sum to one',
            'Padding cannot carry a contact weight',
            'A port cannot mix body and material ownership',
            'A rigid point has exactly one physical body',
            'A surface witness needs its body in the first slot',
        )
        for failed, message in zip(checks, errors):
            if failed:
                raise ValueError(message)
        self.owners = owners.detach().clone()
        self.ids = ids
        # Native barycentric weights are FP32. Restore affine partition in
        # FP64 within their representation error, so common translation and
        # reciprocal forces do not inherit a sum-of-weights drift.
        affine=weights.double()/total
        self.weights = affine.clone() if differentiable_weights else affine.detach().clone()
        self.rigid = rigid.detach().clone()
        self.has_rigid = has_rigid
        self.local_points = local_points.detach().clone()
        self.body_mask = body_mask.detach().clone()
        self.node_count = len(body_mask)
        self.has_repeated_owners = has_repeated_owners
        self.surface_layout = surface_layout

    def _validate_state(self, state, body_com):
        if not torch.compiler.is_compiling() and state.x.is_cuda and torch.cuda.is_current_stream_capturing(): return
        from .inference_kinematics import memoize
        return memoize('port_state_validation',self,(state.x,state.q,body_com,self.body_mask),(),
                       lambda:self._validate_state_uncached(state,body_com))

    def _validate_state_uncached(self, state, body_com):
        batch = len(state.x)
        if state.x.shape != (batch, self.node_count, 3) or state.q.shape != (batch, self.node_count, 4):
            raise ValueError('Physical state shape does not match ports')
        if body_com.shape != (self.node_count, 3):
            raise ValueError('COM offsets must use physical owner indexing')
        args = (state.x, state.q, body_com, self.body_mask)
        if getattr(self,'compiled_response_kernels',False) and not torch.is_grad_enabled() and state.x.is_cuda:
            from .compiled_contact import evaluate as compiled
            validity = compiled(_state_validity_tensor, *args)
        else:
            validity = _state_validity_tensor(*args)
        finite, orientation = validity.tolist()
        if not finite:
            raise ValueError('Nonfinite physical port state')
        if not orientation:
            raise ValueError('Degenerate body orientation')

    def geometry(self, state, body_com, *, jacobian=True, point_chunk_rows=65536):
        from .inference_kinematics import memoize
        return memoize('port_geometry',self,
            (state.x,state.q,body_com,self.ids,self.weights,self.local_points,self.rigid,self.body_mask),
            (jacobian,point_chunk_rows),lambda:self._geometry_uncached(state,body_com,
                jacobian=jacobian,point_chunk_rows=point_chunk_rows))

    def _geometry_uncached(self, state, body_com, *, jacobian=True, point_chunk_rows=65536):
        if point_chunk_rows is not None and (type(point_chunk_rows) is not int or point_chunk_rows<=0):
            raise ValueError('Positive point chunk size or explicit unchunked reference required')
        self._validate_state(state, body_com)
        return self._geometry_tensor(state,body_com,jacobian=jacobian,point_chunk_rows=point_chunk_rows)

    def _geometry_tensor(self, state, body_com, *, jacobian=True, point_chunk_rows=65536):
        """Pure arithmetic after the caller has validated this state/COM."""
        batch = len(state.x); rows, slots = self.owners.shape
        weights = self.weights.to(state.x)
        surface = (self.surface_layout and not torch.is_grad_enabled()
                   and state.x.dtype == state.q.dtype == body_com.dtype)
        particle_only = not self.has_rigid and state.q.dtype==state.x.dtype==body_com.dtype
        if surface:
            point, lever = self._surface_points(state, body_com)
        elif particle_only:
            # Particle ports have exactly zero angular columns. Keep the
            # previous zero-gradient connection to q/COM (and hence Adam's
            # zero-vs-None behavior) without repeating rotations per port.
            if (getattr(self, 'fused_particle_points', False)
                    and not jacobian and not torch.is_grad_enabled() and state.x.is_cuda
                    and state.x.dtype == torch.float64 and slots == 4 and rows >= 2048
                    and state.x.stride(-1) == 1):
                from .particle_port_gpu import particle_points
                return particle_points(state.x, self.ids, weights), None
            zero=state.q[:,0,0]*0+body_com[0,0]*0
            if not jacobian and not torch.is_grad_enabled() and point_chunk_rows is not None and rows>point_chunk_rows:
                # Merit/path checks need endpoint values, not a full broadcast
                # [batch,rows,2,slots,3] temporary. Preserve the exact original
                # row arithmetic, evaluating every row into the final buffer.
                # Gradient-enabled and Jacobian paths retain the old graph.
                point=state.x.new_empty(batch,rows,2,3)
                for first in range(0,rows,point_chunk_rows):
                    last=min(first+point_chunk_rows,rows)
                    point[:,first:last]=((state.x[:,self.ids[first:last]][:,:,None]+zero[:,None,None,None,None])*weights[None,first:last,...,None]).sum(-2)
            else:
                point=((state.x[:,self.ids][:,:,None]+zero[:,None,None,None,None])*weights[None,...,None]).sum(-2)
        else:
            q = so3.normalize(state.q[:, self.ids])[:, :, None].expand(-1, -1, 2, -1, -1)
            offset = self.local_points.to(state.x)[:, :, None] - body_com[self.ids][:, None]
            lever = so3.rotate(q, offset[None].expand(batch, -1, -1, -1, -1))
            lever = lever * self.rigid[None, :, :, None, None]
            point = ((state.x[:, self.ids][:, :, None] + lever) * weights[None, ..., None]).sum(-2)
        if not jacobian:return point,None
        identity = torch.eye(3, device=state.x.device, dtype=state.x.dtype)
        translation = weights[None, ..., None, None] * identity
        translation = translation.expand(batch, rows, 2, slots, 3, 3)
        if particle_only or surface:
            rotation = torch.zeros_like(translation)
            if surface:
                rotation[:, :, 0, 0] = -skew(lever)
        else:
            rotation = -skew(lever) * weights[None, ..., None, None]
        return point, torch.cat((translation, rotation), -1)

    def _surface_points(self, state, body_com):
        from .inference_kinematics import memoize

        return memoize('surface_port_points', self,
                       (state.x, state.q, body_com, self.ids, self.weights, self.local_points),
                       (getattr(self, 'fused_surface_points_cpu', False),
                        getattr(self, 'fused_surface_points_gpu', False)),
                       lambda: self._surface_points_uncached(state, body_com))

    def _surface_points_uncached(self, state, body_com):
        drivers = self.ids[:, 0]
        rotation = so3.normalize(state.q[:, drivers])
        fused = (getattr(self, 'fused_surface_points_cpu', False) if state.x.device.type == 'cpu'
                 else getattr(self, 'fused_surface_points_gpu', False) and state.x.is_cuda and not torch.is_grad_enabled())
        if (fused and state.x.dtype == torch.float64 and self.local_points.dtype == torch.float64
                and self.weights.dtype == torch.float64 and len(drivers)):
            from .rigid_geometry_cpu import surface_points
            return surface_points(state.x, rotation, body_com, self)
        offset = self.local_points[:, 0].to(state.x) - body_com[drivers]
        lever = so3.rotate(rotation, offset[None])
        rigid_point = state.x[:, drivers] + lever
        weights = self.weights.to(state.x)
        material_point = (state.x[:, self.ids] * weights[None, :, 1, :, None]).sum(-2)
        return torch.stack((rigid_point, material_point), 2), lever

    def relative_normal_jacobian(self, state, body_com, normal):
        """Project particle port derivatives without the two full 3x6 arrays.

        Distinct particle owners have scalar translation weights and exactly
        zero angular columns. Rigid or repeated owners keep the original
        contraction, including its coalescing and floating point order.
        """
        if normal.shape != (len(self.owners), 3) or normal.dtype != state.x.dtype or normal.device != state.x.device:
            raise ValueError('Normal rows must match the physical state dtype and device')
        if not bool(torch.isfinite(normal).all()):
            raise ValueError('Finite contact normals required')
        if self.has_rigid or self.has_repeated_owners or not state.q.dtype == state.x.dtype == body_com.dtype:
            jacobian = self.geometry(state, body_com)[1]
            return torch.einsum('ri,brsij->brsj', normal, self.relative_jacobian(jacobian))
        self._validate_state(state, body_com)
        weights = self.weights.to(state.x)
        translation = (weights[:, 1]-weights[:, 0])[..., None]*normal[:, None]
        row = torch.cat((translation, torch.zeros_like(translation)), -1)
        return row[None].expand(len(state.x), -1, -1, -1)

    def relative_jacobian(self, jacobian, *, rows=None):
        relative = jacobian[:, :, 1] - jacobian[:, :, 0]
        # Native nondegenerate contact features normally have distinct real
        # owners. Their padded columns are already exactly zero. Avoid a
        # second dense row tensor and an identity coalescing contraction.
        if not self.has_repeated_owners:return relative
        # Coalesce repeated physical owners before diagonal compliance or
        # metric construction. Opposite endpoint weights can cancel exactly.
        owners=self.owners if rows is None else self.owners[rows]
        same = (owners[:, :, None] == owners[:, None, :]) & (owners[:, :, None] >= 0)
        first = ~torch.tril(same, diagonal=-1).any(-1) & (owners >= 0)
        combined = torch.einsum('rst,brtci->brsci', same.to(relative.dtype), relative)
        return combined * first[None, :, :, None, None]

    def owner_wrenches(self, jacobian, covectors):
        if jacobian is not None:
            return torch.einsum('brpsci,brpc->brsi', jacobian, covectors)
        if self.has_rigid or covectors.shape[1:] != (len(self.owners), 2, 3):
            raise ValueError('Factorized pullback requires complete particle port covectors')
        force = torch.einsum('rps,brpc->brsc', self.weights.to(covectors), covectors)
        return torch.cat((force, torch.zeros_like(force)), -1)

    def point_velocity(self, jacobian, velocity, *, rows=None):
        if velocity.shape[1:] != (self.node_count, 6):
            raise ValueError('Complete physical six-DOF velocities required')
        if rows is not None:
            if rows.ndim!=1 or rows.dtype!=torch.long or rows.device!=self.owners.device or bool(((rows<0)|(rows>=len(self.owners))).any()):
                raise ValueError('Matched contact row indices required')
            ids=self.ids[rows]
            if jacobian is not None:jacobian=jacobian[:,rows]
        else:ids=self.ids
        if jacobian is not None:
            return torch.einsum('brpsci,brsi->brpc', jacobian, velocity[:, ids])
        if self.has_rigid:
            raise ValueError('Rigid port velocity requires its full Jacobian')
        weights=self.weights if rows is None else self.weights[rows]
        return torch.einsum('rps,brsc->brpc', weights.to(velocity), velocity[:, ids, :3])

    def pullback(self, jacobian, covectors, *, rows=None):
        if jacobian is None:
            weights = self.weights if rows is None else self.weights[rows]
            ids = self.ids if rows is None else self.ids[rows]
            if self.has_rigid or covectors.shape[1:] != (len(weights), 2, 3):
                raise ValueError('Factorized pullback requires matching particle port covectors')
            # Particle ports have translation only. Accumulate three channels
            # first, then append the nodal zero rotations, rather than creating
            # a six-channel array for every candidate owner.
            force=torch.einsum('rps,brpc->brsc',weights.to(covectors),covectors)
            result=force.new_zeros(len(force),self.node_count,3)
            result=result.index_add(1,ids.flatten(),force.flatten(1,2))
            return torch.cat((result,torch.zeros_like(result)),-1)
        if rows is not None:
            raise ValueError('Selected pullback requires particle-only port factors')
        pair = self.owner_wrenches(jacobian, covectors)
        result = pair.new_zeros(len(pair), self.node_count, 6)
        return result.index_add(1, self.ids.flatten(), pair.flatten(1, 2))

    def metric_term(self, jacobian, port_metric, *, compact=False):
        if jacobian is None and (not compact or self.has_rigid or self.has_repeated_owners):
            raise ValueError('Factorized metric requires compact distinct particle ports')
        shape = (len(port_metric), len(self.owners), 3, 3) if jacobian is None else (*jacobian.shape[:2], 3, 3)
        if port_metric.shape != shape or not bool(torch.isfinite(port_metric).all()):
            raise ValueError('A finite 3x3 relative-point metric is required')
        scale = port_metric.abs().amax((-1, -2)).clamp_min(1.)
        if bool(((port_metric-port_metric.transpose(-1, -2)).abs().amax((-1, -2)) > 1e-12*scale).any()):
            raise ValueError('Point metric must be symmetric')
        symmetric=(port_metric+port_metric.transpose(-1, -2))/2
        selected=None;topology_key=None;ids=self.ids
        if compact:
            if port_metric.requires_grad:raise ValueError('Compaction requires a frozen contact metric')
            selected=torch.where((symmetric!=0).any((-1,-2)).any(0))[0]
            cache=getattr(self,'_metric_selection_cache',None)
            if cache is None or not torch.equal(cache[0],selected):
                cache=(selected.detach().clone(),object(),self.ids[selected])
                self._metric_selection_cache=cache
            selected,topology_key,ids=cache
            symmetric=symmetric[:,selected];scale=scale[:,selected]
            if jacobian is not None:jacobian=jacobian[:,selected]
        differentiable = port_metric.requires_grad
        # Keep the exact zero spectrum and canonical basis for inactive
        # rows without asking the CUDA eigensolver to decompose them.
        flat=symmetric.detach().reshape(-1,3,3);active=torch.where((flat!=0).any(-1).any(-1))[0]
        eigen=flat.new_zeros(len(flat),3)
        frame=torch.eye(3,device=flat.device,dtype=flat.dtype).expand(len(flat),3,3)
        if len(active):
            values,vectors=so3.eigh_zero_safe(flat[active])
            eigen=eigen.index_copy(0,active,values);frame=frame.index_copy(0,active,vectors)
        eigen=eigen.reshape(*symmetric.shape[:-2],3);frame=frame.reshape(symmetric.shape)
        if bool((eigen < -1e-12*scale[..., None]).any()):
            raise ValueError('Point metric must be positive semidefinite')
        if jacobian is None:
            weights = self.weights[selected].to(port_metric)
            translation = (weights[:, 1]-weights[:, 0])[..., None, None]*torch.eye(3,device=port_metric.device,dtype=port_metric.dtype)
            relative = torch.cat((translation, torch.zeros_like(translation)), -1)[None].expand(len(port_metric), -1, -1, -1, -1)
        else:
            relative = self.relative_jacobian(jacobian,rows=selected)
        if differentiable:
            # J^T W J depends on the full metric. A symmetric square root
            # avoids differentiating arbitrary eigenvectors in a repeated
            # tangential eigenspace.
            root = _PointMetricSquareRoot.apply(symmetric, eigen, frame)
            rows = torch.einsum('brca,brsai->brcsi', root, relative)
            return MetricTerm(ids, rows, torch.ones_like(eigen), topology_key)
        rows = torch.einsum('brac,brsai->brcsi', frame, relative)
        return MetricTerm(ids, rows, eigen.clamp_min(0),topology_key)

    def normal_compliance(self, jacobian, normal, inverse_blocks):
        row = torch.einsum('brc,brsci->brsi', normal, self.relative_jacobian(jacobian))
        return torch.einsum('brsi,brsij,brsj->br', row, inverse_blocks[:, self.ids], row)


class _PointMetricSquareRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, _metric, eigen, frame):
        values = eigen.clamp_min(0).sqrt()
        ctx.save_for_backward(values, frame)
        return (frame * values[..., None, :]) @ frame.transpose(-1, -2)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        values, frame = ctx.saved_tensors
        # Differentiate S^2 = W by solving S dS + dS S = dW. Zero/zero
        # pairs lie in the inactive nullspace and take a zero derivative.
        rotated = frame.transpose(-1, -2) @ ((gradient + gradient.transpose(-1, -2)) * .5) @ frame
        sums = values[..., :, None] + values[..., None, :]
        active = sums > 0
        solution = torch.where(active, rotated, 0.) / torch.where(active, sums, 1.)
        return frame @ solution @ frame.transpose(-1, -2), None, None


def _state_validity_tensor(x,q,body_com,body_mask):
    finite=torch.isfinite(x).all()&torch.isfinite(q).all()&torch.isfinite(body_com).all()
    orientation=~((q.norm(dim=-1)<1e-12)&body_mask[None]).any()
    return torch.stack((finite,orientation))
