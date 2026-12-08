"""Owned native mesh-feature records, evaluated at each current configuration.

This calls only Newton's geometry/ownership predicate, never a dynamics
solver. All candidate records remain available for penetration prevention.
"""
import torch
import warp as wp

from newton._src.geometry.soft_contacts_mesh import (
    _SoftContactFilterData, _make_soft_contact_filter_data, _soft_contact_force_enabled,
)

from . import math3d as so3
from .static_topology import tensor_versions


@wp.kernel
def select_mesh_forces(data: _SoftContactFilterData, enabled: wp.array[wp.int32]):
    i = wp.tid()
    enabled[i] = wp.int32(_soft_contact_force_enabled(i, data))


class MeshForceFilter:
    def __init__(self, model, contacts, count, *, source_checked=False):
        self.model = model
        self.mesh_data = contacts._soft_contact_mesh_data
        if self.mesh_data is None:
            raise ValueError('Native mesh contact topology is required')
        overflow = contacts._soft_contact_source_overflow
        if not source_checked and overflow is not None and bool(wp.to_torch(overflow).any()):
            raise ValueError('Incomplete mesh candidates: native contact source overflow')
        self.data = _make_soft_contact_filter_data(model, contacts, model.particle_q, model.body_q)
        # Native collision buffers are reusable. Freeze record provenance,
        # preserving the immutable model/topology arrays and their owner.
        self.owned = {}
        for name in ('features', 'contact_count', 'contact_shapes', 'source_overflow', 'soft_contact_indices'):
            original = getattr(self.data, name)
            if original is not None:
                if name in ('features', 'contact_shapes', 'soft_contact_indices'):
                    self.owned[name] = wp.from_torch(wp.to_torch(original)[:count].clone(), dtype=original.dtype)
                else: self.owned[name] = wp.clone(original)
                setattr(self.data, name, self.owned[name])
        self.data.contact_max = count
        self.count = count
        self.query_pose = None

    def ordering_features(self):
        """Native primitive provenance, not transient output-buffer slots."""
        return wp.to_torch(self.owned['features']).long()

    def reordered(self,index):
        """Return an independent evaluator with identically permuted records."""
        import copy
        if index.shape!=(self.count,) or index.dtype!=torch.long:
            raise ValueError('One permutation index per mesh contact required')
        result=copy.copy(self)
        result.owned=dict(self.owned)
        result.query_pose=None
        result.data=_SoftContactFilterData()
        for name in self.data._cls.vars:
            setattr(result.data,name,getattr(self.data,name))
        for name in ('features','contact_shapes','soft_contact_indices'):
            original=self.owned[name]
            ordered=wp.to_torch(original).index_select(0,index).contiguous()
            result.owned[name]=wp.from_torch(ordered,dtype=original.dtype)
            setattr(result.data,name,result.owned[name])
        return result

    def cache_query_pose(self, state, body_com, native):
        sources = (state.x, state.q, body_com)
        versions = tensor_versions(sources)
        if self.count and versions is not None:
            # The local jaw query already converted this exact configuration
            # to native FP32. Freeze the selected rows before buffer reuse.
            self.query_pose = sources, versions, self._launch(native.particle_q, native.body_q)

    def __call__(self, state, body_com):
        if len(state.x) != 1:
            raise ValueError('Native mesh filtering requires a single physical scene')
        # Warp's NumPy bridge cannot convert a zero-length CPU allocation.
        # No candidates means an empty selection, on the physical device.
        if self.count == 0:
            return torch.empty((1, 0), dtype=torch.bool, device=state.x.device)
        from .inference_kinematics import memoize

        if self.query_pose is not None:
            sources, versions, eligible = self.query_pose
            requested = (state.x, state.q, body_com)
            if all(a is b for a, b in zip(sources, requested, strict=True)) and tensor_versions(requested) == versions:
                return eligible
        # A contact snapshot owns its feature records. Many physical rows
        # evaluate the same snapshot and pose before accepting a proposal.
        return memoize('surface_mesh_force_eligibility', self, (state.x, state.q, body_com), (),
                       lambda: self._evaluate(state, body_com))

    def _evaluate(self, state, body_com):
        n, b = self.model.particle_count, self.model.body_count
        # Native collision geometry is FP32. Conversions stay on the same
        # device as the shared physical state and never transport via CPU.
        particle = state.x[0, :n].detach().float().contiguous()
        rotation = state.q[0, n:n+b]
        origin = state.x[0, n:n+b]-so3.rotate(rotation, body_com[n:n+b])
        pose = torch.cat((origin, rotation), -1).detach().float().contiguous()
        return self._launch(wp.from_torch(particle, dtype=wp.vec3), wp.from_torch(pose, dtype=wp.transform))

    def _launch(self, particle, pose):
        self.data.particle_q = particle
        self.data.body_q = pose
        result = wp.empty(self.count, dtype=wp.int32, device=self.model.device)
        wp.launch(select_mesh_forces, dim=self.count, inputs=[self.data, result], device=self.model.device)
        return wp.to_torch(result).bool()[None]
