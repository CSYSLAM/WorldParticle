"""DOF/hyperedge topology shared by all physical backends.

Build outside CUDA capture after potential-contact generation. A packed batch
owns disjoint node ranges. Static world nodes never connect dynamic systems.
This module represents relations; it does not supply their physical laws.
"""
from dataclasses import dataclass
from itertools import repeat
from types import SimpleNamespace

import numpy as np
import torch


@dataclass(frozen=True)
class HeterogeneousTopology:
    n: int
    kind: torch.Tensor
    movable: torch.Tensor
    object_id: torch.Tensor
    batch_id: torch.Tensor
    interaction_id: torch.Tensor
    layout: object
    potential_active: torch.Tensor
    topology_generation: int
    interaction_labels: tuple[int, ...]

    def validate_active(self, active):
        """Call before replay; a new pair requires a new potential graph."""
        if active.shape[-1]!=len(self.potential_active):raise ValueError('Relation capacity changed')
        if bool((active.bool()&~self.potential_active).any()):
            raise ValueError('An active relation is outside the declared potential graph')


def interaction_labels(mobile, batches, rows, potential, *, structural_prefix=0, structural_labels=None):
    parent = list(range(len(mobile))) if structural_labels is None else list(structural_labels)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i

    def merge(active_rows, active_mask):
        for row, enabled in zip(active_rows, active_mask):
            if not enabled:
                continue
            members = [owner for owner in row if owner >= 0]
            if not members:
                raise ValueError('A potential relation has no DOF participants')
            if batches is not None and any(batches[owner] != batches[members[0]] for owner in members[1:]):
                raise ValueError('Cross-batch physical relation')
            ids = [owner for owner in members if mobile[owner]]
            if not ids:
                continue
            representative = root(ids[0])
            for owner in ids[1:]:
                if parent[owner] != representative:
                    parent[root(owner)] = representative

    if structural_labels is not None and len(rows) - structural_prefix < 256:
        suffix = rows[structural_prefix:]
        merge(suffix.tolist() if isinstance(suffix, np.ndarray) else suffix, potential[structural_prefix:])
    elif batches is None and structural_prefix and len(rows) - structural_prefix >= 256:
        rows = np.asarray(rows)
        potential = np.asarray(potential, dtype=bool)
        if structural_labels is None:
            merge(rows[:structural_prefix].tolist(), potential[:structural_prefix].tolist())
        suffix = rows[structural_prefix:]
        enabled = potential[structural_prefix:]
        present = suffix >= 0
        if (enabled & ~present.any(axis=1)).any():
            raise ValueError('A potential relation has no DOF participants')
        ids = suffix.clip(min=0)
        movable = present & np.asarray(mobile, dtype=bool)[ids]
        labels = np.fromiter((root(i) for i in range(len(mobile))), dtype=np.int64)[ids]
        low = np.where(movable, labels, len(mobile)).min(axis=1)
        high = np.where(movable, labels, -1).max(axis=1)
        # Relations internal to one already-connected structural component
        # cannot change a representative. Keep inter-component relations
        # in the same order as the unfiltered union.
        merge(suffix[enabled & (low < high)].tolist(), repeat(True))
    else:
        merge(rows.tolist() if isinstance(rows, np.ndarray) else rows, potential)
    return tuple(root(i) for i in range(len(mobile)))


def static_component_labels(scene):
    """Reuse representatives from the fully enabled structural prefix."""
    from .static_topology import tensor_versions

    tensors = (scene.movable, scene.structural_incidence)
    version = tensor_versions(tensors)
    if version is None:
        return None
    cached = getattr(scene, '_static_component_labels', None)
    if cached is None or cached[0] != version:
        movable, rows = tensors
        labels = interaction_labels(movable.tolist(), None, rows.tolist(), repeat(True))
        cached = scene._static_component_labels = (version, labels, tensors)
    return cached[1]


def build_topology(kind,movable,object_id,incidence,relation_kind,*,batch_id=None,potential_active=None,generation=0,
                   make_slots=True,fused_host=False,structural_prefix=0,structural_labels=None):
    n=len(kind);device=kind.device
    single_batch = batch_id is None
    if batch_id is None:batch_id=torch.zeros(n,device=device,dtype=torch.long)
    if potential_active is None:potential_active=torch.ones(len(incidence),device=device,dtype=torch.bool)
    if kind.shape!=(n,) or movable.shape!=(n,) or object_id.shape!=(n,) or batch_id.shape!=(n,):raise ValueError('Invalid node topology shapes')
    if incidence.ndim!=2 or incidence.shape[1]<1 or relation_kind.shape!=(len(incidence),):raise ValueError('Invalid hyperedge shapes')
    if potential_active.shape!=(len(incidence),) or potential_active.dtype!=torch.bool:raise ValueError('Explicit Boolean potential mask required')
    integral=(torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8)
    packed=(fused_host and kind.is_cuda and movable.dtype==torch.bool
            and all(t.dtype in integral and t.device==device for t in (kind,incidence,relation_kind,batch_id))
            and potential_active.device==device and movable.device==device)
    if packed:
        # Keep int64 IDs exact. This transfers only metadata already required
        # by the CPU union-find, with one read rather than scalar waits plus
        # several separate list copies. Row order and representatives remain.
        parts=(kind,movable,batch_id,incidence,relation_kind,potential_active)
        host=torch.cat([t.reshape(-1).long() for t in parts]).cpu().numpy()
        arrays=[];offset=0
        for t in parts:
            arrays.append(host[offset:offset+t.numel()].reshape(tuple(t.shape)))
            offset+=t.numel()
        kinds,mobile,batches,rows,relations,potential=arrays
        if ((kinds<0)|(kinds>3)).any():raise ValueError('Unknown DOF type or mobility')
        if ((rows < -1)|(rows>=n)).any():raise ValueError('Invalid hyperedge owner')
        if ((relations<0)|(relations>=16)).any():raise ValueError('Unknown relation type')
        mobile=mobile.tolist();batches=None if single_batch else batches.tolist();potential=potential.tolist()
    else:
        if bool(((kind<0)|(kind>3)).any()) or movable.dtype!=torch.bool:raise ValueError('Unknown DOF type or mobility')
        if bool(((incidence < -1)|(incidence>=n)).any()):raise ValueError('Invalid hyperedge owner')
        if bool(((relation_kind<0)|(relation_kind>=16)).any()):raise ValueError('Unknown relation type')
        mobile=movable.tolist();batches=None if single_batch else batch_id.tolist()
        rows=incidence.detach().cpu().numpy() if single_batch and structural_prefix else incidence.tolist()
        potential=potential_active.tolist()
    labels=interaction_labels(mobile,batches,rows,potential,structural_prefix=structural_prefix,
                              structural_labels=structural_labels)
    component=torch.tensor(labels,device=device)
    slots = ()
    if make_slots and packed:
        # The host already has the complete ordered incidence for union-find.
        # Pack the corresponding gather lists in one transfer instead of
        # discovering every slot's length with a separate CUDA synchronization.
        host_slots = []
        sizes = []
        for column in rows.T:
            valid_rows = np.flatnonzero(column >= 0)
            host_slots.append(np.stack((valid_rows, column[valid_rows])))
            sizes.append(len(valid_rows))
        if sum(sizes):
            device_slots = torch.from_numpy(np.concatenate(host_slots, axis=1)).to(device, non_blocking=True)
        else:
            device_slots = torch.empty((2, 0), device=device, dtype=torch.long)
        row_slots, node_slots = device_slots.unbind(0)
        slots = tuple(zip(row_slots.split(sizes), node_slots.to(incidence.dtype).split(sizes), strict=True))
    elif make_slots:
        slot_rows = (torch.where(column >= 0)[0] for column in incidence.unbind(dim=1))
        slots = tuple((valid_rows, incidence[valid_rows, column])
                      for column, valid_rows in enumerate(slot_rows))
    layout=SimpleNamespace(incidence=incidence,relation_kind=relation_kind,slots=slots)
    return HeterogeneousTopology(n,kind,movable,object_id,batch_id,component,layout,potential_active,int(generation),labels)
