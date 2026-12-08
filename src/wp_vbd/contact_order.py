"""Canonical complete contact rows, preserving native export slot mappings."""
import copy
from dataclasses import fields,replace

import numpy as np
import torch


def canonical_contacts(packet):
    count=len(packet.owners)
    if not count:return packet
    tensors={field.name:getattr(packet,field.name) for field in fields(packet) if isinstance(getattr(packet,field.name),torch.Tensor)}
    if any(value.ndim<1 or len(value)!=count for value in tensors.values()):
        raise ValueError('Every contact tensor must have one leading row per candidate')
    if count == 1:
        return packet
    primary=[name for name in ('relation_kind','source_kind','owners','shapes','point_ids') if name in tensors]

    def columns(names):
        groups={}
        for name in names:
            value=tensors[name].detach().reshape(count,-1)
            groups.setdefault(value.dtype,[]).append((name,value))
        parts={}
        for group in groups.values():
            array=torch.cat([value for _,value in group],1).cpu().numpy()
            start=0
            for name,value in group:
                stop=start+value.shape[1]
                parts[name]=array[:,start:stop]
                start=stop
        # Preserve lexicographic priority across dtypes. Integer identities
        # stay integer even when geometry is needed as a tie-breaker.
        return [column for name in names for column in parts[name].T]

    keys=columns(primary)
    order=np.lexsort(tuple(reversed(keys)))
    # Particle/shape/feature identities normally identify a unique row.
    # Full geometry/material tie-breaks keep duplicate features complete.
    duplicate=np.ones(count-1,dtype=bool)
    for key in keys:duplicate&=key[order[1:]]==key[order[:-1]]
    if duplicate.any():
        secondary=[name for name in tensors if name not in (*primary,'source_slots')]
        keys+=columns(secondary);order=np.lexsort(tuple(reversed(keys)))
    if np.array_equal(order,np.arange(count)):return packet
    index=torch.as_tensor(order.copy(),device=packet.owners.device,dtype=torch.long)
    # source_slots is permuted along with its contact, so force readout still
    # targets the original native row; it never participates in ordering.
    return replace(packet,**{name:value.index_select(0,index) for name,value in tensors.items()})


def canonical_surface_contacts(packet):
    """Order weighted soft witnesses without changing ports or provenance.

    Native full-surface emission order can vary even with deterministic
    rigid collision enabled. Stable physical keys also make tie-breaking
    in tangent-history matching independent of that emission order.
    """
    count=len(packet.shape)
    if count<2:return packet
    integer=[packet.shape[:,None],packet.corners,packet.rigid_primitive.reshape(count,-1)]
    if packet.mesh_force_filter is not None:
        integer.append(packet.mesh_force_filter.ordering_features().reshape(count,-1))
    primary=torch.cat(integer,-1).detach().cpu().numpy()
    keys=[primary[:,column] for column in range(primary.shape[1])]
    order=np.lexsort(tuple(reversed(keys)))
    duplicates=(primary[order[1:]]==primary[order[:-1]]).all(-1)
    if duplicates.any():
        # Sort complete geometry only for ambiguous feature identities.
        # Two packed transfers avoid a CPU synchronization per column.
        geometry=torch.cat((packet.ports.local_points.flatten(1),packet.ports.weights.flatten(1),
            packet.normal,packet.radius[:,None],packet.shape_margin[:,None],packet.body_local_velocity),-1)
        secondary=geometry.detach().cpu().numpy()
        keys.extend(secondary[:,column] for column in range(secondary.shape[1]))
        order=np.lexsort(tuple(reversed(keys)))
    if np.array_equal(order,np.arange(count)):return packet
    index=torch.as_tensor(order.copy(),device=packet.shape.device,dtype=torch.long)
    # Rebuilding PointPorts would renormalize barycentric weights a second
    # time. Preserve their exact FP64 values and all static port properties.
    ports=copy.copy(packet.ports)
    for name in ('owners','ids','weights','rigid','local_points'):
        setattr(ports,name,getattr(packet.ports,name).index_select(0,index))
    values={field.name:getattr(packet,field.name).index_select(0,index)
            for field in fields(packet) if isinstance(getattr(packet,field.name),torch.Tensor)}
    mesh_filter=packet.mesh_force_filter
    if mesh_filter is not None:mesh_filter=mesh_filter.reordered(index)
    return replace(packet,ports=ports,mesh_force_filter=mesh_filter,**values)
