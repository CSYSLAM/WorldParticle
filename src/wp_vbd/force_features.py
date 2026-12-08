"""Versioned first-order material features: no H, inverse or coarse solve.

The analytic seed/contact row is supplied by the caller and is explicitly
identified as a seed cache. This module never invokes a teacher or rebuilds a
contact metric to fill a neural input. Geometry Jacobians needed for forces
are first derivatives, not solve matrices.
"""
import math
from types import SimpleNamespace

import torch

from . import math3d as so3


def physical_displacement(scene,state,start):
    value=state.x-start.x
    # Native contact backends already store COM positions. Only the legacy
    # origin-coordinate rod backend needs rotating the local COM offset.
    if (scene.metadata.get('history_contract')=='rod_compliant_alm_v1'
            or scene.metadata.get('contract')=='rod_compliant_alm_v1'):
        value=value+so3.rotate(state.q,scene.body_com)-so3.rotate(start.q,scene.body_com)
    return value


def incremental_basis(polar,axial):
    """Same-interval correction directions, without absolute bulk velocity.

    A force-free uniform translation cannot acquire a correction merely
    because it moves. Acceleration and relative material motion still allow
    learned time-step compensation. All vectors remain rotation covariant.
    """
    force,shift,velocity,geometry,gravity,neighbor=polar.unbind(-2)
    acceleration=shift-velocity
    angular_force,turn,spin= axial[...,:3,:].unbind(-2)
    angular_acceleration=turn-spin
    activity=force.norm(dim=-1,keepdim=True)+acceleration.norm(dim=-1,keepdim=True)+neighbor.norm(dim=-1,keepdim=True)
    geometry=geometry*(activity/(1+activity))
    gravity=gravity*(activity/gravity.norm(dim=-1,keepdim=True).clamp_min(1e-30)).clamp_max(1)
    polar=torch.stack((force,acceleration,neighbor,geometry,gravity,
        torch.linalg.cross(angular_force,neighbor)),-2)
    axial=torch.stack((angular_force,angular_acceleration,
        torch.linalg.cross(geometry,force),torch.linalg.cross(geometry,acceleration),
        torch.linalg.cross(geometry,neighbor),torch.linalg.cross(acceleration,gravity)),-2)
    return polar,axial


def material_residual(scene, state, previous, dt):
    from .physics import elastic_nodes
    from .material_damping import damping_system
    from .mixed_physics import joint_system
    value = torch.zeros_like(state.x).repeat(1, 1, 2)
    # Native rod material is already present in the caller's accepted seed
    # row. Legacy joint coordinates belong to the mixed backend only.
    if hasattr(scene, 'tet_material') or hasattr(scene, 'tri_material'):
        gradient, _ = elastic_nodes(scene, state.x, linearize=False)
        if any(scene.material_damping_flags):
            viscous, _, _ = damping_system(scene, state.x, previous.x, dt, linearize=False)
            gradient = gradient + viscous
        value = torch.cat((gradient, torch.zeros_like(gradient)), -1)
    if len(getattr(scene, 'joints', ())) and not hasattr(scene, 'rod') and not hasattr(scene, 'joint_spec') and scene.metadata.get('history_contract') != 'rod_compliant_alm_v1':
        gradient, _, _, _ = joint_system(scene, state, linearize=False)
        value = value + gradient
    return value * scene.dof[None]


def _signed_log(value):
    return value.sign() * torch.log1p(value.abs())


def _incidence_features(scene, x):
    from .static_topology import tensor_versions

    layout = scene.layout
    ids = layout.incidence
    sources = (ids, *(index for slot in layout.slots for index in slot))
    versions = tensor_versions(sources)
    key = (versions, x.dtype, x.device, scene.n)
    cached = getattr(scene, '_force_feature_incidence', None)
    if versions is not None and cached is not None and cached[0] == key:
        return cached[2]
    valid = ids >= 0
    owners = ids.clamp_min(0)
    count = valid.sum(-1).clamp_min(1)
    degree = x.new_zeros(1, scene.n, 1)
    for _, nodes in layout.slots:
        degree.index_add_(1, nodes, x.new_ones(1, len(nodes), 1))
    result = valid, owners, count, degree
    if versions is not None:
        scene._force_feature_incidence = (key, sources, result)
    return result


def contact_velocity(scene, state, previous, contact):
    """Relative point velocity through real weighted owners and COM arms."""
    c = scene.candidates
    velocity = torch.cat((previous.v, previous.omega), -1)
    rigid = c.rigid if hasattr(c, 'rigid') else c
    rr = contact.get('rigid_rows', contact)
    pieces = [state.x.new_zeros(len(state.x), 0, 3)]
    if len(rigid.owners):
        arms = rr['surface'] - state.x[:, rigid.owners]
        speed = previous.v[:, rigid.owners] + torch.linalg.cross(previous.omega[:, rigid.owners], arms)
        pieces[0] = speed[:, :, 1] - speed[:, :, 0] + rigid.surface_velocity[None]
    if 'soft_rows' in contact:
        point = c.soft.ports.point_velocity(contact['soft_rows']['jacobian'], velocity)
        pieces.append(point[:, :, 1]-point[:, :, 0])
    if 'self_rows' in contact:
        row = contact['self_rows']
        contacts = row.get('evaluation_contacts', c.self_contacts)
        point = contacts.ports.point_velocity(row['jacobian'], velocity)
        pieces.append(point[:, :, 1]-point[:, :, 0])
    return torch.cat(pieces, 1)


def inputs(scene, state, start, dt, *, seed_residual=None, contact=None, seed_inverse=None, incremental_motion=False,material_strain=False,volume_strain=False,volume_deficit_floor=None,boundary_acceleration=False):
    """Return scalar features, physical vector dictionaries and raw rows.

    All physics inputs are detached under the declared frozen-feature VJP;
    direct state addition/integration retains its autonomous rollout gradient.
    World-inertia diagonal normalization is an approximation, not an exact
    SO(3)-equivariance contract for anisotropic rotating bodies.
    No metric-derived entity feature or old relation codec is consumed.
    """
    with torch.no_grad():
        x, q = state.x.detach(), state.q.detach()
        n, b, length = scene.n, len(x), scene.length
        device, dtype = x.device, x.dtype
        mass = scene.mass.clamp_min(1e-12)
        shift = (x - start.x.detach()) / length
        if incremental_motion:shift=physical_displacement(scene,state,start)/length
        turn = so3.log(so3.multiply(q, so3.conjugate(start.q.detach())))
        velocity = start.v.detach() * dt / length
        spin = start.omega.detach() * dt
        force = torch.zeros(b, n, 6, device=device, dtype=dtype) if seed_residual is None else seed_residual.detach()
        if seed_inverse is None:
            force_x = -force[..., :3] * dt**2 / (mass[None, :, None] * length)
            rotation = so3.matrix(q)
            inertia = rotation @ scene.inertia @ rotation.transpose(-1, -2)
            angular_diagonal = inertia.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
            force_w = -force[..., 3:] * dt**2 / angular_diagonal
        else:
            if seed_inverse.shape!=(*force.shape,6):
                raise ValueError('One cached physical 6x6 seed inverse per node is required')
            # Reuse A1's already computed local inverse. A single matvec
            # makes stiff drives/materials comparable to free inertial DOFs;
            # no new H, inverse, factorization or coarse amplitude solve.
            response=-(seed_inverse.detach().to(force)@force[...,None])[...,0]
            force_x=response[...,:3]/length
            force_w=response[...,3:]
        ids = scene.layout.incidence
        valid, owners, count, degree = _incidence_features(scene, x)
        positions = x[:, owners]
        old = start.x.detach()[:, owners]
        center = (positions * valid[None, :, :, None]).sum(-2) / count[None, :, None]
        before = (old * valid[None, :, :, None]).sum(-2) / count[None, :, None]
        offset = positions - center[:, :, None]
        old_offset = old - before[:, :, None]
        extent = (offset.square().sum(-1) * valid).sum(-1) / (count * length**2)
        old_extent = (old_offset.square().sum(-1) * valid).sum(-1) / (count * length**2)
        change = ((offset - old_offset).square().sum(-1) * valid).sum(-1) / (count * length**2)
        node_offset, neighbor_velocity = torch.zeros_like(x), torch.zeros_like(x)
        mean_velocity = (velocity[:, owners] * valid[None, :, :, None]).sum(-2) / count[None, :, None]
        for rows, nodes in scene.layout.slots:
            node_offset.index_add_(1, nodes, (x[:, nodes] - center[:, rows]) / length)
            neighbor_velocity.index_add_(1, nodes, mean_velocity[:, rows] - velocity[:, nodes])
        node_offset /= degree.clamp_min(1)
        neighbor_velocity /= degree.clamp_min(1)
        gravity = scene.gravity.to(x).expand_as(x) * dt**2 / length
        if boundary_acceleration:
            from .shell_contact_stability import boundary_acceleration_direction
            gravity = gravity + boundary_acceleration_direction(scene, start, state) / length
        polar = torch.stack((force_x, shift, velocity, node_offset, gravity, neighbor_velocity), -2)
        axial = torch.stack((force_w, turn, spin, torch.linalg.cross(node_offset, force_x),
                             torch.linalg.cross(velocity, neighbor_velocity), torch.linalg.cross(shift, gravity)), -2)
        if incremental_motion:polar,axial=incremental_basis(polar,axial)
        # Stable bounded directions. Values below one remain proportional to
        # their physical scale and a solved/free state has no invented axis.
        polar = polar / polar.norm(dim=-1, keepdim=True).clamp_min(1)
        axial = axial / axial.norm(dim=-1, keepdim=True).clamp_min(1)
        norms = torch.cat((polar.square().sum(-1), axial.square().sum(-1)), -1)
        dot = torch.stack(((polar[..., 0, :] * polar[..., 1, :]).sum(-1),
                           (polar[..., 0, :] * polar[..., 2, :]).sum(-1),
                           (polar[..., 1, :] * polar[..., 2, :]).sum(-1),
                           (axial[..., 0, :] * axial[..., 1, :]).sum(-1)), -1)
        constants = torch.stack((torch.log1p(mass), torch.log1p(degree[0, :, 0]),
            scene.kind.to(dtype), scene.movable.to(dtype), scene.body.to(dtype),
            torch.log1p(scene.inertia.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0) / (mass * length**2)),
            mass.new_full((n,), math.log(dt)), mass.new_full((n,), math.log(length)),
            scene.dof.to(dtype).sum(-1) / 6,
            mass.new_full((n,), float(seed_residual is not None)),
            mass.new_full((n,), 1.), mass.new_zeros(n)), -1)
        nodes = torch.cat((norms, dot, constants[None].expand(b, -1, -1)), -1)
        # Structural material and control values are read directly, never
        # extracted from H's term list or from future teacher states.
        material = x.new_zeros(b, len(ids), 9)
        for key, matkey in (('tets', 'tet_material'), ('triangles', 'tri_material'),
                            ('bend_edges', 'bend_material'), ('joints', 'joint_stiffness'),
                            ('attachments', 'attachment_stiffness')):
            spec = getattr(scene, 'structural_slices', {}).get(key)
            values = getattr(scene, matkey, None)
            if spec is None or values is None:
                continue
            sl, selected = spec
            if not len(selected):
                continue
            v = values[selected].reshape(len(selected), -1)
            width = min(9, v.shape[-1])
            material[:, sl, :width] = torch.log1p(v[:, :width].clamp_min(0) * dt**2) / 10
        # Finite joints append independent structural/drive/limit relations.
        if hasattr(scene, 'joint_spec'):
            spec = scene.joint_spec
            kinds = scene.layout.relation_kind
            structural_rows, drive_rows, limit_rows = (torch.where(kinds == kind)[0] for kind in (3, 11, 12))
            for selected, values in ((structural_rows, spec.stiffness), (drive_rows, spec.drive_k),
                                     (limit_rows, spec.limit_k)):
                if len(selected) == len(spec.owners):
                    values = values.expand(len(selected), 6)
                    values = torch.where(torch.isfinite(values), values, 0.)
                    material[:, selected, :6] = _signed_log(values * dt**2) / 10
            if hasattr(scene, 'joint_controls'):
                target, rate, _ = scene.joint_controls
                if len(drive_rows) == len(target):
                    material[:, drive_rows, 6] = target.norm(dim=-1)
                    material[:, drive_rows, 7] = rate.norm(dim=-1) * dt
        rod = getattr(scene, 'rod', None)
        if rod is not None and getattr(scene, 'inertial_response_features', False):
            selected=torch.where(scene.layout.relation_kind==4)[0]
            if len(selected)!=len(rod.joints):raise ValueError('Inertial rod material must align with physical relation rows')
            material[:,selected,:6]=torch.log1p(rod.joint_stiffness*dt**2)/10
            material[:,selected,6]=torch.log1p(rod.rod_damping.reshape(len(selected),-1).mean(-1)*dt)/10
            material[:,selected,7]=torch.log1p(rod.rod_dahl_eps.reshape(len(selected),-1).mean(-1))
            material[:,selected,8]=torch.log1p(rod.rod_dahl_tau.reshape(len(selected),-1).mean(-1)*dt)
        active = x.new_ones(b, len(ids))
        relation = torch.stack((extent, old_extent, change, (extent - old_extent),
            torch.log1p(count)[None].expand(b, -1),
            x.new_full((b, len(ids)), math.log(dt)),
            x.new_ones(b, len(ids)), x.new_zeros(b, len(ids))), -1)
        # Candidate rows carry real friction/normal/damping coefficients.
        if contact is not None and hasattr(scene, 'candidates'):
            c = scene.candidates
            start_row = len(getattr(scene, 'structural_kind', ()))
            rows = slice(start_row, start_row + len(c.owners))
            if rows.stop <= len(ids):
                relation[:, rows, 3] = contact['raw_depth'] / length
                active[:, rows] = contact['active'].to(dtype)
                if hasattr(c,'normal'):
                    speed=contact_velocity(scene,state,start,contact)
                    # Normal-relative approach and tangent speed are invariant
                    # scalar channels; force/geometry vectors retain direction.
                    normal_speed=(speed*c.normal[None]).sum(-1)
                    tangent=speed-normal_speed[...,None]*c.normal[None]
                    relation[:,rows,6]=normal_speed*dt/length
                    relation[:,rows,7]=tangent.norm(dim=-1)*dt/length
                if hasattr(c, 'mu') and c.mu.shape == (len(c.owners),):
                    material[:, rows, 0] = c.mu
                if hasattr(c, 'material') and c.material.shape == (len(c.owners),):
                    material[:, rows, 1] = torch.log1p(c.material * dt**2) / 10
                if hasattr(c, 'damping') and c.damping.shape == (len(c.owners),):
                    material[:, rows, 2] = torch.log1p(c.damping * dt) / 10
        extra={}
        if material_strain:
            from .material_strain_features import coordinates
            strain_nodes,strain_relation,directions=coordinates(scene,x,len(ids))
            activity=polar[...,:3,:].norm(dim=-1).sum(-1)
            extra=dict(strain_nodes=strain_nodes.float(),strain_relation=strain_relation.float(),
                       material_directions=directions*activity[...,None,None])
        if volume_strain:
            from .material_strain_features import volume_coordinates
            volume_nodes,volume_relation,direction=volume_coordinates(scene,x,len(ids),deficit_floor=volume_deficit_floor)
            activity=polar[...,:3,:].norm(dim=-1).sum(-1)
            extra.update(volume_nodes=volume_nodes.float(),volume_relation=volume_relation.float(),
                         volume_direction=direction*activity[...,None])
        return SimpleNamespace(nodes=nodes.float(), relation=relation.float(),
            material=material.float(), mask=torch.ones_like(material).float(),
            active=active, polar=polar, axial=axial,**extra)
