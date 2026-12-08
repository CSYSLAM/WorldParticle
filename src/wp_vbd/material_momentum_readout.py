"""Grasp-frame readout for the bulk motion of one unpinned volumetric object."""

import torch
from torch import nn
from torch.nn import functional as F

from . import math3d as so3
from .data import State

DT = 1. / 120.
READOUT_RATES = (120, 60)


def setup(values, *, box_type, collision_flag, native_contacts=False, jaw_owners=None):
    """Locate the two physical jaw owners and their horizontal support."""
    if jaw_owners is None:
        joint, mimic = values['joint__owners'], values['mimic__pairs']
        if tuple(mimic.shape) != (1, 2):
            raise ValueError('Identify one pair of coupled jaws or supply two physical jaw owners')
        jaws = joint[mimic[0], 1]
    else:
        jaws = torch.as_tensor(jaw_owners, device=values['mass'].device, dtype=torch.long)
    n = len(values['source__particle_radius'])
    if (tuple(jaws.shape) != (2,) or len(jaws.unique()) != 2 or
            not bool(values['movable'][:n].all()) or bool(((jaws < n) | (jaws >= len(values['mass']) - 1)).any())):
        raise ValueError('The readout requires one movable material and two distinct rigid jaws')
    owner = values['source__shape_body']
    scales = values['source__shape_scale']
    pose = values['source__shape_transform']
    collidable = (values['source__shape_flags'] & collision_flag) != 0
    is_box = values['source__shape_type'] == box_type
    selectors = [(owner + n == jaw) & collidable for jaw in jaws]
    if any(not bool(m.any()) for m in selectors):
        raise ValueError('Both jaws require collision geometry')
    table = collidable & is_box & (owner < 0) & (pose[:, 3:6].abs().amax(-1) < 1e-7)
    if int(table.sum()) > 1 and 'rest_x' in values:
        material = values['rest_x'][:n]
        center = material[:, :2].mean(0)
        inside = ((pose[:, :2] - center).abs() <= scales[:, :2]).all(-1)
        highest = pose[:, 2] + scales[:, 2]
        below = highest <= (material[:, 2] - values['source__particle_radius']).amin() + .002
        admitted = table & inside & below
        table = admitted & (highest == highest.masked_fill(~admitted, -torch.inf).max())
    if int(table.sum()) != 1:
        raise ValueError('A unique horizontal box support under the initial material is required')
    table_id = torch.where(table)[0][0]
    mass = values['mass'][:n].float()
    geometry = {
        'jaws': jaws, 'mass': mass, 'weights': mass / mass.sum(),
        'radius': values['source__particle_radius'].float(),
        'table_position': pose[table_id, :3].float(), 'table_extent': scales[table_id].float(),
        'gravity': values['gravity'].reshape(-1, 3)[0].float(),
        'condition': values['condition'].float(),
        'normal_stiffness': mass.new_tensor(values.get('normal_stiffness', 10000.)),
    }
    if not native_contacts:
        if any(bool((mask & ~is_box).any()) for mask in selectors):
            raise ValueError('Jaw collision geometry must consist of oriented boxes')
        if int(selectors[0].sum()) != int(selectors[1].sum()):
            raise ValueError('Jaws must have equal box counts')
        ids = torch.stack([torch.where(mask)[0] for mask in selectors])
        geometry.update(pad_offset=(pose[ids, :3] - values['body_com'][jaws, None]).float(),
                        pad_rotation=pose[ids, 3:].float(),pad_extent=scales[ids].float(),
                        pad_margin=values['source__shape_margin'][ids].float())
    return geometry


def load_runtime_weights(device, momentum_path, strain_path):
    import hashlib

    saved = torch.load(momentum_path, map_location='cpu', weights_only=True)
    readout_dt = saved.get('dt')
    rate = next((rate for rate in READOUT_RATES if readout_dt == 1/rate), None)
    if rate is None or saved.get('schema') != f'material_momentum_{rate}hz_v1':
        raise ValueError('Invalid material momentum checkpoint or cadence')
    head = MaterialMomentumReadout(carrier_correction=saved.get('carrier_correction', False)).to(device).eval()
    head.load_state_dict(saved['model'], strict=True)
    metadata = dict(material_readout_dt=readout_dt, material_readout_native_contacts=saved.get('franka_native_contacts', False),
                    material_momentum_checkpoint_sha256=hashlib.sha256(momentum_path.read_bytes()).hexdigest())
    strain = None
    if strain_path is not None:
        from .material_strain_readout import MaterialStrainReadout

        local = torch.load(strain_path, map_location='cpu', weights_only=True)
        if (local.get('schema') != f'material_strain_{rate}hz_v1' or local.get('dt') != readout_dt
                or local.get('bulk_sha256') != metadata['material_momentum_checkpoint_sha256']):
            raise ValueError('Local strain weights and the momentum readout do not match')
        strain = MaterialStrainReadout().to(device).eval()
        strain.load_state_dict(local['model'], strict=True)
        metadata['material_strain_checkpoint_sha256'] = hashlib.sha256(strain_path.read_bytes()).hexdigest()
    return head, strain, metadata


def setup_runtime(scene, model, wp, newton, momentum_path, strain_path, *, native_contacts=False, jaw_owners=None):
    """Install matched material readouts at their trained cadence."""
    head, strain, metadata = load_runtime_weights(scene.device, momentum_path, strain_path)
    native_contacts = native_contacts or metadata['material_readout_native_contacts']
    keys = ('particle_radius', 'shape_body', 'shape_type', 'shape_flags', 'shape_transform', 'shape_scale', 'shape_margin')
    values = {f'source__{key}':wp.to_torch(getattr(model,key)) for key in keys}
    values.update(mass=scene.mass, body_com=scene.body_com, movable=scene.movable, gravity=scene.gravity,
                  rest_x=scene.rest_x,
                  normal_stiffness=model.soft_contact_ke)
    if jaw_owners is None:
        values.update(joint__owners=scene.joint_spec.owners, mimic__pairs=scene.mimic_spec.pairs)
    tet = wp.to_torch(model.tet_materials)[0]
    values['condition'] = torch.log1p(torch.cat((tet[:2] / 1000, tet.new_tensor([model.soft_contact_mu]))))
    geometry = setup(values, box_type=int(newton.GeoType.BOX),
                     collision_flag=int(newton.ShapeFlags.COLLIDE_PARTICLES), native_contacts=native_contacts,
                     jaw_owners=jaw_owners)
    scene.material_momentum_readout = head
    scene.material_momentum_geometry = geometry
    scene.metadata.update(metadata, material_readout_native_contacts=native_contacts)
    if strain is not None:
        from .material_strain_readout import build_topology

        scene.material_strain_readout = strain
        scene.material_strain_topology = build_topology(scene.rest_x[:model.particle_count], scene.tets,
                                                        scene.tet_Dm, geometry)


def mean(value, geometry):
    return (value * geometry['weights'][..., None]).sum(-2)


def local_frame(jaw_position):
    up = jaw_position.new_tensor([0., 0., 1.]).expand_as(jaw_position[:, 0])
    axis = jaw_position[:, 1] - jaw_position[:, 0]
    axis = axis - (axis * up).sum(-1, keepdim=True) * up
    lateral = F.normalize(axis, dim=-1)
    other = torch.linalg.cross(up, lateral)
    return torch.stack((lateral, other, up), -1)


def surface_gaps(material, jaw_x, jaw_q, geometry):
    centers = jaw_x[:, :, None] + so3.rotate(jaw_q[:, :, None], geometry['pad_offset'])
    rotation = so3.multiply(jaw_q[:, :, None], geometry['pad_rotation'])
    position = material[:, None, None] - centers[..., None, :]
    offset = so3.rotate(so3.conjugate(rotation)[..., None, :], position).abs()
    offset = offset - geometry['pad_extent'][..., None, :]
    distance = offset.clamp_min(0.).norm(dim=-1) + offset.amax(dim=-1).clamp_max(0.)
    gap = distance - geometry['radius'][..., None, None, :] - geometry['pad_margin'][..., None]
    return gap.amin(dim=2), floor_gaps(material, geometry)


def floor_gaps(material, geometry):
    table_x = geometry['table_position']
    extent = geometry['table_extent']
    inside = ((material[..., :2] - table_x[..., None, :2]).abs() <= extent[..., None, :2]).all(-1)
    bottom = material[..., 2] - geometry['radius']
    return (bottom - (table_x[..., 2:] + extent[..., 2:])).masked_fill(~inside, 1.)


def _mesh_eligibility(scene, state, soft):
    if soft.mesh_force_filter is None:
        return torch.ones((len(state.x), len(soft.corners)), dtype=torch.bool, device=state.x.device)
    return soft.mesh_force_filter(state, scene.body_com)


def _jaw_refresh_needed(scene, trial, contacts, limit):
    jaws = scene.material_momentum_geometry['jaws']
    soft = contacts.soft
    owner = soft.ports.owners[:, 0]
    jaw = (owner[:, None] == jaws).any(-1)
    if not bool(jaw.any()):
        return False
    depth = soft.geometry(trial, scene.body_com, jacobian=False)[-1] - soft.shape_margin
    return bool(((depth > .5 * limit) & jaw & _mesh_eligibility(scene, trial, soft)).any())


def _jaw_overlap(scene, trial):
    fresh = getattr(scene, 'fresh_jaw_oracle', scene.geometry_oracle).query(trial)
    jaws = scene.material_momentum_geometry['jaws']
    soft = fresh.soft
    jaw = ((soft.ports.owners[:, 0, None] == jaws).any(-1) & _mesh_eligibility(scene, trial, soft)[0])
    rows = torch.cat((jaw.new_zeros(fresh.rigid_count), jaw))
    overlap = (fresh.depth(scene, trial) - fresh.physical_margin[None]).clamp_min(0.)
    return fresh, rows, overlap


def _separate_jaw_overlap(scene, start, trial, limit, *, witnesses=None, keep_witnesses=False):
    from .inertial_motion_readout import separate_contacts
    from .surface_joint_system import inverse_mass

    if witnesses is None:
        witnesses = _jaw_overlap(scene, trial)
    sweeps = scene.metadata.get('fresh_jaw_projection_sweeps', 3)
    for sweep in range(sweeps):
        fresh, rows, overlap = witnesses
        if not bool(((overlap > limit) & rows).any()):
            break
        other_bound = overlap + 1e-7
        if scene.metadata.get('local_volume_projection', False):
            # Preserve the ordinary contact allowance away from the jaws.
            # This keeps unrelated resting contacts out of the small coupled
            # solve while the terminal admission still checks every row.
            other_bound = other_bound.clamp_min(scene.metadata.get('training_contact_tolerance_m', .002))
        bound = torch.where(rows, limit, other_bound)
        mobility = inverse_mass(scene, trial) * (scene.kind == 0)[None, :, None, None]
        # The contact system linearizes volume. A small dimensionless
        # clearance leaves room for the nonlinear volume check below.
        margin = .0005 if scene.metadata.get('check_coupled_fresh_jaw_volume', False) else 1e-5
        corrected = separate_contacts(scene, trial, fresh, overlap, bound, mobility,
                                      material_start=start, coupled_iterations=48, volume_clearance=margin)
        unchanged = (corrected is trial or (not trial.x.is_cuda and
                     torch.equal(corrected.x, trial.x) and torch.equal(corrected.q, trial.q)))
        trial = corrected
        if unchanged:
            break
        if sweep + 1 < sweeps or keep_witnesses:
            witnesses = _jaw_overlap(scene, trial)
    return trial, witnesses


def refresh_jaw_overlap(scene, start, trial, contacts, limit):
    """Correct excessive overlap at fresh jaw witnesses after the learned motion."""
    if not _jaw_refresh_needed(scene, trial, contacts, limit):
        return trial
    return _separate_jaw_overlap(scene, start, trial, limit)[0]


def couple_jaw_volume_repair(scene, start, trial, contacts, limit, plan):
    """Alternate fresh pad separation and local volume repair at the grasp."""
    from .volumetric_response import bound_deformation

    balance = scene.metadata.get('balance_fresh_material_jaw_pressure', False)
    if not _jaw_refresh_needed(scene, trial, contacts, limit):
        return balance_jaw_pressure(scene, trial, plan[0]) if balance else trial

    def jaw_depth(witnesses):
        _, rows, overlap = witnesses
        return overlap.masked_fill(~rows, 0.).amax() if overlap.numel() else trial.x.new_zeros(())

    initial = _jaw_overlap(scene, trial)
    corrected, fresh = _separate_jaw_overlap(scene, start, trial, limit, witnesses=initial, keep_witnesses=True)
    if corrected is trial:
        return balance_jaw_pressure(scene, trial, plan[0], witnesses=initial[0]) if balance else trial
    if scene.metadata.get('check_coupled_fresh_jaw_volume', False) and bool(jaw_depth(fresh) <= limit):
        from .volumetric_response import satisfies_element_bounds

        # A feasible joint result already satisfies the exact tetrahedron
        # bound. A second shape projection can undo its contact correction.
        if bool(satisfies_element_bounds(scene, start, corrected)):
            return balance_jaw_pressure(scene, corrected, plan[0], witnesses=fresh[0]) if balance else corrected
    best, best_depth = trial, jaw_depth(initial)
    best_witnesses = initial[0]
    sweeps = scene.metadata.get('fresh_jaw_volume_sweeps', 3)
    for sweep in range(sweeps):
        normal = jaw_volume_normals(scene, corrected, fresh[0], plan[0])
        proposal, _, _, _ = bound_deformation(scene, start, corrected, None, plan, jaw_normal=normal)
        unchanged = (proposal is corrected or (not corrected.x.is_cuda and
                     torch.equal(proposal.x, corrected.x) and torch.equal(proposal.q, corrected.q)))
        if not unchanged:
            fresh = _jaw_overlap(scene, proposal)
        depth = jaw_depth(fresh)
        if bool(depth < best_depth):
            best, best_depth = proposal, depth
            best_witnesses = fresh[0]
        if sweep + 1 == sweeps or bool(depth <= limit):
            break
        corrected, fresh = _separate_jaw_overlap(scene, start, proposal, limit, witnesses=fresh, keep_witnesses=True)
    return balance_jaw_pressure(scene, best, plan[0], witnesses=best_witnesses) if balance else best


def balance_jaw_pressure(scene, trial, nodes, *, witnesses=None):
    """Apply a bounded bulk correction across opposed, nearby jaw witnesses."""
    geometry = scene.material_momentum_geometry
    jaws = geometry['jaws']
    proximity = .0005
    if witnesses is None:
        # Every supported soft witness lies inside the particle hull plus
        # its contact radius. When either jaw's collision sphere is outside
        # that bound, the required pair of opposing witnesses cannot exist.
        particles = trial.x[0, :len(geometry['radius'])]
        center = particles.mean(0)
        radius = (particles - center).norm(dim=-1).amax() + geometry['radius'].amax()
        distance = (trial.x[0, jaws] - center).norm(dim=-1)
        if bool((distance > radius + scene.body_radius[jaws] + proximity + 1e-6).any()):
            return trial
    axis = F.normalize(trial.x[0, jaws[1]] - trial.x[0, jaws[0]], dim=-1)

    def depths(state, contacts):
        soft = contacts.soft
        owner = soft.ports.owners[:, 0]
        signed = soft.geometry(state, scene.body_com, jacobian=False)[-1][0] - soft.shape_margin
        living = _mesh_eligibility(scene, state, soft)[0] & (contacts.soft_material.stiffness > 0.)
        orientation = (soft.normal @ axis)[:, None] * axis.new_tensor([1., -1.])
        matching = living[:, None] & (owner[:, None] == jaws) & (orientation > .75)
        values = signed[:, None].masked_fill(~matching, -torch.inf)
        return torch.cat((values, values.new_full((1, 2), -torch.inf))).amax(0)

    oracle = getattr(scene, 'fresh_jaw_oracle', scene.geometry_oracle)
    before = depths(trial, witnesses if witnesses is not None else oracle.query(trial))
    if not bool((before.min() > -proximity) & (before.max() > 0.) & ((before[0] - before[1]).abs() > .00005)):
        return trial
    shift = (.5 * (before[0] - before[1])).clamp(-.00035, .00035) * axis
    positions = trial.x.index_add(1, nodes, shift[None, None].expand(1, len(nodes), 3))
    candidate = State(positions, trial.q, trial.v, trial.omega, trial.history)
    after = depths(candidate, oracle.query(candidate))
    if bool((after.max() < before.max()) & (after.min() >= before.min())):
        return candidate
    return trial


def candidate_gaps(scene, start, soft, geometry, *, with_normals=False, sample=None):
    """Reduce already queried mesh gaps to one value per jaw and material node."""
    count = len(geometry['mass'])
    if sample is None:
        depth = soft.geometry(start, scene.body_com, jacobian=False)[-1]
        eligible = _mesh_eligibility(scene, start, soft)
    else:
        depth, eligible = sample
    gap = -depth
    owner = soft.ports.owners[:, 0]
    belongs = owner[None] == geometry['jaws'][:, None]
    present = (soft.corners >= 0) & (soft.ports.weights[:, 1, 1:] > 1e-6)
    nearby = eligible[:, None, :, None] & belongs[None, :, :, None] & present[None, None]
    samples = torch.where(nearby, gap[:, None, :, None], .024)
    indices = soft.corners.clamp_min(0).flatten().expand(len(gap), len(geometry['jaws']), -1)
    gaps = gap.new_full((len(gap), len(geometry['jaws']), count), .024).scatter_reduce(
        2, indices, samples.flatten(2), reduce='amin')
    if not with_normals:
        return gaps.float()
    ranks = torch.arange(len(owner), device=owner.device).repeat_interleave(soft.corners.shape[1])
    matches = nearby.flatten(2) & (samples.flatten(2) == gaps.gather(2, indices))
    rows = owner.new_full(gaps.shape, len(owner)).scatter_reduce(
        2, indices, torch.where(matches, ranks, len(owner)), reduce='amin')
    normals = torch.cat((soft.normal, soft.normal.new_zeros(1, 3)), 0)[rows]
    return gaps.float(), normals.float()


def jaw_volume_normals(scene, state, contacts, nodes):
    """Find the nearest active or imminently loaded jaw direction per material node."""
    geometry = scene.material_momentum_geometry
    gaps, normals = candidate_gaps(scene, state, contacts.soft, geometry, with_normals=True)
    nearest, side = gaps.min(dim=1)
    normal = normals.gather(1, side[:, None, :, None].expand(-1, 1, -1, 3))[:, 0].to(state.x)
    normal = F.normalize(normal, dim=-1)
    return (normal * (nearest < .001)[..., None])[:, nodes]


class MaterialMomentumReadout(nn.Module):
    """Read out mass-weighted transport and terminal momentum at 120 Hz."""
    def __init__(self, *, carrier_correction=False):
        super().__init__()
        self.response = nn.Sequential(nn.Linear(22, 80), nn.SiLU(), nn.Linear(80, 80),
                                      nn.SiLU(), nn.Linear(80, 6))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)
        self.relative = None
        if carrier_correction:
            self.relative = nn.Sequential(nn.Linear(22, 24), nn.SiLU(), nn.Linear(24, 2))
            nn.init.zeros_(self.relative[-1].weight)
            nn.init.zeros_(self.relative[-1].bias)

    def forward(self, center, velocity, material, jaw_x, jaw_q, jaw_v, geometry, dt, *, bilateral=False,
                contact=None, residual_fraction=1., floor_overlap=.00025, static_friction=False):
        if contact is None:
            contact = local_frame(jaw_x), *surface_gaps(material, jaw_x, jaw_q, geometry)
        frame, nearest, floor = contact
        gap, gap_floor = nearest.amin(-1), floor.amin(-1)
        density = (1. - nearest / .004).clamp(0., 1.).mean(-1)

        def local(vector):
            return torch.einsum('bi,bij->bj', vector, frame)

        middle = jaw_x.mean(-2)
        carrier = jaw_v.mean(-2)
        jaw_axis = jaw_x[:, 1] - jaw_x[:, 0]
        aperture = jaw_axis.norm(dim=-1, keepdim=True)
        change = ((jaw_v[:, 1] - jaw_v[:, 0]) * F.normalize(jaw_axis, dim=-1)).sum(-1, keepdim=True)
        # All material values and contact features are known at the incoming state.
        features = torch.cat((local(center - middle) * 35., local(velocity - carrier) * 8.,
                              local(carrier) * 8., local(velocity) * 8.,
                              aperture * 20., change * 8., gap * 125., density * 4.,
                              gap_floor[:, None] * 40., geometry['condition'].expand(len(center), -1)), dim=-1)
        features = features.to(self.response[0].weight).clamp(-6., 6.)
        axes = self.response(features).to(center)
        contact = (1. - gap.min(dim=-1).values / .004).clamp(0., 1.)
        free = velocity + dt * geometry['gravity']
        shape_residual = torch.einsum('bij,bj->bi', frame, axes[:, :3].tanh() * .35)
        rate_residual = torch.einsum('bij,bj->bi', frame, axes[:, 3:].tanh() * .35)
        if residual_fraction != 1.:
            shape_residual = shape_residual * residual_fraction
            rate_residual = rate_residual * residual_fraction
        authority = contact[:, None]
        if bilateral:
            opening = .5 * dt * change[:, 0].clamp_min(0.)
            opposing = (1. - (gap.amax(-1) + opening) / .0015).clamp(0., 1.)
            vertical = torch.where(gap_floor > .001, contact * opposing, contact)
            authority = torch.stack((contact, contact, vertical), -1)
        transport = free + authority * shape_residual
        rate = free + authority * rate_residual
        if self.relative is not None:
            from .inertial_motion_readout import limit_vector
            axis = frame[..., 0]
            opposing_gap = gap.amax(-1) + .5 * dt * change[:, 0].clamp_min(0.)
            compression = (-opposing_gap).clamp_min(0.)
            mass = geometry['mass'].sum(-1).clamp_min(1e-12)
            mu = geometry['condition'][..., -1].expm1()
            budget = (2 * geometry['normal_stiffness'] * compression * mu * dt / mass).clamp_max(.18)
            fraction = self.relative(features).sigmoid().to(center)
            error = carrier[:, None] - torch.stack((transport, rate), 1)
            tangent = error - (error * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
            if static_friction:
                settled = ((gap_floor > .005) & (opposing_gap < 0.) &
                           (carrier.norm(dim=-1) <= .025) & (change[:, 0].abs() <= .006) &
                           (tangent.norm(dim=-1).amax(-1) <= .025))
                fraction = torch.where(settled[:, None], 1., fraction)
            correction = limit_vector(tangent, budget[:, None, None]) * fraction[..., None]
            transport, rate = (torch.stack((transport, rate), 1) + correction).unbind(1)
        # Static support is unilateral. It may remove closing motion and
        # dissipate horizontal momentum, but cannot pull toward the surface.
        floor = (-floor_overlap - gap_floor) / dt
        height_rate = torch.maximum(transport[:, 2], floor)
        stopped = (gap_floor + dt * transport[:, 2]) < -floor_overlap
        normal_change = (height_rate - transport[:, 2]).clamp_min(0.)
        friction = geometry['condition'][..., -1].expm1()
        capacity = friction * normal_change
        contact_inertia = geometry.get('floor_contact_inertia_scale')
        if contact_inertia is not None:
            capacity = capacity * contact_inertia
        def shrink(value):
            return value * (1. - capacity / value.norm(dim=-1).clamp_min(1e-12)).clamp(0., 1.)[:, None]
        transport = torch.cat((shrink(transport[:, :2]), height_rate[:, None]), -1)
        rate = torch.cat((shrink(rate[:, :2]), torch.where(stopped, rate[:, 2].clamp_min(0.), rate[:, 2])[:, None]), -1)
        return center + dt * transport, rate


def bound_shape(scene, before, candidate):
    """Keep the common translation and limit only the relative deformation."""
    tets = scene.tets
    old = before[:, tets]
    new = candidate[:, tets]
    old_edge = (old[:, :, 1:] - old[:, :, :1]).transpose(-1, -2)
    new_edge = (new[:, :, 1:] - new[:, :, :1]).transpose(-1, -2)
    base = old_edge @ scene.tet_Dm
    direction = (new_edge - old_edge) @ scene.tet_Dm
    # Favor the full learned shape when it lies inside the volume range.
    # These are parallel geometric checks, with no extra response solve.
    scale = before.new_tensor([1., .5, .25, .125, 0.])
    candidates = base[:, None] + scale[None, :, None, None, None] * direction[:, None]
    volume = torch.linalg.det(candidates)
    old_volume = volume[:, -1:]
    lower = old_volume.clamp_max(.58) - 1e-6
    upper = old_volume.clamp_min(1.6) + 1e-6
    valid = ((volume >= lower) & (volume <= upper)).all(-1)
    return (scale * valid).amax(dim=1)


def _settled_grasp_torsion(start, endpoint, geometry, witness_points, axis, normals,
                          tangent, translation, friction, stationary, dt):
    """Spend the remaining paired Coulomb budget on rotation about the pinch axis."""
    from . import math3d as so3

    count = len(geometry['mass'])
    mass = geometry['mass'].to(start.x)
    start_center = mean(start.x[:, :count], geometry)
    lever = witness_points - start_center[:, None]
    spin_direction = torch.linalg.cross(axis[:, None].expand_as(lever), lever)
    spin_direction = spin_direction - (spin_direction * normals).sum(-1, keepdim=True) * normals
    linear_budget = 2. * dt * friction.sum(-1).amin(-1) / mass.sum()
    spent = translation.norm(dim=-1) / linear_budget.clamp_min(1e-20)[:, None]
    torque = 2. * dt * (friction * spin_direction.norm(dim=-1)[:, None]).sum(-1).amin(-1)
    positioned = endpoint.x[:, :count]
    relative = positioned - mean(positioned, geometry)[:, None]
    flow = torch.linalg.cross(axis[:, None].expand_as(relative), relative)
    inertia = (mass * flow.square().sum(-1)).sum(-1).clamp_min(1e-20)
    capacity = (torque / inertia)[:, None] * (1. - spent).clamp(0., 1.)
    weights = friction.sum(1)
    normal = normals[None, None]
    normal_translation = (translation[:, :, None] * normal).sum(-1, keepdim=True)
    residual = tangent + translation[:, :, None] - normal_translation * normal
    work = (weights[:, None] * (residual * spin_direction[:, None]).sum(-1)).sum(-1)
    mobility = (weights * spin_direction.square().sum(-1)).sum(-1).clamp_min(1e-20)
    spin = (-work / mobility[:, None]).clamp(-capacity, capacity) * stationary[:, None]
    turn = so3.exp(dt * spin[:, :1] * axis)
    return so3.rotate(turn[:, None], relative) - relative, spin[:, 1:, None] * flow


def settled_grasp_motion(scene, start, endpoint, contacts, geometry, floor, rate, dt, witnesses):
    """Limit tangential drift using the two actual load-bearing patches."""
    from .inertial_motion_readout import limit_vector

    soft = contacts.soft
    jaws = geometry['jaws']
    owner = soft.ports.owners[:, 0]
    axis = F.normalize(start.x[:, jaws[1]] - start.x[:, jaws[0]], dim=-1)
    alignment = axis @ soft.normal.T
    belongs = owner[None] == jaws[:, None]
    facing = torch.stack((alignment > .75, alignment < -.75), 1)
    before, old_depth, eligible = witnesses
    after, _, new_depth = soft.geometry(endpoint, scene.body_com, jacobian=False)
    depth = .5 * (old_depth.clamp_min(0.) + new_depth.clamp_min(0.))
    load = depth[:, None] * contacts.soft_material.stiffness * (belongs[None] & facing & eligible[:, None])
    friction = load * contacts.soft_material.friction
    support = friction.sum(-1)
    # The two opposing patches must be able to contribute equally without
    # exceeding either Coulomb cone.
    budget = 2. * dt * support.amin(-1, keepdim=True) / geometry['mass'].sum()
    body_rate, material_transport = ((after - before) / dt).unbind(-2)
    material_rate = (rate[:, soft.corners.clamp_min(0)] * soft.ports.weights[:, 1, 1:, None]).sum(-2)
    incoming = torch.stack((material_transport - body_rate, material_rate - body_rate), 1)
    normal = soft.normal[None, None]
    tangent = incoming - (incoming * normal).sum(-1, keepdim=True) * normal
    weighted = friction / support.clamp_min(1e-12)[..., None]
    slip = torch.einsum('bji,btid->btjd', weighted, tangent).mean(2)
    slip = slip - (slip * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
    body_motion = torch.einsum('bji,bid->bjd', weighted, body_rate)
    coherent = ((floor.amin(-1) > .005)
                & ((body_motion[:, 1] - body_motion[:, 0]).norm(dim=-1) <= .025))
    settled = coherent & (slip.norm(dim=-1).amax(-1) <= .06)
    correction = limit_vector(-slip, budget[..., None]) * settled[:, None, None]
    coarse_hold = scene.metadata.get('dynamic_jaw_friction_coarse_hold', False) and dt > 1. / 120. + 1e-12
    bulk_friction = scene.metadata.get('settled_grasp_bulk_friction', False)
    fit_coarse_bulk = coarse_hold and scene.metadata.get('dynamic_jaw_coarse_bulk_objective', False)
    if bulk_friction or fit_coarse_bulk:
        n = len(geometry['weights'])
        carrier = body_motion.mean(1)
        bulk_transport = mean((endpoint.x[:, :n] - start.x[:, :n]) / dt, geometry)
        bulk_rate = mean(rate[:, :n], geometry)
        drift = torch.stack((bulk_transport - carrier, bulk_rate - carrier), 1)
    if scene.metadata.get('dynamic_jaw_friction', False) or coarse_hold:
        # A slipping grasp still carries a finite kinetic friction budget.
        # Only physical compression on both opposed pads can support it.
        thickness = soft.shape_margin
        compression = .5 * ((old_depth - thickness).clamp_min(0.) + (new_depth - thickness).clamp_min(0.))
        real_friction = (compression[:, None] * contacts.soft_material.stiffness * contacts.soft_material.friction
                         * (belongs[None] & facing & eligible[:, None]))
        remaining = 2. * dt * real_friction.sum(-1).amin(-1, keepdim=True) / geometry['mass'].sum()
        sliding = coherent & ~settled
        target = -slip
        if fit_coarse_bulk:
            # Fit the translation as well as the contact drift with the
            # same impulse. Project away any component doing positive
            # work against the measured slip before spending the cone.
            tangent_drift = drift - (drift * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
            target = -.25 * slip - .75 * tangent_drift
            unit_slip = F.normalize(slip, dim=-1)
            target = target - (target * unit_slip).sum(-1, keepdim=True).clamp_min(0.) * unit_slip
        correction = correction + limit_vector(target, remaining[..., None]) * sliding[:, None, None]
    if bulk_friction:
        drift = drift + correction
        drift = drift - (drift * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
        remaining = (budget - correction.norm(dim=-1)).clamp_min(0.)
        stationary = settled & (body_motion.norm(dim=-1).amax(-1) <= .018)
        correction = correction + limit_vector(-drift, remaining[..., None]) * stationary[:, None, None]
    linear_transport, linear_rate = (value[:, None] for value in correction.unbind(1))
    if scene.metadata.get('settled_grasp_torsion', False):
        compression = .5 * ((old_depth - soft.shape_margin).clamp_min(0.)
                            + (new_depth - soft.shape_margin).clamp_min(0.))
        remaining_friction = (compression[:, None] * contacts.soft_material.stiffness
                              * contacts.soft_material.friction * (belongs[None] & facing & eligible[:, None]))
        still = settled & (body_motion.norm(dim=-1).amax(-1) <= .018)
        shift, angular = _settled_grasp_torsion(
            start, endpoint, geometry, before[:, :, 1], axis, soft.normal,
            tangent, correction, remaining_friction, still, dt)
        if bool((angular.abs() > 1e-10).any()):
            key = 'settled_grasp_torsion_applications'
            scene.metadata[key] = scene.metadata.get(key, 0) + 1
        return dt * linear_transport + shift, linear_rate + angular
    return dt * linear_transport, linear_rate


def project_accepted_grasp_rates(scene, start, state, contacts, accepted, dt):
    """Apply the tangent rate bound using the pose after contact retraction."""
    geometry = scene.material_momentum_geometry
    count = len(geometry['mass'])
    points, _, depth = contacts.soft.geometry(start, scene.body_com, jacobian=False)
    eligible = _mesh_eligibility(scene, start, contacts.soft)
    floor = floor_gaps(start.x[:, :count].float(), geometry)
    _, correction = settled_grasp_motion(scene, start, state, contacts, geometry, floor, state.v, dt,
                                          (points, depth, eligible))
    velocity = torch.cat((state.v[:, :count] + correction * accepted[:, None, None], state.v[:, count:]), 1)
    return State(state.x, state.q, velocity, state.omega, state.history)


def project_jaw_normal(scene, endpoint, contacts, geometry, dt, eligible, *, include_spin=False):
    """Correct the bulk response to unequal opposing normal loads."""
    from .inertial_motion_readout import limit_vector

    soft = contacts.soft
    jaws = geometry['jaws']
    owner = soft.ports.owners[:, 0]
    axis = F.normalize(endpoint.x[:, jaws[1]] - endpoint.x[:, jaws[0]], dim=-1)
    direction = axis @ soft.normal.T
    facing = ((owner == jaws[0]) & (direction > .75)) | ((owner == jaws[1]) & (direction < -.75))
    points, _, depth = soft.geometry(endpoint, scene.body_com, jacobian=False)
    stiffness = contacts.soft_material.stiffness * (facing & eligible & (depth > 0.))
    load = stiffness * depth.clamp_min(0.)
    mass = geometry['mass'].sum()
    if include_spin:
        n = len(geometry['weights'])
        center = mean(endpoint.x[:, :n], geometry)
        lever = points[:, :, 1] - center[:, None]
        angular_jacobian = torch.linalg.cross(lever, soft.normal.expand_as(lever))
        jacobian = torch.cat((direction[..., None], angular_jacobian), -1)
        weighted = jacobian * stiffness[..., None]
        offset = endpoint.x[:, :n] - center[:, None]
        second = offset.transpose(-1, -2) @ (offset * geometry['mass'][..., None])
        eye = torch.eye(3, device=second.device, dtype=second.dtype)
        inertia = second.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * eye - second
        metric = torch.nn.functional.pad(inertia, (1, 0, 1, 0))
        metric[:, 0, 0] = mass
        system = metric / dt**2 + jacobian.transpose(-1, -2) @ weighted
        residual = (load[..., None] * jacobian).sum(-2)
        correction = torch.linalg.solve_ex(system, residual[..., None]).result[..., 0]
        shift = correction[:, 0].clamp(-.0005, .0005)[:, None] * axis
        spin = limit_vector(correction[:, 1:], .005)
        delta = shift[:, None] + so3.rotate(so3.exp(spin)[:, None], offset) - offset
        return delta
    tangent = mass / dt**2 + (stiffness * direction.square()).sum(-1)
    correction = ((load * direction).sum(-1) / tangent).clamp(-.0005, .0005)
    return (correction[:, None] * axis)[:, None]


def attach(head, geometry, scene, start, endpoint, predicted_rate, dt, *, contacts=None, finer_readout=None):
    """Replace the bulk endpoint while retaining the shared material deformation."""
    n = len(geometry['weights'])
    position = start.x[:, :n]
    center = mean(position, geometry)
    velocity = mean(start.v[:, :n], geometry)
    jaws = geometry['jaws']
    previous = position - center[:, None]
    incoming = start.v[:, :n] - velocity[:, None]
    if finer_readout is None:
        strain = getattr(scene, 'material_strain_readout', None)
        readout_dt = scene.metadata.get('material_readout_dt', DT)
    else:
        head, strain, readout_dt = finer_readout
    jaw_x, jaw_q, jaw_v = (value[:, jaws].float() for value in (start.x, start.q, start.v))
    position_f32, center_f32 = position.float(), center.float()
    native_gaps = 'pad_offset' not in geometry
    normal_projection = scene.metadata.get('project_material_jaw_normal', False) and contacts is not None
    friction_projection = scene.metadata.get('settled_grasp_friction', False) and contacts is not None
    if native_gaps or friction_projection:
        points, _, depth = contacts.soft.geometry(start, scene.body_com, jacobian=False)
    if native_gaps or normal_projection or friction_projection:
        eligible = _mesh_eligibility(scene, start, contacts.soft)
    if not native_gaps:
        gaps, floor = surface_gaps(position_f32, jaw_x, jaw_q, geometry)
    else:
        gaps = candidate_gaps(scene, start, contacts.soft, geometry, sample=(depth, eligible))
        floor = floor_gaps(position_f32, geometry)
    contact = local_frame(jaw_x), gaps, floor
    fraction = 1. if abs(dt-readout_dt) < 1e-10 else dt/readout_dt
    target, rate = head(center_f32, velocity.float(), position_f32, jaw_x, jaw_q, jaw_v, geometry, dt,
                        bilateral=scene.metadata.get('material_momentum_bilateral_support', False),
                        contact=contact, residual_fraction=fraction,
                        floor_overlap=scene.metadata.get('material_floor_overlap_limit_m', .00025),
                        static_friction=scene.metadata.get('material_static_friction', False))
    if strain is None:
        shape = endpoint.x[:, :n] - mean(endpoint.x[:, :n], geometry)[:, None]
        learned_rate = predicted_rate[:, :n, :3]
        relative = learned_rate - mean(learned_rate, geometry)[:, None]
    else:
        shape, relative = strain(previous.float(), incoming.float(), center_f32, jaw_x, jaw_q, jaw_v,
                                 geometry, scene.material_strain_topology, contact=contact, dt=readout_dt)
        shape, relative = shape.to(previous), relative.to(incoming)
        if fraction != 1.:
            # Continue the current velocity and scale only the learned
            # acceleration and its contribution to displacement.
            shape = previous + dt*incoming + fraction**2*(shape-previous-readout_dt*incoming)
            relative = incoming + fraction*(relative-incoming)
    blend = bound_shape(scene, previous, shape)[:, None, None]
    x = torch.cat((target[:, None] + previous + blend * (shape - previous), endpoint.x[:, n:]), 1)
    v = torch.cat((rate[:, None] + incoming + blend * (relative - incoming), predicted_rate[:, n:, :3]), 1)
    result = State(x, endpoint.q, endpoint.v, endpoint.omega, endpoint.history)
    if normal_projection:
        include_spin = scene.metadata.get('project_material_jaw_spin', False)
        sweeps = scene.metadata.get('material_jaw_normal_sweeps', 1)
        jaw_reference = result.x[:, :n]
        for sweep in range(sweeps):
            active = eligible if sweep == 0 else _mesh_eligibility(scene, result, contacts.soft)
            correction = project_jaw_normal(scene, result, contacts, geometry, dt, active, include_spin=include_spin)
            x = torch.cat((x[:, :n] + correction, x[:, n:]), 1)
            if sweeps > 1:
                from .inertial_motion_readout import limit_vector
                x = torch.cat((jaw_reference + limit_vector(x[:, :n] - jaw_reference, .0005), x[:, n:]), 1)
            result = State(x, endpoint.q, endpoint.v, endpoint.omega, endpoint.history)
        if sweeps == 1:
            velocity_change = correction / dt
        else:
            velocity_change = (x[:, :n] - jaw_reference) / dt
        v = torch.cat((v[:, :n] + velocity_change, v[:, n:]), 1)
    if friction_projection:
        displacement, rate = settled_grasp_motion(scene, start, result, contacts, geometry, floor, v, dt,
                                                   (points, depth, eligible))
        x = torch.cat((x[:, :n] + displacement, x[:, n:]), 1)
        if not scene.metadata.get('settled_grasp_terminal_rate', False):
            v = torch.cat((v[:, :n] + rate, v[:, n:]), 1)
        result = State(x, endpoint.q, endpoint.v, endpoint.omega, endpoint.history)
    return result, torch.cat((v, predicted_rate[..., 3:]), -1), blend.amin()
def needs_finer_material_step(scene, state, dt, *, depth=None, realized_slip=None):
    """Keep approaching driven material contacts at the finer trained interval."""
    margin = scene.metadata.get('finer_material_contact_approach_m')
    fine = getattr(scene, 'finer_material_readout', None)
    if margin is None or fine is None or dt <= fine[2] + 1e-12:
        return False
    from .actuated_response import actuated_nodes

    contacts = scene.candidates
    soft = contacts.soft
    owners = soft.ports.owners[:, 0]
    point = None
    if depth is None:
        point, _, depth = soft.geometry(state, scene.body_com, jacobian=False)
    driven = scene.movable[owners] & actuated_nodes(scene)[owners] & (contacts.soft_material.stiffness > 0.)
    imminent = driven & (depth > soft.shape_margin - margin)
    speed = scene.metadata.get('finer_material_relative_speed_m_s')
    if speed is None or not bool(imminent.any()):
        return bool(imminent.any())
    if point is None:
        point = soft.geometry(state, scene.body_com, jacobian=False)[0]
    lever = point[:, :, 0] - state.x[:, owners]
    rigid_rate = state.v[:, owners] + torch.linalg.cross(state.omega[:, owners], lever)
    rigid_rate = rigid_rate + so3.rotate(state.q[:, owners], soft.body_local_velocity[None])
    weights = soft.ports.weights[:, 1, 1:]
    vertices = soft.corners.clamp_min(0)
    material_rate = (state.v[:, vertices] * weights[..., None]).sum(-2)
    relative_rate = material_rate - rigid_rate
    refine = relative_rate.norm(dim=-1) > speed
    closing_speed = scene.metadata.get('finer_material_normal_speed_m_s')
    if scene.metadata.get('finer_material_contact_work', False):
        # A separating, unloaded witness cannot exchange friction work.
        # Keep fast slip on already loaded rows and any approaching row
        # that can enter physical contact in the requested interval.
        physical_depth = depth - soft.shape_margin
        closing = -(relative_rate * soft.normal).sum(-1)
        loaded = physical_depth >= 0.
        approaching = (closing > 0.) & (physical_depth + dt * closing >= 0.)
        if soft.mesh_force_filter is not None:
            eligible = soft.mesh_force_filter(state, scene.body_com)
            loaded = loaded & eligible
        if realized_slip is not None:
            # The previous accepted displacement measures sliding during a
            # fixed motor command. Incoming normal approach still uses the
            # current velocity so a new impact can request subdivision.
            linear, angular = realized_slip
            realized_jaw = linear[:, owners] + torch.linalg.cross(angular[:, owners], lever)
            realized_jaw = realized_jaw + so3.rotate(state.q[:, owners], soft.body_local_velocity[None])
            realized_material = (linear[:, vertices] * weights[..., None]).sum(-2)
            refine = (realized_material - realized_jaw).norm(dim=-1) > speed
        closing_limit = speed if closing_speed is None else closing_speed
        return bool((imminent & ((loaded & refine) | (approaching & (closing > closing_limit)))).any())
    if closing_speed is not None:
        closing = -(relative_rate * soft.normal).sum(-1)
        refine = refine | (closing > closing_speed)
    return bool((imminent & refine).any())
