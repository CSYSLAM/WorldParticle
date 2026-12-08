"""Time-scaled joint position/endpoint-velocity chart for neural cloth.

This parameterizes N's increment; it never changes an accepted history,
queries contacts, smooths a trajectory or solves another physical system.
"""
import torch
from torch import nn


class PinnedSurfaceTransport(nn.Module):
    """Decode distributed material motion from shared tokens and actual moving clamps."""

    def __init__(self, width):
        super().__init__()
        self.response = nn.Sequential(
            nn.LayerNorm(width + 4), nn.Linear(width + 4, 64), nn.SiLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def forward(self, scene, start, forecast, latent, dt):
        from . import math3d as so3
        from .inertial_motion_readout import limit_vector, local_lengths
        from .shell_contact_stability import two_clamp_plan

        if getattr(scene, 'fixed_particle_ids', None) is None or len(scene.fixed_particle_ids) < 4:
            return None
        plan = two_clamp_plan(scene)
        if plan is None:
            return None
        pins, groups, directions, fraction = plan
        history = start.history or {}
        previous = history.get('pin_x_prev')
        if previous is None:
            return None
        prescribed = forecast.x[:, pins]
        fields = []
        for group, pair in zip(groups, directions, strict=True):
            old_center = previous[:, group].mean(1, keepdim=True)
            new_center = prescribed[:, group].mean(1, keepdim=True)
            old_dir = torch.nn.functional.normalize(previous[:, pair[1]] - previous[:, pair[0]], dim=-1)
            new_dir = torch.nn.functional.normalize(prescribed[:, pair[1]] - prescribed[:, pair[0]], dim=-1)
            rotation = so3.normalize(torch.cat((torch.linalg.cross(old_dir, new_dir),
                                                1. + (old_dir * new_dir).sum(-1, keepdim=True)), -1))
            offset = start.x - old_center
            fields.append(so3.rotate(rotation[:, None], offset) - offset + (new_center - old_center))
        longitudinal = fraction[None, :, None].expand(len(start.x), -1, -1)
        fields = torch.stack((fields[0] * (1. - longitudinal), fields[1] * longitudinal), -2)
        length = local_lengths(scene)[None, :, None]
        magnitude = fields.norm(dim=-1) / length
        clock = torch.full_like(longitudinal, 120. * dt)
        packet = torch.cat((latent, torch.cat((longitudinal, magnitude, clock), -1).to(latent)), -1)
        coefficients = self.response(packet).tanh().to(fields).unflatten(-1, (2, 2))
        update = (coefficients[..., None] * fields.unsqueeze(-3)).sum(-2)
        mobile = scene.movable & (scene.kind == 1)
        editable = mobile[None, :, None]
        initialized = history.get('pin_initialized')
        if initialized is not None:
            editable = editable & initialized.reshape(-1, 1, 1)
        shift = limit_vector(update[..., 0, :], .2 * length) * editable
        rate = limit_vector(update[..., 1, :], .2 * length) * editable / dt
        return torch.nn.functional.pad(shift, (0, 3)), torch.nn.functional.pad(rate, (0, 3))


class PinnedSurfaceSpanResponse(nn.Module):
    """Decode broad transverse motion for a sheet held between two clamps."""

    def __init__(self, width):
        super().__init__()
        self.response = nn.Sequential(nn.LayerNorm(width + 4), nn.Linear(width + 4, 64),
                                      nn.SiLU(), nn.Linear(64, 2))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    @staticmethod
    def _sections(scene):
        from .shell_contact_stability import two_clamp_plan

        generation = getattr(scene, 'static_geometry_generation', 0)
        cached = getattr(scene, '_pinned_surface_sections', None)
        if cached is not None and cached[0] == generation:
            return cached[1]
        plan = two_clamp_plan(scene)
        sections = None
        if plan is not None:
            pins, groups, pairs, fraction = plan
            rest = scene.rest_x
            centers = [rest[pins[group]].mean(0) for group in groups]
            axis = torch.nn.functional.normalize(centers[1] - centers[0], dim=-1)
            cross_axis = rest[pins[pairs[0][1]]] - rest[pins[pairs[0][0]]]
            cross_axis = cross_axis - (cross_axis @ axis) * axis
            if bool(cross_axis.norm() > 1e-8):
                length_bins = 17
                mobile = scene.movable & (scene.kind == 1)
                index = (fraction * (length_bins - 1)).round().long()
                weight = torch.where(mobile, scene.mass, 0.)
                total = weight.new_zeros(length_bins).index_add(0, index, weight)
                coordinate = rest @ torch.nn.functional.normalize(cross_axis, dim=-1)
                means = weight.new_zeros(length_bins).index_add(0, index, weight * coordinate)
                centered = coordinate - (means / total.clamp_min(1e-20))[index]
                spread = weight.new_zeros(length_bins).index_add(0, index, weight * centered.square())
                leverage = weight * centered / spread[index].clamp_min(1e-20)
                sections = index, centered, fraction, mobile & (spread[index] > 1e-20), leverage, length_bins
        scene._pinned_surface_sections = generation, sections
        return sections

    def forward(self, scene, start, latent, dt):
        from .inertial_motion_readout import limit_vector, local_lengths

        plan = self._sections(scene)
        if plan is None:
            return None
        index, offset, fraction, mobile, leverage, count = plan
        with torch.no_grad():
            # The weighted fit measures the current transverse direction and
            # span of each strip directly from the accepted material nodes.
            shift = start.x.new_zeros((len(start.x), count, 3)).index_add(
                1, index, start.x * leverage[None, :, None])
            rate = start.x.new_zeros((len(start.x), count, 3)).index_add(
                1, index, start.v * leverage[None, :, None])
            stretch = shift.norm(dim=-1)
            axis = shift / stretch.clamp_min(1e-12)[..., None]
            extension = dt * (rate * axis).sum(-1)
            defect = (1. - stretch[:, index]).clamp(-1., 1.)
            section_basis = offset[None, :, None] * axis[:, index] * defect[..., None]
            window = 4. * fraction * (1. - fraction) * mobile
            section_basis = section_basis * window[None, :, None]
            packet = torch.stack((defect, extension[:, index], fraction.expand_as(defect),
                                  torch.full_like(defect, 120. * dt)), -1)
        weights = self.response(torch.cat((latent, packet.to(latent)), -1)).tanh().to(section_basis)
        movement = (120. * dt) ** 2 * weights[..., None] * section_basis[:, :, None]
        bound = .15 * local_lengths(scene)[None, :, None]
        shift, rate = movement.unbind(2)
        return (torch.nn.functional.pad(limit_vector(shift, bound), (0, 3)),
                torch.nn.functional.pad(limit_vector(rate, bound) / dt, (0, 3)))


class PinnedSurfaceTwistResponse(nn.Module):
    """Read learned strip rotation from the live angular deflection of a held sheet."""

    def __init__(self, width):
        super().__init__()
        self.response = nn.Sequential(nn.LayerNorm(width + 6), nn.Linear(width + 6, 64),
                                      nn.SiLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def forward(self, scene, start, forecast, latent, dt):
        from .inertial_motion_readout import limit_vector, local_lengths
        from .shell_contact_stability import two_clamp_plan

        sections = PinnedSurfaceSpanResponse._sections(scene)
        if sections is None:
            return None
        index, offset, fraction, mobile, leverage, count = sections
        pins, groups, pairs, _ = two_clamp_plan(scene)
        cached = getattr(scene, '_pinned_twist_strip_indices', None)
        if cached is None or cached[0] is not sections:
            occupied = torch.bincount(index[mobile], minlength=count) > 0
            strips = torch.where(occupied)[0]
            strip_index = (occupied.long().cumsum(0) - 1).clamp_min(0)[index]
            cached = scene._pinned_twist_strip_indices = sections, strips, strip_index
        _, strips, strip_index = cached
        if len(strips) < 2:
            return None
        with torch.no_grad():
            pairs = torch.stack(pairs)
            rest_spans = scene.rest_x[pins[pairs[:, 1]]] - scene.rest_x[pins[pairs[:, 0]]]
            sign = torch.where((rest_spans[0] * rest_spans[1]).sum() < 0., -1., 1.)
            fixed = forecast.x[:, pins]
            first, last = (fixed[:, group].mean(1) for group in groups)
            longitudinal = torch.nn.functional.normalize(last - first, dim=-1)[:, None]
            left = fixed[:, pairs[0, 1]] - fixed[:, pairs[0, 0]]
            right = sign * (fixed[:, pairs[1, 1]] - fixed[:, pairs[1, 0]])
            slope = start.x.new_zeros((len(start.x), count, 3)).index_add(
                1, index, start.x * leverage[None, :, None])
            ordered = torch.cat((left[:, None], slope[:, strips], right[:, None]), dim=1)
            transverse = ordered - (ordered * longitudinal).sum(-1, keepdim=True) * longitudinal
            widths = transverse.norm(dim=-1)
            direction = transverse / widths.clamp_min(1e-12)[..., None]
            earlier, later = direction[:, :-1], direction[:, 1:]
            sine = (torch.linalg.cross(earlier, later) * longitudinal).sum(-1)
            cosine = (earlier * later).sum(-1)
            # Accumulate neighboring rotations in material order. This
            # keeps the live winding when the two boundary angles differ
            # by more than half a turn.
            angles = torch.atan2(sine, cosine).cumsum(dim=-1)
            total = angles[:, -1:]
            defect = fraction[None] * total - angles[:, strip_index]
            torsion = defect.sin()
            rotation = transverse[:, 1:-1][:, strip_index]
            window = (4. * fraction * (1. - fraction) * mobile)[None, :, None]
            valid = (widths > 1e-8).all(-1, keepdim=True)
            window = window * valid[..., None]
            lever = offset[None, :, None] * window
            tangent = torch.linalg.cross(longitudinal.expand_as(rotation), rotation)
            angular_basis = lever * tangent * torsion[..., None]
            span_basis = lever * rotation * (1. - defect.cos())[..., None]
            basis = torch.stack((angular_basis, span_basis), dim=-2)
            packet = torch.stack((torsion, defect.cos(), widths[:, 1:-1][:, strip_index] - 1.,
                                  fraction.expand_as(defect), (total / torch.pi).expand_as(defect),
                                  torch.full_like(defect, 120. * dt)), dim=-1)
        weights = self.response(torch.cat((latent, packet.to(latent)), dim=-1)).tanh().to(basis)
        movement = (120. * dt)**2 * torch.einsum('bnrk,bnkd->bnrd', weights.unflatten(-1, (2, 2)), basis)
        bound = .2 * local_lengths(scene)[None, :, None]
        shift, rate = movement.unbind(2)
        return (torch.nn.functional.pad(limit_vector(shift, bound), (0, 3)),
                torch.nn.functional.pad(limit_vector(rate, bound) / dt, (0, 3)))


class SurfaceStrainResponse(nn.Module):
    """Read learned membrane motion in the current intrinsic strain directions."""

    def __init__(self, width, *, pinned_only=False, require_payload_contact=False, exclude_payload_contact=False):
        super().__init__()
        if require_payload_contact and exclude_payload_contact:
            raise ValueError('Select one payload contact condition')
        self.pinned_only = pinned_only
        self.require_payload_contact = require_payload_contact
        self.exclude_payload_contact = exclude_payload_contact
        self.node_features = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32))
        self.response = nn.Sequential(nn.LayerNorm(36), nn.Linear(36, 64),
                                      nn.SiLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def forward(self, scene, start, latent, dt, *, contact=None):
        from .inertial_motion_readout import limit_vector, local_lengths

        if not len(scene.triangles) or (self.pinned_only and not len(scene.fixed_particle_ids)):
            return None
        if self.exclude_payload_contact and not hasattr(scene, 'pinned_shell_box'):
            return None
        enabled = None
        if self.require_payload_contact or self.exclude_payload_contact:
            loaded = _loaded_shell_payload(scene, contact, len(start.x))
            enabled = ~loaded if self.exclude_payload_contact else loaded
            if not bool(enabled.any()):
                return None
        faces = scene.triangles
        points = start.x[:, faces]
        edges = (points[:, :, 1:] - points[:, :, :1]).transpose(-1, -2)
        gradient = edges @ scene.tri_Dm
        metric = gradient.transpose(-1, -2) @ gradient
        mean = metric.diagonal(dim1=-2, dim2=-1).mean(-1)
        eye = torch.eye(2, device=points.device, dtype=points.dtype)
        shear = mean[..., None, None] * eye - metric
        iso = gradient * (1. - mean)[..., None, None]
        dev = gradient @ shear
        stiffness = torch.log1p(scene.tri_material[:, 0].clamp_min(0.)) / 8.
        clock = torch.full_like(mean, 120. * dt)
        scalars = torch.stack((mean - 1., shear.square().sum((-1, -2)),
                               stiffness[None].expand_as(mean), clock), -1)
        encoded = torch.cat((self.node_features(latent)[:, faces].mean(2), scalars.to(latent)), -1)
        coefficients = self.response(encoded).tanh().to(points).unflatten(-1, (2, 2))
        basis = torch.stack((iso, dev), -3) @ scene.tri_Dm.transpose(-1, -2)[None, :, None]
        basis = basis.transpose(-1, -2)
        corners = torch.cat((-basis.sum(-2, keepdim=True), basis), -2)
        local = torch.einsum('bfkh,bfhij->bfkij', coefficients, corners) * scene.tri_area[None, :, None, None, None]
        local = local.transpose(2, 3).flatten(1, 2)
        indices = faces.flatten()
        movement = points.new_zeros((len(points), scene.n, 2, 3)).index_add(1, indices, local)
        mobile = scene.movable & (scene.kind == 1)
        bound = .18 * local_lengths(scene)[None, :, None, None]
        if self.pinned_only:
            valence = torch.bincount(indices, minlength=scene.n).clamp_min(1).to(movement)
            movement = movement * (120. * dt) ** 2 / valence[None, :, None, None]
            movement = limit_vector(movement, bound) * mobile[None, :, None, None]
        else:
            mass = scene.mass
            surface_mass = torch.where(mobile, mass, 0.).sum() / mobile.sum().clamp_min(1)
            mobility = torch.where(mobile, surface_mass / mass.clamp_min(1e-20), 0.)
            movement = movement * mobility[None, :, None, None] * (120. * dt) ** 2
            # One scale per displacement or rate keeps the mass-weighted
            # sum and moment of the assembled internal face forces intact.
            scale = (bound / movement.norm(dim=-1, keepdim=True).clamp_min(1e-20)).amin(1, keepdim=True)
            movement = movement * scale.clamp_max(1.)
        if enabled is not None:
            movement = movement * enabled[:, None, None, None]
        shift, rate = movement.unbind(2)
        return torch.nn.functional.pad(shift, (0, 3)), torch.nn.functional.pad(rate / dt, (0, 3))


class SurfaceCurvatureResponse(nn.Module):
    """Read material-dependent hinge motion from existing shared node tokens."""

    def __init__(self, width, *, protect_driven_contacts=False, require_payload_contact=False,
                 require_opposed_grasp=False):
        super().__init__()
        self.protect_driven_contacts = protect_driven_contacts
        self.require_payload_contact = require_payload_contact
        self.require_opposed_grasp = require_opposed_grasp
        self.node_features = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32))
        self.response = nn.Sequential(nn.LayerNorm(70), nn.Linear(70, 64),
                                      nn.SiLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def forward(self, scene, start, latent, dt, *, contact=None):
        from .bending_angle import difference
        from .inertial_motion_readout import local_lengths
        from .material_damping import dihedral, dihedral_gradient

        hinges = getattr(scene, 'bending_indices', ())
        if not len(hinges):
            return None
        loaded = None
        if self.require_payload_contact:
            loaded = _loaded_shell_payload(scene, contact, len(start.x))
            if not bool(loaded.any()):
                return None
        ids = scene.bend_edges[hinges]
        with torch.no_grad():
            grasp_weight = None
            if self.require_opposed_grasp:
                grasp_weight = self._opposed_grasp_hinge_weight(scene, start, contact, ids)
                if grasp_weight is None:
                    return None
            points = start.x[:, ids]
            angle = difference(scene, dihedral(points), scene.bend_angle[hinges])
            derivative = dihedral_gradient(points)
            angular_step = dt * (start.v[:, ids] * derivative).sum((-2, -1))
            angular_feature = angular_step.tanh()
            material = torch.log1p(scene.bend_material[hinges, :2].clamp_min(0.))
            stiffness, damping = material[None].expand(len(points), -1, -1).unbind(-1)
            scalars = torch.stack((angle.sin(), angle.cos() - 1., angular_feature,
                                   stiffness, damping, torch.full_like(angle, 120. * dt)), -1)
            direction = torch.stack((angle.tanh(), angular_feature), -1)
            if grasp_weight is not None:
                direction = direction * grasp_weight[..., None]
            elif self.protect_driven_contacts and hasattr(getattr(scene, 'candidates', None), 'soft'):
                from .shell_contact_stability import loaded_driven_shell_vertices

                contact = loaded_driven_shell_vertices(scene, start, scene.candidates, proximity=.0006)
                direction = direction * (~contact[:, ids].any(-1))[..., None]
            mobile = scene.movable & (scene.kind == 1)
            mass = scene.mass
            inverse = torch.where(mobile, mass.clamp_min(1e-20).reciprocal(), 0.)[ids]
            mobility = (derivative.square().sum(-1) * inverse).sum(-1, keepdim=True)
            basis = (derivative * inverse[..., None]) / mobility.clamp_min(1e-20)[..., None]
        # Preserve the distinction between the common edge and the two
        # opposite vertices while using one readout for all edge orderings.
        feature = self.node_features(latent)[:, ids]
        encoded = torch.cat((feature[:, :, :2].mean(2), feature[:, :, 2:].mean(2),
                             scalars.to(latent)), -1)
        coefficients = self.response(encoded).tanh().to(basis).unflatten(-1, (2, 2))
        amplitude = (coefficients * direction[..., None, :]).sum(-1) * (120. * dt) ** 2
        local = basis[:, :, :, None] * amplitude[:, :, None, :, None]
        movement = basis.new_zeros((len(basis), scene.n, 2, 3)).index_add(
            1, ids.flatten(), local.flatten(1, 2))
        # A common scale preserves the internal force and torque cancellations
        # for a shell with no prescribed vertices.
        bound = .12 * local_lengths(scene)[None, :, None, None]
        scale = (bound / movement.norm(dim=-1, keepdim=True).clamp_min(1e-20)).amin(1, keepdim=True)
        shift, rate = (movement * scale.clamp_max(1.)).unbind(2)
        if loaded is not None:
            shift = shift * loaded[:, None, None]
            rate = rate * loaded[:, None, None]
        return torch.nn.functional.pad(shift, (0, 3)), torch.nn.functional.pad(rate / dt, (0, 3))

    @staticmethod
    def _opposed_grasp_hinge_weight(scene, start, contact, hinges):
        from .actuated_response import material_boundary_nodes
        from .surface_dynamics_decoder import SurfaceDynamicsDecoder
        from .surface_residual_activation import suspended_grasp_confidence

        if contact is None or 'soft_rows' not in contact:
            return None
        grouping = SurfaceDynamicsDecoder.material_groups(scene, object_scale=True)
        cached = getattr(scene, '_grasp_curvature_shell_vertices', None)
        if cached is None or cached[0] is not grouping:
            vertices = torch.where(scene.movable & (scene.kind == 1))[0]
            cached = scene._grasp_curvature_shell_vertices = (grouping, vertices)
        vertices = cached[1]
        if not len(vertices):
            return None
        grasp = suspended_grasp_confidence(scene, contact, vertices, start.x, require_lift=False)
        node_weight = start.x.new_zeros(len(start.x), scene.n).index_copy(1, vertices, grasp[..., 0])
        protected = material_boundary_nodes(scene, contact, start.x)
        # Apply one weight per hinge to preserve internal force and torque.
        return node_weight[:, hinges].amax(dim=-1) * (~protected[:, hinges].any(dim=-1))


def _loaded_shell_payload(scene, contact, batches):
    """Use actual compressive shell witnesses from the causal contact packet."""
    from .actuated_response import actuated_nodes

    candidates = getattr(scene, 'candidates', None)
    if contact is None or 'soft_rows' not in contact or not hasattr(candidates, 'soft'):
        return scene.movable.new_zeros(batches)
    soft = candidates.soft
    owner = soft.ports.owners[:, 0]
    rigid_payload = scene.body[owner] & scene.movable[owner] & ~actuated_nodes(scene)[owner]
    shell = (scene.kind[soft.ports.ids] == 1) & (soft.ports.weights[:, 1] > 0.)
    relevant = rigid_payload & shell.any(dim=-1)
    rows = contact['soft_rows']
    loaded = (rows['raw_depth'] > soft.shape_margin) & (rows['normal_load'] > 0.)
    if 'force_eligible' in rows:
        loaded = loaded & rows['force_eligible']
    return (loaded & relevant).any(dim=-1)


def material_endpoint_field(scene,state,features,dt,output_ids,field,contact=None):
    """Anisotropic NEW velocity residual, with no force/metric assembly.

    Dimensionless membrane/bending frequencies already available as model
    inputs scale tangential/normal authority separately. Actuated contacts
    retain full raw authority; their separate friction/normal map bounds it.
    This does not project the accepted cloth state or alter the parent field.
    """
    from .surface_material_features import normalized_material
    from .actuated_response import material_boundary_nodes
    faces=scene.triangles[(scene.kind[scene.triangles]==1).all(-1)]
    points=state.x[:,faces]
    area=torch.linalg.cross(points[:,:,1]-points[:,:,0],points[:,:,2]-points[:,:,0])
    normals=torch.zeros_like(state.x).index_add(1,faces.flatten(),area[:,:,None,:].expand(-1,-1,3,-1).flatten(1,2))
    normals=torch.nn.functional.normalize(normals[:,output_ids],dim=-1,eps=1e-12)
    material=normalized_material(scene,features,dt)[:,output_ids].to(field)
    coefficient=torch.expm1(8*material).clamp_min(0)
    tangent_scale=torch.rsqrt(1+coefficient[...,:1])
    normal_scale=torch.rsqrt(1+coefficient[...,2:3])
    value=field[:,output_ids,:3]
    normal=(value*normals).sum(-1,keepdim=True)*normals
    filtered=(value-normal)*tangent_scale+normal*normal_scale
    boundary=material_boundary_nodes(scene,contact,state.x)[:,output_ids]
    filtered=torch.where(boundary[...,None],value,filtered)
    return field.index_copy(1,output_ids,torch.cat((filtered,field[:,output_ids,3:]),-1))


def bounded_endpoint_residual(base,raw,limit):
    """Add a separate learned endpoint increment with exact zero migration.

    The caller supplies an O(h) physical speed envelope. Unlike enlarging
    the old response's smooth bound, a zero extra field leaves base exact.
    The final radial cap prevents the two fields exceeding that envelope.
    """
    tiny=torch.finfo(base.dtype).tiny
    residual=raw*(limit/(raw.square().sum(-1,keepdim=True)+limit.square()+tiny).sqrt())
    proposed=base+residual
    return proposed*(limit/proposed.norm(dim=-1,keepdim=True).clamp_min(tiny)).clamp_max(1)


def coupled_increment(scene,start,delta,velocity,seed_velocity,dt,ids,*,factor=1.5,version=1,defect_budget_scale=None):
    if version not in (1,2,3) or factor<=0:
        raise ValueError('A supported surface chart and positive defect factor are required')
    if not len(ids):return delta
    seed=seed_velocity[:,ids,:3]
    gravity=scene.gravity.to(delta)
    if gravity.ndim==1:gravity=gravity[None,None]
    elif gravity.ndim==2:gravity=gravity[None] if len(gravity)==1 else gravity[None,ids]
    else:gravity=gravity[:,ids]
    gravity=gravity.norm(dim=-1,keepdim=True)
    dv=velocity[:,ids,:3]
    if version==1:
        change=(seed-start.v[:,ids]).norm(dim=-1,keepdim=True)
        integral=.5*dt*dv
    else:
        # A1 velocity is (x_A1-x_start)/h. Therefore x_new equals
        # x_start+h*v_endpoint+learned_defect, not a midpoint increment.
        change=(seed+dv.detach()-start.v[:,ids]).norm(dim=-1,keepdim=True)
        if version==3:
            # A coarse predictor's endpoint error also estimates unresolved
            # within-step motion. This retains genuine impact/oscillation
            # defects when the two physical endpoint velocities nearly agree.
            change=change+dv.detach().norm(dim=-1,keepdim=True)
        integral=dt*dv
    budget=factor*dt*(change+gravity*dt)
    if defect_budget_scale is not None:budget=budget*defect_budget_scale
    defect=delta[:,ids,:3]-integral
    # Smooth bounded learned quadrature defect, with finite gradients even
    # for an excessive raw proposal. For finite acceleration its scale is
    # O(h^2); a zero NN remains exactly zero, including in gravity.
    denominator=(defect.square().sum(-1,keepdim=True)+budget.square()+torch.finfo(delta.dtype).tiny).sqrt()
    translated=integral+defect*(budget/denominator)
    field=torch.cat((translated,delta[:,ids,3:]),-1)
    return delta.index_copy(1,ids,field)
