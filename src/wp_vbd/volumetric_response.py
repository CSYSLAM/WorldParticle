"""Predict separate bulk and internal motion from the shared tetrahedral tokens."""

import torch
from torch import nn

from .data import State
from .inference_kinematics import memoize
from .inertial_motion_readout import limit_vector, local_lengths


def material_groups(scene):
    tets = getattr(scene, 'tets', None)
    if tets is None or tets.numel() == 0:
        return None
    generation = getattr(scene, 'static_geometry_generation', 0)
    cached = getattr(scene, '_volumetric_groups', None)
    if cached is not None and cached[0] == generation:
        return cached[1]
    nodes = tets.flatten().unique()
    mobile = scene.dof[nodes, :3].bool().all(-1)
    objects, groups = scene.object_id[nodes].unique(return_inverse=True)
    group_count = len(objects)
    mass = scene.mass[nodes] * mobile
    total_mass = mass.new_zeros(group_count).index_add(0, groups, mass)
    weights = mass / total_mass[groups].clamp_min(1e-20)
    fixed = torch.zeros(group_count, dtype=torch.long, device=nodes.device)
    free = fixed.index_add(0, groups, (~mobile).long()) == 0
    length = local_lengths(scene)[nodes]
    object_length = length.new_zeros(group_count).index_add(0, groups, weights * length)
    elements = torch.searchsorted(nodes, tets.contiguous())
    plan = nodes, groups, weights, free, mobile, length, object_length, elements
    scene._volumetric_groups = generation, plan
    return plan


def satisfies_element_bounds(scene, start, state):
    def deformation(value):
        vertices = value.x[:, scene.tets]
        edges = (vertices[:, :, 1:] - vertices[:, :, :1]).transpose(-1, -2)
        return edges @ scene.tet_Dm

    reference = memoize('tet_volume_floor_reference', scene, (start.x, scene.tets, scene.tet_Dm), (),
                        lambda: deformation(start))
    floor = determinant(reference).clamp_max(scene.metadata['learned_volume_floor']) - 1e-6
    current = deformation(state)
    volume = determinant(current)
    valid = torch.isfinite(volume) & (volume >= floor)
    stretch_limit = scene.metadata.get('learned_element_stretch_limit')
    if stretch_limit is not None:
        valid = valid & within_element_stretch(current, reference, stretch_limit)
    return valid.all()


def determinant(matrix):
    first, second, third = matrix.unbind(-1)
    return (first * torch.linalg.cross(second, third)).sum(-1)


def _all_gram_rows_below(gram, ceiling):
    # Gershgorin bounds the largest eigenvalue of a symmetric matrix.
    # Keep an arithmetic margin around the original spectral threshold.
    bound = gram.abs().sum(-1).amax(-1)
    margin = 32 * torch.finfo(gram.dtype).eps * bound.clamp_min(1.)
    return bool((bound + margin < ceiling).all())


def within_element_stretch(matrix, reference, limit):
    def gram_with_finiteness(value):
        finite = torch.isfinite(value).all(dim=(-1, -2))
        value = torch.where(finite[..., None, None], value, 0.)
        return value.transpose(-1, -2) @ value, finite

    def reference_ceiling():
        gram, finite = gram_with_finiteness(reference)
        squared = torch.linalg.eigvalsh(gram)[..., -1].masked_fill(~finite, torch.inf)
        return squared.clamp_min(limit**2) + 1e-8

    maximum = memoize('tet_stretch_validation_ceiling', None, (reference,), (limit,), reference_ceiling)
    gram, finite = gram_with_finiteness(matrix)
    if not matrix.is_cuda and not torch.is_grad_enabled():
        if _all_gram_rows_below(gram, maximum) and bool(finite.all()):
            return finite
    return torch.linalg.eigvalsh(gram)[..., -1].masked_fill(~finite, torch.inf) <= maximum


class VolumetricResponse(nn.Module):
    """Mass-weighted translation plus a zero-mean deformation increment."""

    def __init__(self, width):
        super().__init__()
        self.bulk = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 12))
        self.local = nn.Sequential(nn.LayerNorm(width + 4), nn.Linear(width + 4, 96), nn.SiLU(), nn.Linear(96, 16))
        for head in (self.bulk, self.local):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, scene, latent, features, dt, plan):
        nodes, groups, weights, free, mobile, length, object_length, _ = plan
        batch, count = len(latent), len(free)
        polar = features.polar[:, nodes]
        local_basis = torch.cat((polar, features.material_directions[:, nodes, :1],
                                 features.volume_direction[:, nodes, None]), -2)

        def average(field):
            weight_shape = (1, len(nodes)) + (1,) * (field.ndim - 2)
            weighted = field * weights.to(field).view(weight_shape)
            return field.new_zeros(batch, count, *field.shape[2:]).index_add(1, groups, weighted)

        node_latent = latent[:, nodes]
        bulk_basis = average(polar)
        bulk_coefficients = self.bulk(average(node_latent)).tanh().to(polar)
        bulk = torch.einsum('boak,bokd->boad', bulk_coefficients.unflatten(-1, (2, 6)), bulk_basis)
        # Bound translation and local deformation by mesh scale and actual h.
        bulk = limit_vector(bulk, .20) * (object_length * (120 * dt))[None, :, None, None]
        bulk = bulk * free[None, :, None, None]
        shape_inputs = torch.cat((node_latent, features.strain_nodes[:, nodes].to(node_latent),
                                  features.volume_nodes[:, nodes].to(node_latent)), -1)
        local_coefficients = self.local(shape_inputs).tanh().to(polar)
        local = torch.einsum('bnak,bnkd->bnad', local_coefficients.unflatten(-1, (2, 8)), local_basis)
        local = limit_vector(local, .08) * (length * (120 * dt))[None, :, None, None]
        local = (local - average(local)[:, groups]) * mobile[None, :, None, None]
        fields = polar.new_zeros(batch, scene.n, 2, 3).index_copy(1, nodes, local + bulk[:, groups])
        return fields.unbind(-2)


def bound_deformation(scene, start, endpoint, predicted_rate, plan, *, supervise=False, jaw_normal=None):
    """Limit internal volume loss while keeping whole-object transport."""
    nodes, groups, weights, free, mobile, length, _, elements = plan
    before = memoize('tet_projection_start', scene, (start.x, nodes), (), lambda: start.x[:, nodes])
    shift = endpoint.x[:, nodes] - before

    def translation(field):
        center = field.new_zeros(len(field), len(free), 3).index_add(
            1, groups, field * weights[None, :, None])
        return center[:, groups] * (free[groups] & mobile)[None, :, None]

    bulk = translation(shift)
    internal = shift - bulk
    minimum_ratio = scene.metadata.get('learned_volume_floor', .50)
    stretch_limit = scene.metadata.get('learned_element_stretch_limit')
    if stretch_limit is not None and scene.metadata.get('local_volume_projection', False):
        corrected = project_element_stretch(scene, before, before + internal, nodes, elements, mobile, length,
                                            stretch_limit, jaw_normal=jaw_normal)
        internal = corrected - before
        internal = internal - translation(internal)
    object_floor = scene.metadata.get('learned_object_volume_floor')
    if object_floor is not None:
        corrected = project_object_volume(scene, before, before + internal, plan, object_floor, jaw_normal)
        internal = corrected - before
        internal = internal - translation(internal)
    if scene.metadata.get('local_volume_projection', False):
        corrected = project_element_volume(scene, before, before + internal, nodes, elements, mobile,
                                           length, minimum_ratio, jaw_normal=jaw_normal)
        internal = corrected - before
        internal = internal - translation(internal)
    # Changes to the translation have no bearing on tetrahedral volume.
    directions = internal[:, elements]

    def reference_matrix():
        points = before[:, elements]
        return (points[:, :, 1:] - points[:, :, :1]).transpose(-1, -2) @ scene.tet_Dm

    rest = memoize('tet_projection_reference_matrix', scene, (before, elements, scene.tet_Dm), (), reference_matrix)
    change = (directions[:, :, 1:] - directions[:, :, :1]).transpose(-1, -2) @ scene.tet_Dm

    full_valid = False
    if not before.is_cuda and not torch.is_grad_enabled() and not supervise:
        # Most CPU substeps already satisfy the full-volume proposal. Avoid
        # computing the smaller rays and grouped reductions in that case.
        full_matrix = rest + change
        full = determinant(full_matrix)
        reference_ratio = memoize('tet_projection_reference_ratio', scene, (rest,), (), lambda: determinant(rest))
        floor = reference_ratio.clamp_max(minimum_ratio) - 1e-6
        legal = torch.isfinite(full) & (full >= floor)
        if stretch_limit is not None:
            legal = legal & within_element_stretch(full_matrix, rest, stretch_limit)
        full_valid = bool(legal.all())
    if full_valid:
        scale = before.new_ones(len(before), len(nodes), 1)
    else:
        # Check a few parallel deformation scales without an iterative solve.
        scales = before.new_tensor([1., .5, .25, 0.])
        candidates = rest[:, None] + scales[None, :, None, None, None] * change[:, None]
        ratio = determinant(candidates)
        floor = ratio[:, -1:].clamp_max(minimum_ratio) - 1e-6
        valid = torch.isfinite(ratio) & (ratio >= floor)
        if stretch_limit is not None:
            valid = valid & within_element_stretch(candidates, rest[:, None], stretch_limit)
        owners = groups[elements[:, 0]][None, None].expand_as(ratio)
        violations = ratio.new_zeros(len(ratio), len(scales), len(free)).scatter_reduce(
            2, owners, (~valid).to(ratio), reduce='amax')
        scale = (scales[None, :, None] * (violations == 0)).amax(1)[:, groups, None]
    shift = bulk + scale * internal
    x = endpoint.x.index_copy(1, nodes, before + shift)
    updated_rate = None
    if predicted_rate is not None:
        velocity = predicted_rate[:, nodes, :3]
        previous_rate = start.v[:, nodes]
        rate_change = velocity - previous_rate
        bulk_rate = translation(rate_change)
        velocity = previous_rate + bulk_rate + scale * (rate_change - bulk_rate)
        updated_rate = predicted_rate.index_copy(1, nodes, torch.cat((velocity, predicted_rate[:, nodes, 3:]), -1))
    penalty = None
    if supervise:
        deficit = ((floor[:, 0] - ratio[:, 0]).clamp_min(0.) / .1).square()
        penalty = .5 * (deficit.mean() + deficit.amax(-1).mean())
    return State(x, endpoint.q, endpoint.v, endpoint.omega, endpoint.history), updated_rate, scale.amin(), penalty


def project_element_stretch(scene, before, proposed, nodes, elements, mobile, length, limit, *, jaw_normal=None):
    """Redistribute excess principal stretch before testing the full deformation."""
    def matrix(x):
        vertices = x[:, elements]
        return (vertices[:, :, 1:] - vertices[:, :, :1]).transpose(-1, -2) @ scene.tet_Dm

    reference = memoize('tet_stretch_reference', scene, (before, elements, scene.tet_Dm), (),
                        lambda: matrix(before))
    maximum = memoize(
        'tet_stretch_reference_ceiling', scene, (reference,), (limit,),
        lambda: torch.linalg.eigvalsh(reference.transpose(-1, -2) @ reference)[..., -1]
                     .clamp_min(limit**2).sqrt())
    mass = memoize(
        'tet_projection_element_inverse_mass', scene, (nodes, elements, mobile, scene.mass), (),
        lambda: torch.where(mobile, scene.mass[nodes].clamp_min(1e-20).reciprocal(), 0.)[elements])
    normal = None if jaw_normal is None else jaw_normal[:, elements]
    indices = elements.flatten()
    x = proposed
    for _ in range(3):
        field = matrix(x)
        finite = torch.isfinite(field).all(dim=(-1, -2))
        safe = torch.where(finite[..., None, None], field, 0.)
        gram = safe.transpose(-1, -2) @ safe
        if not x.is_cuda and not torch.is_grad_enabled() and _all_gram_rows_below(gram, maximum.square()):
            break
        squared, vectors = torch.linalg.eigh(gram)
        stretch = squared[..., -1].clamp_min(0.).sqrt()
        excess = (stretch - maximum).clamp_min(0.)
        active = excess > 1e-6
        if not bool(active.any()):
            break
        axis = vectors[..., -1:]
        mapped = (scene.tet_Dm @ axis)[..., 0]
        weights = torch.cat((-mapped.sum(-1, keepdim=True), mapped), -1)
        direction = (safe @ axis)[..., 0] / stretch.clamp_min(1e-20)[..., None]
        gradient = weights[..., None] * direction[..., None, :]
        if normal is not None:
            gradient = gradient - (gradient * normal).sum(-1, keepdim=True) * normal
        effective = (mass * gradient.square().sum(-1)).sum(-1).clamp_min(1e-20)
        change = -gradient * (excess / effective * active)[..., None, None] * mass[..., None]
        shift = torch.zeros_like(x).index_add(1, indices, change.flatten(1, 2))
        count = x.new_zeros(x.shape[:2]).index_add(
            1, indices, (active[..., None] & (mass > 0.)).flatten(1).to(x.dtype))
        x = x + limit_vector(shift / count.clamp_min(1.)[..., None], .035 * length[:, None])
    return x


def project_object_volume(scene, before, proposed, plan, minimum_ratio, jaw_normal=None):
    """Constrain aggregate compression while allowing individual elements to deform."""
    nodes, groups, _, free, mobile, length, _, elements = plan
    owners = groups[elements[:, 0]]
    inverse = torch.where(mobile, scene.mass[nodes].clamp_min(1e-20).reciprocal(), 0.)
    element_volume = scene.tet_volume.reshape(-1).abs()
    coefficient = element_volume * torch.linalg.det(scene.tet_Dm)
    rest_volume = before.new_zeros(len(free)).index_add(0, owners, element_volume)

    def measure(position):
        points = position[:, elements]
        a, b, c = (points[:, :, 1:] - points[:, :, :1]).unbind(2)
        cross = torch.linalg.cross(b, c)
        volume = (a * cross).sum(-1) * coefficient
        return before.new_zeros(len(before), len(free)).index_add(1, owners, volume), (a, b, c, cross)

    original, _ = measure(before)
    volume, edges = measure(proposed)
    deficit = (original.minimum(rest_volume * minimum_ratio) - volume).clamp_min(0.)
    if not bool((deficit > 1e-8 * rest_volume).any()):
        return proposed
    a, b, c, cross = edges
    gradient = torch.stack((cross, torch.linalg.cross(c, a), torch.linalg.cross(a, b)), -2)
    gradient = torch.cat((-gradient.sum(-2, keepdim=True), gradient), -2) * coefficient[:, None, None]
    gradient = torch.zeros_like(proposed).index_add(1, elements.flatten(), gradient.flatten(1, 2))
    if jaw_normal is not None:
        gradient = gradient - (gradient * jaw_normal).sum(-1, keepdim=True) * jaw_normal
    mobility = inverse * gradient.square().sum(-1)
    denominator = before.new_zeros(len(before), len(free)).index_add(1, groups, mobility)
    impulse = deficit / denominator.clamp_min(1e-20)
    change = inverse[None, :, None] * impulse[:, groups, None] * gradient
    return proposed + limit_vector(change, .035 * length[:, None])


def preserve_free_material_centers(proposed, corrected, groups, weights, free):
    """Keep a local deformation projection from moving a free object's COM."""
    correction = (corrected - proposed) * weights[None, :, None]
    shift = corrected.new_zeros(len(corrected), len(free), 3).index_add(1, groups, correction)
    return corrected - (shift * free[None, :, None])[:, groups]


def limit_free_volume_path(scene, current, candidate, plan):
    """Limit unsafe internal deformation while keeping predicted bulk transport."""
    from .feasibility import tetrahedron_polynomial_minimum, tetrahedron_prefix_coefficients

    nodes, groups, weights, free, _, _, _, elements = plan
    travel = candidate.x[:, nodes] - current.x[:, nodes]
    center = travel.new_zeros(len(travel), len(free), 3).index_add(1, groups, travel * weights[:, None])
    bulk = (center * free[None, :, None])[:, groups]
    internal = travel - bulk
    # Translation cancels in each free object's determinant polynomial.
    without_bulk = current.x.index_copy(1, nodes, current.x[:, nodes] + internal)
    coefficients = tuple(c.reshape(-1, 1) for c in tetrahedron_prefix_coefficients(scene, current.x, without_bulk))
    tet_group = groups[elements[:, 0]]
    low = travel.new_zeros(len(travel), len(free))
    high = torch.ones_like(low)

    def allowed(scale):
        minimum = tetrahedron_polynomial_minimum(coefficients, scale[:, tet_group].flatten()).reshape(len(travel), -1)
        blocked = (~torch.isfinite(minimum) | (minimum < scene.tet_floor)).long()
        bad_group = torch.zeros_like(scale, dtype=torch.long).index_add(1, tet_group, blocked)
        return bad_group == 0

    full = allowed(high)
    if bool((full | ~free).all()):
        return candidate
    for _ in range(12):
        middle = (low + high) * .5
        good = allowed(middle)
        low = torch.where(good, middle, low)
        high = torch.where(good, high, middle)
    scale = torch.where(full | ~free, 1., .99 * low)
    points = current.x[:, nodes] + bulk + scale[:, groups, None] * internal
    points = torch.where((scale[:, groups] < 1.)[..., None], points, candidate.x[:, nodes])
    return State(candidate.x.index_copy(1, nodes, points), candidate.q, candidate.v, candidate.omega, candidate.history)


def project_element_volume(scene, before, proposed, nodes, elements, mobile, length, minimum_ratio,
                           *, jaw_normal=None, restore_margin=False):
    """Correct the volume deficits of individual tets before testing whole-object rays."""
    inverse_mass = memoize(
        'tet_projection_element_inverse_mass', scene, (nodes, elements, mobile, scene.mass), (),
        lambda: torch.where(mobile, scene.mass[nodes].clamp_min(1e-20).reciprocal(), 0.)[elements])
    rest_scale = memoize('tet_projection_rest_determinant', scene, (scene.tet_Dm,), (),
                         lambda: torch.linalg.det(scene.tet_Dm))
    indices = elements.flatten()

    def edges(positions):
        points = positions[:, elements]
        return (points[:, :, 1:] - points[:, :, :1]).unbind(2)

    def reference_ratio():
        a, b, c = edges(before)
        return (a * torch.linalg.cross(b, c)).sum(-1) * rest_scale

    if restore_margin:
        floor = minimum_ratio
    else:
        incoming_ratio = memoize(
            'tet_projection_element_reference_ratio', scene, (before, elements, rest_scale), (), reference_ratio)
        floor = incoming_ratio.clamp_max(minimum_ratio)
    x = proposed
    mobility = inverse_mass > 0.
    normal = None if jaw_normal is None else jaw_normal[:, elements]
    for _ in range(4):
        a, b, c = edges(x)
        first = torch.linalg.cross(b, c)
        ratio = (a * first).sum(-1) * rest_scale
        deficit = (floor - ratio).clamp_min(0.)
        active = deficit > 1e-6
        if not bool(active.any()):
            break
        last = torch.stack((first, torch.linalg.cross(c, a), torch.linalg.cross(a, b)), -2)
        gradient = torch.cat((-last.sum(-2, keepdim=True), last), -2) * rest_scale[:, None, None]
        if normal is not None:
            # Keep the volume repair tangent to nearby jaw witnesses.
            gradient = gradient - (gradient * normal).sum(-1, keepdim=True) * normal
        effective = (inverse_mass * gradient.square().sum(-1)).sum(-1).clamp_min(1e-20)
        change = gradient * (deficit / effective * active)[..., None, None] * inverse_mass[..., None]
        shift = torch.zeros_like(x).index_add(1, indices, change.flatten(1, 2))
        neighbors = x.new_zeros(x.shape[:2]).index_add(
            1, indices, (active[..., None] & mobility).flatten(1).to(x.dtype))
        x = x + limit_vector(shift / neighbors.clamp_min(1.)[..., None], .035 * length[:, None])
    return x
