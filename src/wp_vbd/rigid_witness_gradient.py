"""Continuous derivatives for matching native primitive contact witnesses."""

import copy
from dataclasses import replace
import math

import torch

from . import math3d
from .native_array import native_tensor
from .rigid_collision import RigidContacts
from .self_contact_geometry import edge_edge


def attach(scene, state, candidates):
    """Use the analytic local feature map when it reproduces a native row."""
    rigid = candidates if isinstance(candidates, RigidContacts) else getattr(candidates, 'rigid', None)
    if rigid is None or not len(rigid.owners) or len(state.x) != 1:
        return candidates
    oracle = scene.geometry_oracle
    model = oracle.source_model
    from newton import GeoType

    shapes = native_tensor(oracle.wp, model.shape_type)[rigid.shapes]
    plane = shapes == int(GeoType.PLANE)
    round_shape = (shapes == int(GeoType.SPHERE)) | (shapes == int(GeoType.CAPSULE))
    round_rows = torch.where(round_shape.all(-1))[0]
    other = torch.where(plane[:, :1], shapes[:, 1:], shapes[:, :1])[:, 0]
    plane_rows = torch.where(plane.any(-1) & ((other == int(GeoType.SPHERE))
                             | (other == int(GeoType.CAPSULE)) | (other == int(GeoType.BOX))))[0]
    if not len(round_rows) and not len(plane_rows):
        return candidates
    owners = rigid.owners
    q = state.q[0, owners]
    origin = state.x[0, owners] - math3d.rotate(q, scene.body_com[owners])
    local = native_tensor(oracle.wp, model.shape_transform)[rigid.shapes].to(origin)
    center = origin + math3d.rotate(q, local[..., :3])
    skeleton = origin + math3d.rotate(q, rigid.points)
    points, normal, offsets = rigid.points, rigid.normal, rigid.offsets

    def attach_rows(rows, core, direction):
        nonlocal points, normal, offsets
        expected = math3d.rotate(math3d.conjugate(q[rows]), core - origin[rows])
        world_offset = math3d.rotate(q[rows], rigid.offsets[rows])
        length = (world_offset.detach() * rigid.normal[rows, None]).sum(-1)
        predicted_offset = math3d.rotate(math3d.conjugate(q[rows]), length[..., None] * direction[:, None])
        with torch.no_grad():
            tolerance = max(scene.length, 1.) * 2e-6
            match = ((expected - rigid.points[rows]).abs().amax((1, 2)) <= tolerance
                     ) & ((predicted_offset - rigid.offsets[rows]).abs().amax((1, 2)) <= tolerance
                          ) & ((direction - rigid.normal[rows]).abs().amax(-1) <= 1e-5)
        # Preserve the collision query's actual precision. The reconstructed
        # feature supplies the derivative only for rows that match it.
        accepted = rows[match]
        expected, direction, predicted_offset = expected[match], direction[match], predicted_offset[match]
        points = points.index_add(0, accepted, expected - expected.detach())
        normal = normal.index_add(0, accepted, direction - direction.detach())
        offsets = offsets.index_add(0, accepted, predicted_offset - predicted_offset.detach())

    if len(round_rows):
        cylinder_axis = local.new_tensor([0., 0., 1.])
        scale = native_tensor(oracle.wp, model.shape_scale)[rigid.shapes[round_rows]].to(origin)
        half_height = torch.where(shapes[round_rows] == int(GeoType.CAPSULE), scale[..., 1], 0.)
        rotation = math3d.multiply(q[round_rows], local[round_rows, :, 3:])
        half_axis = math3d.rotate(rotation, cylinder_axis) * half_height[..., None]
        middle = center[round_rows]
        vertices = torch.stack((middle - half_axis, middle + half_axis), 2).flatten(1, 2)
        closest = edge_edge(vertices)
        core = closest.weights @ vertices
        attach_rows(round_rows, core, closest.normal)
    if len(plane_rows):
        index = torch.arange(len(plane_rows), device=plane_rows.device)
        side = plane[plane_rows, 1].long()
        frame = q[plane_rows][index, side]
        local_normal = math3d.rotate(math3d.conjugate(frame.detach()), rigid.normal[plane_rows])
        direction = math3d.rotate(frame, local_normal)
        other_point = skeleton[plane_rows][index, 1 - side]
        plane_point = center[plane_rows][index, side]
        gap = ((other_point - plane_point) * direction).sum(-1)
        projection = other_point - gap[:, None] * direction
        core = torch.where(plane[plane_rows, :, None], projection[:, None], other_point[:, None])
        attach_rows(plane_rows, core, direction)

    result = replace(rigid, points=points, normal=normal, offsets=offsets)
    if rigid is candidates:
        return result
    snapshot = copy.copy(candidates)
    snapshot.rigid = result
    snapshot.normal = torch.cat((normal, candidates.normal[len(normal):]))
    if hasattr(candidates, 'base') and hasattr(candidates.base, 'rigid'):
        snapshot.base = copy.copy(candidates.base)
        snapshot.base.rigid = result
        snapshot.base.normal = snapshot.normal[:len(candidates.base.owners)]
    return snapshot


def attach_surface_primitives(scene, state, candidates, *, planes, boxes):
    """Differentiate matched rigid-side witnesses at the selected material weights."""
    soft = getattr(candidates, 'soft', None)
    if soft is None or not len(soft.shape) or len(state.x) != 1:
        return candidates
    from newton import GeoType

    oracle = scene.geometry_oracle
    model = oracle.source_model
    kinds = native_tensor(oracle.wp, model.shape_type)[soft.shape]
    is_plane = kinds == int(GeoType.PLANE)
    is_box = kinds == int(GeoType.BOX)
    rows = torch.where((is_plane & planes) | (is_box & boxes))[0]
    if not len(rows):
        return candidates
    ports = soft.ports
    owners = ports.ids[rows, 0]
    q = state.q[0, owners]
    origin = state.x[0, owners] - math3d.rotate(q, scene.body_com[owners])
    transform = native_tensor(oracle.wp, model.shape_transform)[soft.shape[rows]].to(origin)
    center = origin + math3d.rotate(q, transform[:, :3])
    frame = math3d.multiply(q, transform[:, 3:])
    point = (state.x[0, ports.ids[rows, 1:]] * ports.weights[rows, 1, 1:, None]).sum(1)
    shape_point = math3d.rotate(math3d.conjugate(frame), point - center)
    shape_witness = torch.cat((shape_point[:, :2], torch.zeros_like(shape_point[:, 2:])), -1)
    normal = math3d.rotate(frame, origin.new_tensor([0., 0., 1.]).expand_as(origin))
    normal = torch.where((normal * soft.normal[rows]).sum(-1, keepdim=True) >= 0., normal, -normal)
    box_row = torch.where(is_box[rows])[0]
    if len(box_row):
        extent = native_tensor(oracle.wp, model.shape_scale)[soft.shape[rows[box_row]]].to(origin)
        closest, box_normal = _box_witness(shape_point[box_row], extent)
        shape_witness = shape_witness.index_copy(0, box_row, closest)
        normal = normal.index_copy(0, box_row, math3d.rotate(frame[box_row], box_normal))
    local = transform[:, :3] + math3d.rotate(transform[:, 3:], shape_witness)
    with torch.no_grad():
        # Features that use a different native closest point keep their
        # frozen derivatives. The comparison includes finite sheet edges.
        tolerance = max(scene.length, 1.) * 2e-6
        match = ((local - ports.local_points[rows, 0]).abs().amax(-1) <= tolerance
                 ) & ((normal - soft.normal[rows]).abs().amax(-1) <= 1e-5)
    accepted = rows[match]
    updated_ports = copy.copy(ports)
    local_delta = local[match] - local[match].detach()
    endpoints = torch.stack((local_delta.to(ports.local_points), torch.zeros_like(local_delta).to(ports.local_points)), 1)
    updated_ports.local_points = ports.local_points.index_add(0, accepted, endpoints)
    normal_delta = normal[match] - normal[match].detach()
    updated_soft = replace(soft, ports=updated_ports, normal=soft.normal.index_add(0, accepted, normal_delta))
    snapshot = _replace_surface(candidates, updated_soft)
    snapshot.live_surface_witness_rows = len(accepted)
    return snapshot


def _replace_surface(candidates, updated_soft):
    snapshot = copy.copy(candidates)
    snapshot.soft = updated_soft
    first = snapshot.rigid_count
    last = first + len(updated_soft.shape)
    snapshot.normal = torch.cat((candidates.normal[:first], updated_soft.normal, candidates.normal[last:]))
    if hasattr(candidates, 'base'):
        snapshot.base = copy.copy(candidates.base)
        snapshot.base.soft = updated_soft
        snapshot.base.normal = snapshot.normal[:last]
    return snapshot


def regularize_infinite_plane_features(scene, state, candidates, temperature):
    """Keep a continuous material witness as the deepest plane corner changes."""
    if not math.isfinite(temperature) or temperature <= 0.:
        raise ValueError('A positive finite plane witness temperature in metres is required')
    soft = getattr(candidates, 'soft', None)
    if soft is None or not len(soft.shape) or len(state.x) != 1:
        return candidates
    from newton import GeoType

    oracle = scene.geometry_oracle
    model = oracle.source_model
    kinds = native_tensor(oracle.wp, model.shape_type)[soft.shape]
    extent = native_tensor(oracle.wp, model.shape_scale)[soft.shape, :2]
    rows = torch.where((kinds == int(GeoType.PLANE)) & (extent == 0.).all(-1) & (soft.feature_size > 1))[0]
    if not len(rows):
        return candidates

    ports = soft.ports
    owners = ports.ids[rows, 0]
    q = state.q[0, owners]
    origin = state.x[0, owners] - math3d.rotate(q, scene.body_com[owners])
    transform = native_tensor(oracle.wp, model.shape_transform)[soft.shape[rows]].to(origin)
    frame = math3d.multiply(q, transform[:, 3:])
    center = origin + math3d.rotate(q, transform[:, :3])
    points = state.x[0, ports.ids[rows, 1:]]
    local = math3d.rotate(math3d.conjugate(frame[:, None]), points - center[:, None])
    up = math3d.rotate(frame, origin.new_tensor([0., 0., 1.]).expand_as(origin))
    side = torch.where((up * soft.normal[rows]).sum(-1) >= 0., 1., -1.)
    corners = soft.corners[rows] >= 0
    distance = (side[:, None] * local[..., 2]).masked_fill(~corners, torch.inf)
    excess = distance - distance.amin(-1, keepdim=True)
    logits = -excess / max(temperature, torch.finfo(excess.dtype).tiny)
    profile = logits.softmax(-1)
    material = (local * profile[..., None]).sum(1)
    projection = torch.cat((material[:, :2], torch.zeros_like(material[:, 2:])), -1)
    rigid_point = transform[:, :3] + math3d.rotate(transform[:, 3:], projection)
    revised = copy.copy(ports)
    weights = torch.nn.functional.pad(profile, (1, 0)).to(ports.weights)
    revised.weights = ports.weights.index_copy(0, rows, torch.stack((ports.weights[rows, 0], weights), 1))
    revised.local_points = ports.local_points.index_copy(0, rows,
        torch.stack((rigid_point.to(ports.local_points), ports.local_points[rows, 1]), 1))
    revised_soft = replace(soft, ports=revised, normal=soft.normal.index_copy(0, rows, up * side[:, None]))
    snapshot = _replace_surface(candidates, revised_soft)
    snapshot.regularized_plane_witness_rows = len(rows)
    return snapshot


def regularize_box_faces(scene, state, candidates, temperature):
    """Use an entropy-regularized material witness on certified flat box faces.

    A single face must be the closest feature for all material corners, so
    signed separation is affine on their convex hull. Its softmin barycenter
    keeps the same normal with at most temperature * log(corners) of extra
    separation relative to the deepest feature. The native packet still
    determines the contact identities and handles edges, corners and meshes.
    """
    if not math.isfinite(temperature) or temperature <= 0.:
        raise ValueError('A positive finite box witness temperature in metres is required')
    soft = getattr(candidates, 'soft', None)
    if soft is None or not len(soft.shape) or len(state.x) != 1:
        return candidates
    from newton import GeoType

    oracle = scene.geometry_oracle
    model = oracle.source_model
    kinds = native_tensor(oracle.wp, model.shape_type)[soft.shape]
    rows = torch.where((kinds == int(GeoType.BOX)) & (soft.feature_size > 1))[0]
    if not len(rows):
        return candidates

    ports = soft.ports
    owners = ports.ids[rows, 0]
    q = math3d.normalize(state.q[0, owners])
    origin = state.x[0, owners] - math3d.rotate(q, scene.body_com[owners])
    transform = native_tensor(oracle.wp, model.shape_transform)[soft.shape[rows]].to(origin)
    extent = native_tensor(oracle.wp, model.shape_scale)[soft.shape[rows]].to(origin)
    frame = math3d.multiply(q, transform[:, 3:])
    center = origin + math3d.rotate(q, transform[:, :3])
    points = state.x[0, ports.ids[rows, 1:]]
    local = math3d.rotate(math3d.conjugate(frame[:, None]), points - center[:, None])
    normal = math3d.rotate(math3d.conjugate(frame), soft.normal[rows])
    axis = normal.abs().argmax(-1, keepdim=True)
    face = torch.zeros_like(normal).scatter(1, axis, normal.gather(1, axis).sign())
    corners = soft.corners[rows] >= 0
    distance = ((local * face[:, None]).sum(-1) - extent.gather(1, axis))
    with torch.no_grad():
        _, corner_normal = _box_witness(local, extent[:, None])
        flat = ((corner_normal - face[:, None]).abs().amax(-1) <= 1e-10) | ~corners
        planar = (normal - face).abs().amax(-1) <= 1e-5
        original = (distance * ports.weights[rows, 1, 1:]).sum(-1)
        deepest = torch.where(corners, distance, torch.inf).amin(-1)
        tolerance = max(scene.length, 1.) * 2e-6
        # Verify the native witness is also on this face and near its minimum.
        native_point = math3d.rotate(math3d.conjugate(transform[:, 3:]),
                                     ports.local_points[rows, 0] - transform[:, :3])
        native_face = (native_point * face).sum(-1) - extent.gather(1, axis)[:, 0]
        admitted = planar & flat.all(-1) & (native_face.abs() <= tolerance) & (original - deepest <= tolerance)
    active = rows[admitted]
    if not len(active):
        return candidates
    gaps = distance[admitted] - deepest[admitted, None]
    scale = max(temperature, torch.finfo(gaps.dtype).tiny)
    profile = torch.where(corners[admitted], -gaps / scale, -torch.inf).softmax(-1)
    material = (local[admitted] * profile[..., None]).sum(1)
    separation = (distance[admitted] * profile).sum(-1)
    face_point = material - separation[:, None] * face[admitted]
    rigid_point = transform[admitted, :3] + math3d.rotate(transform[admitted, 3:], face_point)
    revised = copy.copy(ports)
    weights = torch.nn.functional.pad(profile, (1, 0))
    revised.weights = ports.weights.index_copy(0, active, torch.stack((ports.weights[active, 0], weights), 1))
    revised.local_points = ports.local_points.index_copy(0, active,
        torch.stack((rigid_point.to(ports.local_points), ports.local_points[active, 1]), 1))
    revised_soft = replace(soft, ports=revised,
                           normal=soft.normal.index_copy(0, active, math3d.rotate(frame[admitted], face[admitted])))
    snapshot = _replace_surface(candidates, revised_soft)
    snapshot.regularized_box_witness_rows = len(active)
    return snapshot


def _box_witness(point, extent):
    gap = point.abs() - extent
    clipped = torch.minimum(torch.maximum(point, -extent), extent)
    exterior = (gap > 0.).any(-1, keepdim=True)
    x, y, z = gap.unbind(-1)
    x_face = ((x > y) & (x > z)) | ((y == 0.) & (z == 0.))
    y_face = ~x_face & (((y > x) & (y > z)) | ((x == 0.) & (z == 0.)))
    normal = torch.stack((x_face, y_face, ~(x_face | y_face)), -1) * point.sign()
    within = point - gap.amax(-1, keepdim=True) * normal
    return (torch.where(exterior, clipped, within),
            torch.where(exterior, math3d.normalize(point - clipped), normal))
