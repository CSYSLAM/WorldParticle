"""Scale an inertial correction by the physical mesh and keep its velocity coupled."""

import torch


def local_lengths(scene):
    # Each cached scene owns immutable rest geometry. Contact graph updates
    # cannot change this scale, and static world nodes never enter the cap.
    cached = getattr(scene, '_inertial_local_lengths', None)
    if cached is not None:
        return cached

    rest = scene.rest_x
    length = rest.new_full((len(rest),), scene.length)
    for name in ('tets', 'triangles'):
        element = getattr(scene, name, None)
        if element is None or not len(element):
            continue
        a, b = torch.triu_indices(element.shape[1], element.shape[1], offset=1, device=rest.device)
        first, last = element[:, a].flatten(), element[:, b].flatten()
        spacing = (rest[first] - rest[last]).norm(dim=-1)
        length.scatter_reduce_(0, first, spacing, reduce='amin')
        length.scatter_reduce_(0, last, spacing, reduce='amin')
    length = length.clamp_min(scene.length * 1e-5)
    scene._inertial_local_lengths = length
    return length


def limit_vector(value, bound):
    value_norm = value.norm(dim=-1, keepdim=True)
    return value * (bound / value_norm.clamp_min(1e-20)).clamp_max(1.)


def couple(scene, displacement, velocity, dt, *, additional_linear_budget=None):
    # Cap the learned increment above the inertial carrier. Translation is
    # local to material spacing, while angular corrections are in radians.
    # A separate, smaller quadrature defect still admits distinct endpoint
    # velocity and pose targets from fine-step VBD.
    length = local_lengths(scene)[None, :, None]
    linear_bound = torch.minimum(.06 * length, length.new_full((), .003 * scene.length)) * (180 * dt)
    if additional_linear_budget is not None:
        linear_bound = linear_bound + additional_linear_budget
    angular_bound = .025 * (180 * dt)
    linear = limit_vector(displacement[..., :3], linear_bound)
    angular = limit_vector(displacement[..., 3:], angular_bound)
    linear_defect = limit_vector(velocity[..., :3] * dt - linear, .35 * linear_bound)
    angular_defect = limit_vector(velocity[..., 3:] * dt - angular, .35 * angular_bound)
    return (torch.cat((linear, angular), -1),
            torch.cat((linear + linear_defect, angular + angular_defect), -1) / dt)


def separate_contacts(scene, trial, contacts, overlap, bound, inverse_mass, *,
                      material_start=None, focus_worst=False, coupled_iterations=12, shallow_band=None,
                      target_clearance=None, volume_clearance=1e-5):
    """One mass-weighted normal correction on the existing contact rows."""
    from .rigid_contact_solver import move

    rows = contacts.normal_jacobian(scene, trial)
    owners = contacts.owners.clamp_min(0)
    directions = (inverse_mass[:, owners] @ rows[..., None])[..., 0]
    support = (rows * directions).sum((-1, -2))
    active = (overlap > bound) & (support > 1e-12)
    if focus_worst:
        selected = (overlap-bound).masked_fill(~active, -torch.inf).argmax(-1, keepdim=True)
        active = active & (torch.arange(len(owners), device=owners.device)[None] == selected)
    target = ((.98 if focus_worst else .8) * bound if target_clearance is None
              else bound - target_clearance)
    excess = torch.where(active, overlap - target, 0.)
    if (not focus_worst and scene.metadata.get('coupled_surface_overlap_repair', False)
            and not torch.is_grad_enabled()):
        update = _coupled_normal_update(
            scene, trial, owners, rows, overlap, bound, support, inverse_mass, material_start,
            iterations=coupled_iterations, shallow_band=shallow_band, volume_clearance=volume_clearance)
        if update is not None:
            return _apply_normal_update(scene, trial, update, move)
    if shallow_band is not None:
        return trial
    shift = directions * (excess / support.clamp_min(1e-12))[..., None, None]
    update = trial.x.new_zeros(*trial.x.shape[:2], 6)
    update.index_add_(1, owners.flatten(), shift.flatten(1, 2))
    participation = active[..., None] & (directions != 0).any(-1)
    count = trial.x.new_zeros(trial.x.shape[:2]).index_add_(
        1, owners.flatten(), participation.flatten(1, 2).to(trial.x.dtype))
    update = update / count.clamp_min(1)[..., None]
    return _apply_normal_update(scene, trial, update, move)


def _coupled_normal_update(scene, trial, owners, rows, overlap, bound, support, inverse_mass,
                           material_start, *, iterations, shallow_band=None, volume_clearance=1e-5):
    """Project close normals and local volume floors in the same mass metric."""
    # Include nearly saturated rows to prevent a repaired witness from
    # pushing a neighboring contact or tetrahedron across its own bound.
    gap = overlap - bound
    if shallow_band is None:
        target = gap + .2 * bound.clamp_max(.00025)
        close = target > -.05 * bound
    else:
        target = gap + 1e-7
        close = gap >= -shallow_band
    active = close & (support > 1e-12)
    if material_start is not None and len(scene.tets):
        ids = scene.tets
        rest_det = getattr(scene, '_inertial_tet_rest_det', None)
        if rest_det is None:
            rest_det = torch.linalg.det(scene.tet_Dm)
            scene._inertial_tet_rest_det = rest_det

        def geometry(state):
            vertices = state.x[:, ids]
            a, b, c = (vertices[:, :, 1:] - vertices[:, :, :1]).unbind(2)
            cofactors = torch.stack((torch.linalg.cross(b, c), torch.linalg.cross(c, a),
                                     torch.linalg.cross(a, b)), 2)
            return (a * cofactors[:, :, 0]).sum(-1) * rest_det, cofactors

        ratio, cofactors = geometry(trial)
        previous_ratio, _ = geometry(material_start)
        floor = previous_ratio.clamp_max(scene.metadata.get('learned_volume_floor', .50))
        volume_target = floor - ratio + volume_clearance
        gradient = torch.cat((-cofactors.sum(2, keepdim=True), cofactors), 2)
        gradient = gradient * rest_det[None, :, None, None]
        rows = torch.cat((rows, torch.nn.functional.pad(gradient, (0, 3))), 1)
        owners = torch.cat((owners, ids), 0)
        target = torch.cat((target, volume_target), 1)
        active = torch.cat((active, volume_target > -.025), 1)

    selected = torch.where(active.any(0))[0]
    if not 0 < len(selected) <= 128:
        return None
    owners = owners[selected]
    rows = rows[:, selected]
    directions = (inverse_mass[:, owners] @ rows[..., None])[..., 0]
    inverse_sqrt = (rows * directions).sum((-1, -2)).clamp_min(1e-12).rsqrt()
    shared = (owners[:, None, :, None] == owners[None, :, None, :]).to(rows)
    gram = torch.einsum('brik,bsjk,rsij->brs', rows, directions, shared)
    gram = gram * inverse_sqrt[..., None] * inverse_sqrt[:, None, :]
    multiplier = unilateral_impulse(
        gram, target[:, selected] * inverse_sqrt, iterations=iterations,
        fused=getattr(scene, 'compiled_response_kernels', False),
    )
    shift = directions * (multiplier * inverse_sqrt)[..., None, None]
    return trial.x.new_zeros(*trial.x.shape[:2], 6).index_add(
        1, owners.flatten(), shift.flatten(1, 2))


def unilateral_impulse(gram, target, *, iterations=12, fused=False):
    """Bounded projected solve in a normalized contact mass metric."""
    if (fused and gram.is_cuda and not torch.is_grad_enabled()
            and 0 < target.shape[1] <= 64 and target.shape[0]
            and gram.dtype == target.dtype and gram.dtype in (torch.float32, torch.float64)):
        from .coupled_contact_gpu import solve
        return solve(gram, target, iterations)
    if not gram.is_cuda and not torch.is_grad_enabled():
        return _scripted_unilateral_impulse(gram, target, iterations)
    return _project_unilateral_impulse(gram, target, iterations)


def _project_unilateral_impulse(gram: torch.Tensor, target: torch.Tensor, iterations: int) -> torch.Tensor:
    step = gram.abs().sum(-1).amax(-1, keepdim=True).clamp_min(1.).reciprocal()
    multiplier = torch.zeros_like(target)
    extrapolated = multiplier
    for iteration in range(iterations):
        gradient = target - (gram @ extrapolated[..., None])[..., 0]
        proposal = (extrapolated + step * gradient).clamp_min(0.)
        extrapolated = proposal + iteration / (iteration + 3) * (proposal - multiplier)
        multiplier = proposal
    return multiplier


_scripted_unilateral_impulse = torch.jit.script(_project_unilateral_impulse)


def _apply_normal_update(scene, trial, update, move):
    travel = update[..., :3].norm(dim=-1) + scene.body_radius * update[..., 3:].norm(dim=-1)
    cap = (.12 * local_lengths(scene)).clamp_max(.25 * scene.geometry_oracle.motion_budget)
    update = update * (cap / travel.clamp_min(cap))[..., None]
    return move(scene, trial, update, torch.ones_like(travel))


def separate_material_patch(scene, trial, contacts, bound, material_plan, *, include_jaws=False):
    """Clear shallow material overlap without compressing a free volume."""
    from .actuated_response import actuated_nodes
    from .data import State

    nodes, groups, _, free, _, _, _, _ = material_plan
    soft_owners = contacts.soft.ports.owners
    body = soft_owners[:, 0]
    material = soft_owners[:, 1:].clamp_min(0)
    node_group = torch.full((scene.n,), -1, device=nodes.device, dtype=torch.long)
    node_group[nodes] = groups
    object_ids = node_group[material[:, 0]]
    same_object = (object_ids[:, None] == node_group[material]) | (soft_owners[:, 1:] < 0)
    actuated = actuated_nodes(scene)[body]
    passive = scene.movable[body] & ~actuated
    up = -scene.gravity.reshape(-1, 3)[0]
    support = passive & ((contacts.soft.normal @ up) > .95 * up.norm())
    if include_jaws:
        support = support | actuated
    eligible = (support & (contacts.soft_material.stiffness > 0.) & same_object.all(-1)
                & (object_ids >= 0) & free[object_ids.clamp_min(0)])
    if not bool(eligible.any()):
        return trial

    maximum = 5e-5
    remaining = trial.x.new_full((len(trial.x), 1), maximum)
    mask = torch.arange(len(free), device=nodes.device)
    soft_rows = slice(contacts.rigid_count, contacts.rigid_count + len(body))
    for _ in range(4):
        depth = contacts.soft.geometry(trial, scene.body_com, jacobian=False)[-1]
        overlap = (depth - contacts.physical_margin[soft_rows]).clamp_min(0.)
        excess = overlap - bound[:, soft_rows]
        worst, row = excess.masked_fill(~eligible, -torch.inf).max(-1)
        if not bool(((worst > 0.) & (worst <= maximum)).all()):
            break
        normal = contacts.soft.normal[row]
        # The material-side port weights sum to one, so a whole-object
        # translation along the frozen witness normal changes depth by its length.
        shift = (worst[:, None] + 1e-7).minimum(remaining)
        offset = (mask[None] == object_ids[row, None])[..., None] * (shift * normal)[:, None]
        x = trial.x.index_copy(1, nodes, trial.x[:, nodes] + offset[:, groups])
        trial = State(x, trial.q, trial.v, trial.omega, trial.history)
        remaining = remaining - shift
    return trial


def support_properties(scene, contacts, depth, vertical, *, include_moving_contact=False):
    soft = contacts.soft
    groups = scene.material_object_index
    indices = groups[soft.corners[:,0]][None].expand(len(depth),-1)
    nodes = (scene.kind==0)&scene.movable
    volume = scene.kind[soft.corners[:,0]]==0
    active = volume&(contacts.soft_material.stiffness>0)
    static = soft.ports.owners[:,0]==scene.world
    alignment = (soft.normal*vertical).sum(-1)
    margin = .125*float(scene.metadata.get('training_contact_tolerance_m',.002))
    supported = active&static&(alignment>.98)&(depth-soft.shape_margin>=-margin)
    driven = active&scene.movable[soft.ports.owners[:,0]]&(depth>0.)
    shape = (len(depth),len(scene.material_object_keys))
    size = depth.new_zeros(shape)
    fixed = size.scatter_reduce(1,indices,supported.to(depth),reduce='amax')>0
    moving = size.scatter_reduce(1,indices,driven.to(depth),reduce='amax')>0
    pins = torch.zeros(shape[1],dtype=torch.long,device=depth.device).index_add(
        0,groups,((scene.kind==0)&~scene.movable).long())
    mu = size.scatter_reduce(1,indices,supported*contacts.soft_material.friction[None],reduce='amax')
    supported_objects = fixed if include_moving_contact else fixed & ~moving
    return (supported_objects & (pins == 0)[None]),mu,indices,groups,nodes,supported


def material_mean(scene, field, groups, nodes):
    weights=scene.mass*nodes
    count=len(scene.material_object_keys)
    total=weights.new_zeros(count).index_add(0,groups,weights)
    return field.new_zeros(len(field),count,3).index_add(1,groups,field*weights[None,:,None])/total.clamp_min(1e-20)[None,:,None]


def tangent(value, axis):
    return value-(value*axis).sum(-1,keepdim=True)*axis


def supported_angular_correction(scene, points, field, origin, vertical, properties):
    """Remove bulk angular injection where a static patch supports the COM."""
    supported, friction, contact_groups, groups, nodes, rows = properties
    centers = material_mean(scene,origin,groups,nodes)
    radius = origin - centers[:,groups]
    weights = scene.mass * nodes
    count = supported.shape[-1]
    matrix_shape = (len(origin),count,3,3)
    eye = torch.eye(3,dtype=origin.dtype,device=origin.device)
    inertia = radius.square().sum(-1)[...,None,None]*eye-radius[...,None]*radius[...,None,:]
    inertia = origin.new_zeros(matrix_shape).index_add(1,groups,inertia*weights[None,:,None,None])
    angular = torch.linalg.cross(radius,field)*weights[None,:,None]
    angular = origin.new_zeros(len(origin),count,3).index_add(1,groups,angular)
    scale = inertia.diagonal(dim1=-2,dim2=-1).mean(-1)
    rotation = torch.linalg.solve_ex(inertia+scale.clamp_min(1e-20)[...,None,None]*1e-6*eye,
                                     angular[...,None]).result[...,0]

    # A line or single-corner contact must still allow free tipping about
    # that support. Require a two-dimensional patch around the mass center.
    axis = eye[vertical.abs().argmin().reshape(1)][0]
    u = torch.linalg.cross(vertical,axis)
    u = u/u.norm().clamp_min(1e-20)
    v = torch.linalg.cross(vertical,u)
    center = centers.gather(1,contact_groups[...,None].expand(-1,-1,3))
    planar = (points-center)@torch.stack((u,v),-1)
    ids = contact_groups[...,None].expand_as(planar)
    size = (len(origin),count,2)
    lo = origin.new_zeros(size).scatter_reduce(1,ids,torch.where(rows[...,None],planar,float('inf')),
                                                reduce='amin',include_self=False)
    hi = origin.new_zeros(size).scatter_reduce(1,ids,torch.where(rows[...,None],planar,-float('inf')),
                                                reduce='amax',include_self=False)
    sums = origin.new_zeros(size).scatter_add(1,ids,torch.where(rows[...,None],planar,0.))
    n = origin.new_zeros(len(origin),count).scatter_add(1,contact_groups,rows.to(origin))
    px,py = planar.unbind(-1)
    outer = torch.stack((px.square(),px*py,py.square()),-1)
    sums2 = origin.new_zeros(len(origin),count,3).scatter_add(
        1,contact_groups[...,None].expand_as(outer),torch.where(rows[...,None],outer,0.))
    mx,my = sums.unbind(-1)
    xx,xy,yy = (sums2*n[...,None]-torch.stack((mx.square(),mx*my,my.square()),-1)).unbind(-1)
    patch = ((lo<0)&(hi>0)).all(-1)&(n>=3)&(xx*yy-xy.square()>.01*(xx+yy).square())
    spin = rotation-tangent(rotation,vertical)
    available = tangent(rotation,vertical)+spin*(friction>0)[...,None]
    return available*(supported&patch)[...,None]


def support_velocity(scene, contacts, depth, fields, pose):
    gravity=-scene.gravity.reshape(-1,3)[0]
    axis=gravity/gravity.norm().clamp_min(1e-20)
    properties=support_properties(scene,contacts,depth,axis)
    supported,_,_,groups,nodes,_=properties
    drift=tangent(material_mean(scene,fields[...,:3],groups,nodes),axis)
    translation=fields[...,:3]-drift[:,groups]*((supported[:,groups]&nodes)[...,None])
    if getattr(scene,'inertial_support_angular_balance',False):
        points,_,_=contacts.soft.geometry(pose,scene.body_com,jacobian=False)
        rotation=supported_angular_correction(scene,points[:,:,1],translation,pose.x,axis,properties)
        radius=pose.x-material_mean(scene,pose.x,groups,nodes)[:,groups]
        translation=translation-torch.linalg.cross(rotation[:,groups],radius)*nodes[None,:,None]
    return torch.cat((translation,fields[...,3:]),-1)


def support_volume(scene, trial, start, contacts, inertial_x, dt, *, include_moving_contact=False):
    """Local volume recovery and mass-weighted Coulomb response on static supports."""
    from .data import State

    ids = scene.tets.long()
    inverse_mass = torch.where(scene.movable,scene.mass.clamp_min(1e-12).reciprocal(),0.)
    points = trial.x[:,ids]
    a,b,c = (points[:,:,1:]-points[:,:,:1]).unbind(2)
    gradients = torch.stack((torch.linalg.cross(b,c),torch.linalg.cross(c,a),torch.linalg.cross(a,b)),2)
    scale = scene._inertial_tet_rest_det if hasattr(scene,'_inertial_tet_rest_det') else torch.linalg.det(scene.tet_Dm)
    scene._inertial_tet_rest_det = scale
    ratio = (a*gradients[:,:,0]).sum(-1)*scale
    gradients = torch.cat((-gradients.sum(2,keepdim=True),gradients),2)*scale[None,:,None,None]
    mobile = inverse_mass[ids]
    denominator = (gradients.square().sum(-1)*mobile).sum(-1)
    violation = (.65-ratio).clamp_min(0.)
    changes = gradients*mobile[None,:,:,None]*(violation/denominator.clamp_min(1e-20))[...,None,None]
    x = trial.x
    delta = torch.zeros_like(x).index_add(1,ids.flatten(),changes.flatten(1,2))
    count = x.new_zeros(x.shape[:2]).index_add(1,ids.flatten(),
        ((violation>0)[...,None] & (mobile>0)[None]).flatten(1,2).to(x))
    delta = delta/count.amax(-1,keepdim=True).clamp_min(1)[...,None]
    bound = .10*local_lengths(scene)[None,:]
    scaled = (bound/delta.norm(dim=-1).clamp_min(1e-20)).amin(-1).clamp_max(1.)
    delta = delta*scaled[:,None,None]
    work = State(x+delta,trial.q,trial.v,trial.omega,trial.history)

    soft = contacts.soft
    if not len(soft.shape):return work
    gravity = -scene.gravity.reshape(-1,3)[0]
    acceleration = gravity.norm()
    vertical = gravity/acceleration.clamp_min(1e-20)
    if getattr(scene,'inertial_support_angular_balance',False):
        from . import math3d as so3
        points,_,depth=soft.geometry(start,scene.body_com,jacobian=False)
        properties=support_properties(scene,contacts,depth,vertical)
        _,_,_,groups,nodes,_=properties
        rotation=supported_angular_correction(scene,points[:,:,1],work.x-inertial_x,start.x,vertical,properties)
        center=material_mean(scene,work.x,groups,nodes)[:,groups]
        rotated=so3.rotate(so3.exp(-rotation[:,groups]),work.x-center)+center
        work=State(torch.where(nodes[None,:,None],rotated,work.x),work.q,work.v,work.omega,work.history)
    _,_,depth = soft.geometry(work,scene.body_com,jacobian=False)
    support = (soft.normal*vertical).sum(-1)
    owned = (soft.ports.owners[:,0]==scene.world) & (scene.kind[soft.corners[:,0]]==0)
    force = contacts.soft_material.stiffness > 0
    lift = torch.where(owned&force&(support>.7),
        (depth-soft.shape_margin-.00025).clamp_min(0.)/support.clamp_min(.7),0.)
    supported,friction,contact_groups,groups,nodes,_=support_properties(
        scene,contacts,depth,vertical,include_moving_contact=include_moving_contact)
    shift = x.new_zeros(len(x),len(scene.material_object_keys)).scatter_reduce(
        1,contact_groups,lift,reduce='amax',include_self=True)
    displacement = shift[:,groups].clamp_max(.25*scene.geometry_oracle.motion_budget)*nodes[None]
    # Preserve material-relative deformation. On a nearly horizontal static
    # support Coulomb friction can dissipate, rather than source, bulk slip.
    current=tangent(material_mean(scene,work.x-start.x,groups,nodes),vertical)
    # A fingertip can apply a real horizontal impulse while the object is on
    # the table. Dissipate the predicted transport by the support budget.
    reference=(current if include_moving_contact else
               tangent(material_mean(scene,inertial_x-start.x,groups,nodes),vertical))
    friction_cap=friction*(acceleration*dt**2+shift)
    attenuation=(1-friction_cap/reference.norm(dim=-1).clamp_min(1e-20)).clamp(0.,1.)
    correction=(reference*attenuation[...,None]-current)*supported[...,None]
    position=work.x+displacement[...,None]*vertical+correction[:,groups]*nodes[None,:,None]
    return State(position,work.q,work.v,work.omega,work.history)
