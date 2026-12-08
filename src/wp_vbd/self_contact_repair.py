"""Bounded local contact repair with an explicit finite-overlap tolerance.

Projection gaps use the last accepted feature frames. They are diagnostics of
oriented feature overlap, not an exact solid penetration-depth certificate.
The auxiliary straight-through target teaches proposals to need less repair.
"""
import time

import torch


def _limit_travel(snapshot, trial, anchored, movable):
    offset = trial - snapshot.reference
    travel = offset.norm(dim=-1)
    cap = (.99 * snapshot.motion_budget / travel.clamp_min(1e-30)).clamp_max(1.)
    limited = snapshot.reference + offset * cap[:, None]
    return torch.where(movable[:, None], limited, anchored)


def _project_sparse_residual(snapshot, work, anchored, movable, inverse, rows, *, clustered=False):
    """Finish a bounded cluster of residual witnesses in the same mass metric."""
    from .inertial_motion_readout import unilateral_impulse

    first, second, axis, tolerance = rows
    denominator = inverse[first] + inverse[second]
    steps = 0
    finish_limit = 48 if clustered else 16
    for sweep in range(10 if clustered else 6):
        depth = ((work[first] - work[second]) * axis).sum(-1)
        violating = (depth > tolerance) & (denominator > 0)
        unresolved = torch.where(violating)[0]
        if not len(unresolved):
            break
        if sweep >= 3 and len(unresolved) > finish_limit:
            break
        if len(unresolved) > 32:
            severity = depth[unresolved] / tolerance[unresolved]
            unresolved = unresolved[severity.topk(32).indices]
        touched = torch.zeros_like(movable)
        touched[first[unresolved]] = True
        touched[second[unresolved]] = True
        limit = .75 * tolerance if sweep >= 3 else 0.
        near = (depth > limit) & (denominator > 0) & (touched[first] | touched[second])
        selected = torch.where(near)[0]
        if len(selected) > 64:
            severity = depth[selected] / tolerance[selected]
            selected = selected[severity.topk(64).indices]
        a, b = first[selected], second[selected]
        normals = axis[selected]
        # Shared endpoints contribute to the two signed normal Jacobians.
        mobility = ((a[:, None] == a).to(inverse) - (a[:, None] == b).to(inverse)) * inverse[a, None]
        mobility += ((b[:, None] == b).to(inverse) - (b[:, None] == a).to(inverse)) * inverse[b, None]
        gram = (normals @ normals.T) * mobility
        scale = denominator[selected].rsqrt()
        target = (depth[selected] - .5 * tolerance[selected]) * scale
        normalized = gram * scale[:, None] * scale[None, :]
        response = unilateral_impulse(normalized[None], target[None], iterations=32, fused=work.is_cuda)[0]
        impulse = (response * scale)[:, None] * normals
        trial = work.index_add(0, a, -inverse[a, None] * impulse).index_add(0, b, inverse[b, None] * impulse)
        work = _limit_travel(snapshot, trial, anchored, movable)
        steps += 1
    if clustered:
        for _ in range(6):
            excess = ((work[first] - work[second]) * axis).sum(-1) - tolerance
            unresolved = torch.where((excess > 0.) & (denominator > 0.))[0]
            if not 0 < len(unresolved) <= 8:
                break
            row = unresolved[excess[unresolved].argmax()].reshape(1)
            a, b = first[row], second[row]
            impulse = ((excess[row] + 1e-8) / denominator[row])[:, None] * axis[row]
            trial = work.index_add(0, a, -inverse[a, None] * impulse).index_add(0, b, inverse[b, None] * impulse)
            work = _limit_travel(snapshot, trial, anchored, movable)
            steps += 1
    return work, steps


def _pack_projection_rows(constraints):
    first, second, axis, tolerance = tuple(torch.cat(rows) for rows in zip(*constraints))
    total = len(first)
    # Keep the reference's per-group order when both endpoints contribute
    # to the same vertex. The same layout serves every Jacobi sweep.
    order = []
    cursor = 0
    for owners, _, _, _ in constraints:
        rows = torch.arange(cursor, cursor + len(owners), device=first.device)
        order.extend((rows, rows + total))
        cursor += len(owners)
    return first, second, axis, tolerance, torch.cat(order)


def _project_packed_sweeps(snapshot, work, anchored, movable, inverse, rows, sweeps, local_relaxation,
                          *, warp_local_sweeps=False, adjacency=None):
    first, second, axis, tolerance, order = rows
    if warp_local_sweeps:
        from .self_contact_projection_gpu import project

        return project(work, snapshot.reference, anchored, movable, inverse, first, second,
                       axis, tolerance, order, sweeps, snapshot.motion_budget, local_relaxation,
                       adjacency=adjacency)
    denominator = inverse[first] + inverse[second]
    scale = denominator.clamp_min(1e-30)
    sides = torch.cat((first, second))
    endpoints = sides[order]
    for _ in range(sweeps):
        gap = ((work[second] - work[first]) * axis).sum(-1)
        error = (-.5 * tolerance - gap).clamp_min(0.)
        value = torch.where(denominator > 0., error / scale, 0.)
        active = (value > 0.).to(work.dtype)
        degree = inverse.new_zeros(len(work)).index_add_(0, sides, torch.cat((active, active)))
        impulse = value[:, None] * axis
        negative = -inverse[first, None] * impulse
        positive = inverse[second, None] * impulse
        if local_relaxation:
            relaxation = (.8 / degree[first].maximum(degree[second]).clamp_min(1.))[:, None]
            negative, positive = negative * relaxation, positive * relaxation
        delta = torch.zeros_like(work).index_add_(0, endpoints, torch.cat((negative, positive))[order])
        if not local_relaxation:
            delta = (.8 / degree.max().clamp_min(1.)) * delta
        work = _limit_travel(snapshot, work + delta, anchored, movable)
    return work


def repair_positions(snapshot,positions,mass,movable,*,rest_positions,length,sweeps=8,
                     local_fraction=.01,maximum_fraction=.001,local_relaxation=False,sparse_finish=False,
                     clustered_finish=False,packed_sweeps=False,warp_local_sweeps=False):
    if getattr(snapshot,'guard_snapshot',None) is not None:snapshot=snapshot.guard_snapshot
    if positions.dtype!=torch.float64 or positions.shape!=snapshot.reference.shape:
        raise ValueError('Matched F64 particle positions required')
    if type(sweeps) is not int or not 1<=sweeps<=16 or not 0<local_fraction<.1 or not 0<maximum_fraction<.01:
        raise ValueError('Explicit small overlap tolerances and a bounded repair budget required')
    n=len(positions)
    if rest_positions.shape!=positions.shape:raise ValueError('Fixed rest-geometry feature scales required')
    if mass.shape!=(n,) or movable.shape!=(n,) or movable.dtype!=torch.bool:
        raise ValueError('Matched physical mass and movable-particle mask required')
    if not bool(torch.isfinite(positions).all()) or bool((movable&(mass<=0)).any()):raise ValueError('Finite physical repair inputs required')
    began=time.perf_counter()
    with torch.no_grad():
        inverse=torch.where(movable,mass.clamp_min(1e-30).reciprocal(),0.)
        tolerances_by_kind = tolerances(snapshot, rest_positions, length, local_fraction, maximum_fraction)
        initial_travel = (positions.detach() - snapshot.reference).norm(dim=-1)
        travel = torch.where(movable, initial_travel.clamp_min(1.01 * snapshot.motion_budget), initial_travel)
        cache_geometry = packed_sweeps and warp_local_sweeps and not rest_positions.is_inference()
        cached = getattr(snapshot, '_projection_row_cache', None) if cache_geometry else None
        reused_geometry = cached is not None and cached[0] is tolerances_by_kind and torch.equal(travel, cached[1])
        if reused_geometry:
            _, _, constraints, packed_rows, adjacency = cached
        else:
            constraints = []
            for owners, geometry, tolerance in zip(snapshot.owners, snapshot.geometry, tolerances_by_kind):
                if not len(owners):
                    continue
                split = 3 if geometry.kind == 9 else 2
                # Discard only planes which still separate both primitives
                # after their greatest possible repair travel.
                reach = travel[owners]
                maximum_approach = reach[:, :split].amax(-1) + reach[:, split:].amax(-1)
                reachable = geometry.separation_lower_bound <= maximum_approach
                owners, axis, tolerance = owners[reachable], geometry.separating_axis[reachable], tolerance[reachable]
                if not len(owners):
                    continue
                for a in range(split):
                    for b in range(split, 4):
                        constraints.append((owners[:, a], owners[:, b], axis, tolerance))
            packed_rows = _pack_projection_rows(constraints) if packed_sweeps and constraints else None
            adjacency = None
            if cache_geometry:
                if packed_rows is not None:
                    from .self_contact_projection_gpu import vertex_adjacency

                    first, second, _, _, order = packed_rows
                    adjacency = vertex_adjacency(first, second, order, n)
                snapshot._projection_row_cache = (tolerances_by_kind, travel, constraints, packed_rows, adjacency)
        work=positions.detach().clone()
        before=after=ratio=positions.new_zeros(())
        fixed_bad=excess=positions.new_zeros((),dtype=torch.long)
        diagnostics = (packed_rows[:4],) if packed_rows is not None else constraints
        for a,b,axis,tol in diagnostics:
            depth=-((work[b]-work[a])*axis).sum(-1)
            before=before.maximum(depth.clamp_min(0).max())
            fixed_bad=fixed_bad+((~movable[a])&(~movable[b])&(depth>tol)).sum()
        anchored = positions.detach()
        if packed_rows is not None:
            work = _project_packed_sweeps(snapshot, work, anchored, movable, inverse, packed_rows,
                                          sweeps, local_relaxation, warp_local_sweeps=warp_local_sweeps,
                                          adjacency=adjacency)
        else:
            for _ in range(sweeps):
                delta=torch.zeros_like(work);degree=mass.new_zeros(n)
                impulses=[]
                for a,b,axis,tol in constraints:
                    gap=((work[b]-work[a])*axis).sum(-1)
                    error=(-.5*tol-gap).clamp_min(0.)
                    denominator=inverse[a]+inverse[b]
                    value=torch.where(denominator>0,error/denominator.clamp_min(1e-30),0.)
                    impulse=value[:,None]*axis
                    if local_relaxation:
                        impulses.append((a,b,impulse))
                    else:
                        delta.index_add_(0,a,-inverse[a,None]*impulse);delta.index_add_(0,b,inverse[b,None]*impulse)
                    active=(value>0).to(degree.dtype)
                    degree.index_add_(0,a,active);degree.index_add_(0,b,active)
                if local_relaxation:
                    for a,b,impulse in impulses:
                        # Use the same scale on both endpoints to preserve the
                        # pair response. Dense contact elsewhere cannot damp it.
                        weight=(.8/degree[a].maximum(degree[b]).clamp_min(1.))[:,None]
                        delta.index_add_(0,a,-inverse[a,None]*impulse*weight)
                        delta.index_add_(0,b,inverse[b,None]*impulse*weight)
                    trial=work+delta
                else:
                    trial=work+(.8/degree.max().clamp_min(1.))*delta
                work = _limit_travel(snapshot, trial, anchored, movable)
        sparse_steps = 0
        if sparse_finish and constraints:
            sparse_rows = (packed_rows[:4] if packed_rows is not None
                           else tuple(torch.cat(group) for group in zip(*constraints)))
            work, sparse_steps = _project_sparse_residual(
                snapshot, work, anchored, movable, inverse, sparse_rows, clustered=clustered_finish)
        for a,b,axis,tol in diagnostics:
            depth=-((work[b]-work[a])*axis).sum(-1)
            after=after.maximum(depth.clamp_min(0).max())
            ratio=ratio.maximum((depth/tol).clamp_min(0).max())
            excess=excess+(depth>tol).sum()
        correction=work-positions.detach()
        fixed_ok = ((work == positions.detach()) | movable[:, None]).all()
        before,after,ratio,maximum,fixed_bad,excess,fixed_ok = torch.stack((
            before,after,ratio,correction.norm(dim=-1).max(),fixed_bad.to(work),excess.to(work),fixed_ok.to(work))).tolist()
        if not fixed_ok:raise AssertionError('Contact repair changed a prescribed boundary')
    corrected=positions+correction
    auxiliary=((positions-work.detach()).square().sum(-1)*movable).sum()/movable.sum().clamp_min(1)/length**2
    detail={'sweeps':sweeps,'packed_sweeps':packed_sweeps,'pair_local_relaxation':local_relaxation,
        'warp_local_sweeps':bool(warp_local_sweeps and packed_sweeps and constraints),
        'reused_projection_geometry':reused_geometry,
        'sparse_residual_projections':sparse_steps,
        'local_feature_overlap_fraction':local_fraction,'maximum_overlap_length_fraction':maximum_fraction,
        'maximum_oriented_overlap_before_m':before,'maximum_oriented_overlap_after_m':after,
        'maximum_oriented_overlap_to_tolerance_ratio':ratio,'remaining_excess_constraints':int(excess),
        'prescribed_prescribed_excess_constraints':int(fixed_bad),'maximum_position_repair_m':maximum,
        'seconds':time.perf_counter()-began,'prescribed_positions_unchanged':True,
        'scope':'Finite-budget mass-weighted contact corrections, with fixed boundaries and unchanged query coverage. Oriented overlap tolerance is explicit. Not a zero-intersection or exact solid penetration certificate; material/orientation validation remains the caller responsibility. Auxiliary loss uses a detached repair target.'}
    return corrected,auxiliary,detail


def configure(scene,configuration):
    scene.learned_contact_repair=bool(configuration.get('learned_contact_repair',False))
    scene.contact_repair_sweeps=int(configuration.get('direct_repair_sweeps',8))
    if not 1<=scene.contact_repair_sweeps<=16:raise ValueError('Bounded repair sweeps required')


def tolerances(snapshot,rest_positions,length,local_fraction=.01,maximum_fraction=.001):
    cacheable = not (rest_positions.requires_grad or rest_positions.is_inference())
    if cacheable:
        key = (rest_positions.data_ptr(), rest_positions._version, rest_positions.shape, rest_positions.stride(),
               length, local_fraction, maximum_fraction)
        cached = getattr(snapshot, '_overlap_tolerance_cache', None)
        if cached is not None and cached[0] == key:
            return cached[2]
    values=[]
    for owners,geometry in zip(snapshot.owners,snapshot.geometry):
        ref=rest_positions[owners]
        edges=[(ref[:,1]-ref[:,0]).norm(dim=-1)]
        if geometry.kind==9:edges.extend([(ref[:,2]-ref[:,1]).norm(dim=-1),(ref[:,0]-ref[:,2]).norm(dim=-1)])
        else:edges.append((ref[:,3]-ref[:,2]).norm(dim=-1))
        feature=torch.stack(edges).amin(0)
        values.append(torch.minimum(local_fraction*feature,feature.new_full(feature.shape,maximum_fraction*length)).clamp_min(length*1e-10))
    if cacheable:
        snapshot._overlap_tolerance_cache = (key, rest_positions, values)
    return values


def bounded_path(snapshot,positions,rest_positions,length):
    """Explicit oriented-overlap budget, including the prescribed motion."""
    if getattr(snapshot,'guard_snapshot',None) is not None:snapshot=snapshot.guard_snapshot
    certified = getattr(snapshot, '_separated_path', None)
    if certified is not None and torch.equal(positions, certified[0]):
        return positions.new_tensor(True, dtype=torch.bool)
    # A direct candidate, its terminal checks and acceptance can query
    # several views of the same immutable physical pose.
    key = None
    if not torch.is_grad_enabled() and not positions.is_inference() and not rest_positions.is_inference():
        positions_base = positions._base if positions._base is not None else positions
        rest_base = rest_positions._base if rest_positions._base is not None else rest_positions
        key = (id(positions_base), positions.data_ptr(), positions._version, positions.shape, positions.stride(),
               id(rest_base), rest_positions.data_ptr(), rest_positions._version, length,
               getattr(snapshot, 'native_float32_positions', False),
               getattr(snapshot, 'gpu_finite_self_contact_check', False),
               getattr(snapshot, 'cpu_finite_self_contact_check', False))
        cached = getattr(snapshot, '_bounded_path_cache', None)
        if cached is not None and cached[0] == key:
            return cached[3]
    valid = _bounded_path(snapshot, positions, rest_positions, length)
    if key is not None:
        # The references keep their storage live until the next query.
        snapshot._bounded_path_cache = (key, positions, rest_positions, valid)
    return valid


def _bounded_path(snapshot, positions, rest_positions, length, *, certified_rows=None):
    bounds = tolerances(snapshot,rest_positions,length)
    device_check = ('gpu_finite_self_contact_check' if positions.is_cuda else 'cpu_finite_self_contact_check')
    if certified_rows is None and getattr(snapshot, device_check, False):
        from .self_contact_path_gpu import bounded_path as warp_path
        return warp_path(positions, snapshot, bounds)
    from .self_contact_rows import safe_norm
    if getattr(snapshot, 'native_float32_positions', False):
        # Newton publishes particles through its native FP32 buffer. Check
        # the represented pose as well as the F64 proposal before commit.
        positions = torch.stack((positions, positions.float().double()))
    else:
        positions = positions[None]
    valid=torch.isfinite(positions).all()&(safe_norm(positions-snapshot.reference)<=snapshot.motion_budget).all()
    if certified_rows is not None and not bool(valid):
        return valid
    for index, (owners, geometry, tol) in enumerate(zip(snapshot.owners, snapshot.geometry, bounds)):
        if not len(owners):continue
        p=positions[:,owners];axis=geometry.separating_axis;split=3 if geometry.kind==9 else 2
        projection=(p*axis[:,None]).sum(-1)
        gap=projection[...,split:].amin(-1)-projection[...,:split].amax(-1)
        inside = gap >= -tol
        if certified_rows is not None:
            recovered = _certify_separated_rows(geometry, p, inside)
            if len(recovered):
                certified_rows.append((geometry.kind, snapshot.pairs[index][recovered.unique()]))
        valid=valid&inside.all()
    return valid


def _certify_separated_rows(geometry, positions, inside):
    """Prove continuous separation where a frozen plane is too conservative."""
    from .self_contact_geometry import edge_edge, refined_path_feasible, vertex_face

    failed = torch.where(~inside)
    if not 0 < len(failed[0]) <= 96:
        return failed[1][:0]
    compute = vertex_face if geometry.kind == 9 else edge_edge
    reference = compute(geometry.reference[failed[1]])
    proved = refined_path_feasible(reference, positions[failed], depth=3)
    inside[failed] = proved
    return failed[1][proved]


def accept_separated_path(snapshot, positions, rest_positions, length):
    """Keep a strict certificate only for the pose on the last recovery ray."""
    if snapshot.guard_snapshot is not None:
        snapshot = snapshot.guard_snapshot
    rows = []
    valid = _bounded_path(snapshot, positions, rest_positions, length, certified_rows=rows)
    if rows and bool(valid):
        snapshot._separated_path = (positions.detach().clone(), rows)
    return valid


def forget_separated_sides(scene, snapshot, positions, memory):
    """Release prior side directions when a certified path went around a feature."""
    from .self_contact_memory import KEY

    if snapshot.guard_snapshot is not None:
        snapshot = snapshot.guard_snapshot
    certificate = getattr(snapshot, '_separated_path', None)
    if certificate is None or not torch.equal(certificate[0], positions):
        return memory
    query = scene.geometry_oracle.self_query
    triangles, edges = len(query.triangles), len(query.edges)
    pairs = [pair[:, 0] * triangles + pair[:, 1] if kind == 9 else
             query.particle_count * triangles + pair[:, 0] * edges + pair[:, 1]
             for kind, pair in certificate[1]]
    keep = ~torch.isin(memory[KEY][0], torch.cat(pairs))
    return {name: value[:, keep] for name, value in memory.items()}


def candidate(scene,state,context):
    from .data import State
    if not getattr(scene,'learned_contact_repair',False) or not hasattr(context.contacts,'self_snapshot'):return state
    snapshot=context.contacts.self_snapshot;n=len(snapshot.reference);positions=state.x[0,:n]
    if bool(bounded_path(snapshot,positions,scene.rest_x[:n],scene.length)):return state
    sweeps=getattr(context, 'direct_repair_sweeps', getattr(scene,'contact_repair_sweeps',8))
    if hasattr(context,'direct_repair_remaining'):
        sweeps=min(sweeps,context.direct_repair_remaining)
        if not sweeps:return state
        context.direct_repair_remaining-=sweeps
    repaired,auxiliary,detail=repair_positions(snapshot,positions,scene.mass[:n],scene.movable[:n],
        rest_positions=scene.rest_x[:n],length=scene.length,sweeps=sweeps,
        local_relaxation=getattr(context,'direct_repair_local_relaxation',False),
        sparse_finish=getattr(context,'direct_repair_sparse_finish',False),
        clustered_finish=getattr(context,'direct_repair_clustered_finish',False),
        packed_sweeps=scene.metadata.get('fused_self_contact_geometry', False) and not torch.is_grad_enabled(),
        warp_local_sweeps=positions.is_cuda and scene.metadata.get('warp_local_self_contact_repair', False))
    context.contact_repair_loss=getattr(context,'contact_repair_loss',positions.new_zeros(()))+auxiliary
    context.contact_repairs=getattr(context,'contact_repairs',[])+[detail]
    x=torch.cat((repaired[None],state.x[:,n:]),1)
    return State(x,state.q,state.v,state.omega,state.history)
