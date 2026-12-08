"""Complete candidate, ownership and loaded two-cloth checks without full VBD."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from newton._src.geometry.tri_mesh_collision import TriMeshCollisionDetector
    from wp_vbd.data import State
    from wp_vbd.official import make_example
    from wp_vbd.self_contact_geometry import vertex_face, edge_edge
    from wp_vbd.self_contact_query import SelfContactQuery, interaction_geometry
    from wp_vbd.self_contact_rows import begin, rows, merit

    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    example, configurations, _ = make_example('cloth.example_cloth_bending', reference=False, preserve_defaults=True)
    configuration = configurations[0][1]

    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD construction and step forbidden in self query verification')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden

    builder = newton.ModelBuilder()
    for pos in ((0., 0., .6), (.03, .02, .63)):
        builder.add_cloth_grid(pos=pos, rot=wp.quat_identity(), vel=(0., 0., 0.), dim_x=2, dim_y=2,
                               cell_x=.1, cell_y=.1, mass=.01, tri_ke=50., tri_ka=50., tri_kd=5.,
                               edge_ke=10., edge_kd=10.)
    model = builder.finalize(device='cpu')
    configuration = {**configuration, 'particle_self_contact_margin': .05, 'particle_self_contact_gap': .05}
    query = SelfContactQuery(model, configuration, motion_budget=.01, chunk_size=3)
    position = torch.from_numpy(model.particle_q.numpy().astype(float))
    snapshot = query.snapshot(position)
    for budget in (.004, .04):
        reused = query.with_motion_budget(budget)
        independent = SelfContactQuery(model, configuration, motion_budget=budget, chunk_size=3)
        assert reused.filter_keys is query.filter_keys and reused.query_radius == independent.query_radius
        actual, expected = reused.snapshot(position), independent.snapshot(position)
        assert all(torch.equal(a, b) for a, b in zip(actual.pairs, expected.pairs, strict=True))
        assert all(torch.equal(a, b) for a, b in zip(actual.owners, expected.owners, strict=True))
        offset = position.new_tensor([.008, 0., 0.])
        assert bool(actual.path_feasible(position + offset)) == bool(expected.path_feasible(position + offset))
    assert query.motion_budget == .01

    def reference_pairs(query, positions):
        found = []
        # Exhaustive primitive enumeration deliberately bypasses AABB code,
        # chunking and the provider's compact filter-key lookup.
        for kind in (9, 10):
            left = [[i] for i in range(query.particle_count)] if kind == 9 else query.edges.tolist()
            right = query.triangles.tolist() if kind == 9 else query.edges.tolist()
            pairs = []
            for i, first in enumerate(left):
                for j, second in enumerate(right):
                    if (kind == 10 and i >= j) or set(first).intersection(second):
                        continue
                    if j in query.filter_sets[0 if kind == 9 else 1][i]:
                        continue
                    a, b = int(query.world[first[0]]), int(query.world[second[0]])
                    if a != b and a >= 0 and b >= 0:
                        continue
                    owners = second+first if kind == 9 else first+second
                    compute = vertex_face if kind == 9 else edge_edge
                    if query.rest_radius and float(compute(query.rest[owners][None]).distance[0]) < query.rest_radius:
                        continue
                    if float(compute(positions[owners][None]).distance[0]) <= query.query_radius:
                        pairs.append((i, j))
            found.append(set(pairs))
        return found

    trials = 0
    rng = np.random.default_rng(56)
    for index in range(7):
        trial = position if index == 0 else position+torch.from_numpy(rng.normal(size=position.shape))*.001
        current = query.snapshot(trial)
        expected = reference_pairs(query, trial)
        for actual, required in zip(current.pairs, expected):
            pairs = set(map(tuple, actual.tolist()))
            assert len(pairs) == len(actual) and required <= pairs
            trials += len(required)
        assert bool(current.path_feasible(trial))
        assert bool(current.path_feasible(trial+trial.new_tensor([.001, 0., 0.])))
        assert not bool(current.path_feasible(trial+trial.new_tensor([.02, 0., 0.])))

    detector = TriMeshCollisionDetector(model, vertex_positions=model.particle_q, init_collision_info=True,
                                        topological_contact_filter_threshold=2)
    for sets, values, offsets in ((query.filter_sets[0], detector.vertex_triangle_filtering_list, detector.vertex_triangle_filtering_list_offsets),
                                  (query.source_topological_edge_filter_sets, detector.edge_filtering_list, detector.edge_filtering_list_offsets)):
        values, offsets = values.numpy(), offsets.numpy()
        assert all(set(values[offsets[i]:offsets[i+1]]) == row for i, row in enumerate(sets))
    # The source geometric BVH is a separate implementation; no VBD solver
    # is instantiated. Source EE duplicates are canonicalized explicitly.
    detector.vertex_triangle_collision_detection(query.query_radius)
    detector.edge_edge_collision_detection(query.query_radius)
    source_counts = []
    for kind, buffer, offsets, counts, capacity in (
        (9, detector.vertex_colliding_triangles, detector.vertex_colliding_triangles_offsets,
         detector.vertex_colliding_triangles_count, detector.vertex_colliding_triangles_buffer_sizes),
        (10, detector.edge_colliding_edges, detector.edge_colliding_edges_offsets,
         detector.edge_colliding_edges_count, detector.edge_colliding_edges_buffer_sizes),
    ):
        buffer, offsets, counts, capacity = (value.numpy() for value in (buffer, offsets, counts, capacity))
        assert (counts <= capacity).all()
        source = set()
        for i, count in enumerate(counts):
            for slot in range(int(count)):
                a, b = map(int, buffer[2*(offsets[i]+slot):2*(offsets[i]+slot)+2])
                if kind == 9 or b not in query.filter_sets[1][a]:
                    source.add((a, b) if kind == 9 else tuple(sorted((a, b))))
        assert source <= set(map(tuple, snapshot.pairs[0 if kind == 9 else 1].tolist()))
        source_counts.append(len(source))

    vf, ee = (pairs[0].tolist() for pairs in snapshot.pairs)
    filtered = {**configuration,
                'particle_external_vertex_contact_filtering_map': {vf[0]: {vf[1]}},
                'particle_external_edge_contact_filtering_map': {ee[0]: {ee[1]}, ee[1]: {ee[0]}}}
    external = SelfContactQuery(model, filtered, motion_budget=.01).snapshot(position)
    assert tuple(vf) not in set(map(tuple, external.pairs[0].tolist()))
    assert tuple(ee) not in set(map(tuple, external.pairs[1].tolist()))

    def expect_rejection(call):
        try:
            call()
        except ValueError:
            return
        raise AssertionError('Invalid query was accepted')
    expect_rejection(lambda: SelfContactQuery(model, configuration, motion_budget=.01, max_rows=1).snapshot(position))
    expect_rejection(lambda: SelfContactQuery(model, {**configuration, 'particle_external_edge_contact_filtering_map': {ee[0]: {ee[1]}}}, motion_budget=.01))
    expect_rejection(lambda: SelfContactQuery(model, {**configuration, 'particle_external_vertex_contact_filtering_map': {model.particle_count: {0}}}, motion_budget=.01))
    intersecting = position.clone()
    intersecting[9:] = position[:9]
    expect_rejection(lambda: query.snapshot(intersecting))
    rest_query = SelfContactQuery(model, {**configuration, 'particle_rest_shape_contact_exclusion_radius': .06}, motion_budget=.01)
    rest = rest_query.snapshot(position)
    required = reference_pairs(rest_query, position)
    assert all(value <= set(map(tuple, actual.tolist())) for value, actual in zip(required, rest.pairs))
    assert sum(map(len, rest.pairs)) < sum(map(len, snapshot.pairs))

    original_world = model.particle_world.numpy().copy()
    model.particle_world.assign(np.r_[np.zeros(9), np.ones(9)].astype(np.int32))
    isolated_query = SelfContactQuery(model, configuration, motion_budget=.01)
    isolated = isolated_query.snapshot(position)
    assert all(bool((isolated_query.world[owner] == isolated_query.world[owner[:, :1]]).all()) for owner in isolated.owners)
    model.particle_world.assign(np.r_[np.zeros(9), -np.ones(9)].astype(np.int32))
    global_snapshot = SelfContactQuery(model, configuration, motion_budget=.01).snapshot(position)
    assert all(torch.equal(a, b) for a, b in zip(global_snapshot.pairs, snapshot.pairs))
    model.particle_world.assign(original_world)

    n = query.node_count
    x = torch.cat((position, position.new_zeros(1, 3)))[None]
    q = x.new_zeros(1, n, 4)
    q[..., 3] = 1.
    z = torch.zeros_like(x)
    start = State(x, q, z, z)
    moved = x.clone()
    moved[:, 9:18] += x.new_tensor([.0002, 0., -.0001])
    moved.requires_grad_(True)
    state = State(moved, q, z, z)
    c = snapshot.contacts
    count = len(c.kind)
    com = x.new_zeros(n, 3)
    context = begin(c, start, com, 1/600, x.new_full((count,), 100.), x.new_full((count,), 2.),
                    x.new_full((count,), .5), .02)
    result = rows(c, state, com, context)
    assert bool(result['valid'].all())
    loaded = {str(kind): int((result['active'][0] & (c.kind == kind)).sum()) for kind in (9, 10)}
    assert all(value > 0 for value in loaded.values())
    force = -result['residual'][0, :, :3]
    balance = float(force.sum(0).abs().max())
    assert balance < 1e-10
    lower_force, upper_force = force[:9].sum(0), force[9:18].sum(0)
    assert float(lower_force[2]) < 0 < float(upper_force[2])
    frozen = {key: result[key].detach() for key in ('normal_load', 'damping_active')}
    derivative = torch.autograd.grad(merit(c, state, com, context, frozen).sum(), moved)[0]
    derivative_error = float((derivative-result['residual'][..., :3]).abs().max())
    assert derivative_error < 1e-9
    q0 = SelfContactQuery(example.model, configurations[0][1], motion_budget=.01)
    authored = q0.snapshot(torch.from_numpy(example.model.particle_q.numpy().astype(float)))
    assert bool(authored.path_feasible(authored.reference))
    assert interaction_geometry({'particle_self_contact_radius': .1, 'particle_self_contact_margin': .2}) == (.1, .1)
    assert interaction_geometry({'particle_self_contact_margin': .3})[0] == .2
    result = {
        'status': 'PASS', 'device': 'cpu', 'fixture': 'two_Newton_cloth_grids_18_particles',
        'random_position_queries': 7, 'exhaustively_checked_near_pairs': trials,
        'initial_broad_candidates_VF_EE': list(map(len, snapshot.pairs)),
        'source_independent_BVH_unique_pairs_VF_EE': source_counts,
        'source_vertex_and_raw_edge_topological_filter_sets_identical': True,
        'source_directed_topology_asymmetric_pairs': len(query.topology_asymmetric_pairs),
        'reciprocal_EE_rule': 'Exclude unordered pair if either source topology direction excludes it; asymmetric external EE maps rejected.',
        'canonical_EE_unique_and_shared_endpoints_excluded': True,
        'shared_topology_motion_budget_query_equivalence': True,
        'explicit_external_filter_world_global_and_rest_exclusion_checks': 'PASS',
        'overflow_asymmetry_invalid_filter_and_intersecting_initial_state_rejected': True,
        'loaded_four_owner_rows_by_kind': loaded,
        'maximum_total_internal_force_error': balance,
        'net_lower_layer_force_N': lower_force.detach().tolist(),
        'net_upper_layer_force_N': upper_force.detach().tolist(),
        'lagged_merit_derivative_max_error': derivative_error,
        'official_bending_initial_candidates_VF_EE': list(map(len, authored.pairs)),
        'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
        'implementation_sha256': hashlib.sha256((ROOT/'src/wp_vbd/self_contact_query.py').read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope': 'Complete bounded-motion candidates on tested material geometries, supplied-pair path certificates, reciprocal loaded VF/EE rows and analytic gradients. Quadratic chunked broad-phase work is not scalable realtime evidence. No shared-network/solver/training admission yet.',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
