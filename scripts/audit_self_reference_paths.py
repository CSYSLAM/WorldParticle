"""Check complete recorded self-contact transitions without a learned solve.

Lengths in this report are the source simulation's coordinate values. A failed
separating-plane certificate does not by itself prove a physical intersection.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
NEWTON = Path('/home/oem/code/engine/newton')
sys.path[:0] = [str(ROOT / 'src'), str(NEWTON)]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def visualization_units(demo):
    """Describe the explicitly documented rollers conversion, without scaling physics."""
    if demo != 'cloth.example_cloth_rollers':
        return {'simulation_length_unit': 'source_coordinates',
                'source_to_render_length_scale': None}
    path = NEWTON / 'newton/examples/cloth/example_cloth_rollers.py'
    source = path.read_text()
    scales = [ast.literal_eval(node.value) for node in ast.walk(ast.parse(source))
              if isinstance(node, ast.Assign) and any(
                  isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                  and target.value.id == 'self' and target.attr == 'viz_scale'
                  for target in node.targets)]
    if scales != [.01] or '# Visualization scale: simulation is in cm, visualization in meters' not in source:
        raise ValueError('The pinned source no longer declares the audited visualization units')
    if 'scaled_positions = positions * self.viz_scale' not in source:
        raise ValueError('The source rendering conversion changed')
    return {'simulation_length_unit': 'centimeter', 'render_length_unit': 'meter',
            'source_to_render_length_scale': scales[0], 'source': str(path),
            'source_sha256': sha(path), 'physical_arrays_rescaled': False,
            'mass_unit': 'not_inferred_from_visualization_scale'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--indices', type=int, nargs='+', required=True)
    parser.add_argument('--motion-budget', type=float, required=True)
    parser.add_argument('--max-rows', type=int, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    if len(set(args.indices)) != len(args.indices):
        parser.error('Distinct physical transitions required')
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.mixed_contact_data import apply_pin_input, query
    from wp_vbd.mixed_experiment import select
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.self_contact_geometry import edge_edge, path_feasible, splitting, vertex_face
    from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
    from wp_vbd.training_scope import load_scope

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    scene, states = load_reference(args.data, wp, newton, 'cpu')
    assert scene.metadata['official_demo'] in load_scope(ROOT)['target_demos']
    assert not scene.metadata['solver_configuration']['integrate_with_external_rigid_solver']
    units = visualization_units(scene.metadata['official_demo'])
    scene.metadata.update(self_contact_max_rows=args.max_rows,
                          self_contact_motion_budget=args.motion_budget,
                          self_contact_broad_phase='kdtree',
                          self_contact_responsive_pairs_only=True)
    scene.geometry_oracle = SelfContactCollisionOracle(
        scene.geometry_oracle.source_model, scene, wp, newton)

    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD forbidden during reference path audit')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    n = scene.metadata['particle_count']
    rows = []
    with torch.no_grad():
        for index in args.indices:
            if not 0 <= index < len(states['x']) - 1:
                raise ValueError('A complete recorded transition is required')
            begin = time.perf_counter()
            set_controls(scene, states, index)
            state = apply_pin_input(scene, select(states, slice(index, index+1)), states, index)
            history = {key: value.clone() for key, value in state.history.items()}
            query(scene, state, wp)
            snapshot = scene.candidates.self_snapshot
            target = states['x'][index+1, :n]
            reference_exact = torch.equal(snapshot.reference, states['x'][index, :n])
            pins_exact = torch.equal(target[scene.fixed_particle_ids], states['input_pin_x'][index])
            if not reference_exact or not pins_exact:
                raise ValueError('Recorded endpoints and accepted boundary history are misaligned')
            travel = (target-snapshot.reference).norm(dim=-1)
            mobile = scene.movable[:n]
            prescribed = ~mobile
            families = []
            for kind, owners, geometry, compute in zip(
                    (9, 10), snapshot.owners, snapshot.geometry, (vertex_face, edge_edge)):
                candidate = target[owners]
                feasible = path_feasible(geometry, candidate)
                failed = (~feasible).nonzero().flatten()
                witnesses = []
                # Distances below are endpoint geometry diagnostics, not CCD.
                for offset in failed[:8].tolist():
                    end_geometry = compute(candidate[offset:offset+1])
                    first, second = splitting(candidate[offset], kind)
                    axis = geometry.separating_axis[offset]
                    gap = (second@axis).amin()-(first@axis).amax()
                    witnesses.append({'candidate_row': offset,
                                      'particle_ids': owners[offset].tolist(),
                                      'reference_distance_source_units': float(geometry.distance[offset]),
                                      'reference_separation_lower_bound_source_units': float(geometry.separation_lower_bound[offset]),
                                      'endpoint_distance_source_units': float(end_geometry.distance[0]),
                                      'endpoint_original_axis_gap_source_units': float(gap)})
                families.append({'kind': kind, 'candidate_rows': len(owners),
                                 'uncertified_target_paths': len(failed), 'witnesses': witnesses})
                del candidate, feasible, failed
            assert all(torch.equal(value, state.history[key]) for key, value in history.items())
            row = {'physical_step': index, 'seconds': time.perf_counter()-begin,
                   'source_reference_matches_accepted_state_bitexact': reference_exact,
                   'next_pins_match_authored_command_bitexact': pins_exact,
                   'maximum_endpoint_travel_source_units': float(travel.max()),
                   'maximum_dynamic_endpoint_travel_source_units': float(travel[mobile].max()),
                   'maximum_prescribed_endpoint_travel_source_units': float(travel[prescribed].max()),
                   'motion_envelope_contains_target': bool((travel <= args.motion_budget).all()),
                   'command_path_certified': bool(snapshot.path_feasible(state.x[0, :n])),
                   'recorded_target_path_certified': bool(snapshot.path_feasible(target)),
                   'families': families, 'history_unchanged': True}
            rows.append(row)
            print(json.dumps(row), flush=True)
    result = {'status': 'RECORDED_SELF_CONTACT_PATH_AUDIT_COMPLETE', 'device': 'cpu',
              'demo': scene.metadata['official_demo'], 'units': units,
              'motion_budget_source_units': args.motion_budget,
              'max_rows': args.max_rows, 'responsive_self_pairs_only': True,
              'all_requested_recorded_paths_certified': all(row['recorded_target_path_certified'] for row in rows),
              'cases': rows, 'data_sha256': sha(args.data), 'script_sha256': sha(__file__),
              'implementation_sha256': {path.name: sha(path) for path in (ROOT/'src/wp_vbd').glob('*.py')},
              'process_peak_host_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'scope': 'Complete queries and frozen whole-feature path certificates for these recorded transitions only. '
                       'A failed certificate is not proof of collision. No learned forward/backward, GPU resource, '
                       'full-trajectory or training admission claim. Raw physics arrays retain source units.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ('cases', 'implementation_sha256')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
