"""Inspect original remaining rod assets without constructing or stepping VBD.

Check independent adapter prerequisites as well as its first rejection. This
is an implementation audit, not teacher qualification or training admission.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NEWTON = Path('/home/oem/code/engine/newton')
sys.path[:0] = [str(ROOT/'src'), str(NEWTON)]
DEMOS = (
    'cable.example_cable_cross_slide_table',
    'cable.example_cable_pile',
    'cable.example_cable_plectoneme',
    'contacts.example_contacts_rj45_plug',
    'vbd.example_cable_twist_buckling',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError('Keep previous source audits immutable')
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example, solver_configuration_record
    from wp_vbd.rod_contact_scene import export_model
    from wp_vbd.training_scope import load_scope

    scope = load_scope(ROOT)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=NEWTON, text=True).strip() == scope['newton_sha']
    assert set(DEMOS) <= set(scope['target_demos'])
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    original_init = newton.solvers.SolverVBD.__init__
    original_step = newton.solvers.SolverVBD.step
    original_calls = {'construct': 0, 'step': 0}
    # Preserve the original constructor signature used by make_example's
    # tracker, while proving that no real solver was constructed here.
    import functools

    @functools.wraps(original_init)
    def forbidden_init(*unused, **kwargs):
        original_calls['construct'] += 1
        raise AssertionError('Original VBD construction is forbidden in this audit')

    def forbidden_step(*unused, **kwargs):
        original_calls['step'] += 1
        raise AssertionError('Original VBD stepping is forbidden in this audit')

    newton.solvers.SolverVBD.__init__ = forbidden_init
    newton.solvers.SolverVBD.step = forbidden_step
    rows = []
    try:
        for demo in DEMOS:
            module = importlib.import_module('newton.examples.'+demo)
            source = Path(module.__file__)
            row = {'demo': demo, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
            try:
                example, solvers, arguments = make_example(demo, reference=False, preserve_defaults=True)
                assert len(solvers) == 1
                model = example.model
                configuration = solvers[0][1]
                assert not configuration['integrate_with_external_rigid_solver']
                types = model.joint_type.numpy()
                rod_ids = np.flatnonzero(types == int(newton.JointType.ROD))
                endpoints = np.stack((model.joint_parent.numpy()[rod_ids], model.joint_child.numpy()[rod_ids]), -1)
                inverse_mass = model.body_inv_mass.numpy()
                adjacency = [set() for _ in range(model.body_count)]
                for parent, child in endpoints:
                    assert parent >= 0 and child >= 0
                    adjacency[parent].add(int(child))
                    adjacency[child].add(int(parent))
                remaining = set(np.unique(endpoints).tolist())
                components = []
                while remaining:
                    seed = min(remaining)
                    stack, visited = [seed], {seed}
                    while stack:
                        for other in adjacency[stack.pop()]:
                            if other not in visited:
                                visited.add(other)
                                stack.append(other)
                    remaining -= visited
                    pins = sorted(i for i in visited if inverse_mass[i] == 0)
                    components.append({'bodies': len(visited), 'prescribed_bodies': pins,
                                       'maximum_rod_degree': max(len(adjacency[i]) for i in visited)})
                def counts(values, enum):
                    ids, totals = np.unique(values, return_counts=True)
                    return {enum(int(key)).name: int(value) for key, value in zip(ids, totals)}
                nonrod = (types != int(newton.JointType.ROD)) & (types != int(newton.JointType.FREE))
                allowed = [int(getattr(newton.GeoType, name)) for name in
                           ('PLANE', 'SPHERE', 'BOX', 'CAPSULE', 'CYLINDER', 'CONE', 'ELLIPSOID')]
                gaps = []
                if configuration['rigid_contact_history']:
                    gaps.append('cross_step_contact_matching_and_numeric_history')
                if np.any(nonrod):
                    gaps.append('finite_general_joints_in_rod_contact_assembly')
                if any(len(component['prescribed_bodies']) > 1 for component in components):
                    gaps.append('multiple_prescribed_boundaries_in_one_rod_component')
                if np.any(model.body_flags.numpy() != int(newton.BodyFlags.DYNAMIC)):
                    gaps.append('flagged_body_ownership')
                if np.any(~np.isin(model.shape_type.numpy(), allowed)):
                    gaps.append('nonanalytic_shape_contact_geometry')
                try:
                    export_model(model, configuration, demo, newton, example.sim_dt, 'cpu')
                    adapter = {'status': 'EXPORT_SUPPORTED'}
                except ValueError as error:
                    adapter = {'status': 'EXPORT_REJECTED', 'reason': str(error)}
                row.update(status='ORIGINAL_ASSET_INSPECTED', body_count=model.body_count,
                           particle_count=model.particle_count, joint_counts=counts(types, newton.JointType),
                           shape_counts=counts(model.shape_type.numpy(), newton.GeoType),
                           solver_configuration=solver_configuration_record(configuration),
                           original_arguments=arguments, original_substeps=example.sim_substeps,
                           dt=example.sim_dt, rod_components=components,
                           zero_inverse_mass_body_count=int((inverse_mass == 0).sum()),
                           independent_implementation_gaps=gaps, current_adapter=adapter)
            except Exception as error:
                row.update(status='CONSTRUCTION_AUDIT_FAILED', failure=repr(error))
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        newton.solvers.SolverVBD.__init__ = original_init
        newton.solvers.SolverVBD.step = original_step
    assert original_calls == {'construct': 0, 'step': 0}, original_calls
    result = {'status': 'REMAINING_ROD_ASSETS_AUDITED' if all(r['status'] == 'ORIGINAL_ASSET_INSPECTED' for r in rows) else 'PARTIAL_SOURCE_AUDIT',
              'newton_sha': scope['newton_sha'], 'device': 'cpu', 'examples': rows,
              'original_vbd_calls': original_calls, 'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Unmodified original assets and constructor defaults, capture disabled. Independent prerequisites are structural checks, not proof that these are the only remaining gaps. No dynamics, teacher labels, GPU use, training, quality or realtime acceptance.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
