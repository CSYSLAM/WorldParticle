"""Audit the native face/edge grippers without constructing full VBD."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
NEWTON = Path('/home/oem/code/engine/newton')
sys.path[:0] = [str(ROOT/'src'), str(NEWTON)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.official import make_example
    from wp_vbd.mixed_contact_scene import export_model
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init(); wp.set_device('cpu')
    rows = []
    for name in ('vbd.example_vbd_gripper_soft_triangle', 'vbd.example_vbd_gripper_soft_grid'):
        example, solvers, _ = make_example(name, reference=False, preserve_defaults=True)
        model = example.model; configuration = solvers[0][1]
        assert len(solvers) == 1 and not configuration['integrate_with_external_rigid_solver']
        surface = bool(example.contacts._enable_rigid_soft_full_surface_contact)
        assert surface and np.all(model.joint_type.numpy() == int(newton.JointType.PRISMATIC))
        try:
            export_model(model, configuration, name, newton, example.sim_dt, 'cpu')
        except ValueError as error:
            current_rejection = str(error)
        else:
            raise AssertionError('Finite mixed joints must remain gated until implemented')
        source = NEWTON/'newton/examples'/('/'.join(name.split('.'))+'.py')
        rows.append({'demo': name, 'particles': model.particle_count, 'bodies': model.body_count,
                     'triangles': model.tri_count, 'joint_types': ['PRISMATIC']*model.joint_count,
                     'body_flags': model.body_flags.numpy().tolist(),
                     'full_surface_contact': surface, 'particle_self_contact': configuration['particle_enable_self_contact'],
                     'authored_frames': example.params['num_frames'], 'substeps_per_frame': example.sim_substeps,
                     'missing_operators': ['weighted_face_edge_rigid_contact', 'mixed_finite_joint_controls_and_history'],
                     'current_export_rejection': current_rejection,
                     'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                     'scope': 'Static requirements only; source face/edge contacts must be retained, never replaced by vertex-only contacts to admit this demo.'})
    result = {'status': 'NEXT_GRIPPER_OPERATORS_IDENTIFIED', 'examples': rows,
              'full_vbd_constructor_calls': 0, 'full_vbd_prediction_calls': 0,
              'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
