"""Recheck selected curriculum weights after a declared numerical operator fix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True); parser.add_argument('--device', default='cpu')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import numpy as np
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, external_inputs
    from wp_vbd.rigid_contact_data import load_reference as load_contact, query
    from wp_vbd.general_joint_data import load_reference as load_joint, set_controls, apply_prescribed_input
    from wp_vbd.mixed_contact_data import load_reference as load_mixed, apply_pin_input, query as query_mixed
    from wp_vbd.surface_joint_data import load_reference as load_surface
    from wp_vbd.rod_contact_data import load_reference as load_rod, query as query_rod, apply_prescribed_input as apply_rod_input
    from wp_vbd import math3d as so3
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    if args.device.startswith('cuda'): wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    directory = ROOT/'reports'/args.stage
    frozen = json.loads((directory/'checkpoint.json').read_text())
    manifest = json.loads((directory/'data_manifest.json').read_text())
    training = json.loads((directory/'training.json').read_text())
    path = ROOT/frozen['checkpoint']; parent = Path(training['config']['initialize_from'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen['checkpoint_sha256']
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == frozen['parent_checkpoint_sha256']
    loaders = {'rigid_contact_primal_dual_v21': load_contact, 'rigid_joint_contact_finite_v26': load_joint,
               'elastic_shape_contact_v33': load_mixed, 'elastic_surface_joint_contact_v38': load_surface,
               'rod_shape_contact_com_v40': load_rod}
    episodes = []
    for row in manifest['current_optimization_scenes']:
        data = ROOT/row['path']; assert hashlib.sha256(data.read_bytes()).hexdigest() == row['sha256']
        with np.load(data, allow_pickle=False) as archive:
            contract = json.loads(str(archive['metadata']))['contract']
        scene, states = loaders[contract](data, wp, newton, args.device)
        episodes.append((row['dataset_id'], scene, states, row['validation_starts']))
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden during development revalidation')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    begin = time.perf_counter()
    def validate(checkpoint):
        stored = torch.load(checkpoint, weights_only=True, map_location=args.device)
        configuration={**stored['config']['model'],**manifest.get('model_config_overrides',{})}
        model = MixedSolver(configuration).to(args.device).eval(); model.load_state_dict(stored['model'])
        metrics = {}
        with torch.no_grad():
            for label, scene, states, starts in episodes:
                by_object = {}; contract = scene.metadata['contract']
                for index in starts:
                    current = select(states, slice(index, index+1))
                    for offset in range(2):
                        step = index+offset
                        if contract == 'rod_shape_contact_com_v40':
                            current=apply_rod_input(scene,current,states,step);query_rod(scene, current, wp)
                        elif contract in ('elastic_shape_contact_v33', 'elastic_surface_joint_contact_v38'):
                            if contract == 'elastic_surface_joint_contact_v38': set_controls(scene, states, step)
                            current = apply_pin_input(scene, current, states, step); query_mixed(scene, current, wp)
                        else:
                            if contract == 'rigid_joint_contact_finite_v26':
                                set_controls(scene, states, step); current = apply_prescribed_input(scene, current, states, step)
                            query(scene, current, wp)
                        current, diagnostic = model(scene, current, scene.metadata['dt'], **external_inputs(states, slice(step, step+1)))
                        if not bool(diagnostic['accepted'].all()): raise RuntimeError(f'Rejected {label} {step}')
                    target = select(states, slice(index+2, index+3))
                    position = (current.x-target.x)/scene.length
                    angle = so3.log(so3.multiply(current.q, so3.conjugate(target.q)))*scene.body[None, :, None]
                    for obj in torch.unique(scene.object_id[scene.movable]).tolist():
                        mask = (scene.object_id == obj) & scene.movable
                        by_object.setdefault(str(obj), []).append(float((1e4*position[:, mask].square()+100*angle[:, mask].square()).mean()))
                for obj, values in by_object.items(): metrics[label+'/'+obj] = sum(values)/len(values)
                print('validated '+checkpoint.name+' '+label, flush=True)
        return metrics
    baseline = validate(parent); current = validate(path); original = training['reference_validation']
    assert baseline.keys() == current.keys() == original.keys()
    regression_floor=manifest['config']['training'].get('development_regression_floor',1e-4)
    def within(reference): return all(current[key] <= value+.05*max(value, regression_floor) for key, value in reference.items())
    checks = {'original_training_per_object_caps': within(original), 'current_source_parent_per_object_caps': within(baseline)}
    implementation = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')}
    changed = sorted(name for name, sha in training['implementation_sha256'].items() if implementation.get(name) != sha)
    result = {'status': 'CURRENT_OPERATOR_DEVELOPMENT_CAPS_PASS' if all(checks.values()) else 'CURRENT_OPERATOR_DEVELOPMENT_REVIEW_REQUIRED',
              'checks': checks, 'checkpoint_sha256': frozen['checkpoint_sha256'],
              'parent_checkpoint_sha256': frozen['parent_checkpoint_sha256'],
              'source_training_commit': training['source_git_commit'],
              'current_source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'changed_model_sources_since_training': changed,
              'parent_metrics_on_current_source': baseline, 'selected_metrics_on_current_source': current,
              'full_vbd_prediction_calls': 0, 'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'seconds': time.perf_counter()-begin, 'implementation_sha256': implementation,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Revalidation on the same declared development suffix, using both the original and current-source parent baseline. No reselection, optimization, held-out generalization or complete native task claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'status': result['status'], 'checks': checks, 'changed_sources': changed}), flush=True)
    if not all(checks.values()): raise SystemExit(1)


if __name__ == '__main__': main()
