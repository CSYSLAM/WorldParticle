"""Snapshot every trained demo with one checkpoint and an explicit source tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', default='shared_surface_joint_v39')
    parser.add_argument('--source-root', type=Path); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path, nargs=2)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    import numpy as np
    if args.compare:
        with np.load(args.compare[0], allow_pickle=False) as before, np.load(args.compare[1], allow_pickle=False) as after:
            assert before.files == after.files
            for name in before.files: assert np.array_equal(before[name], after[name]), name
            demos = before['demos'].tolist(); count = len(before.files)-1
        report = {'status':'PASS', 'executed_demos':demos, 'trained_demo_count':len(demos), 'array_count':count,
                  'state_velocity_orientation_history_bitexact':True, 'new_optimizer_updates':0,
                  'snapshot_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in args.compare],
                  'scope':'One actual current-input prediction per trained demo on one checkpoint, using explicit before/after sources. No complete trajectory or new training claim.'}
        args.output.write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report, indent=2)); return
    if args.source_root is None: parser.error('--source-root required')
    sys.path[:0] = [str(args.source_root/'src'), '/home/oem/code/engine/newton']
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, controlled_start, external_inputs, load_sample
    from wp_vbd.rigid_contact_data import load_reference as load_contact, query
    from wp_vbd.general_joint_data import load_reference as load_joint, set_controls, apply_prescribed_input
    from wp_vbd.mixed_contact_data import load_reference as load_mixed, apply_pin_input, query as query_mixed
    from wp_vbd.surface_joint_data import load_reference as load_surface
    from wp_vbd.rod_contact_data import load_reference as load_rod, query as query_rod
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    directory = ROOT/'reports'/args.stage; frozen = json.loads((directory/'checkpoint.json').read_text())
    checkpoint = ROOT/frozen['checkpoint']; assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == frozen['checkpoint_sha256']
    stored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    network = MixedSolver(stored['config']['model']).eval(); network.load_state_dict(stored['model'])
    manifest = json.loads((directory/'data_manifest.json').read_text())
    loaders = {'rigid_contact_primal_dual_v21':load_contact, 'rigid_joint_contact_finite_v26':load_joint,
               'elastic_shape_contact_v33':load_mixed, 'elastic_surface_joint_contact_v38':load_surface,
               'rod_shape_contact_com_v40':load_rod}
    episodes = []; data_hashes = {}
    for row in manifest['current_optimization_scenes']:
        path = ROOT/row['path']; sha = hashlib.sha256(path.read_bytes()).hexdigest(); assert sha == row['sha256']
        data_hashes[row['path']] = sha
        with np.load(path, allow_pickle=False) as archive: contract = json.loads(str(archive['metadata']))['contract']
        scene, states = loaders[contract](path, wp, newton, 'cpu')
        index = 800 if contract == 'elastic_surface_joint_contact_v38' else 655 if contract == 'elastic_shape_contact_v33' else 871 if row['demo'] == 'basic.example_basic_urdf' else min(160, len(states['x'])-2)
        if row['demo']=='cable.example_cable_bundle_hysteresis':index=298
        episodes.append((scene, states, index, True))
    affected = {scene.metadata['official_demo'] for scene, *_ in episodes}
    old = json.loads((ROOT/'reports/shared_legacy_suite_v25/data_manifest.json').read_text())
    for demo in sorted(set(frozen['trained_official_demos'])-affected):
        row = next(r for r in old['scenes'] if r.get('demo') == demo and r['split'] in ('train', 'train_temporal_prefix_and_validation_suffix'))
        path = ROOT/row['path']; sha = hashlib.sha256(path.read_bytes()).hexdigest(); assert sha == row['sha256']; data_hashes[row['path']] = sha
        scene, states = load_sample(path, 'cpu')
        index = int(scene.qualified_starts[0]) if scene.metadata.get('data_layout') == 'teacher_queried_windows_v1' else min(100, len(states['x'])-2)
        episodes.append((scene, states, index, False))
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in compatibility predictions')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    snapshots = {}; demos = []
    for number, (scene, states, index, modern) in enumerate(episodes):
        current = controlled_start(scene, select(states, slice(index, index+1)), states, index)
        contract = scene.metadata['contract']
        if contract in ('elastic_shape_contact_v33', 'elastic_surface_joint_contact_v38'):
            if contract == 'elastic_surface_joint_contact_v38': set_controls(scene, states, index)
            current = apply_pin_input(scene, current, states, index); query_mixed(scene, current, wp)
        elif contract == 'rod_shape_contact_com_v40':
            if scene.metadata.get('prescribed_rod_training_schema') or scene.metadata.get('zero_Dahl_prescribed_fresh_training_schema'):
                from wp_vbd.rod_contact_data import apply_prescribed_input
                current=apply_prescribed_input(scene,current,states,index)
            query_rod(scene, current, wp)
        elif modern:
            if contract == 'rigid_joint_contact_finite_v26':
                set_controls(scene, states, index); current = apply_prescribed_input(scene, current, states, index)
            query(scene, current, wp)
        with torch.no_grad(): result, diagnostic = network(scene, current, scene.metadata['dt'], **external_inputs(states, slice(index, index+1)))
        assert bool(diagnostic['accepted'].all()), scene.metadata['official_demo']
        for key in ('x', 'q', 'v', 'omega'): snapshots[f'{number}__{key}'] = getattr(result, key).numpy()
        for key, value in (result.history or {}).items(): snapshots[f'{number}__history__{key}'] = value.numpy()
        demos.append(scene.metadata['official_demo']); print(demos[-1], flush=True)
    assert set(demos) == set(frozen['trained_official_demos']) and len(demos) == len(set(demos))
    snapshots['demos'] = np.asarray(demos)
    args.output.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(args.output, **snapshots)
    sources = {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if not name.startswith('wp_vbd') or path is None: continue
        path = Path(path).resolve()
        assert path.is_relative_to((args.source_root/'src').resolve()), path
        sources[name] = {'path':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    args.output.with_suffix('.provenance.json').write_text(json.dumps({'source_root':str(args.source_root),
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.source_root,text=True).strip(),
        'imported_sources':sources,'input_data_sha256':data_hashes,'checkpoint_sha256':frozen['checkpoint_sha256']},indent=2)+'\n')


if __name__ == '__main__': main()
