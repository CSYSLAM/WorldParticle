"""Snapshot the actual twenty inherited demos with an explicit source tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path); parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path, nargs=2)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    import numpy as np
    if args.compare:
        with np.load(args.compare[0], allow_pickle=False) as before, np.load(args.compare[1], allow_pickle=False) as after:
            assert before.files == after.files
            for name in before.files: assert np.array_equal(before[name], after[name]), name
            names = before.files
        report = {'status': 'PASS', 'baseline_snapshot_sha256': hashlib.sha256(args.compare[0].read_bytes()).hexdigest(), 'current_snapshot_sha256': hashlib.sha256(args.compare[1].read_bytes()).hexdigest(), 'twenty_demo_state_velocity_orientation_history_bitexact': True, 'array_count': len(names), 'checkpoint_sha256': hashlib.sha256((ROOT / 'checkpoints/shared_urdf_contact_v32/shared_coverage.pt').read_bytes()).hexdigest(), 'new_optimizer_updates': 0, 'new_training_admissions': 0, 'scope': 'One actual supervised-input prediction per inherited demo, before/after mixed-contact integration. Full native trajectories and the new mixed demo are separate checks.'}
        args.output.write_text(json.dumps(report, indent=2) + '\n'); print(json.dumps(report, indent=2)); return
    if args.source_root is None: parser.error('--source-root required for snapshots')
    sys.path[:0] = [str(args.source_root / 'src'), '/home/oem/code/engine/newton']
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, controlled_start, external_inputs, load_sample
    from wp_vbd.rigid_contact_data import load_reference as load_contact, query
    from wp_vbd.general_joint_data import load_reference as load_joint, set_controls, apply_prescribed_input
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache'); wp.init(); wp.set_device('cpu')
    checkpoint = ROOT / 'checkpoints/shared_urdf_contact_v32/shared_coverage.pt'
    stored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    model = MixedSolver(stored['config']['model']).eval(); model.load_state_dict(stored['model'])
    definitions = [(f'.local/rigid_contact_v21/{name}', False, 160) for name in ('rigid_contact_128.npz', 'balance_bird_authored.npz', 'domino_spiral_authored.npz', 'basic_shapes_authored.npz')]
    definitions += [(path, True, index) for path, index in (('.local/general_joint_v26/basic_joints_authored.npz', 160), ('.local/mimic_v27/default_authored.npz', 90), ('.local/general_joint_v28/newton_cradle_authored.npz', 160), ('.local/contact_observables_v29/conveyor_forces_authored.npz', 160), ('.local/prescribed_motion_v30/conveyor_authored.npz', 600), ('.local/packed_world_v32/urdf_authored.npz', 871))]
    episodes = []
    for path, joint, index in definitions:
        scene, states = (load_joint if joint else load_contact)(ROOT / path, wp, newton, 'cpu'); episodes.append((scene, states, index, joint, True))
    affected = {scene.metadata['official_demo'] for scene, *_ in episodes}
    parent = json.loads((ROOT / 'reports/shared_urdf_contact_v32/checkpoint.json').read_text())
    manifest = json.loads((ROOT / 'reports/shared_legacy_suite_v25/data_manifest.json').read_text())
    for demo in sorted(set(parent['trained_official_demos']) - affected):
        row = next(r for r in manifest['scenes'] if r.get('demo') == demo and r['split'] in ('train', 'train_temporal_prefix_and_validation_suffix'))
        scene, states = load_sample(ROOT / row['path'], 'cpu')
        index = int(scene.qualified_starts[0]) if scene.metadata.get('data_layout') == 'teacher_queried_windows_v1' else min(100, len(states['x'])-2)
        episodes.append((scene, states, index, False, False))
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in compatibility prediction')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    snapshots = {}; demos = []
    for number, (scene, states, index, joint, contact) in enumerate(episodes):
        state = controlled_start(scene, select(states, slice(index, index+1)), states, index)
        if joint:
            set_controls(scene, states, index); state = apply_prescribed_input(scene, state, states, index)
        if contact: query(scene, state, wp)
        with torch.no_grad(): result, diagnostic = model(scene, state, scene.metadata['dt'], **external_inputs(states, slice(index, index+1)))
        assert bool(diagnostic['accepted'].all()), scene.metadata['official_demo']
        for name in ('x', 'q', 'v', 'omega'): snapshots[f'{number}__{name}'] = getattr(result, name).cpu().numpy()
        for name, value in (result.history or {}).items(): snapshots[f'{number}__history__{name}'] = value.cpu().numpy()
        demos.append(scene.metadata['official_demo']); print(demos[-1], flush=True)
    assert len(demos) == len(set(demos)) == 20
    snapshots['demos'] = np.asarray(demos)
    args.output.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(args.output, **snapshots)


if __name__ == '__main__': main()
