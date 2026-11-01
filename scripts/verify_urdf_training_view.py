"""Check full 100-world training inputs and real two-step shared-head gradients."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--device', default='cuda:0'); parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.general_joint_data import load_reference, set_controls
    from wp_vbd.rigid_contact_data import query
    from wp_vbd.mixed_experiment import select, external_inputs, loss
    from wp_vbd.mixed_solver import MixedSolver
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    path = ROOT / '.local/packed_world_v32/urdf_authored.npz'
    admission = json.loads((ROOT / 'reports/packed_world_v32/tape_admission.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == admission['sha256']
    scene, states = load_reference(path, wp, newton, args.device)
    assert scene.world == 1300 and scene.metadata['packed_world_count'] == 100 and len(states['x']) == 6001
    for key in ('input_joint_target', 'input_joint_target_rate', 'input_joint_effort', 'input_force', 'input_torque'):
        assert len(states[key]) == 6000 and states[key].stride(0) == 0
        assert all(torch.equal(states[key][0], states[key][index]) for index in (324, 5999))
    checkpoint = ROOT / 'checkpoints/shared_joint_batch_v31/shared_strict.pt'
    stored = torch.load(checkpoint, map_location=args.device, weights_only=True)
    config = copy.deepcopy(stored['config']['model']); config['rigid_component_batch'] = True
    model = MixedSolver(config).to(args.device).eval(); model.load_state_dict(stored['model'])
    for name, parameter in model.named_parameters(): parameter.requires_grad_(name.startswith('protected_response.coarse_response.'))
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in training-view verification')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    rows = []
    for index in (324, 600):
        model.zero_grad(set_to_none=True); current = select(states, slice(index, index + 1))
        for step in (index, index + 1):
            set_controls(scene, states, step); query(scene, current, wp)
            current, diagnostic = model(scene, current, scene.metadata['dt'], **external_inputs(states, slice(step, step + 1)))
            assert bool(diagnostic['accepted'].all()), (index, step, diagnostic['iterations'])
        objective = loss(scene, current, select(states, slice(index + 2, index + 3)))
        objective.backward()
        gradient = torch.cat([p.grad.flatten() for p in model.protected_response.coarse_response.parameters()])
        assert bool(torch.isfinite(objective) & torch.isfinite(gradient).all())
        row = {'index': index, 'two_step_loss': float(objective.detach()), 'head_gradient_norm': float(gradient.norm()), 'body_count': scene.world, 'world_count': scene.metadata['packed_world_count']}
        rows.append(row); print(json.dumps(row), flush=True)
    assert any(row['head_gradient_norm'] > 0 for row in rows)
    result = {'status': 'FULL_WORLD_TRAINING_VIEW_AND_GRADIENTS_READY', 'device': args.device, 'data_sha256': admission['sha256'], 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'teacher_states': 6001, 'native_world_count': 100, 'native_body_count': 1300, 'constant_inputs_expand_without_full_time_storage': True, 'two_step_probes': rows, 'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0, 'teacher_trajectory_reads_for_this_supervised_probe': 1, 'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'src/wp_vbd').glob('*.py')}, 'scope': 'Full original 100-world data and gradients, no optimizer step. Does not count URDF as trained or establish complete native task quality/generalization/realtime.'}
    args.report.parent.mkdir(parents=True, exist_ok=True); args.report.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
