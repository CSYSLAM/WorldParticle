"""Verify actual ground-loaded bending windows before optimizer admission."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT/'.local/cloth_self_contact_v60/bending_authored.npz')
    parser.add_argument('--indices',type=int,nargs='+',default=[880,950,1050,1300,1700])
    parser.add_argument('--broad-phase',choices=('chunked','kdtree'),default='chunked')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_rod_memory_v54/shared_strict.pt')
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.self_contact_data import load_reference
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, external_inputs, loss
    from wp_vbd.mixed_contact_data import apply_pin_input, query
    from wp_vbd.general_joint_data import set_controls
    torch.set_num_threads(1)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cpu')
    path = args.data
    scene, states = load_reference(path, wp, newton)
    if args.broad_phase!='chunked':
        from wp_vbd.self_contact_runtime import SelfContactCollisionOracle
        source=scene.geometry_oracle.source_model
        scene.metadata['self_contact_broad_phase']=args.broad_phase
        scene.geometry_oracle=SelfContactCollisionOracle(source,scene,wp,newton)
    def forbidden(*unused, **kwargs):
        raise AssertionError('Full VBD forbidden during training view checks')
    newton.solvers.SolverVBD.__init__ = forbidden
    newton.solvers.SolverVBD.step = forbidden
    checkpoint = args.checkpoint
    stored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    model = MixedSolver({**stored['config']['model'], 'particle_self_contact_v58': True}).eval()
    model.load_state_dict(stored['model'])
    for name, value in model.named_parameters():
        value.requires_grad_(name.startswith('protected_response.coarse_response.'))
    results = []
    for index in args.indices:
        if not 0<=index<len(states['x'])-2:raise ValueError('Two complete physical prediction steps required')
        model.zero_grad(set_to_none=True)
        current = select(states, slice(index, index+1))
        objective = current.x.new_zeros(())
        active_ground, active_self = 0, {str(kind): 0 for kind in (9, 10)}
        for offset in range(2):
            step = index+offset
            set_controls(scene, states, step)
            current = apply_pin_input(scene, current, states, step)
            query(scene, current, wp)
            predicted, diagnostic = model(scene, current, scene.metadata['dt'],
                                           **external_inputs(states, slice(step, step+1)))
            assert bool(diagnostic['accepted'].all())
            assert torch.equal(current.x[:, ~scene.movable], predicted.x[:, ~scene.movable])
            active_ground = max(active_ground, diagnostic['active_particle_shape_rows'])
            for key, value in diagnostic['active_self_rows_by_kind'].items():
                active_self[key] = max(active_self[key], value)
            target = select(states, slice(step+1, step+2))
            objective = objective+loss(scene, predicted, target)/2
            current = predicted
        objective.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert gradients and all(bool(torch.isfinite(value).all()) for value in gradients)
        norm = sum(float(value.norm()) for value in gradients)
        assert active_ground > 0 and norm > 1e-8
        results.append({'index': index, 'two_hop_loss': float(objective.detach()),
                        'active_particle_shape_rows': active_ground, 'active_self_rows_by_kind': active_self,
                        'shared_head_gradient_norm_sum': norm, 'two_hop_accepted': True})
    result = {'status': 'PASS', 'device': 'cpu', 'demo': scene.metadata['official_demo'],
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'data_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'cases': results,
              'all_other_model_tensors_loaded_unchanged': True, 'fixed_dof_exact': True,
              'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'nonzero_self_contact_learning_claimed': False,'broad_phase':args.broad_phase,
              'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Actual source-state two-hop material/ground windows with finite nonzero shared-head gradients before optimization. Self row counts are separate; zero active self rows cannot establish self-contact learning. No complete rollout or selected admission claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'implementation_sha256'}, indent=2))


if __name__ == '__main__':
    main()
