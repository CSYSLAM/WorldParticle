"""Run real two-step mixed/contact losses and shared-head backpropagation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0'); parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--indices', type=int, nargs='+', default=[160, 600, 900, 1200])
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/shared_urdf_contact_v32/shared_coverage.pt')
    parser.add_argument('--data', type=Path, default=ROOT / '.local/mixed_contact_v33/soft_rigid_authored.npz')
    parser.add_argument('--require-dynamic-coupling',action='store_true')
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, external_inputs, loss
    from wp_vbd.mixed_contact_data import load_reference, apply_pin_input, query
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT / '.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    if args.device.startswith('cuda'):wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    data = args.data
    scene, states = load_reference(data, wp, newton, args.device)
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in supervised mixed prediction')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    checkpoint = args.checkpoint
    stored = torch.load(checkpoint, weights_only=True, map_location=args.device)
    model = MixedSolver(stored['config']['model']).to(args.device).eval(); model.load_state_dict(stored['model'])
    for name, value in model.named_parameters(): value.requires_grad_(name.startswith('protected_response.coarse_response.'))
    results = []; begin = time.perf_counter()
    for index in args.indices:
        model.zero_grad(set_to_none=True); current = select(states, slice(index, index+1)); objective = current.x.new_zeros(())
        contacts = []; active = []; coupled = []; fixed_before = current.x[:, scene.fixed_particle_ids].clone()
        for offset in range(2):
            current = apply_pin_input(scene, current, states, index+offset); query(scene, current, wp)
            contacts.append(len(scene.candidates.owners))
            current, diagnostic = model(scene, current, scene.metadata['dt'], **external_inputs(states, slice(index+offset, index+offset+1)))
            active.append(diagnostic.get('active_particle_shape_rows', 0))
            coupled.append(diagnostic.get('active_dynamic_particle_body_rows',0))
            assert bool(diagnostic['accepted'].all()), (index, offset, diagnostic['iterations'])
            objective = objective + loss(scene, current, select(states, slice(index+offset+1, index+offset+2))) / 2
        assert bool(torch.isfinite(objective)); objective.backward()
        gradient = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad and p.grad is not None]).double()
        assert bool(torch.isfinite(gradient).all()) and float(gradient.norm()) > 0
        if args.require_dynamic_coupling:assert max(coupled)>0 and float(gradient.norm())>1e-8
        pin_motion=float((states['input_pin_x'][index]-fixed_before[0]).norm(dim=-1).max()) if len(scene.fixed_particle_ids) else 0.
        results.append({'index': index, 'two_step_loss': float(objective.detach()), 'head_gradient_norm': float(gradient.norm()), 'contact_rows': contacts, 'active_particle_shape_rows': active, 'active_dynamic_particle_body_rows':coupled, 'prescribed_pin_motion_m': pin_motion, 'all_native_particles': scene.metadata['particle_count'], 'all_native_bodies': scene.metadata['body_count']})
        print(json.dumps(results[-1]), flush=True)
    report = {'status': 'PASS', 'device': args.device, 'data_sha256': hashlib.sha256(data.read_bytes()).hexdigest(), 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'results': results, 'seconds': time.perf_counter()-begin, 'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0, 'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'src/wp_vbd').glob('*.py')}, 'scope': 'Actual complete-asset supervised forward/backward across contact and lifting phases; no optimizer, selected training or autonomous full-demo quality claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True); args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__': main()
