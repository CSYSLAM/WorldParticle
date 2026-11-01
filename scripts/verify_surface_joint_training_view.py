"""Execute real two-step weighted-contact/joint losses and backpropagation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/shared_mixed_bag_v36/shared_strict.pt')
    parser.add_argument('--device', default='cpu'); parser.add_argument('--indices', type=int, nargs='+', default=[400, 800, 1800, 6000])
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--anomaly', action='store_true', help='Identify the actual backward operation producing nonfinite gradients')
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.surface_joint_data import load_reference
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.mixed_contact_data import apply_pin_input, query
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.mixed_experiment import select, loss, external_inputs
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.autograd.set_detect_anomaly(args.anomaly)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    if args.device.startswith('cuda'): wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    scene, states = load_reference(args.data, wp, newton, args.device)
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in shared surface predictions')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    stored = torch.load(args.checkpoint, weights_only=True, map_location=args.device)
    model = MixedSolver(stored['config']['model']).to(args.device).eval(); model.load_state_dict(stored['model'])
    for name, value in model.named_parameters(): value.requires_grad_(name.startswith('protected_response.coarse_response.'))
    results = []; begin = time.perf_counter(); failure = None
    scale = (stored['config'].get('loss_reference_dt', scene.metadata['dt'])/scene.metadata['dt'])**4
    try:
        for index in args.indices:
            model.zero_grad(set_to_none=True); current = select(states, slice(index, index+1))
            objective = current.x.new_zeros(()); counts = []
            for offset in range(2):
                set_controls(scene, states, index+offset)
                current = apply_pin_input(scene, current, states, index+offset); query(scene, current, wp)
                current, diagnostic = model(scene, current, scene.metadata['dt'], **external_inputs(states, slice(index+offset, index+offset+1)))
                if not bool(diagnostic['accepted'].all()): raise RuntimeError(f'Prediction rejected at {index+offset}')
                objective = objective+loss(scene, current, select(states, slice(index+offset+1, index+offset+2)))/2
                counts.append(diagnostic['active_soft_feature_rows'])
            (objective*scale).backward()
            gradients = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad and p.grad is not None]).double()
            norm = gradients.norm()
            row = {'index': index, 'raw_two_step_loss': float(objective.detach()), 'loss_dt_scale': scale,
                   'head_gradient_norm': float(norm) if bool(torch.isfinite(norm)) else None, 'nonfinite_gradient_entries': int((~torch.isfinite(gradients)).sum()),
                   'active_soft_feature_rows': counts,
                   'target_input_change': float((states['input_joint_target'][index]-states['input_joint_target'][max(index-1, 0)]).abs().max())}
            results.append(row); print(json.dumps(row), flush=True)
            if not bool(torch.isfinite(gradients).all()) or not float(gradients.norm()) > 0:
                raise RuntimeError('A real finite nonzero shared-head gradient is required')
    except Exception as error:
        failure = repr(error)
    result = {'status': 'PASS' if failure is None else 'FAIL', 'failure': failure, 'device': args.device,
              'demo': scene.metadata['official_demo'], 'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'results': results, 'seconds': time.perf_counter()-begin,
              'new_optimizer_updates': 0, 'new_training_admissions': 0, 'full_vbd_prediction_calls': 0,
              'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Actual two-step forward/backward through one shared model on the full authored asset. No optimizer or selected gripper training, autonomous task quality or realtime claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
    if failure: raise SystemExit(failure)


if __name__ == '__main__': main()
