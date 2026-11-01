"""Check complete weighted-contact, elastic and finite-joint assembly."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), '/home/oem/code/engine/newton']
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu'); parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists(): raise FileExistsError(args.report)
    import torch
    import warp as wp
    import newton
    import newton.viewer
    from wp_vbd.surface_joint_data import load_reference
    from wp_vbd.general_joint_data import set_controls
    from wp_vbd.mixed_contact_data import apply_pin_input, query
    from wp_vbd.mixed_experiment import select, external_inputs
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.data import State
    from wp_vbd import math3d as so3, surface_joint_system as physics
    torch.set_num_threads(1); torch.manual_seed(20261101)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache'); wp.init(); wp.set_device(args.device)
    if args.device.startswith('cuda'): wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    episodes = [(name, *load_reference(ROOT/'.local/surface_joint_v38'/f'{name}_authored.npz', wp, newton, args.device)) for name in ('triangle', 'grid')]
    def forbidden(*unused, **kwargs): raise AssertionError('Full VBD forbidden in composite physics verification')
    newton.solvers.SolverVBD.__init__ = forbidden; newton.solvers.SolverVBD.step = forbidden
    results = []
    for name, scene, states in episodes:
        scene.use_exact_inertia = True; scene.predictive_contact_metric = True
        for index in (400, 800, 6000):
            set_controls(scene, states, index)
            start = apply_pin_input(scene, select(states, slice(index, index+1)), states, index)
            query(scene, start, wp)
            dt = scene.metadata['dt']
            tx, tq = predictor(scene, start, dt, **external_inputs(states, slice(index, index+1)))
            context = physics.begin(scene, start, scene.candidates, dt)
            perturb = torch.randn(len(start.x), scene.n, 6, device=args.device, dtype=torch.float64)*1e-6*scene.dof
            current = State(start.x+perturb[..., :3], so3.multiply(so3.exp(perturb[..., 3:]), start.q), start.v, start.omega, start.history)
            residual, metric, frozen = physics.system(scene, current, start, tx, tq, context)
            assert bool(frozen['valid'].all()) and bool(torch.isfinite(residual).all())
            delta = torch.zeros_like(perturb, requires_grad=True)
            trial = State(current.x+delta[..., :3], so3.multiply(so3.exp(delta[..., 3:]), current.q), current.v, current.omega, current.history)
            gradient, = torch.autograd.grad(physics.merit(scene, trial, start, tx, tq, context, frozen).sum(), delta, retain_graph=True)
            error = float((gradient*scene.dof-residual).abs().max())
            scale = max(1., float(residual.abs().max()))
            from wp_vbd import surface_contact_rows
            soft_energy = surface_contact_rows.merit(scene.candidates.soft, trial, scene.body_com, context.soft, frozen['soft_rows']).sum()
            soft_gradient, = torch.autograd.grad(soft_energy, delta)
            soft_error = float((soft_gradient*scene.dof-frozen['soft_rows']['residual']*scene.dof).abs().max())
            ids = scene.candidates.soft.ports.ids
            mobile = scene.movable[ids] & (scene.candidates.soft.ports.owners >= 0) & (scene.candidates.soft.ports.weights > 0).any(1)
            count = mobile.sum(-1).clamp_min(1)
            allocation = (mobile/count[:, None]).double().sum(-1)
            assert error < 1e-8*scale, (name, index, error, scale)
            a = torch.randn(len(start.x), scene.n, 6, 1, device=args.device, dtype=torch.float64)*scene.dof[None, :, :, None]
            b = torch.randn_like(a)*scene.dof[None, :, :, None]
            ha, hb = metric(a), metric(b)
            symmetry = float(((a*hb).sum()-(b*ha).sum()).abs()/max(float(a.norm()*hb.norm()), 1.))
            energy = float((a*ha).sum())
            assert symmetry < 1e-12 and energy > 0, (symmetry, energy)
            soft = scene.candidates.soft
            feature = {str(size): int((frozen['soft_rows']['active'] & (soft.feature_size == size)[None]).sum()) for size in (1, 2, 3)}
            results.append({'demo': scene.metadata['official_demo'], 'index': index,
                            'complete_merit_residual_gradient_max_error': error, 'residual_scale': scale,
                            'unallocated_soft_merit_gradient_max_error': soft_error,
                            'legacy_fp32_energy_allocation_sums_diagnostic': allocation.tolist(),
                            'matrix_free_metric_symmetry_relative_error': symmetry,
                            'positive_metric_energy_probe': energy, 'active_soft_feature_rows': feature})
            print(json.dumps(results[-1]), flush=True)
    result = {'status': 'PASS', 'device': args.device, 'results': results,
              'full_vbd_prediction_calls': 0, 'new_optimizer_updates': 0, 'new_training_admissions': 0,
              'implementation_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/wp_vbd').glob('*.py')},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Actual authored assets and driven/held states: complete merit derivative versus assembled mobile residual, and sparse positive metric. H is a frozen solve metric, not the exact nonlinear Hessian. No autonomous task, selected training or general surface CCD claim.'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__': main()
