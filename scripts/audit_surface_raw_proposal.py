"""Check live raw-proposal supervision on short autonomous reference inputs.

No optimizer, model update or native dynamics. This establishes gradient
reachability, not convergence or a task-quality certificate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'reference', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--include-chart-gate', action='store_true')
    a = p.parse_args()
    if not 6 <= a.steps <= 12:
        p.error('Use6..12 actual diagnostic intervals')
    os.environ['WP_VBD_NEWTON_ROOT'] = str(ROOT/'.local/newton_pinned_25298')
    os.environ['WP_VBD_STATE_RESIDENCY'] = 'native'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda('cuda:0', ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow, IntrinsicClothShape, RawClothProposal
    from wp_vbd.inference_policy import configure
    from wp_vbd.mixed_solver import MixedSolver
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init(); wp.set_device('cuda:0')
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    def forbid(*args, **kwargs):
        raise AssertionError('Native dynamics forbidden in raw proposal audit')
    for cls in (newton.solvers.SolverVBD, newton.solvers.SolverFeatherstone):
        cls.__init__ = cls.step = forbid
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = MixedSolver(configure(dict(saved['model_config']), 'assembly')).to('cuda:0').eval()
    model.load_state_dict(saved['model'], strict=True)
    prefixes = ('direct_response.surface_additive.contact_material_output.',
                'direct_response.surface_additive.coupled_free_output.')
    if a.include_chart_gate:
        prefixes = (*prefixes, 'direct_response.surface_additive.chart_gate.')
    selected = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
        if parameter.requires_grad:
            selected.append((name, parameter))
    if not selected:
        raise ValueError('Initialized local/free coupling readouts required')
    env = ClothReferenceWindow(a.reference, model, wp, newton, 'cuda:0')
    shape = IntrinsicClothShape(env)
    observer = RawClothProposal(model.direct_response)
    calls = [0]
    hook = model.protected_response.hierarchy.register_forward_hook(
        lambda *args: calls.__setitem__(0, calls[0]+1))
    rows = []
    try:
        env.reset(0)
        for index in range(a.steps):
            env.state = env.state.detach()
            observer.clear()
            state, _ = env.step()
            target = env.target(env.index)
            loss = shape.penalty(observer.raw, target, worst_weight=1.)
            gradients = torch.autograd.grad(loss, [v for _, v in selected], allow_unused=True)
            norms = {}
            for prefix in prefixes:
                terms = [g.square().sum() for (name, _), g in zip(selected, gradients)
                         if name.startswith(prefix) and g is not None]
                norms[prefix] = float(torch.stack(terms).sum().sqrt()) if terms else 0.
            if not all(torch.isfinite(g).all() for g in gradients if g is not None):
                raise ValueError('Nonfinite raw-proposal derivative')
            metrics = {}
            with torch.no_grad():
                for name, value in [('seed', observer.seed), ('raw_proposal', observer.raw), ('accepted', state)]:
                    stretch, area = shape.values(value)
                    metrics[name] = dict(maximum_principal_stretch=float(stretch.max()), minimum_area=float(area.min()))
            rows.append(dict(step=index+1, raw_loss=float(loss.detach()), gradient_norms=norms, stages=metrics))
        env.assert_reference_unchanged()
        unchanged = all(torch.equal(value.detach().cpu(), saved['model'][name])
                        for name, value in model.state_dict().items())
        if not unchanged or calls[0] != a.steps or observer.calls != a.steps:
            raise AssertionError('Observer must not change weights or add network calls')
    finally:
        hook.remove(); observer.remove()
    reachable = any(any(v > 0 for v in row['gradient_norms'].values()) for row in rows)
    active = any(row['raw_loss'] > 0 for row in rows)
    status = ('PASS_FINITE_RAW_GRADIENTS' if reachable else
              'NO_REACHABLE_RAW_GRADIENT' if active else 'NO_ACTIVE_RAW_VIOLATION_IN_PROBED_WINDOW')
    report = dict(status=status,
        checkpoint_sha256=hashlib.file_digest(a.checkpoint.open('rb'), 'sha256').hexdigest(),
        reference=str(a.reference), actual_student_steps=a.steps, encoder_calls=calls[0],
        include_chart_gate=a.include_chart_gate,
        trainable_parameters=sum(v.numel() for _, v in selected),
        state_gradient_horizon=1, optimizer_updates=0, native_solver_calls=0,
        all_model_tensors_unchanged=unchanged, samples=rows, scope=__doc__)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
