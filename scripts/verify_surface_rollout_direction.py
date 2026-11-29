"""Check a truncated gradient direction against actual autonomous inference.

Uses an audited TRAINING continuation only. Every probe recomputes its own
warmup and history; no hidden warm-state substitution or native dynamics.
The optional exported proposal is exploratory, never a qualified model.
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
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--warmup', type=int, default=16)
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--state-gradient-horizon', type=int, default=3)
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--export', type=Path)
    a = p.parse_args()
    if (a.index < 0 or a.warmup < 0 or a.steps < 1 or
            not 1 <= a.state_gradient_horizon <= 6 or
            a.steps % a.state_gradient_horizon or not 0 < a.learning_rate <= 3e-4):
        p.error('Use nonnegative starts/warmup, a divisible state horizon and a bounded positive rate')
    audit = json.loads((a.reference/'continuation_audit.json').read_text())
    if audit['status'] != 'PASS' or audit['split'] != 'training':
        raise ValueError('Only an independently audited training continuation may choose a direction')
    os.environ.update(WP_VBD_NEWTON_ROOT=str(ROOT/'.local/newton_pinned_25298'),
                      WP_VBD_STATE_RESIDENCY='native')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from wp_vbd.gpu_ownership import claim_cuda
    ownership = claim_cuda('cuda:0', ROOT)
    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import torch
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.cloth_closed_loop import ClothReferenceWindow, IntrinsicClothShape, window_objective
    from wp_vbd.cached_dynamics import cpu
    torch.set_num_threads(1)
    torch.manual_seed(20261126)
    torch.use_deterministic_algorithms(True)
    wp.config.kernel_cache_dir = str(ROOT/'.local/p0/warp-cache')
    wp.init()
    wp.set_device('cuda:0')
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    forbidden = [0]
    def forbid(*args, **kwargs):
        forbidden[0] += 1
        raise AssertionError('Native dynamics forbidden')
    for cls in (newton.solvers.SolverVBD, newton.solvers.SolverFeatherstone):
        cls.__init__ = cls.step = forbid
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    config = configure(dict(saved['model_config']), 'assembly')
    model = MixedSolver(config).cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    prefix = 'direct_response.surface_additive.coupled_free_adapter.'
    parameters = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefix))
        if parameter.requires_grad:
            parameters.append(parameter)
    if not parameters:
        raise ValueError('The checkpoint must initialize the nonlinear material adapter')
    originals = [v.detach().clone() for v in parameters]
    env = ClothReferenceWindow(a.reference, model, wp, newton, 'cuda:0')
    calls = [0]
    hook = model.protected_response.hierarchy.register_forward_hook(
        lambda *args: calls.__setitem__(0, calls[0]+1))

    def rollout(gradient):
        env.reset(a.index)
        with torch.no_grad():
            for _ in range(a.warmup):
                env.inference_step() if not gradient else env.step()
        shape = IntrinsicClothShape(env)
        maximum_stretch, minimum_area, maximum_gap = 0., float('inf'), 0.
        parts, losses = {}, []
        chunk = None
        for step in range(a.steps):
            if gradient and step % a.state_gradient_horizon == 0:
                env.state = env.state.detach()
            with torch.set_grad_enabled(gradient):
                previous = env.state
                prediction, _ = env.step() if gradient else env.inference_step()
                value, terms = window_objective(env, prediction, env.target(env.index), previous,
                    elapsed=env.student_steps/180, material_only=True)
                if not torch.isfinite(value):
                    raise ValueError('Nonfinite autonomous objective')
                if gradient:
                    chunk = value if chunk is None else chunk+value
                    if (step+1) % a.state_gradient_horizon == 0:
                        (chunk/a.steps).backward()
                        chunk = None
                losses.append(float(value.detach()))
                for name, term in terms.items():
                    parts[name] = parts.get(name, 0.)+float(term.detach())/a.steps
            with torch.no_grad():
                stretch, area = shape.values(prediction)
                maximum_stretch = max(maximum_stretch, float(stretch.max()))
                minimum_area = min(minimum_area, float(area.min()))
                maximum_gap = max(maximum_gap, float(env.corner_tool_distance(prediction).max()))
        env.assert_reference_unchanged()
        return dict(loss=sum(losses)/len(losses), terms=parts,
                    maximum_principal_stretch=maximum_stretch,
                    minimum_triangle_area_ratio=minimum_area,
                    maximum_corner_tool_distance_m=maximum_gap,
                    necessary_shape_tracking_guard=(maximum_stretch <= 1.6 and minimum_area >= .25
                                                    and maximum_gap <= .05))

    records, candidate = [], None
    try:
        training = rollout(True)
        gradients = [torch.zeros_like(v) if v.grad is None else v.grad.detach().clone() for v in parameters]
        if not all(torch.isfinite(g).all() for g in gradients):
            raise ValueError('Nonfinite gradient')
        direction = [-a.learning_rate*g/(g.abs()+1e-8) for g in gradients]
        if not any(bool(d.ne(0).any()) for d in direction):
            raise ValueError('The declared adapter has no live gradient')
        slope = sum(float((g*d).sum()) for g, d in zip(gradients, direction))
        for fraction in (0., -.1, .01, .1, 1.):
            with torch.no_grad():
                for parameter, original, delta in zip(parameters, originals, direction):
                    parameter.copy_(original+fraction*delta)
            result = dict(fraction=fraction, **rollout(False))
            if not records:
                if abs(result['loss']-training['loss']) > 1e-9*max(1., abs(training['loss'])):
                    raise AssertionError('Actual deployment and gradient forward objectives differ')
            result['actual_loss_change'] = result['loss']-records[0]['loss'] if records else 0.
            result['approximate_predicted_change'] = fraction*slope
            records.append(result)
            if (fraction > 0 and result['necessary_shape_tracking_guard'] and
                    result['loss'] < records[0]['loss']*(1-1e-4) and
                    (candidate is None or result['loss'] < candidate[0]['loss'])):
                candidate = result, cpu(model.state_dict())
            print(json.dumps(result), flush=True)
        report = dict(status='PASS_ACTUAL_DESCENT' if candidate else 'NO_VERIFIED_ACTUAL_DESCENT',
            checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
            reference=str(a.reference.resolve()), reference_split='training',
            index=a.index, warmup=a.warmup, steps=a.steps,
            state_gradient_horizon=a.state_gradient_horizon,
            gradient_objective=training, probes=records,
            approximate_direction_slope=slope,
            selected_training_fraction=None if candidate is None else candidate[0]['fraction'],
            encoder_calls=calls[0], native_calls=forbidden[0], optimizer_updates=0,
            selected_parameter_count=sum(v.numel() for v in parameters),
            scope=__doc__, qualified=False)
        if a.export and candidate is not None:
            from checkpoint_storage import atomic_save
            atomic_save(dict(model=candidate[1], model_config=config,
                stage='training_only_actual_direction_probe_v54', qualified=False,
                direction_probe=report, step=0), a.export)
            report['exploratory_checkpoint'] = str(a.export.resolve())
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2)+'\n')
    finally:
        hook.remove()
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)
        for name, value in model.state_dict().items():
            if not torch.equal(value.detach().cpu(), saved['model'][name]):
                raise AssertionError('Diagnostic left changed weights: '+name)


if __name__ == '__main__':
    main()
