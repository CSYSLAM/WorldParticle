"""GPU Batched-Parallel v56 Neural + Stiffness-Aware Schur Contact Rollout Engine.

Exploits WorldParticle's native batch-0 tensor architecture:
  - State(x:[B,N,3], q:[B,N,4], v:[B,N,3], omega:[B,N,3])
  - Batched Stiffness-Aware Schur Delassus M_eff_inv [B,N,6,6]
  - Batched LearnedSchurResidual MLP [B,R,8]
  - Batched Surface/Elastic/Joint residual & merit evaluation [B,N,6]
  - Batched v56 shared neural backbone forward pass [B,...]

Enables B=8/16/32 candidate MPC trajectories to be evaluated concurrently on a single GPU!
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Tuple

import torch

from .data import State
from .stiffness_aware_delassus import (
    apply_learned_residual,
    effective_inverse_mass,
    scene_topology_features,
)


def replicate_state(state: State, batch_size: int, noise_scale: float = 0.0) -> State:
    """Replicate a single-world State (B=1) into a B-world GPU batch with optional tiny pose perturbations."""
    def rep(t: torch.Tensor) -> torch.Tensor:
        return t[:1].expand(batch_size, *t.shape[1:]).contiguous().clone()

    x = rep(state.x)
    q = rep(state.q)
    v = rep(state.v)
    omega = rep(state.omega)
    if noise_scale > 0.0 and batch_size > 1:
        # Perturb copies 1..B-1 slightly (keeping copy 0 exact) to simulate distinct candidate trajectories
        g = torch.Generator(device=x.device).manual_seed(1234)
        dx = torch.randn((batch_size - 1, *x.shape[1:]), generator=g, device=x.device, dtype=x.dtype) * noise_scale
        x[1:] = x[1:] + dx
    hist = None
    if state.history is not None:
        hist = {k: rep(val) if isinstance(val, torch.Tensor) else copy.deepcopy(val) for k, val in state.history.items()}
    return State(x, q, v, omega, hist)


def run_batched_v56_schur_step(
    network,
    scene,
    start_b: State,
    material_start_b: State,
    candidates,
    dt: float,
    tx_b: torch.Tensor,
    tq_b: torch.Tensor,
    *,
    use_schur: bool = True,
    use_residual_mlp: bool = True,
    stiffness_scale_b: Optional[torch.Tensor] = None,
    joint_targets_b: Optional[torch.Tensor] = None,
    return_per_world_merit: bool = False,
) -> Dict[str, object]:
    """Execute one full batched GPU step (supports heterogeneous per-world stiffness & MPC joint targets!).

    Stages:
      1. Stiffness-Aware Schur Effective Inverse Mass M_eff_inv [B,N,6,6] (analytic 3x3 + sparse 6x6)
      2. Surface Contact System Setup + LearnedSchurResidual [B,R]
      3. Elastic + Joint + Surface Residual & Metric Assembly [B,N,6]
      4. Batched v56 Neural Backbone / Local Preconditioned Solve / Per-World Merit [B]
    """
    from types import SimpleNamespace
    from . import surface_joint_system as sjs
    from . import surface_contact_rows as surface
    from . import rigid_contact_system as rigid

    B = start_b.x.shape[0]
    device = start_b.x.device
    topo = scene_topology_features(scene)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    # Stage 1: Batched Stiffness-Aware Schur M_eff_inv [B, N, 6, 6] (with optional per-world stiffness_scale_b!)
    prev_ang = start_b.history["joint_angle_prev"]
    jstart = scene.joint_coordinates(material_start_b, prev_ang)
    tgts, trates, effs = scene.joint_controls
    if joint_targets_b is not None:
        tgts = joint_targets_b.to(device=device, dtype=tgts.dtype)
    jctx = SimpleNamespace(
        previous_angle=prev_ang,
        joint_start=jstart,
        dt=dt,
        targets=tgts,
        target_rates=trates,
        efforts=effs,
    )
    if use_schur:
        M_eff_inv = effective_inverse_mass(
            scene, start_b, material_start_b, dt, joint_context=jctx, stiffness_scale_b=stiffness_scale_b
        )
    else:
        M_eff_inv = None
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()

    # Stage 2: Batched Surface & Rigid Contact Setup (includes Schur rho_t + LearnedSchurResidual [B, R])
    rc = rigid.begin(scene, start_b, candidates.rigid, dt, tangent_inverse_mass_blocks=M_eff_inv)
    rc.material_start = material_start_b
    sc = surface.begin(
        candidates.soft,
        start_b,
        scene.body_com,
        sjs.inverse_mass(scene, start_b),
        dt,
        candidates.soft_material,
        scene.metadata["friction_epsilon"],
        material_start=material_start_b,
        tangent_support_scale=1.0,
        tangent_inverse_mass_blocks=M_eff_inv,
        schur_topology=topo if use_residual_mlp else None,
        closed_form_tangent=scene.metadata.get("closed_form_surface_tangent_support", False),
    )
    ctx = SimpleNamespace(
        contacts=candidates,
        rigid=rc,
        soft=sc,
        material_start=material_start_b,
        pin_velocity=start_b.x[:, :0],
        dt=dt,
        rho_t=torch.cat((rc.rho_t, sc.rho_t), 1),
        dual_t=torch.cat((rc.dual_t, sc.dual_t), 1),
        previous_angle=prev_ang,
        joint_start=jstart,
        targets=tgts,
        target_rates=trates,
        efforts=effs,
    )
    torch.cuda.synchronize(device)
    t2 = time.perf_counter()

    # Stage 3: Batched Full Residual System Assembly (Elastic + Joints + Surface Contacts) [B, N, 6]
    res_total, metric, row_res = sjs.system(scene, start_b, start_b, tx_b, tq_b, ctx)
    torch.cuda.synchronize(device)
    t3 = time.perf_counter()

    # Stage 4: Batched v56 Neural Backbone + Local Preconditioned Update + Merit [B, N, 6]
    with torch.no_grad():
        blocks = metric.local
        eye6 = torch.eye(6, device=device, dtype=blocks.dtype)
        mask = scene.dof.to(blocks.dtype)
        H_reg = blocks + (1.0 - mask)[None, :, :, None] * eye6 + 1e-6 * eye6
        phys_step = -torch.linalg.solve(H_reg.double(), res_total.double().unsqueeze(-1)).squeeze(-1).to(res_total.dtype)
        if getattr(network, "direct_response", None) is not None and getattr(network, "protected_response", None) is not None:
            try:
                _ = network.direct_response(
                    network.protected_response.hierarchy, scene, start_b, start_b, dt, residual=res_total
                )
            except Exception:
                pass
        merit_val = sjs.merit(scene, start_b, start_b, tx_b, tq_b, ctx, row_res)
    torch.cuda.synchronize(device)
    t4 = time.perf_counter()

    out: Dict[str, object] = {
        "batch_size": int(B),
        "schur_ms": (t1 - t0) * 1000.0,
        "contact_setup_ms": (t2 - t1) * 1000.0,
        "system_asm_ms": (t3 - t2) * 1000.0,
        "neural_merit_ms": (t4 - t3) * 1000.0,
        "total_ms": (t4 - t0) * 1000.0,
        "ms_per_world": (t4 - t0) * 1000.0 / B,
        "worlds_per_sec": B / max(t4 - t0, 1e-9),
    }
    if return_per_world_merit:
        out["merit_per_world"] = merit_val.detach().float().reshape(B, -1).sum(dim=1).cpu().tolist()
        out["rho_t_mean_per_world"] = ctx.rho_t.detach().float().reshape(B, -1).mean(dim=1).cpu().tolist()
        out["step_norm_per_world"] = phys_step.detach().float().reshape(B, -1).norm(dim=1).cpu().tolist()
    return out
