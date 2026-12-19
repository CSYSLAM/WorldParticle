"""Phase 2 Optimization Benchmark on Tesla T4:
1. Analytic 3x3 + Sparse 6x6 Schur Preconditioning speedup & numerical exactness vs legacy FP64 LU inv.
2. Heterogeneous GPU Batched Multi-Physics + Multi-Action Shooting (B=1..32 distinct stiffness & MPC targets in 1 pass).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("WP_VBD_NEWTON_ROOT", "/content/newton")

import numpy as np
import torch


def _legacy_effective_inverse_mass(scene, start, material_start, dt, joint_context=None):
    """Original FP64 torch.linalg.inv(H64) implementation for exact A/B speedup & error verification."""
    from wp_vbd import math3d as so3
    from wp_vbd.mixed_physics import elastic_nodes
    from wp_vbd.mixed_metric import _diagonal_tensor
    dtype, device = start.x.dtype, start.x.device
    inv_dt2 = 1.0 / (dt * dt)
    m = scene.mass.to(dtype=dtype) * inv_dt2
    rot = so3.matrix(start.q)
    inertia = rot @ scene.inertia.to(dtype=dtype) @ rot.transpose(-1, -2) * inv_dt2
    blocks = start.x.new_zeros(len(start.x), scene.n, 6, 6)
    eye3 = torch.eye(3, device=device, dtype=dtype)
    blocks[..., :3, :3] = m[None, :, None, None] * eye3
    blocks[..., 3:, 3:] = inertia
    _, elastic_metric = elastic_nodes(scene, start.x)
    if any(getattr(scene, "material_damping_flags", ())):
        from wp_vbd.material_damping import damping_system
        _, viscous_metric, _ = damping_system(scene, start.x, material_start.x, dt)
        elastic_metric = elastic_metric + viscous_metric
    blocks[..., :3, :3] = blocks[..., :3, :3] + elastic_metric.to(dtype=dtype)
    if joint_context is not None and getattr(scene, "joint_spec", None) is not None and len(scene.joint_spec.owners) > 0:
        from wp_vbd import general_joint_system as joints
        jr = joints.joint_rows(scene, start, joint_context)
        blocks = _diagonal_tensor(blocks, [joints.joint_metric_term(scene, jr)], scene.dof.to(dtype=dtype))
    dof = scene.dof.to(dtype=dtype)
    mask = dof[None, :, :, None] * dof[None, :, None, :]
    blocks = 0.5 * (blocks + blocks.transpose(-1, -2)) * mask
    eye6 = torch.eye(6, device=device, dtype=dtype)
    H64 = (blocks + (1.0 - dof)[None, :, :, None] * eye6).to(torch.float64)
    H_inv = torch.linalg.inv(H64).to(dtype=dtype) * mask
    return inv_dt2 * 0.5 * (H_inv + H_inv.transpose(-1, -2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("/content/schur_exp/phase2_opt"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    os.environ["WP_VBD_AUTO_TANGENT_SUPPORT"] = "1"
    os.environ["WP_VBD_SCHUR_INCLUDE_JOINTS"] = "1"
    os.environ["WP_VBD_SCHUR_RESIDUAL_CKPT"] = str(ROOT / "model_releases/schur_residual/residual_mlp.pt")

    from wp_vbd.newton_source import activate_newton_source
    activate_newton_source()
    import warp as wp
    import newton
    from wp_vbd.batched_schur_v56 import replicate_state, run_batched_v56_schur_step
    from wp_vbd.stiffness_aware_delassus import effective_inverse_mass
    from wp_vbd.w1_bag_scene import solver_configuration
    from wp_vbd.mixed_solver import MixedSolver
    from types import SimpleNamespace

    wp.init()
    device = torch.device("cuda:0")
    ckpt = torch.load(ROOT / "model_releases/shared_vbd_v56_panel_flow/model.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["model_config"]
    from wp_vbd.shared_direct_model import SharedDirectModel
    net = SharedDirectModel(cfg).to(device).eval()
    net.load_state_dict(ckpt["model_state"], strict=False)

    # Build Piper scene for live A/B Schur + Heterogeneous Batched MPC benchmark
    from wp_vbd.piper_soft_place_scene import build as build_piper, schedule as sched_piper
    env = build_piper(wp, newton, device="cuda:0")
    dt = float(env.frame_dt / 3.0)
    solver = MixedSolver(
        env.model,
        solver_configuration(dt, substeps=3, friction=2.0, tangent_support_scale=1.0),
        network=net,
        device=device,
    )
    # Advance a few steps to grab an active contact state
    st = env.state_0
    for fi in range(60):
        q_tgt = sched_piper(env, fi * env.frame_dt)
        st = solver.step_frame(st, q_tgt)
    start_1 = solver.last_start_state
    mat_1 = solver.last_material_start
    cands = solver.last_candidates
    scene = solver.scene
    tx1, tq1 = start_1.x.clone(), start_1.q.clone()

    results = {"device": torch.cuda.get_device_name(0), "nodes": int(scene.n)}

    # Part A: Exactness & Speedup of Analytic 3x3 + Sparse 6x6 Schur vs Legacy FP64 LU inv
    part_a = []
    for B in (1, 8, 16, 32):
        sb = replicate_state(start_1, B, noise_scale=1e-4)
        mb = replicate_state(mat_1, B, noise_scale=0.0)
        prev_ang = sb.history["joint_angle_prev"]
        jstart = scene.joint_coordinates(mb, prev_ang)
        tgts, trates, effs = scene.joint_controls
        jctx = SimpleNamespace(previous_angle=prev_ang, joint_start=jstart, dt=dt, targets=tgts, target_rates=trates, efforts=effs)

        # Exactness check
        ref = _legacy_effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
        fast = effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
        rel_err = float((fast - ref).abs().max() / ref.abs().max().clamp_min(1e-12))

        # Warmup & time
        for _ in range(4):
            _legacy_effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
            effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(15):
            _legacy_effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
        torch.cuda.synchronize(device)
        leg_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

        t1 = time.perf_counter()
        for _ in range(15):
            effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
        torch.cuda.synchronize(device)
        fast_ms = (time.perf_counter() - t1) * 1000.0 / 15.0

        row = {
            "B": B,
            "legacy_fp64_ms": round(leg_ms, 3),
            "analytic_3x3_ms": round(fast_ms, 3),
            "schur_speedup": round(leg_ms / max(fast_ms, 1e-6), 2),
            "max_rel_err": float(f"{rel_err:.3e}"),
        }
        part_a.append(row)
        print(f"[Part A | B={B:2d}] legacy={leg_ms:.2f}ms -> fast={fast_ms:.2f}ms ({row['schur_speedup']}x) rel_err={rel_err:.2e}", flush=True)
    results["part_a_schur_analytic_speedup"] = part_a

    # Part B: Heterogeneous GPU Batched Multi-Physics + Multi-Action Shooting (B=16 & B=32)
    part_b = []
    for B in (1, 4, 8, 16, 32):
        sb = replicate_state(start_1, B, noise_scale=1e-4)
        mb = replicate_state(mat_1, B, noise_scale=0.0)
        txb = tx1.expand(B, -1, -1).contiguous()
        tqb = tq1.expand(B, -1, -1).contiguous()
        # Heterogeneous stiffness scales spanning 0.5x .. 4.0x across the batch!
        stiff_b = torch.linspace(0.5, 4.0, B, device=device, dtype=sb.x.dtype)
        # Heterogeneous MPC gripper targets across the batch!
        tgts0 = scene.joint_controls[0]
        jt_b = tgts0.expand(B, *tgts0.shape[1:]).clone() if tgts0.ndim >= 2 else tgts0[None].expand(B, -1).clone()
        if jt_b.shape[-1] >= 2:
            offsets = torch.linspace(-0.008, 0.008, B, device=device, dtype=jt_b.dtype)
            jt_b[:, -2:] = jt_b[:, -2:] + offsets[:, None]

        # Warmup
        for _ in range(3):
            run_batched_v56_schur_step(net, scene, sb, mb, cands, dt, txb, tqb, stiffness_scale_b=stiff_b, joint_targets_b=jt_b)
        runs = [
            run_batched_v56_schur_step(
                net, scene, sb, mb, cands, dt, txb, tqb,
                stiffness_scale_b=stiff_b, joint_targets_b=jt_b, return_per_world_merit=(k == 0)
            )
            for k in range(10)
        ]
        tot_ms = float(np.mean([r["total_ms"] for r in runs]))
        schur_ms = float(np.mean([r["schur_ms"] for r in runs]))
        wps = B / (tot_ms / 1000.0)
        rho_means = runs[0].get("rho_t_mean_per_world", [])
        merits = runs[0].get("merit_per_world", [])
        row = {
            "B": B,
            "schur_ms": round(schur_ms, 2),
            "total_ms": round(tot_ms, 2),
            "ms_per_world": round(tot_ms / B, 2),
            "worlds_per_sec": round(wps, 1),
            "rho_t_min_max": [round(min(rho_means), 2), round(max(rho_means), 2)] if rho_means else [],
            "merit_spread": round(max(merits) - min(merits), 4) if len(merits) > 1 else 0.0,
        }
        part_b.append(row)
        print(f"[Part B | B={B:2d}] schur={schur_ms:.2f}ms total={tot_ms:.2f}ms ({row['ms_per_world']}ms/w, {row['worlds_per_sec']} w/s) rho_range={row['rho_t_min_max']}", flush=True)
    results["part_b_heterogeneous_batched_mpc"] = part_b

    (a.out / "phase2_opt_benchmark.json").write_text(json.dumps(results, indent=2))
    print("\n=== PHASE2_BENCHMARK_DONE ===", flush=True)


if __name__ == "__main__":
    main()
