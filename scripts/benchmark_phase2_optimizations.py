"""Phase 2 Optimization Benchmark on Tesla T4 (Piper 135-node & W1 Bag 257-node):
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
from types import SimpleNamespace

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


def benchmark_scene(scene_key: str, network, out_dir: Path) -> dict:
    import warp as wp
    import newton
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.batched_schur_v56 import replicate_state, run_batched_v56_schur_step
    from wp_vbd.stiffness_aware_delassus import effective_inverse_mass
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd.w1_bag_scene import solver_configuration as _vbd_solver_cfg

    device = torch.device("cuda:0")
    if scene_key == "piper":
        from wp_vbd.piper_soft_place_scene import build, controller
        e = build(wp, newton, asset=ROOT / "assets/robot_assets/piper/piper.urdf", output=out_dir / "piper_tmp", device="cuda:0", substeps=3, friction=2.0)
        solver_cfg = _vbd_solver_cfg(newton)
        dt = e.sim_dt
        scene = export_model(e.model, solver_cfg, "research.piper_soft_place", newton, dt, "cuda:0")
        scene.metadata.update(detection_motion_budget=0.012, soft_tangent_support_scale=1.0, surface_tangent_memory=True, surface_tangent_history_capacity=8192, prismatic_mimic_rows=True, single_axis_joint_rows=True)
        ex_solver = SurfaceJointExampleSolver(network, scene, dt, wp, newton, e.model, e.state_0, learned=True)
        for fi in range(15):
            controller(e, fi * e.frame_dt, wp)
            for _ in range(3):
                ex_solver.step(e.state_0, e.state_1, e.control, None, dt)
                e.state_0, e.state_1 = e.state_1, e.state_0
    else:
        from wp_vbd.w1_bag_scene import build, controller
        e = build(wp, newton, asset=ROOT / "assets/robot_assets/w1-030/robot.urdf", output=out_dir / "w1_tmp", device="cuda:0", substeps=3, friction=2.5, bag_profile="flexible", bag_grip="oblique")
        solver_cfg = _vbd_solver_cfg(newton)
        dt = e.sim_dt
        scene = export_model(e.model, solver_cfg, "research.w1_bag", newton, dt, "cuda:0")
        scene.metadata.update(detection_motion_budget=0.012, soft_tangent_support_scale=1.0, surface_tangent_memory=True, surface_tangent_history_capacity=16384, prismatic_mimic_rows=True, single_axis_joint_rows=True)
        ex_solver = SurfaceJointExampleSolver(network, scene, dt, wp, newton, e.model, e.state_0, learned=True)
        for fi in range(10):
            controller(e, fi * e.frame_dt, wp)
            for _ in range(3):
                ex_solver.step(e.state_0, e.state_1, e.control, None, dt)
                e.state_0, e.state_1 = e.state_1, e.state_0

    ex_solver.refresh_control(e.control)
    start_1 = ex_solver.read(e.state_0)
    start_1.history = {k: v.clone() for k, v in ex_solver.history.items()}
    cands = ex_solver.oracle.query(start_1)

    res = {"scene": scene_key, "nodes": int(scene.n), "soft_contacts": int(len(cands.soft.shape)), "rigid_contacts": int(cands.rigid_count)}
    print(f"\n=== Phase 2 Benchmark on `{scene_key}` (N={scene.n}) ===", flush=True)

    # Part A: Exactness & Multi-Substep Schur Caching Speedup (k=1, 2, 3) vs Legacy FP64 LU inv
    part_a = []
    for B in (1, 8, 16, 32):
        sb = replicate_state(start_1, B, noise_scale=1e-4)
        mb = replicate_state(start_1, B, noise_scale=0.0)
        prev_ang = sb.history["joint_angle_prev"]
        jstart = scene.joint_coordinates(mb, prev_ang)
        tgts, trates, effs = scene.joint_controls
        jctx = SimpleNamespace(previous_angle=prev_ang, joint_start=jstart, dt=dt, targets=tgts, target_rates=trates, efforts=effs)

        os.environ["WP_VBD_SCHUR_CACHE_STEPS"] = "1"
        ref = _legacy_effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
        fast = effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
        rel_err = float((fast - ref).abs().max() / ref.abs().max().clamp_min(1e-12))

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
        fast_k1_ms = (time.perf_counter() - t1) * 1000.0 / 15.0

        # Measure k=3 substep Schur caching (1 refresh per 60Hz frame of 3 substeps!)
        os.environ["WP_VBD_SCHUR_CACHE_STEPS"] = "3"
        if hasattr(scene, "_schur_minv_cache"):
            delattr(scene, "_schur_minv_cache")
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        for _ in range(15):
            effective_inverse_mass(scene, sb, mb, dt, joint_context=jctx)
        torch.cuda.synchronize(device)
        fast_k3_ms = (time.perf_counter() - t2) * 1000.0 / 15.0
        os.environ["WP_VBD_SCHUR_CACHE_STEPS"] = "1"

        row = {
            "B": B,
            "legacy_fp64_ms": round(leg_ms, 3),
            "analytic_k1_ms": round(fast_k1_ms, 3),
            "cached_k3_ms": round(fast_k3_ms, 3),
            "cache_k3_speedup": round(leg_ms / max(fast_k3_ms, 1e-6), 2),
            "max_rel_err": float(f"{rel_err:.3e}"),
        }
        part_a.append(row)
        print(f"  [Part A | B={B:2d}] legacy={leg_ms:.2f}ms -> k1={fast_k1_ms:.2f}ms -> k3_cached={fast_k3_ms:.2f}ms ({row['cache_k3_speedup']}x) rel_err={rel_err:.2e}", flush=True)
    res["part_a_schur_speedup"] = part_a

    # Part B: Heterogeneous GPU Batched Multi-Physics + Multi-Action Shooting (B=1..32)
    part_b = []
    base_wps = None
    for B in (1, 4, 8, 16, 32):
        sb = replicate_state(start_1, B, noise_scale=1e-4)
        mb = replicate_state(start_1, B, noise_scale=0.0)
        txb, tqb = predictor(scene, sb, dt)
        stiff_b = torch.linspace(0.5, 4.0, B, device=device, dtype=sb.x.dtype)
        # Keep joint targets shape-consistent with scene.joint_controls[0]
        tgts0 = scene.joint_controls[0]
        jt_b = None
        if tgts0.ndim == 2 and tgts0.shape[0] == 1:
            jt_b = tgts0.expand(B, -1).clone()
            offsets = torch.linspace(-0.008, 0.008, B, device=device, dtype=jt_b.dtype)
            jt_b[:, -2:] = jt_b[:, -2:] + offsets[:, None]
        elif tgts0.ndim == 1:
            jt_b = tgts0[None, :].expand(B, -1).clone()
            offsets = torch.linspace(-0.008, 0.008, B, device=device, dtype=jt_b.dtype)
            jt_b[:, -2:] = jt_b[:, -2:] + offsets[:, None]

        for _ in range(3):
            run_batched_v56_schur_step(network, scene, sb, mb, cands, dt, txb, tqb, stiffness_scale_b=stiff_b, joint_targets_b=jt_b)
        runs = [
            run_batched_v56_schur_step(
                network, scene, sb, mb, cands, dt, txb, tqb,
                stiffness_scale_b=stiff_b, joint_targets_b=jt_b, return_per_world_merit=(k == 0),
            )
            for k in range(10)
        ]
        tot_ms = float(np.mean([r["total_ms"] for r in runs]))
        schur_ms = float(np.mean([r["schur_ms"] for r in runs]))
        wps = B / (tot_ms / 1000.0)
        if base_wps is None:
            base_wps = wps
        rho_means = runs[0].get("rho_t_mean_per_world", [])
        merits = runs[0].get("merit_per_world", [])
        row = {
            "B": B,
            "schur_ms": round(schur_ms, 2),
            "total_ms": round(tot_ms, 2),
            "ms_per_world": round(tot_ms / B, 2),
            "worlds_per_sec": round(wps, 1),
            "throughput_speedup": round(wps / max(base_wps, 1e-6), 2),
            "rho_t_min_max": [round(min(rho_means), 2), round(max(rho_means), 2)] if rho_means else [],
            "merit_spread": round(max(merits) - min(merits), 4) if len(merits) > 1 else 0.0,
        }
        part_b.append(row)
        print(f"  [Part B | B={B:2d}] schur={schur_ms:.2f}ms total={tot_ms:.2f}ms ({row['ms_per_world']}ms/w, {row['worlds_per_sec']} w/s, {row['throughput_speedup']}x) rho_range={row['rho_t_min_max']}", flush=True)
    res["part_b_heterogeneous_batched_mpc"] = part_b
    return res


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
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure

    wp.init()
    stored = torch.load(ROOT / "model_releases/shared_vbd_v56_panel_flow/model.pt", map_location="cpu", weights_only=False)
    rcfg = configure(dict(stored["model_config"]), "assembly")
    network = MixedSolver(rcfg).to("cuda:0").eval()
    network.load_state_dict(stored["model"], strict=False)

    results = {
        "device": torch.cuda.get_device_name(0),
        "piper": benchmark_scene("piper", network, a.out),
        "w1": benchmark_scene("w1", network, a.out),
    }
    (a.out / "phase2_opt_benchmark.json").write_text(json.dumps(results, indent=2))
    print("\n=== PHASE2_BENCHMARK_DONE ===", flush=True)


if __name__ == "__main__":
    main()
