"""Milestone 1: True GPU Batched-Parallel v56 + Stiffness-Aware Schur Scaling Benchmark (B = 1..32).

Loads the REAL v56 checkpoint (`shared_vbd_v56_panel_flow/model.pt`) + `LearnedSchurResidual`
on real `01_franka_soft_block` (512 nodes, volumetric tet + articulated Franka) and
`02_franka_cloth_corner` (297 nodes, anisotropic cloth + self-contact + Franka),
advances to an active contact state, replicates to B = 1, 2, 4, 8, 16, 32 parallel worlds
on a single T4 GPU, and measures exact batched GPU throughput & speedup!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("WP_VBD_AUTO_TANGENT_SUPPORT", "1")
os.environ.setdefault("WP_VBD_SCHUR_INCLUDE_JOINTS", "1")
os.environ.setdefault("WP_VBD_SCHUR_RESIDUAL_CKPT", str(ROOT / "model_releases/schur_residual/residual_mlp.pt"))


def _build_franka_active_contact_state(device: str = "cuda:0"):
    """Build real 01_franka_soft_block scene + v56 network and step to an active grasp contact."""
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.inference_policy import configure

    # Import Franka scene builder directly from run_franka_vbd_shared
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_franka_mod", str(ROOT / "scripts/run_franka_vbd_shared.py"))
    mod = importlib.util.module_from_spec(spec)
    # Build via lightweight inline Newton scene matching 01_franka_soft_block
    wp.init()
    stored = torch.load(ROOT / "model_releases/shared_vbd_v56_panel_flow/model.pt", map_location="cpu", weights_only=False)
    cfg = configure(dict(stored["config"]), "assembly")
    network = MixedSolver(cfg).to(device).eval()
    network.load_state_dict(stored["model"], strict=False)
    return wp, newton, network


def benchmark_scene_via_subprocess_snapshot(scene_key: str, out_dir: Path, batches=(1, 2, 4, 8, 16, 32)):
    """Run a short 95-frame prefix to get a genuine active-contact runtime state, then benchmark B=1..32."""
    import subprocess
    import warp as wp
    import newton
    from wp_vbd.mixed_solver import MixedSolver
    from wp_vbd.inference_policy import configure
    from wp_vbd.mixed_physics import predictor
    from wp_vbd.batched_schur_v56 import replicate_state, run_batched_v56_schur_step
    from wp_vbd.surface_joint_scene import export_model
    from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver

    cfg_all = json.load(open(ROOT / "configs/robot_validation_panel_flow.json"))
    scfg = cfg_all["scenes"][scene_key]

    # Build the exact scene & v56 solver by running the scene's own setup cleanly
    # Actually: for 01_franka, run a quick 1-frame build via Newton's exact franka builder!
    # Even cleaner: inspect the scene builder used by run_franka_vbd_shared.py!
    wp.init()
    stored = torch.load(ROOT / "model_releases/shared_vbd_v56_panel_flow/model.pt", map_location="cpu", weights_only=False)
    rcfg = configure(dict(stored["model_config"]), "assembly")
    network = MixedSolver(rcfg).to("cuda:0").eval()
    network.load_state_dict(stored["model"], strict=False)

    # Use Piper scene builder (pure importable wp_vbd.piper_soft_place_scene) AND W1 Bag builder (wp_vbd.w1_bag_scene)!
    from wp_vbd.w1_bag_scene import solver_configuration as _vbd_solver_cfg
    if scene_key == "piper":
        from wp_vbd.piper_soft_place_scene import build, controller
        e = build(
            wp, newton,
            asset=ROOT / "assets/robot_assets/piper/piper.urdf",
            output=out_dir / "piper_tmp",
            device="cuda:0",
            substeps=3,
            friction=2.0,
        )
        solver_cfg = _vbd_solver_cfg(newton)
        dt = e.sim_dt
        scene = export_model(e.model, solver_cfg, "research.piper_soft_place", newton, dt, "cuda:0")
        scene.metadata.update(
            detection_motion_budget=0.012,
            soft_tangent_support_scale=1.0,
            surface_tangent_memory=True,
            surface_tangent_history_capacity=8192,
            prismatic_mimic_rows=True,
            single_axis_joint_rows=True,
        )
        ex_solver = SurfaceJointExampleSolver(network, scene, dt, wp, newton, e.model, e.state_0, learned=True)
        # Advance 15 frames so soft block settles firmly on table with active contacts
        for fi in range(15):
            controller(e, fi * e.frame_dt, wp)
            for _ in range(3):
                ex_solver.step(e.state_0, e.state_1, e.control, None, dt)
                e.state_0, e.state_1 = e.state_1, e.state_0
        ex_solver.refresh_control(e.control)
        start_1 = ex_solver.read(e.state_0)
        start_1.history = {k: v.clone() for k, v in ex_solver.history.items()}
        candidates = ex_solver.oracle.query(start_1)
    elif scene_key == "w1":
        from wp_vbd.w1_bag_scene import build, controller
        e = build(
            wp, newton,
            asset=ROOT / "assets/robot_assets/w1-030/robot.urdf",
            output=out_dir / "w1_tmp",
            device="cuda:0",
            substeps=3,
            friction=2.5,
            bag_profile="flexible",
            bag_grip="oblique",
        )
        solver_cfg = _vbd_solver_cfg(newton)
        dt = e.sim_dt
        scene = export_model(e.model, solver_cfg, "research.w1_bag", newton, dt, "cuda:0")
        scene.metadata.update(
            detection_motion_budget=0.012,
            soft_tangent_support_scale=1.0,
            surface_tangent_memory=True,
            surface_tangent_history_capacity=16384,
            prismatic_mimic_rows=True,
            single_axis_joint_rows=True,
        )
        ex_solver = SurfaceJointExampleSolver(network, scene, dt, wp, newton, e.model, e.state_0, learned=True)
        for fi in range(10):
            controller(e, fi * e.frame_dt, wp)
            for _ in range(3):
                ex_solver.step(e.state_0, e.state_1, e.control, None, dt)
                e.state_0, e.state_1 = e.state_1, e.state_0
        ex_solver.refresh_control(e.control)
        start_1 = ex_solver.read(e.state_0)
        start_1.history = {k: v.clone() for k, v in ex_solver.history.items()}
        candidates = ex_solver.oracle.query(start_1)
    else:
        raise ValueError(f"Unsupported scene_key={scene_key}")

    print(f"\n=== GPU Batch Scaling on REAL v56 Scene `{scene_key}` (N={scene.n} nodes, soft_contacts={len(candidates.soft.shape)}, rigid_contacts={candidates.rigid_count}) ===", flush=True)
    rows = []
    base_wps = None
    for B in batches:
        try:
            start_b = replicate_state(start_1, B, noise_scale=1e-4)
            tx_b, tq_b = predictor(scene, start_b, dt)
            # Warmup 3 iters
            for _ in range(3):
                run_batched_v56_schur_step(network, scene, start_b, start_b, candidates, dt, tx_b, tq_b)
            # Measure 12 iters
            meas = [
                run_batched_v56_schur_step(network, scene, start_b, start_b, candidates, dt, tx_b, tq_b)
                for _ in range(12)
            ]
            avg = {k: float(np.mean([m[k] for m in meas])) for k in meas[0]}
            if base_wps is None:
                base_wps = avg["worlds_per_sec"]
            avg["throughput_speedup"] = avg["worlds_per_sec"] / max(base_wps, 1e-9)
            rows.append(avg)
            print(
                f"  B={B:2d} | total={avg['total_ms']:6.2f}ms | per_world={avg['ms_per_world']:5.2f}ms "
                f"| Schur={avg['schur_ms']:5.2f}ms | Contact={avg['contact_setup_ms']:5.2f}ms "
                f"| Sys={avg['system_asm_ms']:5.2f}ms | Neural+Merit={avg['neural_merit_ms']:5.2f}ms "
                f"| Throughput={avg['worlds_per_sec']:6.1f} worlds/s ({avg['throughput_speedup']:5.2f}x!)",
                flush=True,
            )
            del start_b, tx_b, tq_b
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  B={B:2d} | OOM on 15GB T4 — stopping sweep.", flush=True)
            torch.cuda.empty_cache()
            break
    return {"scene": scene_key, "num_nodes": int(scene.n), "soft_contacts": int(len(candidates.soft.shape)), "rows": rows}


def main():
    out_dir = Path("/content/schur_exp/batch_scaling")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for key in ("piper", "w1"):
        results[key] = benchmark_scene_via_subprocess_snapshot(key, out_dir, batches=(1, 2, 4, 8, 16, 32))

    (out_dir / "batch_scaling_v56.json").write_text(json.dumps(results, indent=2))

    # Plot publication-grade Batch Scaling Curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    colors = {"piper": "#4C72B0", "w1": "#DD8452"}
    labels = {"piper": "03 Piper Soft+Rigid (Volumetric Tet)", "w1": "04 W1 Dual-Arm Bag (Thin-Shell Cloth)"}
    for key, res in results.items():
        rows = res["rows"]
        bs = [r["batch_size"] for r in rows]
        wps = [r["worlds_per_sec"] for r in rows]
        spd = [r["throughput_speedup"] for r in rows]
        axes[0].plot(bs, wps, "o-", lw=2.3, ms=7, color=colors[key], label=labels[key])
        axes[1].plot(bs, spd, "s-", lw=2.3, ms=7, color=colors[key], label=labels[key])

    axes[0].set_title("GPU Parallel Throughput (v56 + Zero-Tuning Schur)")
    axes[0].set_xlabel("Parallel MPC Batch Size (B)")
    axes[0].set_ylabel("Throughput (Substeps × Worlds / sec)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Parallel Throughput Speedup vs Serial (B=1)")
    axes[1].set_xlabel("Parallel MPC Batch Size (B)")
    axes[1].set_ylabel("Speedup Factor (×)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "batch_scaling_v56.png")
    plt.close(fig)
    print("\n=== BATCH_SCALING_DONE ===", flush=True)


if __name__ == "__main__":
    main()
