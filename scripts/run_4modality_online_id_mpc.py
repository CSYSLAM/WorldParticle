"""Route 1 Full Suite: Online Physics ID + Zero-Tuning Schur-MPC Across 4 Real-Robot Modalities on v56.

Modalities (all using the SAME frozen v56 checkpoint + Zero-Tuning Stiffness-Aware Schur + LearnedSchurResidual):
  1. `franka` — Franka Arm + Volumetric Soft Block (hidden narrow, softer, slippery block)
  2. `cloth`  — Franka Arm + Thin-Shell Cloth w/ Self-Contact (hidden 3x stiffer + low-friction cloth)
  3. `piper`  — AgileX Piper Arm + Soft-on-Rigid Stacking (hidden softer + low-friction soft block)
  4. `w1`     — Dexforce W1 Dual-Arm + Flexible Paper Bag Packing (hidden 4x stiffer + low-friction bag)

For each modality:
  - Stage 1: Contact Probe & Online Physics System Identification (Schur vs Fixed-Scale ID error!)
  - Stage 2: Closed-Loop Schur-MPC Replanning conditioned ONLY on identified phi_hat (never true phi*!)
  - Stage 3: Full-Horizon 3-Way Evaluation on True Hidden World phi*:
      (a) Open-Loop Nominal (fixed scale s=1 or nominal control)
      (b) Fixed-Scale Baseline MPC (s=1 without Schur, or fixed nominal Oracle)
      (c) Ours: Online Physics ID + Zero-Tuning Schur-MPC (s=1, zero manual tuning!)
  - Stage 4: Renders official high-res 3-way side-by-side comparison MP4 video!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wp_vbd.online_physics_id import (
    extract_observation,
    online_identify_physics,
    run_v56_rollout,
    set_cli_flag,
)


def _base_scene_args(cfg_all: dict, key: str, *, scale_override: str = "1") -> Tuple[str, List[str], str]:
    scfg = cfg_all["scenes"][key]
    args = list(scfg["arguments"])
    args = set_cli_flag(args, "--checkpoint", ["model_releases/shared_vbd_v56_panel_flow/model.pt"])
    args = set_cli_flag(args, "--device", ["cuda:0"])
    args = set_cli_flag(args, "--execution-policy", ["assembly"])
    if key == "w1":
        args = set_cli_flag(args, "--soft-tangent-support-scale", [scale_override])
    else:
        args = set_cli_flag(args, "--tangent-support-scale", [scale_override])
    return scfg["runner"], args, scfg["renderer"]


def _eval_franka_metrics(rec_dir: Path) -> Dict[str, float]:
    pts = np.load(rec_dir / "trajectory.npz")["particle_position"]
    com0, com_end = pts[0].mean(0), pts[-1].mean(0)
    lift_m = float(com_end[2] - com0[2])
    peak_lift = float(pts[:, :, 2].mean(1).max() - com0[2])
    slip_m = float(np.linalg.norm(com_end[:2] - com0[:2]))
    r0 = float(np.linalg.norm(pts[0] - com0, axis=-1).mean())
    r_end = float(np.linalg.norm(pts[-1] - com_end, axis=-1).mean())
    dist = abs(r_end - r0) / max(r0, 1e-6)
    cost = -10.0 * lift_m + 2.0 * slip_m + 0.5 * dist
    return dict(lift_m=round(lift_m, 4), peak_lift_m=round(peak_lift, 4), slip_m=round(slip_m, 4), dist=round(dist, 4), cost=round(cost, 4))


def _eval_cloth_metrics(rec_dir: Path) -> Dict[str, float]:
    pts = np.load(rec_dir / "trajectory.npz")["particle_position"]
    z0_max = float(pts[0, :, 2].max())
    z_end_max = float(pts[-1, :, 2].max())
    z_end_mean = float(pts[-1, :, 2].mean())
    z0_mean = float(pts[0, :, 2].mean())
    corner_lift_m = z_end_max - z0_max
    mean_lift_m = z_end_mean - z0_mean
    # Check bilateral hold stability in last 20% frames
    tail_max = pts[int(0.8 * len(pts)) :, :, 2].max(axis=1)
    hold_drop = float(tail_max.max() - tail_max[-1])
    cost = -10.0 * corner_lift_m - 4.0 * mean_lift_m + 8.0 * max(0.0, hold_drop)
    return dict(
        corner_lift_m=round(corner_lift_m, 4),
        mean_lift_m=round(mean_lift_m, 4),
        hold_drop_m=round(hold_drop, 4),
        cost=round(cost, 4),
    )


def _eval_piper_metrics(rec_dir: Path) -> Dict[str, float]:
    arc = np.load(rec_dir / "trajectory.npz")
    pts = arc["particle_position"]
    com0, com_end = pts[0].mean(0), pts[-1].mean(0)
    peak_lift = float(pts[:, :, 2].mean(1).max() - com0[2])
    # Target rigid cube center is STACK = [0.40, 0.10, 0.181]; stacked soft block COM should be near [0.40, 0.10, ~0.238]
    target_xy = np.array([0.40, 0.10])
    end_xy_err = float(np.linalg.norm(com_end[:2] - target_xy))
    end_z = float(com_end[2])
    # During lift-only horizon (before transfer), maximize lift & minimize slip + elastic over-squeeze
    r0 = float(np.linalg.norm(pts[0] - com0, axis=-1).mean())
    r_min = float(min(np.linalg.norm(p - p.mean(0), axis=-1).mean() for p in pts))
    max_squeeze = max(0.0, (r0 - r_min) / max(r0, 1e-6))
    if len(pts) < 220:
        lift_m = float(com_end[2] - com0[2])
        slip_m = float(np.linalg.norm(com_end[:2] - com0[:2]))
        cost = -10.0 * lift_m + 2.5 * slip_m + 8.0 * max_squeeze
    else:
        # Full stack evaluation: block rests ON rigid cube (end_z > 0.215) and centered over cube
        on_cube_bonus = 1.0 if (end_z > 0.210 and end_xy_err < 0.045) else 0.0
        cost = 10.0 * end_xy_err - 5.0 * on_cube_bonus - 2.0 * peak_lift
    return dict(
        peak_lift_m=round(peak_lift, 4),
        end_z_m=round(end_z, 4),
        stack_xy_err_m=round(end_xy_err, 4),
        max_squeeze=round(max_squeeze, 4),
        stacked_ok=bool(end_z > 0.210 and end_xy_err < 0.045) if len(pts) >= 220 else bool(peak_lift > 0.08),
        cost=round(cost, 4),
    )


def _eval_w1_metrics(rec_dir: Path) -> Dict[str, float]:
    arc = np.load(rec_dir / "trajectory.npz")
    pts = arc["particle_position"]  # bag shell vertices
    body_q = arc["body_pose"]  # (T, B, 7)
    # Free rigid cube is the last dynamic body in w1_bag_scene
    cube_pos = body_q[:, -1, :3]
    cube0, cube_end = cube_pos[0], cube_pos[-1]
    peak_cube_lift = float(cube_pos[:, 2].max() - cube0[2])
    bag_xy = pts[-1, :, :2].mean(0)
    cube_to_bag_xy = float(np.linalg.norm(cube_end[:2] - bag_xy))
    bag_z_max = float(pts[-1, :, 2].max())
    # Bag mouth opening height (stays open above table TABLE_TOP=1.0)
    bag_height = bag_z_max - 1.0
    if len(pts) < 220:
        # Horizon check: cube lifted AND bag rim held upright (>0.20m)
        cost = -8.0 * peak_cube_lift - 4.0 * bag_height
    else:
        packed_ok = bool(cube_to_bag_xy < 0.09 and cube_end[2] > 1.01 and cube_end[2] < 1.24 and peak_cube_lift > 0.15)
        cost = 10.0 * cube_to_bag_xy - 5.0 * float(packed_ok) - 2.0 * bag_height
    return dict(
        peak_cube_lift_m=round(peak_cube_lift, 4),
        cube_to_bag_xy_m=round(cube_to_bag_xy, 4),
        cube_end_z_m=round(float(cube_end[2]), 4),
        bag_height_m=round(bag_height, 4),
        packed_ok=bool(cube_to_bag_xy < 0.09 and cube_end[2] > 1.01 and cube_end[2] < 1.24 and peak_cube_lift > 0.15)
        if len(pts) >= 220
        else bool(peak_cube_lift > 0.10 and bag_height > 0.18),
        cost=round(cost, 4),
    )


def _video_frame_count(mp4: Path) -> int:
    if not (mp4.is_file() and mp4.stat().st_size > 10000):
        return 0
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-count_frames",
                "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames",
                "-of", "default=nokey=1:noprint_wrappers=1",
                str(mp4),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return int(out) if out.isdigit() else 0
    except Exception:
        return 0


def _render_3way_video(
    renderer: str,
    panels: List[Tuple[str, Path]],
    out_mp4: Path,
    panel_width: int = 800,
) -> None:
    """Render each trajectory with its official renderer and stack into a crisp 3-way side-by-side MP4."""
    env = os.environ.copy()
    env["WP_VBD_NEWTON_ROOT"] = "/content/newton"
    env["PYGLET_HEADLESS"] = "1"
    mp4s: List[Tuple[str, Path]] = []
    for title, rec_dir in panels:
        npz_path = rec_dir / "trajectory.npz"
        if not npz_path.is_file():
            continue
        expected_min_frames = 150
        try:
            with np.load(npz_path) as arc:
                expected_min_frames = max(120, int(arc["particle_position"].shape[0]))
        except Exception:
            pass
        vid = rec_dir / "rendered.mp4"
        if _video_frame_count(vid) < expected_min_frames:
            if vid.is_file():
                vid.unlink(missing_ok=True)
            rc = subprocess.run(
                [sys.executable, renderer, "--recording", str(rec_dir), "--output", str(vid)],
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            if rc != 0:
                continue
        if vid.is_file():
            mp4s.append((title, vid))
    if not mp4s:
        return

    try:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont

        frames_lists = []
        for _, v in mp4s:
            r = imageio.get_reader(str(v))
            frames_lists.append([f for f in r])
            r.close()
        n_frames = min(len(fl) for fl in frames_lists)
        if n_frames <= 0:
            return

        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        writer = imageio.get_writer(str(out_mp4), fps=30)
        h_target = int(round(frames_lists[0][0].shape[0] * (panel_width / frames_lists[0][0].shape[1])))
        h_target += h_target % 2  # keep even height for yuv420p
        banner_h = 48
        for fi in range(n_frames):
            imgs = []
            for (title, _), fl in zip(mp4s, frames_lists):
                im = Image.fromarray(fl[fi]).resize((panel_width, h_target), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (panel_width, h_target + banner_h), (20, 24, 32))
                canvas.paste(im, (0, banner_h))
                draw = ImageDraw.Draw(canvas)
                col = (85, 235, 135) if "Ours" in title else (255, 105, 105)
                draw.text((14, 10), title, fill=col, font=font)
                imgs.append(canvas)
            total_w = sum(im.width for im in imgs)
            combined = Image.new("RGB", (total_w, imgs[0].height), (15, 15, 18))
            x_off = 0
            for im in imgs:
                combined.paste(im, (x_off, 0))
                x_off += im.width
            writer.append_data(np.asarray(combined))
        writer.close()
        print(f"  [VIDEO] Saved 3-way comparison: {out_mp4} ({n_frames}f, {out_mp4.stat().st_size // 1024} KB)", flush=True)
    except Exception as exc:
        print(f"  [VIDEO WARN] Compositing failed: {exc}", flush=True)


def run_franka_modality(cfg_all: dict, out_root: Path) -> Dict[str, Any]:
    print("\n" + "=" * 76, flush=True)
    print("MODALITY 1/4: 01_franka_soft_block (Online Physics ID + Zero-Tuning Schur-MPC)", flush=True)
    print("=" * 76, flush=True)
    work = out_root / "01_franka"
    work.mkdir(parents=True, exist_ok=True)
    runner, base_args, renderer = _base_scene_args(cfg_all, "franka", scale_override="1")

    # TRUE HIDDEN PERTURBATION (unseen by planner!): narrow + slippery + softer soft block
    true_flags = {
        "--block-size-m": ["0.044", "0.044", "0.060"],
        "--friction": ["0.6"],
        "--material-mu": ["3500"],
        "--material-lambda": ["3500"],
    }
    probe_frames = 140
    horizon_frames = 165
    full_frames = 270

    # Step 1: Collect noisy sparse 3D observation from true hidden world under nominal probe
    probe_args = set_cli_flag(base_args, "--frames", [str(probe_frames)])
    for fl, vs in true_flags.items():
        probe_args = set_cli_flag(probe_args, fl, vs)
    true_probe_dir = work / "true_probe"
    rc, wall = run_v56_rollout(ROOT, runner, probe_args, true_probe_dir, use_schur=True)
    assert rc == 0, "Franka true probe failed"
    obs_true = extract_observation(true_probe_dir, subsample=4, noise_std_m=0.0005, seed=101)

    # Step 2: Online Physics ID across unknown (width, friction, stiffness) hypotheses
    hyps = [
        {"label": "nom_60mm_mu2.0", "params": {"w": 0.060, "mu": 2.0, "el": 5000}, "cli_flags": {"--block-size-m": ["0.060", "0.060", "0.060"], "--friction": ["2.0"], "--material-mu": ["5000"], "--material-lambda": ["5000"]}},
        {"label": "med_50mm_mu1.0", "params": {"w": 0.050, "mu": 1.0, "el": 4000}, "cli_flags": {"--block-size-m": ["0.050", "0.050", "0.060"], "--friction": ["1.0"], "--material-mu": ["4000"], "--material-lambda": ["4000"]}},
        {"label": "nar_44mm_mu0.6_soft", "params": {"w": 0.044, "mu": 0.6, "el": 3500}, "cli_flags": true_flags},
        {"label": "nar_40mm_mu0.4_vsoft", "params": {"w": 0.040, "mu": 0.4, "el": 2500}, "cli_flags": {"--block-size-m": ["0.040", "0.040", "0.060"], "--friction": ["0.4"], "--material-mu": ["2500"], "--material-lambda": ["2500"]}},
    ]
    best_schur, id_schur = online_identify_physics(ROOT, runner, base_args, probe_frames, obs_true, hyps, work / "id_schur", use_schur=True)
    best_fixed, id_fixed = online_identify_physics(ROOT, runner, base_args, probe_frames, obs_true, hyps, work / "id_fixed", use_schur=False)
    print(f"  => Online ID Selected: Schur={best_schur['label']} (err={best_schur['id_error_mm']}mm) | Fixed(s=1)={best_fixed['label']} (err={best_fixed['id_error_mm']}mm)", flush=True)

    # Step 3: Closed-Loop Schur-MPC Replanning conditioned ONLY on best_schur!
    mpc_cands = []
    for gc in (0.024, 0.021, 0.019, 0.016):
        c_args = set_cli_flag(base_args, "--frames", [str(horizon_frames)])
        for fl, vs in best_schur["cli_flags"].items():
            c_args = set_cli_flag(c_args, fl, vs)
        c_args = set_cli_flag(c_args, "--grip-closed", [f"{gc:.4f}"])
        c_dir = work / f"mpc_g{int(gc*1000)}"
        rc, w_s = run_v56_rollout(ROOT, runner, c_args, c_dir, use_schur=True)
        m = _eval_franka_metrics(c_dir) if rc == 0 else dict(cost=1e9, lift_m=0.0)
        m["grip_closed"] = gc
        m["wall_s"] = round(w_s, 1)
        mpc_cands.append(m)
        print(f"  [MPC Cand] grip={gc:.3f}m -> lift={m.get('lift_m')}m slip={m.get('slip_m')}m J={m['cost']} ({w_s:.1f}s)", flush=True)
    u_star = min(mpc_cands, key=lambda r: r["cost"])["grip_closed"]

    # Step 4: Execute 3-Way Full 270-frame Comparison on TRUE HIDDEN WORLD phi*
    def full_run(tag: str, grip: float, use_schur: bool) -> Tuple[Path, Dict[str, Any]]:
        args = set_cli_flag(base_args, "--frames", [str(full_frames)])
        for fl, vs in true_flags.items():
            args = set_cli_flag(args, fl, vs)
        args = set_cli_flag(args, "--grip-closed", [f"{grip:.4f}"])
        d = work / f"full_{tag}"
        rc, w_s = run_v56_rollout(ROOT, runner, args, d, use_schur=use_schur)
        m = _eval_franka_metrics(d) if rc == 0 else dict(lift_m=0.0, cost=1e9)
        m["wall_s"] = round(w_s, 1)
        m["grip_closed"] = grip
        print(f"  [FULL {tag:18s}] grip={grip:.3f}m -> lift={m.get('lift_m')}m peak={m.get('peak_lift_m')}m ({w_s:.1f}s)", flush=True)
        return d, m

    d_ol, m_ol = full_run("open_loop", 0.024, True)
    d_fx, m_fx = full_run("fixed_scale_s1", u_star, False)
    d_ours, m_ours = full_run("ours_schur_mpc", u_star, True)

    _render_3way_video(
        renderer,
        [
            (f"Open-Loop Nominal (lift={m_ol['lift_m']*100:.1f}cm)", d_ol),
            (f"Fixed-Scale s=1 (lift={m_fx['lift_m']*100:.1f}cm)", d_fx),
            (f"Ours: Online-ID Schur-MPC (lift={m_ours['lift_m']*100:.1f}cm)", d_ours),
        ],
        out_root / "compare_01_franka_online_id_mpc.mp4",
    )
    res = {
        "scene": "01_franka_soft_block",
        "true_hidden_physics": true_flags,
        "online_id_schur": {"selected": best_schur["label"], "correct": best_schur["label"] == "nar_44mm_mu0.6_soft", "all": id_schur},
        "online_id_fixed": {"selected": best_fixed["label"], "correct": best_fixed["label"] == "nar_44mm_mu0.6_soft", "all": id_fixed},
        "mpc_candidates": mpc_cands,
        "selected_grip_closed": u_star,
        "open_loop": m_ol,
        "fixed_scale_mpc": m_fx,
        "ours_online_id_mpc": m_ours,
    }
    (work / "summary.json").write_text(json.dumps(res, indent=2))
    return res


def run_cloth_modality(cfg_all: dict, out_root: Path) -> Dict[str, Any]:
    print("\n" + "=" * 76, flush=True)
    print("MODALITY 2/4: 02_franka_cloth_corner (Online Physics ID + Zero-Tuning Schur-MPC)", flush=True)
    print("=" * 76, flush=True)
    work = out_root / "02_cloth"
    work.mkdir(parents=True, exist_ok=True)
    runner, base_args, renderer = _base_scene_args(cfg_all, "cloth", scale_override="1")

    # TRUE HIDDEN PERTURBATION: 3x stiffer OOD cloth membrane & bending + lower friction!
    true_flags = {
        "--membrane-stiffness": ["1800"],
        "--bending-stiffness": ["0.00015"],
        "--friction": ["1.0"],
    }
    probe_frames = 120
    horizon_frames = 165
    full_frames = 240

    probe_args = set_cli_flag(base_args, "--frames", [str(probe_frames)])
    for fl, vs in true_flags.items():
        probe_args = set_cli_flag(probe_args, fl, vs)
    true_probe_dir = work / "true_probe"
    rc, _ = run_v56_rollout(ROOT, runner, probe_args, true_probe_dir, use_schur=True)
    assert rc == 0, "Cloth true probe failed"
    obs_true = extract_observation(true_probe_dir, subsample=4, noise_std_m=0.0005, seed=202)

    hyps = [
        {"label": "soft_km300_mu2.0", "params": {"km": 300, "mu": 2.0}, "cli_flags": {"--membrane-stiffness": ["300"], "--bending-stiffness": ["0.000025"], "--friction": ["2.0"]}},
        {"label": "nom_km600_mu2.0", "params": {"km": 600, "mu": 2.0}, "cli_flags": {"--membrane-stiffness": ["600"], "--bending-stiffness": ["0.00005"], "--friction": ["2.0"]}},
        {"label": "stiff3x_km1800_mu1.0", "params": {"km": 1800, "mu": 1.0}, "cli_flags": true_flags},
        {"label": "stiff5x_km3000_mu0.7", "params": {"km": 3000, "mu": 0.7}, "cli_flags": {"--membrane-stiffness": ["3000"], "--bending-stiffness": ["0.00025"], "--friction": ["0.7"]}},
    ]
    best_schur, id_schur = online_identify_physics(ROOT, runner, base_args, probe_frames, obs_true, hyps, work / "id_schur", use_schur=True)
    best_fixed, id_fixed = online_identify_physics(ROOT, runner, base_args, probe_frames, obs_true, hyps, work / "id_fixed", use_schur=False)
    print(f"  => Online ID Selected: Schur={best_schur['label']} (err={best_schur['id_error_mm']}mm) | Fixed(s=1)={best_fixed['label']} (err={best_fixed['id_error_mm']}mm)", flush=True)

    # Closed-Loop Schur-MPC over overhead pregrasp opening (tighter initial engagement for stiff slippery cloth!)
    mpc_cands = []
    for open_m in (0.0015, 0.0009, 0.0004):
        c_args = set_cli_flag(base_args, "--frames", [str(horizon_frames)])
        for fl, vs in best_schur["cli_flags"].items():
            c_args = set_cli_flag(c_args, fl, vs)
        c_args = set_cli_flag(c_args, "--overhead-pregrasp-opening-m", [f"{open_m:.4f}"])
        c_dir = work / f"mpc_o{int(open_m*10000)}"
        rc, w_s = run_v56_rollout(ROOT, runner, c_args, c_dir, use_schur=True)
        m = _eval_cloth_metrics(c_dir) if rc == 0 else dict(cost=1e9, corner_lift_m=0.0)
        m["overhead_pregrasp_opening_m"] = open_m
        m["wall_s"] = round(w_s, 1)
        mpc_cands.append(m)
        print(f"  [MPC Cand] opening={open_m:.4f}m -> corner_lift={m.get('corner_lift_m')}m mean_lift={m.get('mean_lift_m')}m J={m['cost']} ({w_s:.1f}s)", flush=True)
    u_star = min(mpc_cands, key=lambda r: r["cost"])["overhead_pregrasp_opening_m"]

    def full_run(tag: str, open_m: float, use_schur: bool, scale_str: str = "1") -> Tuple[Path, Dict[str, Any]]:
        _, b_args, _ = _base_scene_args(cfg_all, "cloth", scale_override=scale_str)
        args = set_cli_flag(b_args, "--frames", [str(full_frames)])
        for fl, vs in true_flags.items():
            args = set_cli_flag(args, fl, vs)
        args = set_cli_flag(args, "--overhead-pregrasp-opening-m", [f"{open_m:.4f}"])
        d = work / f"full_{tag}"
        rc, w_s = run_v56_rollout(ROOT, runner, args, d, use_schur=use_schur)
        m = _eval_cloth_metrics(d) if rc == 0 else dict(corner_lift_m=0.0, cost=1e9)
        m["wall_s"] = round(w_s, 1)
        m["overhead_pregrasp_opening_m"] = open_m
        print(f"  [FULL {tag:18s}] open={open_m:.4f}m scale={scale_str} -> corner_lift={m.get('corner_lift_m')}m mean={m.get('mean_lift_m')}m ({w_s:.1f}s)", flush=True)
        return d, m

    d_fx, m_fx = full_run("fixed_s1_no_schur", 0.0015, False, scale_str="1")
    d_ora, m_ora = full_run("fixed_oracle_s128", 0.0015, False, scale_str="128")
    d_ours, m_ours = full_run("ours_schur_mpc", u_star, True, scale_str="1")

    _render_3way_video(
        renderer,
        [
            (f"Fixed-Scale s=1 (lift={m_fx['corner_lift_m']*100:.1f}cm)", d_fx),
            (f"Fixed Oracle s=128 (lift={m_ora['corner_lift_m']*100:.1f}cm)", d_ora),
            (f"Ours: Online-ID Schur-MPC (lift={m_ours['corner_lift_m']*100:.1f}cm)", d_ours),
        ],
        out_root / "compare_02_cloth_online_id_mpc.mp4",
    )
    res = {
        "scene": "02_franka_cloth_corner",
        "true_hidden_physics": true_flags,
        "online_id_schur": {"selected": best_schur["label"], "correct": best_schur["label"] == "stiff3x_km1800_mu1.0", "all": id_schur},
        "online_id_fixed": {"selected": best_fixed["label"], "correct": best_fixed["label"] == "stiff3x_km1800_mu1.0", "all": id_fixed},
        "mpc_candidates": mpc_cands,
        "selected_opening_m": u_star,
        "fixed_s1_no_schur": m_fx,
        "fixed_oracle_s128": m_ora,
        "ours_online_id_mpc": m_ours,
    }
    (work / "summary.json").write_text(json.dumps(res, indent=2))
    return res


def run_piper_modality(cfg_all: dict, out_root: Path) -> Dict[str, Any]:
    print("\n" + "=" * 76, flush=True)
    print("MODALITY 3/4: 03_piper_soft_place (Online Physics ID + Zero-Tuning Schur-MPC)", flush=True)
    print("=" * 76, flush=True)
    work = out_root / "03_piper"
    work.mkdir(parents=True, exist_ok=True)
    runner, base_args, renderer = _base_scene_args(cfg_all, "piper", scale_override="1")

    # TRUE HIDDEN PERTURBATION: softer & low-friction soft block (slips under nominal grip!)
    true_flags = {
        "--material-mu": ["2500"],
        "--material-lambda": ["2500"],
        "--friction": ["0.7"],
    }
    probe_frames = 135
    horizon_frames = 170
    full_frames = 312

    probe_args = set_cli_flag(base_args, "--frames", [str(probe_frames)])
    for fl, vs in true_flags.items():
        probe_args = set_cli_flag(probe_args, fl, vs)
    true_probe_dir = work / "true_probe"
    rc, _ = run_v56_rollout(ROOT, runner, probe_args, true_probe_dir, use_schur=True)
    assert rc == 0, "Piper true probe failed"
    obs_true = extract_observation(true_probe_dir, subsample=4, noise_std_m=0.0005, seed=303)

    hyps = [
        {"label": "nom_mu5k_f2.0", "params": {"el": 5000, "mu": 2.0}, "cli_flags": {"--material-mu": ["5000"], "--material-lambda": ["5000"], "--friction": ["2.0"]}},
        {"label": "soft_mu2.5k_f0.7", "params": {"el": 2500, "mu": 0.7}, "cli_flags": true_flags},
        {"label": "stiff_mu10k_f1.2", "params": {"el": 10000, "mu": 1.2}, "cli_flags": {"--material-mu": ["10000"], "--material-lambda": ["10000"], "--friction": ["1.2"]}},
    ]
    best_schur, id_schur = online_identify_physics(ROOT, runner, base_args, probe_frames, obs_true, hyps, work / "id_schur", use_schur=True)
    best_fixed, id_fixed = online_identify_physics(ROOT, runner, base_args, probe_frames, obs_true, hyps, work / "id_fixed", use_schur=False)
    print(f"  => Online ID Selected: Schur={best_schur['label']} (err={best_schur['id_error_mm']}mm) | Fixed(s=1)={best_fixed['label']} (err={best_fixed['id_error_mm']}mm)", flush=True)

    # Closed-Loop Schur-MPC over Piper grip closure WP_VBD_PIPER_CLOSED_M
    mpc_cands = []
    for gc in (0.022, 0.019, 0.016):
        c_args = set_cli_flag(base_args, "--frames", [str(horizon_frames)])
        for fl, vs in best_schur["cli_flags"].items():
            c_args = set_cli_flag(c_args, fl, vs)
        c_dir = work / f"mpc_g{int(gc*1000)}"
        rc, w_s = run_v56_rollout(ROOT, runner, c_args, c_dir, use_schur=True, extra_env={"WP_VBD_PIPER_CLOSED_M": f"{gc:.4f}"})
        m = _eval_piper_metrics(c_dir) if rc == 0 else dict(cost=1e9, peak_lift_m=0.0)
        m["piper_closed_m"] = gc
        m["wall_s"] = round(w_s, 1)
        mpc_cands.append(m)
        print(f"  [MPC Cand] closed={gc:.3f}m -> peak_lift={m.get('peak_lift_m')}m J={m['cost']} ({w_s:.1f}s)", flush=True)
    u_star = min(mpc_cands, key=lambda r: r["cost"])["piper_closed_m"]

    def full_run(tag: str, gc: float, use_schur: bool) -> Tuple[Path, Dict[str, Any]]:
        args = set_cli_flag(base_args, "--frames", [str(full_frames)])
        for fl, vs in true_flags.items():
            args = set_cli_flag(args, fl, vs)
        d = work / f"full_{tag}"
        rc, w_s = run_v56_rollout(ROOT, runner, args, d, use_schur=use_schur, extra_env={"WP_VBD_PIPER_CLOSED_M": f"{gc:.4f}"})
        m = _eval_piper_metrics(d) if rc == 0 else dict(stacked_ok=False, cost=1e9)
        m["wall_s"] = round(w_s, 1)
        m["piper_closed_m"] = gc
        print(f"  [FULL {tag:18s}] closed={gc:.3f}m -> stacked={m.get('stacked_ok')} xy_err={m.get('stack_xy_err_m')}m end_z={m.get('end_z_m')}m ({w_s:.1f}s)", flush=True)
        return d, m

    d_ol, m_ol = full_run("open_loop", 0.022, True)
    d_fx, m_fx = full_run("fixed_scale_s1", u_star, False)
    d_ours, m_ours = full_run("ours_schur_mpc", u_star, True)

    _render_3way_video(
        renderer,
        [
            (f"Open-Loop Nominal (stacked={m_ol.get('stacked_ok')})", d_ol),
            (f"Fixed-Scale s=1 (stacked={m_fx.get('stacked_ok')})", d_fx),
            (f"Ours: Online-ID Schur-MPC (stacked={m_ours.get('stacked_ok')})", d_ours),
        ],
        out_root / "compare_03_piper_online_id_mpc.mp4",
    )
    res = {
        "scene": "03_piper_soft_place",
        "true_hidden_physics": true_flags,
        "online_id_schur": {"selected": best_schur["label"], "correct": best_schur["label"] == "soft_mu2.5k_f0.7", "all": id_schur},
        "online_id_fixed": {"selected": best_fixed["label"], "correct": best_fixed["label"] == "soft_mu2.5k_f0.7", "all": id_fixed},
        "mpc_candidates": mpc_cands,
        "selected_piper_closed_m": u_star,
        "open_loop": m_ol,
        "fixed_scale_mpc": m_fx,
        "ours_online_id_mpc": m_ours,
    }
    (work / "summary.json").write_text(json.dumps(res, indent=2))
    return res


def run_w1_modality(cfg_all: dict, out_root: Path) -> Dict[str, Any]:
    print("\n" + "=" * 76, flush=True)
    print("MODALITY 4/4: 04_w1_bag_packing (Online Physics ID + Zero-Tuning Schur-MPC)", flush=True)
    print("=" * 76, flush=True)
    work = out_root / "04_w1_bag"
    work.mkdir(parents=True, exist_ok=True)
    runner, base_args, renderer = _base_scene_args(cfg_all, "w1", scale_override="1")

    # TRUE HIDDEN PERTURBATION: 4x stiffer OOD paper bag + lower friction!
    # Bag material order: membrane, mem_damp, bend, bend_damp, rim_bend, rim_damp, crease_bend, crease_damp
    true_flags = {
        "--bag-material": ["1200", "0.06", "0.012", "0.0006", "0.24", "0.004", "0.0024", "0.0002"],
        "--friction": ["1.2"],
    }
    probe_frames = 115
    horizon_frames = 175
    full_frames = 288

    probe_args = set_cli_flag(base_args, "--frames", [str(probe_frames)])
    for fl, vs in true_flags.items():
        probe_args = set_cli_flag(probe_args, fl, vs)
    true_probe_dir = work / "true_probe"
    rc, _ = run_v56_rollout(ROOT, runner, probe_args, true_probe_dir, use_schur=True)
    assert rc == 0, "W1 true probe failed"
    obs_true = extract_observation(true_probe_dir, subsample=4, noise_std_m=0.0005, seed=404)

    hyps = [
        {"label": "nom_1x_m300_f2.5", "params": {"bag_scale": 1.0, "mu": 2.5}, "cli_flags": {"--bag-material": ["300", "0.03", "0.003", "0.0003", "0.06", "0.002", "0.0006", "0.0001"], "--friction": ["2.5"]}},
        {"label": "stiff4x_m1200_f1.2", "params": {"bag_scale": 4.0, "mu": 1.2}, "cli_flags": true_flags},
        {"label": "stiff8x_m2400_f0.8", "params": {"bag_scale": 8.0, "mu": 0.8}, "cli_flags": {"--bag-material": ["2400", "0.09", "0.024", "0.001", "0.48", "0.006", "0.0048", "0.0003"], "--friction": ["0.8"]}},
    ]
    best_schur, id_schur = online_identify_physics(ROOT, runner, base_args, probe_frames, obs_true, hyps, work / "id_schur", use_schur=True)
    best_fixed, id_fixed = online_identify_physics(ROOT, runner, base_args, probe_frames, obs_true, hyps, work / "id_fixed", use_schur=False)
    print(f"  => Online ID Selected: Schur={best_schur['label']} (err={best_schur['id_error_mm']}mm) | Fixed(s=1)={best_fixed['label']} (err={best_fixed['id_error_mm']}mm)", flush=True)

    # Closed-Loop Schur-MPC over left-arm rim grip offset + dual-arm rim/mouth tracking
    mpc_cands = []
    for rim_dz in (0.0, -0.008, -0.015):
        c_args = set_cli_flag(base_args, "--frames", [str(horizon_frames)])
        for fl, vs in best_schur["cli_flags"].items():
            c_args = set_cli_flag(c_args, fl, vs)
        c_args = c_args + ["--track-bag-rim-during-grasp", "--track-bag-mouth-for-release"]
        c_dir = work / f"mpc_r{int(abs(rim_dz)*1000)}"
        rc, w_s = run_v56_rollout(ROOT, runner, c_args, c_dir, use_schur=True, extra_env={"WP_VBD_W1_RIM_DZ": f"{rim_dz:.4f}"})
        m = _eval_w1_metrics(c_dir) if rc == 0 else dict(cost=1e9, bag_height_m=0.0)
        m["rim_dz_m"] = rim_dz
        m["wall_s"] = round(w_s, 1)
        mpc_cands.append(m)
        print(f"  [MPC Cand] rim_dz={rim_dz:.3f}m -> bag_h={m.get('bag_height_m')}m lift={m.get('peak_cube_lift_m')}m J={m['cost']} ({w_s:.1f}s)", flush=True)
    u_star = min(mpc_cands, key=lambda r: r["cost"])["rim_dz_m"]

    def full_run(tag: str, rim_dz: float, use_schur: bool, track: bool = True) -> Tuple[Path, Dict[str, Any]]:
        args = set_cli_flag(base_args, "--frames", [str(full_frames)])
        for fl, vs in true_flags.items():
            args = set_cli_flag(args, fl, vs)
        if track:
            args = args + ["--track-bag-rim-during-grasp", "--track-bag-mouth-for-release"]
        d = work / f"full_{tag}"
        rc, w_s = run_v56_rollout(ROOT, runner, args, d, use_schur=use_schur, extra_env={"WP_VBD_W1_RIM_DZ": f"{rim_dz:.4f}"})
        m = _eval_w1_metrics(d) if rc == 0 else dict(packed_ok=False, cost=1e9)
        m["wall_s"] = round(w_s, 1)
        m["rim_dz_m"] = rim_dz
        print(f"  [FULL {tag:18s}] rim_dz={rim_dz:.3f}m -> packed={m.get('packed_ok')} xy_err={m.get('cube_to_bag_xy_m')}m bag_h={m.get('bag_height_m')}m ({w_s:.1f}s)", flush=True)
        return d, m

    d_fx, m_fx = full_run("fixed_s1_no_schur", 0.0, False, track=False)
    d_ol, m_ol = full_run("open_loop_schur", 0.0, True, track=False)
    d_ours, m_ours = full_run("ours_schur_mpc", u_star, True, track=True)

    _render_3way_video(
        renderer,
        [
            (f"Fixed-Scale s=1 (packed={m_fx.get('packed_ok')})", d_fx),
            (f"Open-Loop Nominal (packed={m_ol.get('packed_ok')})", d_ol),
            (f"Ours: Online-ID Schur-MPC (packed={m_ours.get('packed_ok')})", d_ours),
        ],
        out_root / "compare_04_w1_bag_online_id_mpc.mp4",
    )
    res = {
        "scene": "04_w1_bag_packing",
        "true_hidden_physics": true_flags,
        "online_id_schur": {"selected": best_schur["label"], "correct": best_schur["label"] == "stiff4x_m1200_f1.2", "all": id_schur},
        "online_id_fixed": {"selected": best_fixed["label"], "correct": best_fixed["label"] == "stiff4x_m1200_f1.2", "all": id_fixed},
        "mpc_candidates": mpc_cands,
        "selected_rim_dz_m": u_star,
        "fixed_s1_no_schur": m_fx,
        "open_loop_nominal": m_ol,
        "ours_online_id_mpc": m_ours,
    }
    (work / "summary.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", nargs="+", choices=("franka", "cloth", "piper", "w1"), default=["franka", "cloth", "piper", "w1"])
    p.add_argument("--out", type=Path, default=Path("/content/schur_exp/route1_4modality"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg_all = json.load(open(ROOT / "configs/robot_validation_panel_flow.json"))

    dispatch = {
        "franka": run_franka_modality,
        "cloth": run_cloth_modality,
        "piper": run_piper_modality,
        "w1": run_w1_modality,
    }
    summary_path = a.out / "all_4modality_summary.json"
    all_res = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    for s in a.scenes:
        all_res[s] = dispatch[s](cfg_all, a.out)
        summary_path.write_text(json.dumps(all_res, indent=2))
    print("\n=== ALL_REQUESTED_MODALITIES_DONE ===", flush=True)


if __name__ == "__main__":
    main()
