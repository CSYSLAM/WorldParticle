"""Phase 2 Combined Upgrade Verification + Clean True-Schur Demo Suite (02, 04, 05, 06).

Runs on Tesla T4 with frozen official v56 weights:
  1. Direct A/B comparison on `02_franka_cloth_corner`:
     - Original v56 (`s=128`, no Schur, no Hinge Regularizer) -> official `audit_franka_cloth_corner.py`
     - Ours Upgraded (`s=1` Zero-Tuning Schur + LearnedSchurResidual + Nonlinear Hinge Regularizer + k=3 Cache) -> official audit
     - Renders crisp 2-way side-by-side comparison video `compare_02_original_v56_vs_ours_upgraded.mp4`!
  2. Clean True-Schur single-scene upgraded renders for `02`, `04` (w/ dual-arm rim/mouth tracking!), `05`, `06`
     to replace the earlier unfixed no-Schur files in `v56_all8_demos/videos/`!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CKPT = "model_releases/shared_vbd_v56_panel_flow/model.pt"
RESIDUAL_CKPT = str(ROOT / "model_releases/schur_residual/residual_mlp.pt")


def set_flag(args: List[str], flag: str, values: List[str]) -> List[str]:
    out: List[str] = []
    i = 0
    found = False
    while i < len(args):
        if args[i] == flag:
            found = True
            out.append(flag)
            out.extend(values)
            i += 1
            while i < len(args) and not (args[i].startswith("--") and len(args[i]) > 2):
                i += 1
            continue
        out.append(args[i])
        i += 1
    if not found:
        out.append(flag)
        out.extend(values)
    return out


def make_env(*, use_schur: bool, use_hinge: bool, cache_k: int = 3) -> Dict[str, str]:
    env = os.environ.copy()
    env["WP_VBD_NEWTON_ROOT"] = "/content/newton"
    env["WP_VBD_STATE_RESIDENCY"] = "native"
    env["PYGLET_HEADLESS"] = "1"
    env["EGL_PLATFORM"] = "surfaceless"
    if use_schur:
        env["WP_VBD_AUTO_TANGENT_SUPPORT"] = "1"
        env["WP_VBD_SCHUR_INCLUDE_JOINTS"] = "1"
        env["WP_VBD_SCHUR_CACHE_STEPS"] = str(cache_k)
        if Path(RESIDUAL_CKPT).is_file():
            env["WP_VBD_SCHUR_RESIDUAL_CKPT"] = RESIDUAL_CKPT
    else:
        env["WP_VBD_AUTO_TANGENT_SUPPORT"] = "0"
        env["WP_VBD_SCHUR_CACHE_STEPS"] = "1"
        env.pop("WP_VBD_SCHUR_RESIDUAL_CKPT", None)
    env["WP_VBD_HINGE_REGULARIZER"] = "1" if use_hinge else "0"
    return env


def compose_side_by_side(panels: List[tuple], out_mp4: Path, panel_width: int = 960) -> None:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    frames_lists = []
    for _, v in panels:
        r = imageio.get_reader(str(v))
        frames_lists.append([f for f in r])
        r.close()
    n_frames = min(len(fl) for fl in frames_lists)
    if n_frames <= 0:
        return
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    h_target = int(round(frames_lists[0][0].shape[0] * (panel_width / frames_lists[0][0].shape[1])))
    h_target += h_target % 2
    banner_h = 50
    writer = imageio.get_writer(str(out_mp4), fps=30)
    for fi in range(n_frames):
        imgs = []
        for (title, _), fl in zip(panels, frames_lists):
            im = Image.fromarray(fl[fi]).resize((panel_width, h_target), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (panel_width, h_target + banner_h), (20, 24, 32))
            canvas.paste(im, (0, banner_h))
            draw = ImageDraw.Draw(canvas)
            col = (85, 235, 135) if "Ours" in title else (255, 130, 100)
            draw.text((16, 11), title, fill=col, font=font)
            imgs.append(canvas)
        combined = Image.new("RGB", (sum(im.width for im in imgs), imgs[0].height), (15, 15, 18))
        x_off = 0
        for im in imgs:
            combined.paste(im, (x_off, 0))
            x_off += im.width
        writer.append_data(np.asarray(combined))
    writer.close()
    print(f"[VIDEO] Saved {out_mp4} ({n_frames}f, {out_mp4.stat().st_size // 1024} KB)", flush=True)


def run_step(cmd: List[str], env: Dict[str, str], log_path: Path) -> tuple[int, float]:
    t0 = time.perf_counter()
    with log_path.open("w") as lf:
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    return rc, round(time.perf_counter() - t0, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("/content/schur_exp/phase2_upgraded"))
    p.add_argument("--cases", nargs="+", default=["cloth_ab", "04_w1_bag_packing", "05_w1_cylinder_soft_ball", "06_franka_rigid_on_cloth"])
    a = p.parse_args()

    cfg = json.loads((ROOT / "configs/robot_validation_panel_flow.json").read_text())
    rec_root = a.out / "recordings"
    vid_root = a.out / "videos"
    log_root = a.out / "logs"
    for d in (rec_root, vid_root, log_root):
        d.mkdir(parents=True, exist_ok=True)
    summary_path = a.out / "upgrade_summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    def save_summary() -> None:
        summary_path.write_text(json.dumps(summary, indent=2))

    # 1. 02_franka_cloth_corner: Official v56 (s=128) vs Ours Upgraded (s=1 Schur + Hinge Regularizer + k=3 Cache)
    if "cloth_ab" in a.cases:
        print("\n==================== 02_cloth A/B: Original v56 (s=128) vs Ours Upgraded ====================", flush=True)
        scfg = cfg["scenes"]["cloth"]
        base_args = set_flag(list(scfg["arguments"]), "--checkpoint", [CKPT])
        base_args = set_flag(base_args, "--device", ["cuda:0"])
        base_args = set_flag(base_args, "--execution-policy", ["assembly"])

        ab_res = {}
        mp4s = {}
        for tag, scale, use_schur, use_hinge in (
            ("orig_v56_s128", "128", False, False),
            ("ours_upgraded_s1", "1", True, True),
        ):
            rdir = rec_root / f"02_cloth_{tag}"
            args = set_flag(base_args, "--tangent-support-scale", [scale])
            args = set_flag(args, "--output", [str(rdir)])
            env = make_env(use_schur=use_schur, use_hinge=use_hinge, cache_k=3)
            if not (rdir / "trajectory.npz").is_file():
                rc, wt = run_step([sys.executable, "-u", scfg["runner"], *args], env, log_root / f"02_{tag}.infer.log")
            else:
                rc, wt = 0, 0.0
            print(f"  [{tag:18s}] infer rc={rc} wall={wt}s", flush=True)
            entry: Dict[str, Any] = {"infer_rc": rc, "infer_wall_s": wt}
            if rc == 0 and (rdir / "trajectory.npz").is_file():
                # Run OFFICIAL audit_franka_cloth_corner.py!
                rep = a.out / f"audit_02_{tag}.json"
                arc_rc, _ = run_step(
                    [sys.executable, "-u", "scripts/audit_franka_cloth_corner.py", "--recording", str(rdir), "--report", str(rep)],
                    env, log_root / f"02_{tag}.audit.log",
                )
                if rep.is_file():
                    ad = json.loads(rep.read_text())
                    entry["audit_status"] = ad.get("status")
                    entry["audit_reasons"] = ad.get("reasons")
                    entry["final_severe_panel_hinges"] = ad.get("final_severe_panel_hinges")
                    entry["min_late_width_ratio"] = ad.get("minimum_late_panel_width_ratio")
                    entry["min_late_normal_coherence"] = ad.get("minimum_late_panel_normal_coherence")
                    entry["max_self_crossing_m"] = ad.get("maximum_sampled_self_crossing_depth_m")
                    entry["corner_lift_m"] = ad.get("corner_lift_m")
                    entry["final_cloth_vertical_span_m"] = ad.get("final_cloth_vertical_span_m")
                print(f"  [{tag:18s}] AUDIT: status={entry.get('audit_status')} hinges={entry.get('final_severe_panel_hinges')} coherence={entry.get('min_late_normal_coherence')} width={entry.get('min_late_width_ratio')} cross={entry.get('max_self_crossing_m')} lift={entry.get('corner_lift_m')}", flush=True)

                vid = vid_root / ("02_franka_cloth_corner.mp4" if tag == "ours_upgraded_s1" else "02_franka_cloth_corner_orig_v56.mp4")
                if not (vid.is_file() and vid.stat().st_size > 10000):
                    rrc, rwt = run_step([sys.executable, "-u", scfg["renderer"], "--recording", str(rdir), "--output", str(vid)], env, log_root / f"02_{tag}.render.log")
                    entry["render_rc"] = rrc
                    entry["render_wall_s"] = rwt
                if vid.is_file():
                    mp4s[tag] = vid
            ab_res[tag] = entry
            summary["02_cloth_ab"] = ab_res
            save_summary()

        if "orig_v56_s128" in mp4s and "ours_upgraded_s1" in mp4s:
            h_orig = ab_res["orig_v56_s128"].get("final_severe_panel_hinges", "?")
            h_ours = ab_res["ours_upgraded_s1"].get("final_severe_panel_hinges", "?")
            c_orig = ab_res["orig_v56_s128"].get("audit_status", "?")
            c_ours = ab_res["ours_upgraded_s1"].get("audit_status", "?")
            compose_side_by_side(
                [
                    (f"Original v56 s=128 ({c_orig}, {h_orig} sharp hinges)", mp4s["orig_v56_s128"]),
                    (f"Ours Upgraded s=1 Schur+Hinge ({c_ours}, {h_ours} hinges)", mp4s["ours_upgraded_s1"]),
                ],
                vid_root / "compare_02_original_v56_vs_ours_upgraded.mp4",
            )

    # 2. Clean True-Schur Upgraded single-scene demos for 04, 05, 06
    robot_specs = {
        "04_w1_bag_packing": ("w1", "--soft-tangent-support-scale", True, ["--track-bag-rim-during-grasp", "--track-bag-mouth-for-release"]),
        "05_w1_cylinder_soft_ball": ("w1_dual", None, False, []),
        "06_franka_rigid_on_cloth": ("franka_rigid_cloth", "--rigid-tangent-support-scale", True, []),
    }
    for name in a.cases:
        if name not in robot_specs:
            continue
        scene_key, scale_flag, use_hinge, extra_flags = robot_specs[name]
        print(f"\n==================== {name} (TRUE SCHUR + UPGRADED) ====================", flush=True)
        scfg = cfg["scenes"][scene_key]
        args = set_flag(list(scfg["arguments"]), "--checkpoint", [CKPT])
        args = set_flag(args, "--device", ["cuda:0"])
        args = set_flag(args, "--execution-policy", ["assembly"])
        if scale_flag is not None:
            args = set_flag(args, scale_flag, ["1"])
        for ef in extra_flags:
            if ef not in args:
                args.append(ef)
        rdir = rec_root / name
        args = set_flag(args, "--output", [str(rdir)])
        env = make_env(use_schur=True, use_hinge=use_hinge, cache_k=3)
        if not (rdir / "trajectory.npz").is_file():
            rc, wt = run_step([sys.executable, "-u", scfg["runner"], *args], env, log_root / f"{name}.infer.log")
        else:
            rc, wt = 0, 0.0
        print(f"  [INFER] rc={rc} wall={wt}s", flush=True)
        entry = {"infer_rc": rc, "infer_wall_s": wt}
        vid = vid_root / f"{name}.mp4"
        if rc == 0 and (rdir / "trajectory.npz").is_file():
            if not (vid.is_file() and vid.stat().st_size > 10000):
                rrc, rwt = run_step([sys.executable, "-u", scfg["renderer"], "--recording", str(rdir), "--output", str(vid)], env, log_root / f"{name}.render.log")
                entry["render_rc"] = rrc
                entry["render_wall_s"] = rwt
            if vid.is_file():
                entry["video_bytes"] = vid.stat().st_size
                print(f"  [RENDER] saved {vid.name} ({vid.stat().st_size // 1024} KB)", flush=True)
        summary[name] = entry
        save_summary()

    print("\n=== PHASE2_UPGRADE_AND_DEMOS_DONE ===", flush=True)


if __name__ == "__main__":
    main()
