"""Run and render the remaining 8 acceptance demos (02..09) under frozen v56 + Zero-Tuning Schur (s=1)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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


def ffprobe_info(mp4: Path) -> Dict[str, Any]:
    if not (mp4.is_file() and mp4.stat().st_size > 10000):
        return {"ok": False, "size_bytes": 0}
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-count_frames",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height,r_frame_rate,duration,nb_read_frames",
                "-of", "default=nokey=1:noprint_wrappers=1",
                str(mp4),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).splitlines()
        return {"ok": True, "size_bytes": mp4.stat().st_size, "probe": out}
    except Exception as exc:
        return {"ok": False, "size_bytes": mp4.stat().st_size, "error": str(exc)}


def build_jobs(cfg: dict, out_root: Path) -> Dict[str, Dict[str, Any]]:
    rec_root = out_root / "recordings"
    vid_root = out_root / "videos"
    rec_root.mkdir(parents=True, exist_ok=True)
    vid_root.mkdir(parents=True, exist_ok=True)

    def robot_job(name: str, scene_key: str, scale_flag: str | None = "--tangent-support-scale") -> Dict[str, Any]:
        scfg = cfg["scenes"][scene_key]
        args = list(scfg["arguments"])
        args = set_flag(args, "--checkpoint", [CKPT])
        args = set_flag(args, "--device", ["cuda:0"])
        args = set_flag(args, "--execution-policy", ["assembly"])
        if scale_flag is not None:
            args = set_flag(args, scale_flag, ["1"])
        rec_dir = rec_root / name
        args = set_flag(args, "--output", [str(rec_dir)])
        vid = vid_root / f"{name}.mp4"
        return {
            "name": name,
            "infer": [sys.executable, "-u", scfg["runner"], *args],
            "render": [sys.executable, "-u", scfg["renderer"], "--recording", str(rec_dir), "--output", str(vid)],
            "done_marker": rec_dir / "trajectory.npz",
            "video": vid,
            "rec_path": rec_dir,
        }

    jobs: Dict[str, Dict[str, Any]] = {
        "02_franka_cloth_corner": robot_job("02_franka_cloth_corner", "cloth", "--tangent-support-scale"),
        "03_piper_soft_on_rigid": robot_job("03_piper_soft_on_rigid", "piper", "--tangent-support-scale"),
        "04_w1_bag_packing": robot_job("04_w1_bag_packing", "w1", "--soft-tangent-support-scale"),
        "05_w1_cylinder_soft_ball": robot_job("05_w1_cylinder_soft_ball", "w1_dual", None),
        "06_franka_rigid_on_cloth": robot_job("06_franka_rigid_on_cloth", "franka_rigid_cloth", "--rigid-tangent-support-scale"),
    }

    # 07: Official cloth twist (modern v56 record_cloth_twist_model + standalone 2-view renderer)
    rec07 = rec_root / "07_official_cloth_twist"
    vid07 = vid_root / "07_official_cloth_twist.mp4"
    jobs["07_official_cloth_twist"] = {
        "name": "07_official_cloth_twist",
        "infer": [
            sys.executable, "-u", "scripts/record_cloth_twist_model.py",
            "--checkpoint", CKPT,
            "--device", "cuda:0",
            "--execution-policy", "assembly",
            "--simulation-substeps", "3",
            "--frames", "660",
            "--output", str(rec07),
        ],
        "render": [
            sys.executable, "-u", "scripts/render_cloth_twist_standalone.py",
            "--recording", str(rec07),
            "--output", str(vid07),
        ],
        "done_marker": rec07 / "particle_position.npy",
        "video": vid07,
        "rec_path": rec07,
    }

    # 08 & 09: Domino spiral (nominal & low friction) using official v56 rigid_contact snapshot
    rigid_dir = "model_releases/shared_vbd_v56_panel_flow/rigid_contact"
    for name, extra in (
        ("08_domino_spiral_nominal", []),
        ("09_domino_spiral_low_friction", ["--friction", "0.65"]),
    ):
        rep = rec_root / f"{name}.json"
        vid = vid_root / f"{name}.mp4"
        jobs[name] = {
            "name": name,
            "infer": [
                sys.executable, "-u", "scripts/run_rigid_contact_live.py",
                "--demo", "contacts.example_domino_spiral",
                "--checkpoint", f"{rigid_dir}/model.pt",
                "--support-readout-checkpoint", f"{rigid_dir}/rigid_support.pt",
                "--rigid-tangent-readout-checkpoint", f"{rigid_dir}/rigid_tangent.pt",
                "--device", "cuda:0",
                "--frames", "300",
                "--simulation-substeps", "5",
                "--causal-history",
                "--repair-rigid-overlap",
                "--stabilize-static-support",
                "--no-packed-static-support",
                "--headless",
                "--skip-caller-collision",
                "--test-final",
                "--report", str(rep),
                *extra,
            ],
            "render": [
                sys.executable, "-u", "scripts/render_domino_recording.py",
                "--recording", str(rep),
                "--output", str(vid),
            ],
            "done_marker": rep,
            "require_test_final": True,
            "video": vid,
            "rec_path": rep,
        }
    return jobs


def main() -> None:
    p = argparse.ArgumentParser()
    default_order = [
        "08_domino_spiral_nominal",
        "09_domino_spiral_low_friction",
        "07_official_cloth_twist",
        "05_w1_cylinder_soft_ball",
        "03_piper_soft_on_rigid",
        "02_franka_cloth_corner",
        "04_w1_bag_packing",
        "06_franka_rigid_on_cloth",
    ]
    p.add_argument("--cases", nargs="+", default=default_order)
    p.add_argument("--out", type=Path, default=Path("/content/schur_exp/all8_demos"))
    p.add_argument("--no-schur", action="store_true")
    a = p.parse_args()

    cfg = json.loads((ROOT / "configs/robot_validation_panel_flow.json").read_text())
    jobs = build_jobs(cfg, a.out)
    log_dir = a.out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    summary_path = a.out / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    infer_env = os.environ.copy()
    infer_env["WP_VBD_NEWTON_ROOT"] = str(ROOT / cfg["newton_root"])
    infer_env["WP_VBD_STATE_RESIDENCY"] = "native"
    infer_env["PYGLET_HEADLESS"] = "1"
    if a.no_schur:
        infer_env["WP_VBD_AUTO_TANGENT_SUPPORT"] = "0"
        infer_env.pop("WP_VBD_SCHUR_RESIDUAL_CKPT", None)
    else:
        infer_env["WP_VBD_AUTO_TANGENT_SUPPORT"] = "1"
        infer_env["WP_VBD_SCHUR_INCLUDE_JOINTS"] = "1"
        if Path(RESIDUAL_CKPT).is_file():
            infer_env["WP_VBD_SCHUR_RESIDUAL_CKPT"] = RESIDUAL_CKPT

    render_env = infer_env.copy()
    render_env["EGL_PLATFORM"] = "surfaceless"

    for name in a.cases:
        job = jobs[name]
        print(f"\n==================== {name} ====================", flush=True)
        entry = summary.setdefault(name, {})

        # 1. Inference (reuse if already complete)
        already_done = job["done_marker"].is_file()
        if already_done and job.get("require_test_final"):
            try:
                already_done = json.loads(job["done_marker"].read_text()).get("test_final") == "PASS"
            except Exception:
                already_done = False
        if not already_done:
            # Clean partial directory for run_cloth_twist.py which requires non-existing dir
            if name == "07_official_cloth_twist" and job["rec_path"].is_dir():
                import shutil
                shutil.rmtree(job["rec_path"], ignore_errors=True)
            t0 = time.perf_counter()
            log_file = log_dir / f"{name}.infer.log"
            with log_file.open("w") as lf:
                rc = subprocess.run(job["infer"], cwd=str(ROOT), env=infer_env, stdout=lf, stderr=subprocess.STDOUT).returncode
            dt = round(time.perf_counter() - t0, 1)
            entry["infer_rc"] = rc
            entry["infer_wall_s"] = dt
            print(f"  [INFER] rc={rc} wall={dt}s", flush=True)
            if rc != 0:
                tail = log_file.read_text(errors="replace").splitlines()[-15:]
                print("  [INFER ERR TAIL]\n    " + "\n    ".join(tail), flush=True)
                summary_path.write_text(json.dumps(summary, indent=2))
                continue
        else:
            print("  [INFER] Reusing existing trajectory", flush=True)
            entry.setdefault("infer_rc", 0)

        # 2. Extract quick run.json metrics if present
        rj = job["rec_path"] / "run.json" if job["rec_path"].is_dir() else job["rec_path"]
        if rj.is_file():
            try:
                data = json.loads(rj.read_text())
                entry["status"] = data.get("status")
                entry["frames_completed"] = data.get("frames_completed", data.get("frames"))
                entry["frame_timing"] = data.get("frame_timing")
            except Exception:
                pass

        # 3. Render official MP4 video
        vinfo = ffprobe_info(job["video"])
        if not vinfo.get("ok"):
            job["video"].unlink(missing_ok=True)
            job["video"].with_suffix(".video.json").unlink(missing_ok=True)
            t1 = time.perf_counter()
            rlog = log_dir / f"{name}.render.log"
            with rlog.open("w") as lf:
                rrc = subprocess.run(job["render"], cwd=str(ROOT), env=render_env, stdout=lf, stderr=subprocess.STDOUT).returncode
            rdt = round(time.perf_counter() - t1, 1)
            vinfo = ffprobe_info(job["video"])
            entry["render_rc"] = rrc
            entry["render_wall_s"] = rdt
            entry["video_info"] = vinfo
            print(f"  [RENDER] rc={rrc} wall={rdt}s video={vinfo}", flush=True)
            if rrc != 0:
                tail = rlog.read_text(errors="replace").splitlines()[-12:]
                print("  [RENDER ERR TAIL]\n    " + "\n    ".join(tail), flush=True)
        else:
            entry["video_info"] = vinfo
            print(f"  [RENDER] Reusing existing video: {vinfo}", flush=True)

        summary_path.write_text(json.dumps(summary, indent=2))

    print("\n=== ALL_8_DEMOS_COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
