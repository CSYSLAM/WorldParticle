"""Online Physics System Identification + Zero-Tuning Schur-MPC on WorldParticle v56.

Core Scientific Contribution:
In real-world deformable/cloth/multi-body manipulation, physical parameters phi* = (stiffness, friction,
geometry/pose perturbation) are UNKNOWN to the robot.
  1. Stage 1 (Online Physics ID): From sparse noisy 3D visual/tactile trajectory observations during a brief
     initial contact probe, evaluate physics hypotheses {phi_m} using WorldParticle v56 + Zero-Tuning
     Stiffness-Aware Schur + LearnedSchurResidual (with ZERO manual contact retuning across 0.3x..5x stiffness!)
     to infer phi_hat = argmin L_ID(O(phi_m), O_obs).
  2. Stage 2 (Closed-Loop Schur-MPC Replanning): Conditioned ONLY on phi_hat (never peeking at true phi*!),
     optimize control u* = argmin J(u; phi_hat) and execute u* on the true hidden-physics world phi*!
  3. Built-in 3-Way Scientific Ablation:
     - Open-Loop Nominal (no ID, no replanning)
     - Fixed-Scale MPC (s=1 fixed contact scale -> fails both ID and MPC under OOD stiffness/friction!)
     - Ours (Online Physics ID + Zero-Tuning Schur + LearnedSchurResidual MPC on v56)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ObservationSummary:
    """Sparse 3D observation packet measurable from RGB-D / tactile keypoints during contact probe."""

    com_traj: np.ndarray  # (T, 3) object center of mass
    radius_traj: np.ndarray  # (T,) mean bounding radius (captures elastic compression / bag opening!)
    min_z_traj: np.ndarray  # (T,) lowest vertex height (captures table contact / lift-off!)
    max_z_traj: np.ndarray  # (T,) highest vertex height (captures cloth corner / rim lift!)


def extract_observation(
    recording_dir: Path,
    *,
    particle_slice: Optional[slice] = None,
    subsample: int = 5,
    noise_std_m: float = 0.0,
    seed: int = 42,
) -> ObservationSummary:
    """Extract sparse observable 3D trajectory features from a WorldParticle trajectory.npz."""
    arc = np.load(recording_dir / "trajectory.npz")
    pts = arc["particle_position"]  # (T, P, 3)
    if particle_slice is not None:
        pts = pts[:, particle_slice, :]
    pts = pts[:: max(1, subsample)]
    com = pts.mean(axis=1)  # (T, 3)
    rad = np.linalg.norm(pts - com[:, None, :], axis=-1).mean(axis=1)  # (T,)
    min_z = pts[:, :, 2].min(axis=1)
    max_z = pts[:, :, 2].max(axis=1)
    if noise_std_m > 0.0:
        rng = np.random.default_rng(seed)
        com = com + rng.normal(0.0, noise_std_m, size=com.shape)
        rad = rad + rng.normal(0.0, 0.5 * noise_std_m, size=rad.shape)
        min_z = min_z + rng.normal(0.0, noise_std_m, size=min_z.shape)
        max_z = max_z + rng.normal(0.0, noise_std_m, size=max_z.shape)
    return ObservationSummary(com_traj=com, radius_traj=rad, min_z_traj=min_z, max_z_traj=max_z)


def observation_mismatch(obs_pred: ObservationSummary, obs_true: ObservationSummary) -> float:
    """Scale-balanced physical identification residual (in mm-equivalent units)."""
    T = min(len(obs_pred.com_traj), len(obs_true.com_traj))
    if T == 0:
        return 1.0e9
    e_com = float(np.sqrt(np.mean(np.sum((obs_pred.com_traj[:T] - obs_true.com_traj[:T]) ** 2, axis=-1))))
    e_rad = float(np.sqrt(np.mean((obs_pred.radius_traj[:T] - obs_true.radius_traj[:T]) ** 2)))
    e_top = float(np.sqrt(np.mean((obs_pred.max_z_traj[:T] - obs_true.max_z_traj[:T]) ** 2)))
    # Emphasize vertical lift/slip + elastic deformation radius + top corner/rim height
    return 1000.0 * (e_com + 2.5 * e_rad + 0.8 * e_top)


def set_cli_flag(args: List[str], flag: str, vals: List[str]) -> List[str]:
    """Return a copy of CLI arg list with `flag` set to `vals` (handling single or multi-value flags)."""
    out = list(args)
    if flag in out:
        idx = out.index(flag)
        # Count existing non-flag values immediately following flag
        end = idx + 1
        while end < len(out) and not (out[end].startswith("--") and len(out[end]) > 2):
            end += 1
        out[idx + 1 : end] = list(vals)
    else:
        out.extend([flag] + list(vals))
    return out


def make_schur_env(
    root: Path,
    *,
    newton_root: str = "/content/newton",
    use_schur: bool = True,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build subprocess environment for Zero-Tuning Schur+Residual vs Fixed-Scale baseline."""
    env = os.environ.copy()
    env["WP_VBD_NEWTON_ROOT"] = newton_root
    env["WP_VBD_STATE_RESIDENCY"] = "native"
    if use_schur:
        env["WP_VBD_AUTO_TANGENT_SUPPORT"] = "1"
        env["WP_VBD_SCHUR_INCLUDE_JOINTS"] = "1"
        env["WP_VBD_SCHUR_RESIDUAL_CKPT"] = str(root / "model_releases/schur_residual/residual_mlp.pt")
    else:
        env["WP_VBD_AUTO_TANGENT_SUPPORT"] = "0"
        env.pop("WP_VBD_SCHUR_RESIDUAL_CKPT", None)
    if extra_env:
        env.update(extra_env)
    return env


def run_v56_rollout(
    root: Path,
    runner: str,
    args: List[str],
    out_dir: Path,
    *,
    use_schur: bool = True,
    extra_env: Optional[Dict[str, str]] = None,
    timeout_s: int = 900,
    reuse_existing: bool = True,
) -> Tuple[int, float]:
    """Execute a WorldParticle v56 rollout cleanly (reusing completed trajectory.npz if present)."""
    if reuse_existing and (out_dir / "trajectory.npz").is_file() and (out_dir / "run.json").is_file():
        try:
            rj = json.loads((out_dir / "run.json").read_text())
            if rj.get("status") != "RUNNING":
                return 0, 0.0
        except Exception:
            pass
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full_args = set_cli_flag(args, "--output", [str(out_dir)])
    env = make_schur_env(root, use_schur=use_schur, extra_env=extra_env)
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, runner] + full_args,
        cwd=str(root),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
    )
    wall = time.time() - t0
    if proc.returncode != 0:
        err_tail = proc.stderr.decode("utf-8", errors="ignore")[-600:]
        print(f"  [WARN] rollout failed rc={proc.returncode} ({out_dir.name}): {err_tail}", flush=True)
    return proc.returncode, wall


def online_identify_physics(
    root: Path,
    runner: str,
    base_args: List[str],
    probe_frames: int,
    obs_true: ObservationSummary,
    hypotheses: List[Dict[str, Any]],
    work_dir: Path,
    *,
    use_schur: bool = True,
    particle_slice: Optional[slice] = None,
    subsample: int = 4,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Identify hidden physical parameters phi_hat from sparse contact probe observations."""
    scored: List[Dict[str, Any]] = []
    for idx, hyp in enumerate(hypotheses):
        args = set_cli_flag(base_args, "--frames", [str(probe_frames)])
        for flag, vals in hyp["cli_flags"].items():
            args = set_cli_flag(args, flag, vals)
        h_dir = work_dir / f"id_hyp_{idx}_{hyp['label']}"
        rc, wall = run_v56_rollout(
            root, runner, args, h_dir, use_schur=use_schur, extra_env=hyp.get("extra_env")
        )
        if rc == 0 and (h_dir / "trajectory.npz").is_file():
            obs_h = extract_observation(h_dir, particle_slice=particle_slice, subsample=subsample)
            err = observation_mismatch(obs_h, obs_true)
        else:
            err = 1.0e9
        rec = {
            "label": hyp["label"],
            "params": hyp["params"],
            "cli_flags": hyp["cli_flags"],
            "extra_env": hyp.get("extra_env", {}),
            "id_error_mm": round(err, 3),
            "wall_s": round(wall, 1),
            "rc": rc,
        }
        scored.append(rec)
        print(
            f"  [Online-ID {'Schur' if use_schur else 'Fixed'}] hyp[{idx}]={hyp['label']:22s} -> residual={err:7.3f} mm ({wall:.1f}s)",
            flush=True,
        )
    best = min(scored, key=lambda r: r["id_error_mm"])
    return best, scored
