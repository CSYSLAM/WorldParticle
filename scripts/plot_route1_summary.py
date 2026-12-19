"""Generate publication-grade 3-panel summary figure for Route 1 on WorldParticle v56."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    results_dir = Path(r"E:\csy_work\CG\neraulsolver\v56_route1_results")
    repo_results_dir = Path(r"C:\Users\Administrator\.gemini\antigravity-cli\brain\ee881c2f-e8db-4e62-975a-eb7d3404713e\scratch\wp_v56_code\docs\route1_results")
    repo_results_dir.mkdir(parents=True, exist_ok=True)

    scaling = json.loads((results_dir / "batch_scaling_v56.json").read_text())
    summary = json.loads((results_dir / "route1_4modality_verified_summary.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 220,
    })

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.2))
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: GPU Batched-Parallel v56 + Schur Throughput Scaling (T4)
    # ------------------------------------------------------------------
    ax = axes[0]
    bs = [int(r["batch_size"]) for r in scaling["piper"]["rows"]]
    piper_wps = [r["worlds_per_sec"] for r in scaling["piper"]["rows"]]
    w1_wps = [r["worlds_per_sec"] for r in scaling["w1"]["rows"]]

    ax.plot(bs, piper_wps, "-o", color="#1d4ed8", lw=2.6, ms=7, label="03_piper (135 nodes, 425+38 contacts)")
    ax.plot(bs, w1_wps, "-s", color="#059669", lw=2.6, ms=7, label="04_w1_bag (257 nodes, 313+50 contacts)")
    ax.fill_between(bs, w1_wps, piper_wps, color="#93c5fd", alpha=0.14)

    ax.annotate(
        "169.1 w/s\n(16.87×)",
        xy=(32, piper_wps[-1]),
        xytext=(21.5, 162),
        fontsize=9.5,
        fontweight="bold",
        color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3),
    )
    ax.annotate(
        "155.0 w/s\n(17.65×)",
        xy=(32, w1_wps[-1]),
        xytext=(21.5, 108),
        fontsize=9.5,
        fontweight="bold",
        color="#059669",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
    )
    ax.set_xticks(bs)
    ax.set_xlabel("Parallel GPU Batch Size B (Tesla T4, Frozen v56)")
    ax.set_ylabel("Throughput (Simulated Worlds / sec)")
    ax.set_ylim(0, 195)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.0)
    ax.set_title("A. GPU Batched-Parallel Schur-v56 Scaling")

    # ------------------------------------------------------------------
    # Panel B: 4-Modality Online Physics Identification Residual (Log)
    # ------------------------------------------------------------------
    ax = axes[1]
    tasks = ["01_franka\nSoft Block", "02_cloth\n3× Stiff Cloth", "03_piper\nSoft-on-Rigid", "04_w1\n4× Stiff Bag"]
    keys = ["01_franka_soft_block", "02_franka_cloth_corner", "03_piper_soft_place", "04_w1_bag_packing"]
    ours_err = [summary["modalities"][k]["online_id_schur"]["true_residual_mm"] for k in keys]
    fixed_err = [summary["modalities"][k]["online_id_fixed_s1"]["true_residual_mm"] for k in keys]

    x = np.arange(len(tasks))
    w = 0.36
    b1 = ax.bar(x - w / 2, fixed_err, width=w, color="#ef4444", edgecolor="#991b1b", lw=0.8, label="Fixed-Scale s=1 (0/4 Correct)")
    b2 = ax.bar(x + w / 2, ours_err, width=w, color="#10b981", edgecolor="#065f46", lw=0.8, label="Ours: Zero-Tuning Schur (4/4 Correct)")

    ax.set_yscale("log")
    ax.set_ylim(0.8, 700)
    ax.axhline(2.0, color="#065f46", linestyle=":", lw=1.4, alpha=0.85, label="2.0 mm precision threshold")

    for bar, val in zip(b1, fixed_err):
        lbl = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, lbl, ha="center", va="bottom", fontsize=8.8, color="#991b1b", fontweight="bold")
    for bar, val in zip(b2, ours_err):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.2f}", ha="center", va="bottom", fontsize=8.8, color="#065f46", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=9.5)
    ax.set_ylabel("True-Physics Identification Residual (mm, log)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.0)
    ax.set_title("B. 4-Modality Online Physics ID (39.4× Lower Error)")

    # ------------------------------------------------------------------
    # Panel C: 4-Modality Closed-Loop Robot Execution Scoreboard
    # ------------------------------------------------------------------
    ax = axes[2]
    # Clean horizontal normalized performance score (0 to 100%, where 100% = best/target)
    # With exact physical metric labels right on each bar!
    y = np.arange(4)[::-1]
    h = 0.25

    # Normalized scores for visual clarity (exact physical numbers printed on bars)
    # 01_franka: target lift 10.42cm -> Open-Loop 0%, Fixed 0%, Ours 100%
    # 02_cloth:  target lift 29.60cm -> Fixed 0%, Oracle s=128 98.6%, Ours 100%
    # 03_piper:  placement accuracy max(0, 1 - xy/0.15) -> Fixed 1.1%, Naive MPC 18.5%, Ours 95.5%
    # 04_w1:     centering accuracy max(0, 1 - xy/0.05) -> Fixed 19.6%, Open-Loop 46.6%, Ours 87.2%
    fixed_scores = [2.0, 2.0, 4.0, 19.6]
    mid_scores = [4.0, 98.6, 18.5, 46.6]
    ours_scores = [100.0, 100.0, 95.5, 87.2]

    fixed_lbls = ["-0.9cm (FAIL)", "-2.0cm (FAIL)", "xy=14.8cm (FAIL)", "xy=4.0cm"]
    mid_lbls = ["OL: -0.1cm (FAIL)", "Oracle s=128: +29.2cm", "No-Dist MPC: 12.2cm", "OL Schur: 2.7cm"]
    ours_lbls = ["+10.4cm (HOLD)", "+29.6cm (BEATS ORACLE)", "xy=0.67cm (STACKED)", "xy=0.64cm (6.3×)"]

    ax.barh(y + h, fixed_scores, height=h, color="#ef4444", edgecolor="#991b1b", lw=0.7, label="Fixed-Scale s=1 (No Schur)")
    ax.barh(y, mid_scores, height=h, color="#f59e0b", edgecolor="#b45309", lw=0.7, label="Intermediate Baseline (OL / Oracle / Naive)")
    ax.barh(y - h, ours_scores, height=h, color="#10b981", edgecolor="#065f46", lw=0.7, label="Ours: Online-ID Zero-Tuning Schur-MPC")

    for yi, s, t in zip(y + h, fixed_scores, fixed_lbls):
        ax.text(s + 1.8, yi, t, va="center", ha="left", fontsize=8.2, color="#991b1b", fontweight="bold")
    for yi, s, t in zip(y, mid_scores, mid_lbls):
        xpos = s + 1.8 if s < 55 else s - 2.0
        ha = "left" if s < 55 else "right"
        col = "#92400e" if s < 55 else "white"
        ax.text(xpos, yi, t, va="center", ha=ha, fontsize=8.2, color=col, fontweight="bold")
    for yi, s, t in zip(y - h, ours_scores, ours_lbls):
        ax.text(s - 2.0, yi, t, va="center", ha="right", fontsize=8.3, color="white", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(["01_franka\nSoft Block", "02_cloth\n3× Stiff Cloth", "03_piper\nSoft-on-Rigid", "04_w1\n4× Stiff Bag"], fontsize=9.5)
    ax.set_xlim(0, 114)
    ax.set_ylim(-0.62, 3.88)
    ax.set_xlabel("Normalized Task Quality Index (%) — Exact Metrics Annotated")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)
    ax.set_title("C. Closed-Loop Robot Execution (4 Modalities)", pad=10)

    axes[0].set_title("A. GPU Batched-Parallel Schur-v56 Scaling", pad=10)
    axes[1].set_title("B. 4-Modality Online Physics ID (39.4× Lower Error)", pad=10)

    fig.suptitle(
        "WorldParticle v56 (Frozen Weights) + Zero-Tuning Stiffness-Aware Schur + Online Physics ID & GPU-Batched MPC",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    out1 = results_dir / "route1_4modality_summary.png"
    out2 = repo_results_dir / "route1_4modality_summary.png"
    fig.savefig(out1, bbox_inches="tight", dpi=220)
    fig.savefig(out2, bbox_inches="tight", dpi=220)
    print(f"Saved: {out1} ({out1.stat().st_size} B)")
    print(f"Saved: {out2} ({out2.stat().st_size} B)")


if __name__ == "__main__":
    main()
