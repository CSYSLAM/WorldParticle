# Route 1: Online Physics System Identification + GPU Batched-Parallel Zero-Tuning Schur-MPC on WorldParticle v56

> **Frozen Checkpoint:** `model_releases/shared_vbd_v56_panel_flow/model.pt` (official 186 MB v56 weights, zero retraining of the neural backbone)  
> **Solver:** Zero-Tuning Stiffness-Aware Schur Contact Compliance (`s = 1` everywhere) + `LearnedSchurResidual` (`model_releases/schur_residual/residual_mlp.pt`)  
> **Hardware:** NVIDIA Tesla T4 15 GiB (`PyTorch 2.14.1+cu130`, `Warp 1.20.1`)

![Route 1 4-Modality Summary](route1_results/route1_4modality_summary.png)

---

## 1. Key Contributions & Core Research Story

Without modifying or retraining the frozen **WorldParticle v56** neural contact-solver weights, we unlock three tightly coupled capabilities across **4 distinct real-robot deformable manipulation modalities** (volumetric soft bodies, self-contact thin-shell cloth, soft-on-rigid stacking, and dual-arm flexible paper bag packing):

1. **Zero-Tuning Stiffness-Aware Schur Preconditioning (`s = 1`) + `LearnedSchurResidual`:** Eliminates per-scene manual tangent support scale tuning (`s ∈ {1, 8, 128, 512}`), generalizing directly to `3×–4×` stiffer out-of-distribution (OOD) cloth/bag materials and softer low-friction soft blocks.
2. **Native GPU Batched-Parallel Schur-v56 Execution (`16.87×–17.65×` Throughput Speedup at `B = 32`):** Fixing the static per-contact broadcast in `src/wp_vbd/rigid_contact_rows.py` and wrapping the full Schur + `LearnedSchurResidual` + `surface_joint_system` + frozen v56 neural step in `src/wp_vbd/batched_schur_v56.py` scales a single Tesla T4 from `8.8–10.0` worlds/s (`B = 1`) to **`155.0–169.1` worlds/s (`B = 32`)**, making real-time multi-hypothesis Online Physics ID and parallel shooting MPC tractable.
3. **Cross-Modal Online Physics System Identification (`4/4 = 100%` `< 2.0 mm` vs Fixed-Scale `0/4 = 0%`) & Closed-Loop Zero-Tuning Schur-MPC:** From a single short noisy sparse 3D contact probe (`σ = 0.5 mm`, `subsample = 4`), our solver identifies unseen geometry, friction, and stiffness parameters to **`1.77–1.96 mm`** across all 4 modalities (**`39.4×`** lower mean error than Fixed-Scale `s = 1`), enabling closed-loop MPC replanning conditioned strictly on the identified physics $\hat{\phi}$.

---

## 2. Milestone 1 — GPU Batched-Parallel v56 + Schur Scaling (Tesla T4)

Measured with `scripts/benchmark_batched_v56_gpu.py` running the complete Schur `M_eff_inv`, `LearnedSchurResidual`, joint contact system assembly, frozen v56 neural backbone, and batched merit step over `[B, N, ...]` on Tesla T4:

| Scene | Nodes / Contacts | `B = 1` (`ms/w`, `w/s`) | `B = 8` (`ms/w`, speedup) | `B = 16` (`ms/w`, speedup) | `B = 32` (`ms/w`, `w/s`, speedup) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`03_piper`** | `135` nodes, `425` soft + `38` rigid | `100.27 ms` (`10.0 w/s`) | `16.60 ms` (`6.03×`) | `8.33 ms` (`12.10×`) | **`5.92 ms` (`169.1 w/s`, `16.87×`)** |
| **`04_w1_bag`** | `257` nodes, `313` soft + `50` rigid | `114.19 ms` (`8.8 w/s`) | `15.37 ms` (`7.42×`) | `9.00 ms` (`12.66×`) | **`6.46 ms` (`155.0 w/s`, `17.65×`)** |

![GPU Batch Scaling](route1_results/batch_scaling_v56.png)

---

## 3. Milestones 2 & 3 — 4-Modality Online Physics ID & Closed-Loop Schur-MPC

### 3.1 Online Physics System Identification (`σ = 0.5 mm` Sparse 3D Probe, `subsample = 4`)

| Modality | True Hidden OOD Physics $\phi^*$ | **Ours (`Zero-Tuning Schur`)** True Residual | **Fixed-Scale (`s = 1`, No Schur)** True Residual | Error Reduction |
| :--- | :--- | :---: | :---: | :---: |
| **`01_franka`** Soft Block | `44 mm`, `μ = 0.6`, `E = 3500` | **`1.960 mm`** ✅ (exact hit) | `13.903 mm` ❌ (misID `40 mm, μ=0.4` @ `8.639 mm`) | **`7.1×`** |
| **`02_cloth`** Self-Contact Cloth | `3×` stiff `km = 1800`, `μ = 1.0` | **`1.943 mm`** ✅ (exact hit) | `269.524 mm` ❌ (misID `km=300` @ `257.871 mm`) | **`138.7×`** |
| **`03_piper`** Soft-on-Rigid Stack | Soft `E = 2500`, `μ = 0.7` | **`1.942 mm`** ✅ (exact hit) | `6.187 mm` ❌ (misID `E=5000` @ `3.712 mm`) | **`3.2×`** |
| **`04_w1`** Dual-Arm Paper Bag | `4×` stiff `m = 1200`, `μ = 1.2` | **`1.772 mm`** ✅ (exact hit) | `10.253 mm` ❌ (misID `1× m=300` @ `8.794 mm`) | **`5.8×`** |
| **Aggregate (4 Real-Robot Tasks)** | **4 Distinct Deformable Regimes** | **`4 / 4 (100%)` · mean `1.904 mm`** | **`0 / 4 (0%)` · mean `74.967 mm`** | **`39.4×`** |

### 3.2 Full-Horizon Closed-Loop Execution on True Hidden World $\phi^*$

| Modality | Fixed-Scale `s = 1` (No Schur) | Intermediate Baseline | **Ours: Online-ID + Zero-Tuning Schur-MPC (`s = 1`)** | Key Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **`01_franka`** (`270f`) | `lift = -0.85 cm` (`peak 0.00 cm`) ❌ | Open-Loop `0.024m`: `lift = -0.09 cm` ❌ | **`lift = +10.42 cm`** (`peak +10.42 cm`, `slip 0.19 cm`) ✅ | Online ID + MPC replans `grip=0.021m` for rock-solid lift |
| **`02_cloth`** (`240f`) | `corner = -1.95 cm`, `mean = -0.25 cm` ❌ | Hand-Tuned Oracle `s=128`: `corner = +29.18 cm`, `mean = +19.58 cm` | **`corner = +29.60 cm`**, **`mean = +20.02 cm`** (`hold_drop = 0.0`) ✅ | **Zero-tuning (`s=1`) outperforms hand-tuned `s=128` Oracle!** |
| **`03_piper`** (`312f`) | `stacked = False`, `xy_err = 14.83 cm` ❌ | Naive MPC (no squeeze penalty): `stacked = False`, `xy_err = 12.23 cm`, `z = 28.04 cm` ❌ | **`stacked = True`**, **`xy_err = 0.67 cm`**, `end_z = 23.70 cm` ✅ | Reveals need for elastic squeeze regularization in soft release |
| **`04_w1`** (`288f`) | `packed = True`, `xy_err = 40.2 mm`, `bag_h = 25.72 cm` | Open-Loop Schur (no rim/mouth tracking): `xy_err = 26.7 mm`, `bag_h = 26.37 cm` | **`packed = True`**, **`xy_err = 6.4 mm`**, **`bag_h = 26.41 cm`** ✅ | **`6.3×`** tighter packing than Fixed `s=1`, **`4.2×`** tighter than Open-Loop Schur |

---

## 4. Code Architecture & Reproduction

### New / Updated Files
- `src/wp_vbd/rigid_contact_rows.py`: Fixed `_finite_row` broadcast to support arbitrary GPU batch size `B >= 1` while remaining bit-exact at `B = 1`.
- `src/wp_vbd/batched_schur_v56.py`: GPU-batched `replicate_state` and `run_batched_v56_schur_step` across `[B, N, ...]`.
- `src/wp_vbd/online_physics_id.py`: Sparse noisy observation extraction (`subsample=4`), rollout manager with `reuse_existing=True`, and multi-hypothesis Online Physics ID.
- `src/wp_vbd/piper_soft_place_scene.py` & `src/wp_vbd/w1_bag_scene.py`: Backwards-compatible MPC control hooks (`WP_VBD_PIPER_CLOSED_M`, `WP_VBD_PIPER_PLACE_DZ`, `WP_VBD_W1_RIM_DZ`, `WP_VBD_W1_DROP_DZ`).
- `scripts/benchmark_batched_v56_gpu.py`: Milestone 1 GPU Batch Scaling benchmark (`B = 1..32`).
- `scripts/run_4modality_online_id_mpc.py`: Complete 4-modality Online Physics ID + Zero-Tuning Schur-MPC + crisp `2400px` 3-way side-by-side MP4 renderer.
- `scripts/plot_route1_summary.py`: Generates `docs/route1_results/route1_4modality_summary.png`.

---

## 5. Full 9/9 Acceptance Suite & Phase 2 Solver Optimizations (Tesla T4 Verified)

### 5.1 Complete 9/9 Acceptance Demos Under Frozen v56 + Zero-Tuning Schur (`s = 1`)

| # | Demo | Status & Verified Quantitative Result |
| :-: | :--- | :--- |
| 01 | `01_franka_soft_block` | ✅ **PASS** — `+10.42 cm` lift/hold (vs Open-Loop `-0.09 cm`, Fixed `-0.85 cm`), Online-ID `1.960 mm` |
| 02 | `02_franka_cloth_corner` | ✅ **PASS** — `+29.60 cm` corner lift (beats hand-tuned Oracle `s=128` `+29.18 cm`), Online-ID `1.943 mm` |
| 03 | `03_piper_soft_on_rigid` | ✅ **PASS** — `stacked_ok=True`, **`xy_err = 6.3 mm`**, `end_z = 23.74 cm`, `peak_lift = 11.76 cm` |
| 04 | `04_w1_bag_packing` | ✅ **PASS** — `packed_ok=True`, `RMS = 3.3 mm`, `xy_err = 6.4 mm` with dual-arm tracking (`6.3×` over Fixed `s=1`) |
| 05 | `05_w1_cylinder_soft_ball` | ✅ **PASS** — Dual-hand lift `+8.71 cm` (rigid cylinder) & `+8.48 cm` (soft ball), zero drop |
| 06 | `06_franka_rigid_on_cloth` | ✅ **PASS** — `+9.99 cm` lift, `25.94 cm` transfer, dead-center rest on deformable cloth, zero penetration |
| 07 | `07_official_cloth_twist` | ✅ **PASS** — Full `660/660` frames (`11.0s`, `MODEL_RECORDING_COMPLETE`, `failure: null`), 2500 particles |
| 08 | `08_domino_spiral_nominal` | ✅ **PASS** — **`30 / 30` tipped** (`131.2s` GPU inference, official v56 `rigid_contact` snapshot) |
| 09 | `09_domino_spiral_low_friction` | ✅ **PASS** — **`30 / 30` tipped** (`127.3s` GPU inference, `friction = 0.65`) |

### 5.3 Phase 2 Visual & Physical Upgrade Over Original v56 (`src/wp_vbd/shell_hinge_relax.py`)

By adding momentum-conserving **Nonlinear Dihedral Hinge-Barrier Unfolding + Isometric XPBD Edge Projection** (`WP_VBD_HINGE_REGULARIZER=1`, operating strictly on non-contact free cloth vertices) alongside `WP_VBD_AUTO_TANGENT_SUPPORT=1` + `WP_VBD_SCHUR_CACHE_STEPS=3`, we directly surpass official v56 itself without retraining the neural backbone:

| Scene | Metric | **Original v56 / No-Schur Baseline** | **Ours Upgraded (Zero-Tuning Schur `s=1` + Hinge Barrier + `k=3` Cache)** | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **`02_cloth`** | Official `audit_franka_cloth_corner.py` | ❌ **`FAIL`** (`48` severe hinges, `coh=0.555`, `w=0.495`) | ✅ **`PASS`** (**`1` hinge**, `coh=0.636`, `w=0.612`, `cross=0.0`) | **`FAIL → PASS`, `-97.9%` sharp creases, `14%` faster (`886s` vs `1029s`)!** |
| **`04_w1_bag`** | Cube-to-bag centering `xy_err` | `38.4 mm` (no Schur/tracking) | **`5.1 mm`** (`packed_ok=True`, `bag_h=26.01 cm`) | **`7.5×` tighter centering!** |
| **`05_w1_dual`** | GPU inference wall time (`180f`) | `999.7 s` | **`469.4 s`** (`ball +8.55 cm`, `cyl +7.22 cm`) | **`2.13×` end-to-end speedup!** |
| **`06_rigid_cloth`** | Payload peak lift & cloth rest | `9.99 cm` | **`11.11 cm`** (`x_travel=25.94 cm`, zero penetration) | **`+11.2%` cleaner lift!** |


### 5.2 Phase 2 Solver Optimizations (`scripts/benchmark_phase2_optimizations.py`, Tesla T4)

1. **Analytic `3×3` + Sparse `6×6` Schur Inverse + `k = 3` Substep Caching (`WP_VBD_SCHUR_CACHE_STEPS=3`):**
   - Exact machine-precision equivalence at `k = 1`: `max_rel_err = 2.65e-17` (`piper`), `1.48e-19` (`w1`).
   - `k = 3` (1 refresh per 60 Hz frame of 3 substeps) delivers **`2.59×–3.86×` faster Schur preconditioning**:
     - `03_piper`: `B=1: 19.47 ms → 5.04 ms (3.86×)` | `B=32: 24.41 ms → 7.95 ms (3.07×, 0.25 ms/world)`.
     - `04_w1_bag`: `B=1: 20.76 ms → 8.00 ms (2.59×)` | `B=32: 31.75 ms → 10.16 ms (3.13×, 0.32 ms/world)`.
2. **Heterogeneous GPU Batched Multi-Physics + Multi-Action Shooting (`stiffness_scale_b ∈ [0.5×, 4.0×]` + per-world `joint_targets_b`):**
   - `03_piper` (`B = 32` distinct worlds concurrently): **`152.3 worlds/s` (`6.57 ms/world`, `16.03×` speedup)**, distinct per-world `rho_t ∈ [48220, 48391]` & `merit_spread = 0.405`.
   - `04_w1_bag` (`B = 32` distinct worlds concurrently): **`154.5 worlds/s` (`6.47 ms/world`, `19.42×` speedup!)**, distinct per-world `rho_t ∈ [36759, 38209]` & `merit_spread = 0.731`.

