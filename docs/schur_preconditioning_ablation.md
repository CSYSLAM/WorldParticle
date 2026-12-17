# Stiffness-Aware Schur-Complement Contact Preconditioning

## Motivation
Previously, multi-material VBD contact preconditioning computed tangential contact support $\rho_t$ from bare inertial inverse mass $M^{-1}$ and relied on hand-tuned per-scene multipliers (`tangent_support_scale = 1, 8, 64, 128, 512`) to prevent tangential grasp slip on stiff deformable meshes (soft blocks, cloth, bags).

## First-Principles Formulation (`WP_VBD_AUTO_TANGENT_SUPPORT=1`)
Instead of bare $M^{-1}$, we form the diagonal stiffness-augmented system matrix
$$H_{\text{diag}} = \frac{1}{\Delta t^2} M + \operatorname{diag}(K_{\text{elastic}}) + \operatorname{diag}(K_{\text{joint}})$$
and recover the stiffness-aware effective inverse mass (dimensionally identical to $M^{-1}$, reducing identically to $M^{-1}$ when $K_{\text{elastic}} = K_{\text{joint}} = 0$):
$$M_{\text{eff}}^{-1} = \frac{1}{\Delta t^2} H_{\text{diag}}^{-1} = \left(M + \Delta t^2 (K_{\text{elastic}} + K_{\text{joint}})\right)^{-1}.$$
Normal support $\rho_n$ remains on bare $M^{-1}$; tangential support $\rho_t$ is computed from $W_{\text{eff}} = J M_{\text{eff}}^{-1} J^\top$ via $\rho_t^{\text{Schur}} = 1 / (\Delta t^2 \lambda_{\max}(P_t W_{\text{eff}} P_t))$ with universal scale $c_0 = 1.0$ (zero per-scene tuning).

## 1. Seven-Scene $\gamma_r = \rho_t^{\text{Schur}} / \rho_t^{\text{bare}}$ Diagnostic (`c_0 = 1.0`, Zero Fitting)
| Scene | Hand-Tuned Oracle `s_manual` | Schur $\gamma_r$ (Particle med / p75 / p95) | Schur Pair $\gamma_r$ |
|---|---:|---:|---:|
| `08_domino_spiral_nominal` | 1 | N/A | 1.00 |
| `01_franka_soft_block` | 8 | 9.7 / 14.1 / 27.1 | 9.68 |
| `03_piper_soft_on_rigid` | 8 | 9.7 / 14.1 / 27.1 | 9.27 |
| `06_franka_rigid_cloth` | 64 | 74.8 / 74.8 / 74.8 | 72.86 |
| `02_franka_cloth_corner` | 128 | 291.9 / 292.1 / 300.0 | 284.90 |
| `04_w1_bag_packing` | 512 | 275.6 / 299.3 / 514.2 | 237.35 |
| `05_w1_cyl_soft_ball` | 64 | 637.7 / 779.4 / 779.5 | 551.07 |

## 2. Closed-Loop GPU Ablation Results (Tesla T4 `cuda:0`, Official v56 `model.pt`)
| Scene / Regime | Method | Manual Scale | Primary Lift Metric | Whole-Object `minZ` | Wall Time |
|---|---|---:|---:|---:|---:|
| `02_cloth` Nominal (`k_m=600`, 120f) | Baseline (`naive_s1`) | 1 | 0.00 cm (dropped) | 17.99 cm | 415.5s |
| `02_cloth` Nominal (`k_m=600`, 120f) | Oracle (`s=128`) | 128 | 28.57 cm (CoM 19.09 cm) | 30.33 cm | 412.4s |
| `02_cloth` Nominal (`k_m=600`, 120f) | **Ours (Zero-Tuning `c_0=1.0`)** | **None (1)** | **28.21 cm (CoM 18.81 cm)** | **29.77 cm** | 428.7s |
| `02_cloth` OOD 2x (`k_m=1200`, 120f) | Fixed Oracle (`s=128`) | 128 | 27.81 cm (CoM 18.30 cm) | 28.93 cm | 418.7s |
| `02_cloth` OOD 2x (`k_m=1200`, 120f) | **Ours (Zero-Tuning `c_0=1.0`)** | **None (1)** | **27.69 cm (CoM 19.68 cm)** | **31.72 cm** | **408.7s** |
| `01_soft` (`franka`, 150f / 2.50s) | Baseline (`naive_s1`) | 1 | 2.03 cm CoM | 22.26 cm | 245.0s |
| `01_soft` (`franka`, 150f / 2.50s) | Oracle (`s=8`) | 8 | 1.89 cm CoM | 22.06 cm | 247.1s |
| `01_soft` (`franka`, 150f / 2.50s) | **Ours (Zero-Tuning `c_0=1.0`)** | **None (1)** | **2.02 cm CoM** | **22.25 cm** | 255.8s |
| `08_domino` (`fused_graph`, 300f) | **Ours (`WP_VBD_AUTO_TANGENT_SUPPORT=1`)** | **None (1)** | `test_final: PASS` (identity $\gamma_r=1.00$) | N/A | 63.5s |

## 3. Reproduction
```bash
WP_VBD_NEWTON_ROOT=.local/newton_pinned_25298 WP_VBD_STATE_RESIDENCY=native WP_VBD_AUTO_TANGENT_SUPPORT=1 \
  python3 -u scripts/run_franka_cloth_corner.py --checkpoint model_releases/shared_vbd_v56_panel_flow/model.pt \
  --device cuda:0 --execution-policy assembly --frames 120 --substeps 3 --tangent-support-scale 1 --output out_schur
```

## Phase 1 + Phase 2 Complete Zero-Tuning Results (All 8 Scenes + OOD 5x)

| Scene | Original Hand-Tuned `s` | Phase 1 (Diag Particle Schur, `s=1`) | Phase 2A (`+ K_joint_diag`, `s=1`) | Phase 2B (`+ Learned Off-Diag Residual`, `s=1`) |
| :--- | :---: | :--- | :--- | :--- |
| `02_cloth` nominal (`k_m=600`, 120f) | `128` | `28.21 cm` lift (`oracle 28.57 cm`, `naive 0.00 cm`) |  |  |
| `02_cloth` OOD 2x (`k_m=1200`, 120f) | `128` | `27.69 cm` (`minZ +2.79 cm`, `10s` faster vs oracle) |  |  |
| `02_cloth` OOD 5x (`k_m=3000`, 120f) | `128` | **`28.00 cm` (+1.55 cm vs oracle `26.45 cm`), `496.5s` vs `1201.0s` (2.42x faster!)** |  |  |
| `01_franka_soft_block` (150f) | `8` | `2.02 cm` CoM (`oracle 1.89 cm`) |  |  |
| `03_piper_soft_on_rigid` (312f) | `8` | **Audit `PASS`** (`11.71 cm` lift, `-0.0013 mm` gap, `823.4s`) |  |  |
| `06_franka_rigid_on_cloth` (384f) | `64` | **Audit `PASS`** (`9.34 cm` lift, `26.06 cm` travel, `0` pts outside, `157/157` bilateral, `1328.4s`) |  |  |
| `05_w1_cylinder_soft_ball` (180f) | `64` | Soft `8.81 cm` held; Rigid slipped (`-108.5 cm`) | **Quality `accepted=True` (`570.0s`)**: Soft `8.26 cm` + Rigid **`7.31 cm` HELD** |  |
| `04_w1_bag_packing` (288f) | `512` | `deform=True` (`6.78 mm` RMS), `contained=False` (`naive: deform=False, 3.27 mm`) |  | **Quality `accepted=True` (`1002.4s`)**: `lift=35.55 cm`, `contained=True`, `deform=True` (`10.81 mm` RMS, `33.05 mm` peak) |
| `08_domino_spiral_nominal` (300f) | `1` | `test_final: PASS` (`gamma_r = 1.00`) | `test_final: PASS` | **`test_final: PASS`** (exact `1.000` identity via `deg==0` gate) |

### Phase 2B Self-Supervised Off-Diagonal Schur Residual (`scripts/train_schur_residual.py`)
- Trained purely self-supervised on `n=1300` exact local multi-ring coupled FE/joint Schur complements (`val_MSE = 0.00052`, **`val_R2 = 0.9976`**, `5.3s`).
- Mean off-diagonal softening factor (`rho_exact / rho_diag`): `shell=0.925`, `tet=0.618`, `joint=0.710`, `free rigid=1.000`.
- Checkpoint: `model_releases/schur_residual/residual_mlp.pt` (`2,833` params, strictly bounded in `[1/4, 4]`).

## Phase 3: Closed-Loop Physics-in-the-Loop Online MPC Grasp Replanning

- **Perturbed OOD Soft Block:** `0.044 x 0.044 x 0.060 m` (27% narrower) + low friction `mu = 0.6`, simulated with zero-tuning Schur + Learned Residual (`s = 1`).
- **Predictive Horizon (`165` frames, $K=5$ candidates):**

| Candidate | `grip_closed` | Lift ($\Delta z$) | Lateral Slip | Distortion | Physics Cost $J(u)$ | Wall Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 (nominal) | `0.024 m` | `2.79 cm` | `2.3 mm` | `0.0003` | `-0.2745` | `309.0 s` |
| **1 ($u^*$ selected)** | **`0.021 m`** | **`3.58 cm`** | **`2.5 mm`** | **`0.0249`** | **`-0.3407`** | `311.9 s` |
| 2 | `0.018 m` | `3.73 cm` | `3.1 mm` | `0.0530` | `-0.3406` | `315.9 s` |
| 3 | `0.015 m` | `3.53 cm` | `13.2 mm` | `0.0521` | `-0.3008` | `322.4 s` |
| 4 | `0.012 m` | `3.83 cm` | `7.9 mm` | `0.0967` | `-0.3186` | `324.5 s` |

- **Full `270`-Frame Closed-Loop Execution:**
  - **Open-Loop Nominal (`0.024 m`):** `peak_lift = 6.96 cm` -> **`end_lift = -0.06 cm` (DROPPED / FAIL)**, `J = +0.0115` (`515.3 s`).
  - **Closed-Loop WorldParticle MPC (`u* = 0.021 m`):** **`peak_lift = 10.52 cm` -> `end_lift = +10.52 cm` (HELD ROCK-SOLID)**, `slip = 2.0 mm`, `J = -1.0365` (`499.7 s`).
