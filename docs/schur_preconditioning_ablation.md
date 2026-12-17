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
