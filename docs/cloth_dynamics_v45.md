# Cloth dynamics correction v45

Status: research candidate; not a replacement for the validated v43 six-scene checkpoint. The v44 visual preview was rejected for discontinuous folding. No remote push is authorized.

## Observed failure

The 16-cell flat-rest cloth has 289 particles and 512 triangles. Its physical sheet measures 18 cm and weighs about 12 g. Initial folded geometry and stress-free material geometry are recorded separately.

Stage tracing found a step at physical time 0.633 s whose maximum principal stretch increased from about 1.031 after the analytic predictor to 1.687 after the network. Replacing the fabric shader or lowering table friction did not resolve this. Independent position and endpoint-velocity corrections can inject deformation that is inconsistent over time.

At 60 Hz, the rejected v44 lift had a maximum hinge change of 96.54 degrees and mass-weighted deformation acceleration RMS of 3.85 m/s². The continuous native VBD reference had 22.53 degrees and 1.40 m/s². These comparisons use saved states without interpolation or temporal filtering. Metrics alone do not certify realistic cloth.

## Current correction

The analytic predictor, one shared-network call per requested substep, physical contact map and three nominal substeps per video frame are retained. A time-scaled cloth readout couples the position correction to endpoint velocity and bounds its learned integration defect. It changes the network increment, not the recorded output trajectory.

The first midpoint-chart candidate improved the 60 Hz maximum hinge change to 28.43 degrees, but still had excessive deformation acceleration at 180 Hz. A later endpoint-Euler candidate improved conditional loss but dropped the cloth in autonomous replay; it is rejected.

The next candidate adds a zero-initialized 650→128→12 surface readout expert, with 86,176 parameters. It reads existing shared latent features and strain features; it adds no shared encoder pass or physical iteration. All original network tensors are frozen in this course. Zero initialization reproduces parent predictions bit for bit on the checked native queries.

## Supervision and limitations

The short course combines 176 queries from one independently simulated continuous native trajectory with 96 queries from the model's own autonomous trajectory. Each own-state query receives a pure native VBD endpoint starting from that exact physical state and control target. The native labels use four microsteps and 60 iterations offline; inference must not call native VBD or read the teacher trajectory. All 96 own-state labels pass fixed speed, displacement, area and stretch checks.

Frozen encoder and temporal tensors are verified bit-identical before reusing existing cached native features with the midpoint parent. Cache provenance records the old and new checkpoint hashes and the migration proof. Past histories are causal. Holdout query intervals are conditional checks from the same scene, not independent scene generalization.

Teacher-relative strain-rate, hinge-rate, hinge integration-defect and worst-triangle losses supplement position, velocity and contact supervision. A raw-position auxiliary loss supplies a gradient before the bounded readout. The midpoint chart cannot express about 5.1% of ideal own-state teacher corrections before contact filtering, so a low training loss cannot establish closed-loop recovery.

The existing official and augmented native cache remains replay input. Scenes without movable cloth produce no surface-expert gradients. The original stopped full-corpus course is not resumed. Short courses stop when their held-out objective fails to improve; failed candidates are retained as rejected evidence rather than promoted.

## Acceptance

Run the complete four-second free-cloth grasp on GPU with substep diagnostics. Inspect grasp retention, penetration, material distortion, hinge jumps and 60/180 Hz deformation acceleration, together with the full camera replay. The pure VBD reference is explicitly labeled as a reference and never presented as neural inference. No vertex filtering, pose attachment or synthetic interpolation is allowed to hide instability.

Any selected cloth weight also requires the bag and rigid-on-cloth task regressions, since both contain movable surface material. Pure volumetric tasks retain frozen network parameters, but surface-task behavior is not implied by that fact. Default recipes remain unchanged until these checks pass.

Working evidence and candidate checkpoints: `outputs/cloth_v45/`. The earlier preview directory `outputs/cloth_v44/videos/` contains rejected/legacy material, not a completed dynamics fix.

## Current measured candidate

`outputs/cloth_v45/train_own_expert_stable/best.pt` is selected at update 30; the short course stopped at update 40 after two held-out checks without improvement. Its conditional validation objective changed from 1.63784 to 1.58358. The earlier high-learning-rate expert course selected update zero and is rejected.

The complete GPU cloth run finishes all four seconds with 720 physical steps, 720 network calls and no adaptive retries. All original parent tensors remain bit-identical; only the new surface expert is trained. Fresh encoder/response predictions also remain bit-identical to v43 on the checked real Franka and Piper volumetric inputs.

| Lift metric, actual 60 Hz samples | Rejected v44 | Midpoint parent, assembly | New expert, assembly | Pure VBD reference |
| --- | ---: | ---: | ---: | ---: |
| Maximum hinge change, degrees | 96.54 | 30.66 | 24.62 | 22.53 |
| Mass-weighted deformation acceleration RMS, m/s² | 3.85 | 2.54 | 1.93 | 1.40 |
| Hinge angular rate p99, rad/s | 24.55 | 8.10 | 5.73 | 5.24 |

The original v44 comparison uses its saved fused execution; the intermediate and new expert columns use the same deterministic assembly policy. Sampling rates and physical scene parameters match. This is a combined readout/training improvement, not evidence that the expert alone caused the entire v44-to-v45 difference.

The new cloth task geometry audit passes: the held corner lifts 28.8 cm, the whole cloth clears the table, bilateral corner contact is present at every checked hold frame, maximum robot/cloth surface overlap is 0.282 mm and no late severe panel hinges remain. Its maximum principal stretch is 1.288 at 60 Hz and 1.334 at 180 Hz; do not substitute the coarser statistic for the substep maximum.

Residual substep jitter remains. At 180 Hz the new lift's deformation acceleration RMS is 5.88 m/s² versus 2.69 for native VBD, and the hold interval is also less smooth than the reference. This limits the result to a materially improved visual candidate, not a solved general cloth model. Bag and rigid-on-cloth regressions are tracked in `outputs/cloth_v45/progress.json`; the original six-demo default is unchanged.

Full camera replay and synchronized before/after videos: `outputs/cloth_v45/review_videos/`. The reference video is separately and explicitly marked `PURE VBD` / `no network`. All three videos have been completely decoded and checked; recorded cloth vertices are rendered without motion interpolation or temporal smoothing.

The same weight also passes the complete 4.8-second W1 bag regression. The independent check places all checked shrunken cube corners inside the actual capped bag shell, finds bilateral left-finger contact in 98.69% of post-grasp samples and confirms visible bag deformation. The cap exists only for containment verification. This scene's quarter-speed video is `04_w1_bag_regression.mp4`; it is separate from the half-speed cloth comparisons.

The complete 6.4-second rigid-on-cloth regression also passes the saved-state placement/support audit. The payload lifts 11.36 cm and moves 26.36 cm horizontally; the final cloth maximum principal stretch over the full recording is 1.0253. Bottom-point gaps to the actual deformed cloth are approximately 1.90–3.06 mm during the final hold, consistent with this scene's cloth collision radius. Final payload speed remains below 0.30 mm/s. The audit checks every final hold frame and uses no fitted support plane or dynamics. Video: `05_rigid_cloth_regression.mp4`.

Actual budgets: free cloth 720 physical substeps / 720 network calls; W1 bag 881 / 881; rigid-on-cloth 1,152 / 1,152. W1 retains the existing adaptive step selection, so its nominal three substeps per frame do not mean exactly 864 intervals. All three runs record zero rejected-step retries. Inference uses deterministic assembly here; these timings do not replace the production execution-policy benchmarks.

The reusable own-state observer is `scripts/collect_cloth_correction_prefixes.py`. It verifies the recipe checkpoint/Newton hashes, records 16 causal accepted contexts per query and writes pending queries explicitly on interruption. `scripts/label_grasp_prefixes.py` accepts only complete, unretried recordings before offline native labeling. Neither data script replaces an online proposed state with a teacher pose.
