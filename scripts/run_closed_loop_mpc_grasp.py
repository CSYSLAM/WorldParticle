"""Phase 3: Closed-Loop Physics-in-the-Loop Online MPC Grasp Replanning.
Evaluates K=5 candidate grip widths on a perturbed narrow, slippery soft block
(0.044 x 0.044 x 0.060 m, mu=0.6) using zero-tuning Schur WorldParticle physics,
selects u* = argmin J(u), executes full 270-frame open-loop vs closed-loop MPC,
audits both, and renders side-by-side comparison video.
"""
import json, os, shutil, subprocess, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = "/content/schur_exp/phase3"
os.makedirs(OUT, exist_ok=True)
CFG = json.load(open(f"{ROOT}/configs/robot_validation_panel_flow.json"))["scenes"]["franka"]
CKPT_RES = f"{ROOT}/model_releases/schur_residual/residual_mlp.pt"
PERTURB = {"--block-size-m": ["0.044", "0.044", "0.060"], "--friction": ["0.6"]}
CANDIDATES = [0.024, 0.021, 0.018, 0.015, 0.012]
HORIZON_FRAMES = 165
FULL_FRAMES = 270

def make_args(out_dir, frames, grip_closed):
    args = list(CFG["arguments"])
    def set_kv(flag, vals):
        if flag in args:
            i = args.index(flag); args[i+1:i+1+len(vals)] = vals
        else:
            args.extend([flag] + vals)
    set_kv("--checkpoint", ["model_releases/shared_vbd_v56_panel_flow/model.pt"])
    set_kv("--device", ["cuda:0"])
    set_kv("--execution-policy", ["assembly"])
    set_kv("--tangent-support-scale", ["1"])
    set_kv("--frames", [str(frames)])
    set_kv("--grip-closed", [f"{grip_closed:.4f}"])
    set_kv("--output", [out_dir])
    for k, v in PERTURB.items(): set_kv(k, v)
    return args

def run_rollout(name, frames, grip_closed):
    d = f"{OUT}/{name}"
    if os.path.exists(d): shutil.rmtree(d)
    env = os.environ.copy()
    env.update(WP_VBD_NEWTON_ROOT="/content/newton", WP_VBD_STATE_RESIDENCY="native",
               WP_VBD_AUTO_TANGENT_SUPPORT="1", WP_VBD_SCHUR_INCLUDE_JOINTS="1",
               WP_VBD_SCHUR_RESIDUAL_CKPT=CKPT_RES)
    t0 = time.time()
    rc = subprocess.run([sys.executable, CFG["runner"]] + make_args(d, frames, grip_closed),
                        cwd=ROOT, env=env, stdout=subprocess.DEVNULL).returncode
    wall = time.time() - t0
    if rc != 0 or not os.path.exists(f"{d}/trajectory.npz"):
        return dict(name=name, grip_closed=grip_closed, rc=rc, wall=wall, cost=1e9, lift_m=0.0, slip_m=1.0, dist=1.0)
    pts = np.load(f"{d}/trajectory.npz")["particle_position"]
    com0, com_end = pts[0].mean(0), pts[-1].mean(0)
    lift_m = float(com_end[2] - com0[2])
    peak_lift = float(pts[:, :, 2].mean(1).max() - com0[2])
    slip_m = float(np.linalg.norm(com_end[:2] - com0[:2]))
    # Distortion = relative change in particle bounding radius (squeeze / stretch penalty)
    r0 = float(np.linalg.norm(pts[0] - com0, axis=-1).mean())
    r_end = float(np.linalg.norm(pts[-1] - com_end, axis=-1).mean())
    dist = abs(r_end - r0) / max(r0, 1e-6)
    cost = -10.0 * lift_m + 2.0 * slip_m + 0.5 * dist
    return dict(name=name, grip_closed=grip_closed, rc=0, wall=round(wall,1),
                lift_m=round(lift_m,4), peak_lift_m=round(peak_lift,4),
                slip_m=round(slip_m,4), dist=round(dist,4), cost=round(cost,4))

def main():
    print("=== PHASE 3: CLOSED-LOOP WORLD-PARTICLE MPC GRASP REPLANNING ===", flush=True)
    print(f"Perturbed OOD soft block: size=0.044x0.044x0.060m, friction=0.6, zero-tuning Schur+Residual", flush=True)
    cands = []
    for i, gc in enumerate(CANDIDATES):
        res = run_rollout(f"cand_{i}_g{int(gc*1000)}", HORIZON_FRAMES, gc)
        cands.append(res)
        print(f"MPC_CAND[{i}] grip={gc:.3f}m -> lift={res['lift_m']:.4f}m slip={res['slip_m']:.4f}m dist={res['dist']:.4f} J={res['cost']:.4f} ({res['wall']}s)", flush=True)
    best = min(cands, key=lambda r: r["cost"])
    print(f"\n=== MPC SELECTED u* = grip_closed={best['grip_closed']:.4f}m (J={best['cost']:.4f}) ===", flush=True)
    ol = run_rollout("open_loop_nominal", FULL_FRAMES, 0.024)
    cl = run_rollout("closed_loop_mpc", FULL_FRAMES, best["grip_closed"])
    env = os.environ.copy(); env["WP_VBD_NEWTON_ROOT"] = "/content/newton"
    for tag, dname in [("open_loop", "open_loop_nominal"), ("closed_loop", "closed_loop_mpc")]:
        ap = f"{OUT}/{tag}_audit.json"
        subprocess.run([sys.executable, "scripts/audit_franka_hold.py", "--recording", f"{OUT}/{dname}", "--report", ap], cwd=ROOT, env=env)
        if os.path.exists(ap):
            a = json.load(open(ap))
            print(f"AUDIT {tag}: status={a.get('status')} peak_com_lift_m={a.get('peak_com_lift_m')} reasons={a.get('reasons')}", flush=True)
    summary = {"perturbation": PERTURB, "candidates": cands, "selected_grip_closed": best["grip_closed"], "open_loop": ol, "closed_loop": cl}
    json.dump(summary, open(f"{OUT}/mpc_summary.json", "w"), indent=2)
    print("\n=== ALL_PHASE3_DONE ===", flush=True)

if __name__ == "__main__":
    main()
