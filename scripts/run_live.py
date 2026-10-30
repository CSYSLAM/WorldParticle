"""Asset + physical parameters -> native Newton viewer, learned stepping only."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(ROOT/"src"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=ROOT/"assets/live/cloth_slide.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"checkpoints/live_v2/shared.pt")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="e.g. material.mu=100 or plane.ground_mu=0.6")
    parser.add_argument("--friction", type=float, help="Set both particle and ground mu (their arithmetic mean is used)")
    parser.add_argument("--frames", type=int, help="Close after this many rendered frames (default: interactive)")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--eager", action="store_true", help="Disable fixed-shape CUDA replay")
    parser.add_argument("--no-loop", action="store_true", help="Continue beyond the 2-second pilot horizon")
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    return parser.parse_args()


def main():
    args = parse_args()
    import numpy as np
    import torch
    from wp_vbd.assets import load_asset_spec, build_asset
    from wp_vbd.model import SharedSolver
    from wp_vbd.runtime import CapturedStepper
    from wp_vbd import math3d as so3

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(args.checkpoint, map_location="cuda:0", weights_only=True)
    config = checkpoint["config"]
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config["newton_root"], text=True).strip()
    if source != config["newton_sha"]:
        raise RuntimeError("Newton source differs from the checkpoint source pin")
    sys.path.insert(0, config["newton_root"])
    import newton
    import warp as wp

    def forbid_teacher(*unused, **kwargs):
        raise RuntimeError("SolverVBD is forbidden in the live inference process")
    newton.solvers.SolverVBD.__init__ = forbid_teacher
    newton.solvers.SolverVBD.step = forbid_teacher
    wp.config.kernel_cache_dir = str(ROOT/".local/p0/warp-cache")
    wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
    wp.init()
    wp.set_device(config["device"])
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    model = SharedSolver(config["model"]).to(config["device"]).eval()
    model.load_state_dict(checkpoint["model"])
    spec = load_asset_spec(args.asset)
    for override in args.set:
        key, value = override.split("=", 1)
        container = spec
        parts = key.split(".")
        for part in parts[:-1]:
            container = container[part]
        if parts[-1] not in container:
            raise ValueError(f"Unknown asset key: {key}")
        container[parts[-1]] = json.loads(value)
    if args.friction is not None:
        if spec.get("contacts") != "plane":
            raise ValueError("--friction requires a plane-contact asset")
        spec["plane"].update(particle_mu=args.friction, ground_mu=args.friction)
    if spec.get("contacts") and config["scope"]["contacts"] == "UNSUPPORTED":
        raise ValueError("This checkpoint was not trained for contact")
    if abs(spec.get("dt", config["dt"])-config["dt"]) > 1e-10:
        raise ValueError("This pilot checkpoint requires its trained timestep")
    if args.substeps < 1 or (args.frames is not None and args.frames < 1):
        raise ValueError("substeps and frame cap must be positive")
    dt = config["dt"]
    horizon = config["steps"]*dt
    viewer = newton.viewer.ViewerGL(width=args.width, height=args.height, vsync=False, paused=args.paused)
    viewer.gui.ui.io.set_ini_filename(str(ROOT/".local/live-viewer.ini"))
    viewer.renderer.set_title("WorldParticle | legacy pilot | asset + material")
    pending = deepcopy(spec)
    state = scene = render_model = render_state = None
    simulation_time, resets, total_steps = 0.0, 0, 0
    needs_reset, failure = False, ""
    loop = not args.no_loop
    timings = []
    parameter_history = []
    stepper, initial_state = None, None

    def sync_render():
        with wp.ScopedStream(stream):
            if render_model.particle_count:
                wp.to_torch(render_state.particle_q).copy_(state.x[0])
                wp.to_torch(render_state.particle_qd).copy_(state.v[0])
            else:
                n = render_model.body_count
                pose = wp.to_torch(render_state.body_q)
                pose[:, :3].copy_(state.x[0, :n]-so3.rotate(state.q[0, :n], scene.body_com[:n]))
                pose[:, 3:].copy_(state.q[0, :n])
                twist = wp.to_torch(render_state.body_qd)
                twist[:, :3].copy_(state.v[0, :n])
                twist[:, 3:].copy_(state.omega[0, :n])

    def reset(apply=False):
        nonlocal state, scene, render_model, render_state, simulation_time, failure, resets, spec, stepper, initial_state
        if render_model is not None and not apply:
            from wp_vbd.data import State
            state = State(*(getattr(initial_state,key).clone() for key in ("x","q","v","omega")))
            simulation_time, failure = 0.0, ""
            resets += 1
            sync_render()
            return
        candidate = deepcopy(pending if apply else spec)
        # Validate and build before replacing the current scene.
        replacement, geometry, initial = build_asset(candidate, config["device"], newton, wp)
        render_model, scene, state = replacement, geometry, initial
        render_state = render_model.state()
        initial_state = state.detach()
        stepper = None if args.eager else CapturedStepper(model,scene,state,dt)
        spec = candidate
        viewer.set_model(render_model)
        sync_render()
        simulation_time, failure = 0.0, ""
        resets += 1
        parameter_history.append({"material": deepcopy(spec["material"]), "plane": deepcopy(spec.get("plane")), "gravity": spec.get("gravity")})

    reset()
    center = scene.rest_x[scene.movable].mean(0).cpu().numpy()
    distance = max(.85, float((scene.rest_x.max(0).values-scene.rest_x.min(0).values).norm())*2)
    viewer.set_camera(wp.vec3(*(center+np.array([distance, -distance, .8*distance]))))
    viewer.camera.look_at(center)

    def request_reset():
        nonlocal needs_reset
        needs_reset = "current"
    viewer.set_reset_callback(request_reset)

    def ui(imgui):
        nonlocal needs_reset, loop
        imgui.text("Legacy shared pilot (K=2)")
        imgui.text("Long-rollout quality: NOT ACCEPTED")
        imgui.text(f"Asset: {args.asset.name}")
        imgui.text(f"Entities: {scene.n}, dt: {dt:.6f} s")
        imgui.text(f"Sim time: {simulation_time:.3f} / {horizon:.1f} s pilot")
        if timings:
            milliseconds = 1000*np.median(timings[-60:])
            imgui.text(f"Inference: {milliseconds:.2f} ms/step")
        _, loop = imgui.checkbox("Loop at pilot horizon", loop)
        imgui.separator()
        imgui.text("Physical parameters")
        if imgui.button("Apply parameters + reset"):
            needs_reset = "apply"
        for key, value in pending["material"].items():
            if key == "damping":
                continue
            imgui.set_next_item_width(220)
            _, pending["material"][key] = imgui.input_float(key, float(value), max(abs(value)*.05, .001), 0, "%.5g")
        if pending.get("contacts") == "plane":
            for key in ("particle_mu", "ground_mu", "ke", "kd"):
                value = float(pending["plane"][key])
                imgui.set_next_item_width(220)
                _, pending["plane"][key] = imgui.input_float(key.replace('_',' '), value, .05 if "mu" in key else 10., 0, "%.5g")
            mixed = .5*(spec["plane"]["particle_mu"]+spec["plane"]["ground_mu"])
            imgui.text(f"Applied mixed friction mu: {mixed:.3f}")
        imgui.text("Zero material damping pilot; plane contact only")
        if failure:
            imgui.text_wrapped(f"Paused: {failure}")

    viewer.register_ui_callback(ui, position="panel")
    count, start_wall = 0, time.perf_counter()
    try:
        while viewer.is_running() and (args.frames is None or count < args.frames):
            if needs_reset:
                try:
                    reset(apply=needs_reset == "apply")
                except (ValueError, KeyError) as error:
                    failure = str(error)
                needs_reset = False
            advance = viewer.should_step()
            if advance and not failure:
                if loop and simulation_time >= horizon-1e-9:
                    reset()
                for _ in range(args.substeps):
                    with wp.ScopedStream(stream):
                        render_state.clear_forces()
                        viewer.apply_forces(render_state)
                    force = torch.zeros_like(state.x)
                    torque = None
                    if render_model.particle_count:
                        force[0] = wp.to_torch(render_state.particle_f)
                    else:
                        n = render_model.body_count
                        force[0, :n] = wp.to_torch(render_state.body_f)[:, :3]
                        torque = torch.zeros_like(state.omega)
                        torque[0, :n] = wp.to_torch(render_state.body_f)[:, 3:]
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    with torch.no_grad():
                        candidate, diagnostic = stepper.step(state,force,torque) if stepper is not None else model(scene, state, dt, force=force, torque=torque)
                    finite = all(bool(torch.isfinite(getattr(candidate,key)).all()) for key in ("x", "q", "v", "omega"))
                    if not bool(diagnostic["accepted"].all()) or not finite:
                        failure = "Proposal rejected; state retained. Reset to resume."
                        break
                    torch.cuda.synchronize()
                    timings.append(time.perf_counter()-begin)
                    state = candidate.detach()
                    simulation_time += dt
                    total_steps += 1
                sync_render()
            viewer.begin_frame(simulation_time)
            viewer.log_state(render_state)
            viewer.end_frame()
            count += 1
        if args.screenshot and viewer.is_running():
            from PIL import Image
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(viewer.get_frame(render_ui=True).numpy()).save(args.screenshot)
    finally:
        wall = time.perf_counter()-start_wall
        report = {"status": "FAIL" if failure else "LIVE_INFERENCE_EXECUTED", "failure": failure, "runtime": "EAGER" if args.eager else "CUDA_GRAPH", "asset": str(args.asset.resolve()), "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), "checkpoint_step": checkpoint["step"], "newton_source": source, "teacher_constructor_and_step": "FORBIDDEN", "trajectory_files_read": 0, "frames": count, "physical_steps": total_steps, "resets": resets, "wall_seconds": wall, "simulated_seconds_per_wall_second": total_steps*dt/max(wall,1e-9), "inference_p50_ms": float(1000*np.median(timings)) if timings else None, "parameter_history": parameter_history, "final_position": state.x[0].cpu().tolist(), "scope": "Small asset pilot, zero material damping; plane contact for particles only; no full official-demo acceptance"}
        viewer.close()
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps({key:value for key,value in report.items() if key not in ("final_position", "parameter_history")}, indent=2))
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
