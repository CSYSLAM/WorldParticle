"""Run pinned, unmodified Newton VBD examples and record P0 evidence.

Launch with Newton's environment, for example:
    uv run --no-sync --offline --project /path/to/newton python \
        scripts/smoke_reference.py --device cuda:0

These are reference smoke checks, not teacher-convergence or safety proofs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/p0.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/p0_reference")
    parser.add_argument("--device", default=None)
    parser.add_argument("--case", choices=["softbody", "cloth", "rigid", "rod", "joints"])
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-index", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def source_head(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def construct_example(example_class, viewer, example_args, newton, wp, config):
    """Supply public constructor flags missing from the examples' CLI parsers.

    Constructors return the original, real Newton objects. Aliases are restored
    immediately after construction. No simulation method or test is replaced.
    """
    solver_class = newton.solvers.SolverVBD
    pipeline_class = newton.CollisionPipeline

    def solver(*args, **kwargs):
        kwargs["deterministic"] = getattr(wp.DeterministicMode, config["deterministic_mode"])
        return solver_class(*args, **kwargs)

    def pipeline(*args, **kwargs):
        kwargs["deterministic"] = config["collision_deterministic"]
        return pipeline_class(*args, **kwargs)

    try:
        newton.solvers.SolverVBD = solver
        newton.CollisionPipeline = pipeline
        return example_class(viewer, example_args)
    finally:
        newton.solvers.SolverVBD = solver_class
        newton.CollisionPipeline = pipeline_class


def run_worker(args: argparse.Namespace, config: dict) -> int:
    import numpy as np

    name = args.case
    case = config["cases"][name]
    result_path = args.output_dir / f"{name}_{args.run_index}.json"
    result = {
        "case": name,
        "run_index": args.run_index,
        "status": "RUNNING",
        "seed": config["seed"],
        "newton_sha": source_head(Path(config["newton_root"])),
        "module": case["module"],
        "frames": case["frames"],
        "checkpoint": "N/A",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "command": [sys.executable, *sys.argv],
    }
    start = time.perf_counter()
    viewer = None
    try:
        if result["newton_sha"] != config["newton_sha"]:
            raise RuntimeError("Newton HEAD differs from configs/p0.json; re-audit before running")
        sys.path.insert(0, config["newton_root"])
        import warp as wp
        import newton
        import newton.examples
        from newton.viewer import ViewerNull

        np.random.seed(config["seed"])
        wp.config.kernel_cache_dir = str(ROOT / ".local/p0/warp-cache")
        # Use the solver's and pipeline's separate public determinism controls.
        # Warp 1.17's global transform cannot compile a diagnostic atomic_max
        # whose return is consumed in Newton's primitive narrow phase.
        wp.config.deterministic = wp.DeterministicMode.NOT_GUARANTEED
        wp.init()
        wp.set_device(args.device or config["reference_device"])
        device = wp.get_device()
        module = importlib.import_module(case["module"])
        example_class = module.Example
        parser = (
            example_class.create_parser()
            if hasattr(example_class, "create_parser")
            else newton.examples.create_parser()
        )
        example_args = parser.parse_args(case["arguments"])
        for key, value in case.get("argument_overrides", {}).items():
            setattr(example_args, key, value)
        example_args.seed = config["seed"]
        example_args.test = True
        example_args.num_frames = case["frames"]
        example_args.viewer = "null"
        viewer = ViewerNull(num_frames=case["frames"])
        setup_start = time.perf_counter()
        example = construct_example(example_class, viewer, example_args, newton, wp, config)
        wp.synchronize_device(device)
        result["setup_seconds"] = time.perf_counter() - setup_start
        solver = example.solver
        if not isinstance(solver, newton.solvers.SolverVBD):
            raise TypeError(f"Expected SolverVBD, got {type(solver).__name__}")
        result.update({
            "device": str(device),
            "device_name": device.name,
            "newton_file": newton.__file__,
            "warp_version": wp.__version__,
            "deterministic_mode": config["deterministic_mode"],
            "collision_deterministic": config["collision_deterministic"],
            "constructor_configuration": "Original SolverVBD/CollisionPipeline instances receive their public deterministic parameters; global Warp transform is disabled; upstream Example methods and tests are unchanged.",
            "precision": "float32",
            "model_counts": {
                key: int(getattr(example.model, key, 0))
                for key in ("particle_count", "body_count", "joint_count", "tri_count", "tet_count", "shape_count")
            },
            "dt": float(example.sim_dt),
            "substeps_per_frame": int(example.sim_substeps),
            "iterations": int(solver.iterations),
            "uses_captured_graph": getattr(example, "graph", None) is not None,
            "args": vars(example_args),
        })
        durations = []
        for frame in range(case["frames"]):
            frame_start = time.perf_counter()
            example.step()
            wp.synchronize_device(device)
            elapsed = time.perf_counter() - frame_start
            if frame >= config["warmup_frames"]:
                durations.append(elapsed)
            if hasattr(example, "test_post_step"):
                example.test_post_step()
        if not callable(getattr(example, "test_final", None)):
            raise RuntimeError("Official example does not provide test_final()")
        example.test_final()
        arrays = {}
        for field in ("particle_q", "particle_qd", "body_q", "body_qd"):
            array = getattr(example.state_0, field, None)
            if array is not None:
                value = array.numpy()
                if not np.isfinite(value).all():
                    raise AssertionError(f"Non-finite final state: {field}")
                arrays[field] = value
        if "body_q" in arrays and arrays["body_q"].size:
            norms = np.linalg.norm(arrays["body_q"][:, 3:7], axis=1)
            if not np.allclose(norms, 1.0, atol=1e-4, rtol=0):
                raise AssertionError("Final rigid quaternion is not normalized")
        state_path = args.output_dir / f"{name}_{args.run_index}.npz"
        np.savez_compressed(state_path, **arrays)
        result["state_file"] = state_path.name
        result["state_sha256"] = hashlib.sha256(state_path.read_bytes()).hexdigest()
        result["state_array_sha256"] = {
            field: hashlib.sha256(value.tobytes()).hexdigest() for field, value in arrays.items()
        }
        samples = np.asarray(durations)
        result["timing"] = {
            "warmup_frames": config["warmup_frames"],
            "measured_frames": len(durations),
            "synchronized_frame_seconds_p50": float(np.median(samples)),
            "synchronized_frame_seconds_p95": float(np.percentile(samples, 95)),
            "measured_total_seconds": float(samples.sum()),
            "mean_substep_seconds": float(samples.mean() / example.sim_substeps),
            "note": "Includes collision and controls; per-frame synchronization; excludes rendering and setup. Not a production benchmark.",
        }
        result["simulated_seconds"] = case["frames"] * float(example.frame_dt)
        result["official_test_final"] = "PASS"
        result["status"] = "PASS"
    except (Exception, SystemExit) as error:
        result.update(status="FAIL", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        result["wall_seconds"] = time.perf_counter() - start
        if viewer is not None:
            viewer.close()
        write_json(result_path, result)
    print(json.dumps({"case": name, "run_index": args.run_index, "status": result["status"], "report": str(result_path)}), flush=True)
    return 0 if result["status"] == "PASS" else 1


def run_suite(args: argparse.Namespace, config: dict) -> int:
    import numpy as np

    repeats = config["repeats"] if args.repeats is None else args.repeats
    if repeats < 1:
        raise ValueError("--repeats must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "config.snapshot.json", config)
    results = []
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ([args.case] if args.case else config["cases"]):
        runs = []
        for run_index in range(repeats):
            command = [
                sys.executable, str(Path(__file__).resolve()), "--worker", "--case", name,
                "--run-index", str(run_index), "--config", str(args.config.resolve()),
                "--output-dir", str(args.output_dir.resolve()),
            ]
            if args.device:
                command.extend(["--device", args.device])
            log_path = args.output_dir / f"{name}_{run_index}.log"
            report_path = args.output_dir / f"{name}_{run_index}.json"
            # A stale report must never turn a failed new process into a pass.
            if report_path.exists():
                report_path.unlink()
            print(f"Running {name}, repeat {run_index + 1}/{repeats}", flush=True)
            try:
                with log_path.open("w") as log:
                    process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=config["worker_timeout_seconds"])
                run = json.loads(report_path.read_text()) if report_path.exists() else {"status": "FAIL", "error": "Worker produced no report"}
                run["returncode"] = process.returncode
                if process.returncode:
                    run["status"] = "FAIL"
            except subprocess.TimeoutExpired:
                run = {"status": "FAIL", "error": "Worker timeout"}
            run["log"] = log_path.name
            runs.append(run)
        item = {"case": name, "runs": runs, "status": "PASS" if all(run["status"] == "PASS" for run in runs) else "FAIL"}
        if item["status"] == "PASS" and repeats >= 2:
            differences = {}
            with np.load(args.output_dir / runs[0]["state_file"]) as reference:
                for run in runs[1:]:
                    with np.load(args.output_dir / run["state_file"]) as candidate:
                        if reference.files != candidate.files:
                            raise AssertionError("Repeat state schemas differ")
                        for field in reference.files:
                            a, b = reference[field], candidate[field]
                            differences[field] = max(differences.get(field, 0.0), float(np.max(np.abs(a - b), initial=0.0)))
                            if not np.allclose(a, b, atol=config["repeatability_atol"], rtol=config["repeatability_rtol"]):
                                item["status"] = "FAIL"
            item["repeatability"] = {"status": "PASS" if item["status"] == "PASS" else "FAIL", "max_abs_errors": differences, "atol": config["repeatability_atol"], "rtol": config["repeatability_rtol"]}
        elif item["status"] == "PASS":
            item["repeatability"] = {"status": "NOT_TESTED"}
        results.append(item)
        print(f"{name}: {item['status']}", flush=True)
        write_json(args.output_dir / "summary.json", {"stage": "P0_REFERENCE_SMOKE", "cases": results, "status": "PASS" if all(item["status"] == "PASS" for item in results) else "FAIL"})
    return 0 if all(item["status"] == "PASS" for item in results) else 1


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text())
    if args.worker and not args.case:
        raise ValueError("Worker requires --case")
    return run_worker(args, config) if args.worker else run_suite(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
