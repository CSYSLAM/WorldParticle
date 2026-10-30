"""Capture actual P0 runtime versions, source hashes, and CUDA availability."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("newton", "warp-lang", "torch", "open3d", "flash-attn", "numpy", "pytorch-lightning")
AUDITED_FILES = {
    "worldparticle": [
        "trajectory_model.py", "TrajDataset.py", "config.yaml", "LICENSE",
        "models/particle_network_cross_attn_feat.py", "models/cross_attn_feat.py",
        "models/super_particle_layers.py", "models/layers/attention.py", "models/layers/merge.py",
    ],
    "newton": [
        "pyproject.toml", "LICENSE.md", "newton/_src/sim/builder.py",
        "newton/_src/sim/state.py", "newton/_src/sim/collide.py", "newton/_src/geometry/narrow_phase.py",
        "newton/_src/solvers/vbd/solver_vbd.py", "newton/_src/solvers/vbd/particle_vbd_kernels.py",
        "newton/_src/solvers/vbd/rigid_vbd_kernels.py", "newton/_src/solvers/vbd/tri_mesh_collision.py",
        "newton/_src/solvers/vbd/interval_arithmetic.py", "newton/tests/test_solver_vbd.py",
    ],
}


def command(args: list[str], *, cwd: Path | None = None) -> dict:
    try:
        process = subprocess.run(args, cwd=cwd, text=True, capture_output=True, timeout=30)
        return {"command": args, "returncode": process.returncode, "stdout": process.stdout.strip(), "stderr": process.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": args, "error": str(error)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_probe(name: str) -> dict:
    packages = {}
    for package in PACKAGES:
        try:
            distribution = importlib.metadata.distribution(package)
            record = distribution.read_text("RECORD")
            packages[package] = {
                "version": distribution.version,
                "direct_url": distribution.read_text("direct_url.json"),
                "distribution_record_sha256": hashlib.sha256(record.encode()).hexdigest() if record else None,
                "upstream_commit": None,
                "commit_note": "Wheel metadata does not supply an upstream commit; version and distribution record are captured.",
            }
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    result = {"name": name, "python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": packages, "imports": {}}
    modules = ("torch", "open3d", "flash_attn", "warp") if name == "worldparticle" else ("warp", "newton")
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
            detail = {"status": "PASS", "file": module.__file__, "version": getattr(module, "__version__", None)}
            if module_name == "torch":
                detail.update(cuda_build=module.version.cuda, cuda_available=module.cuda.is_available(), upstream_commit=module.version.git_version)
                if module.cuda.is_available():
                    detail["gpu_name"] = module.cuda.get_device_name(0)
            elif module_name == "warp":
                module.config.kernel_cache_dir = str(ROOT / ".local/p0/warp-cache")
                module.init()
                detail["devices"] = [str(device) for device in module.get_devices()]
            elif module_name == "open3d":
                from open3d.ml.torch import ops
                detail["torch_radius_search_available"] = callable(ops.radius_search)
            result["imports"][module_name] = detail
        except Exception as error:
            result["imports"][module_name] = {"status": "FAIL", "error": f"{type(error).__name__}: {error}"}
    return result


def audit_sources(config: dict) -> dict:
    sources = {}
    for name, root in {"worldparticle": ROOT, "newton": Path(config["newton_root"])}.items():
        sources[name] = {
            "root": str(root),
            "head": command(["git", "rev-parse", "HEAD"], cwd=root)["stdout"],
            "tracked_diff": command(["git", "diff", "--stat", "HEAD"], cwd=root)["stdout"],
            "files": {relative: sha256(root / relative) for relative in AUDITED_FILES[name]},
        }
    return sources


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=["worldparticle", "reference"])
    parser.add_argument("--finalize", action="store_true", help="Evaluate P0 gates from saved actual results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/p0.json")
    parser.add_argument("--plan", type=Path, default=ROOT / "docs/plans/WorldParticle_VBD_Replacement_Plan_v4.1.md")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.runtime:
        data = runtime_probe(args.runtime)
        output = args.output or ROOT / f"reports/p0_runtime_{args.runtime}.json"
    else:
        data = {
            "stage": "P0", "status": "RUNNING", "checkpoint": "N/A",
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_sha256": sha256(args.config),
            "plan": {"path": str(args.plan.relative_to(ROOT)), "sha256": sha256(args.plan)},
            "sources": audit_sources(config),
            "gpu": command(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv,noheader"]),
            "nvcc": command(["/usr/local/cuda/bin/nvcc", "--version"]),
            "runtimes": {},
        }
        for name in ("worldparticle", "reference"):
            path = ROOT / f"reports/p0_runtime_{name}.json"
            data["runtimes"][name] = json.loads(path.read_text()) if path.exists() else {"status": "NOT_CAPTURED"}
        data["release_source_mapping"] = {
            "warp": {"version": "1.17.0", "tag": "v1.17.0", "tag_commit": "f4c57f26f1e3936a89afd283e39fcabf6d548dc7", "evidence": "git ls-remote https://github.com/NVIDIA/warp.git refs/tags/v1.17.0 refs/tags/v1.17.0^{}", "wheel_build_commit_verified": False}
        }
        if args.finalize:
            def read_report(relative):
                path = ROOT / relative
                return json.loads(path.read_text()) if path.exists() else {}

            summary = read_report("reports/p0_reference/summary.json")
            cases = summary.get("cases", [])
            checks = {
                "five_reference_categories": {item["case"] for item in cases} == set(config["cases"]) and summary.get("status") == "PASS",
                "reference_repeatability": len(cases) == 5 and all(item.get("repeatability", {}).get("status") == "PASS" and len(item["runs"]) >= 2 for item in cases),
                "runtime_imports": all(data["runtimes"][name].get("imports") and all(item["status"] == "PASS" for item in data["runtimes"][name]["imports"].values()) for name in ("worldparticle", "reference")),
                "torch_warp_bridge": read_report("reports/p0_torch_warp_bridge.json").get("status") == "PASS",
                "implementation_probes": read_report("reports/p0_plan_probes.json").get("status") == "PASS",
                "reference_source_pin": data["sources"]["newton"]["head"] == config["newton_sha"] and not data["sources"]["newton"]["tracked_diff"],
                "existing_checkpoint_hashed": read_report("reports/p0_assets.json").get("status") == "PRESENT_HASHED_NOT_EXECUTED",
            }
            data["checks"] = checks
            data["status"] = "PASS" if all(checks.values()) else "FAIL"
            data["next_stage"] = "P1" if data["status"] == "PASS" else "P0"
            data["not_established"] = ["Converged teacher accuracy and discrete target (P1)", "Complete joint/drive/limit/history and restart coverage", "New learned solver or shared checkpoint", "DAT or inversion safety proof (P3)", "Production speedup"]
        output = args.output or ROOT / "reports/P0_environment.json"
        lock = {
            "format": "P0 environment evidence, not an installer lockfile",
            "plan": data["plan"], "sources": data["sources"], "runtimes": data["runtimes"],
            "gpu": data["gpu"], "nvcc": data["nvcc"],
            "release_source_mapping": data["release_source_mapping"],
            "limitations": ["Wheel upstream commits and archive hashes are unavailable unless explicitly present in distribution metadata.", "Original WorldParticle environment.yaml is a declared environment; captured runtimes are the actual environments used."],
        }
        lock_path = ROOT / "configs/environment.lock"
        lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(output)
    imports = data.get("imports", {})
    return 1 if any(item["status"] != "PASS" for item in imports.values()) or data.get("status") == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
