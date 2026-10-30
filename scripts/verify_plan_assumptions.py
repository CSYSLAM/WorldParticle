"""Reproduce two implementation constraints without changing the research goal."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/p0_plan_probes.json")
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args()
    source = ROOT / "models/layers/merge.py"
    spec = importlib.util.spec_from_file_location("p0_merge", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generator = torch.Generator().manual_seed(args.seed)
    features = torch.randn(1, 8, 4, dtype=torch.float64, generator=generator)
    permutation = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6])
    merge, unmerge = module.k_partite_soft_matching(features, k=2)
    shuffled_merge, shuffled_unmerge = module.k_partite_soft_matching(features[:, permutation], k=2)
    original = unmerge(merge(features))
    restored = shuffled_unmerge(shuffled_merge(features[:, permutation]))[:, torch.argsort(permutation)]
    permutation_error = float((original - restored).abs().max())

    hessian = torch.full((3, 3), 0.75, dtype=torch.float64)
    hessian.fill_diagonal_(1.0)
    start = torch.ones(3, dtype=torch.float64)
    proposed = start - hessian @ start
    energy_before = float(0.5 * start @ hessian @ start)
    energy_after = float(0.5 * proposed @ hessian @ proposed)
    passed = permutation_error > 1e-6 and abs(energy_before - 3.75) < 1e-12 and abs(energy_after - 8.4375) < 1e-12
    data = {
        "status": "PASS" if passed else "FAIL", "seed": args.seed, "device": "cpu", "dtype": "float64",
        "merge_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "merge_order_dependence": {"max_abs_error": permutation_error, "interpretation": "The original modulo-index partition changes under permutation. This is a component probe, not a trained-model accuracy test; the target remains permutation consistency."},
        "synchronous_update_counterexample": {"energy_before": energy_before, "energy_after": energy_after, "hessian_eigenvalues": torch.linalg.eigvalsh(hessian).tolist()},
        "dense_trace_memory_estimate": {str(n): {"bytes_fp32": n*n*4, "GiB_fp32": n*n*4/2**30} for n in (10000, 100000)},
        "memory_note": "Array-size calculation only; no large allocation or GPU timing is performed.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
