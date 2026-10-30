"""Inventory VBD example source entry points without importing or executing them.

This records direct constructors and indirect SolverVBD class references. Mode
selection, assets, and other solver components remain explicit review items.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def symbol_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def inspect_example(path: Path, source_root: Path) -> dict | None:
    content = path.read_text()
    tree = ast.parse(content, filename=str(path))
    aliases = {"SolverVBD"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            aliases.update(alias.asname or alias.name for alias in node.names if alias.name == "SolverVBD")
    references = sorted({node.lineno for node in ast.walk(tree) if isinstance(node, (ast.Name, ast.Attribute)) and symbol_name(node) in aliases})
    if not references:
        return None
    constructors = sorted({node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and symbol_name(node.func) in aliases})
    choices = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and symbol_name(node.func) == "add_argument":
            if not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value != "--solver":
                continue
            for keyword in node.keywords:
                if keyword.arg == "choices":
                    try:
                        value = ast.literal_eval(keyword.value)
                        if isinstance(value, (list, tuple)):
                            choices = value
                    except (ValueError, TypeError):
                        pass
    relative = path.relative_to(source_root)
    module = ".".join(relative.with_suffix("").parts)
    return {
        "id": ".".join(relative.with_suffix("").parts[2:]),
        "category": relative.parts[2],
        "module": module,
        "source": str(relative),
        "source_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "vbd_constructor_lines": constructors,
        "vbd_reference_lines": references,
        "literal_solver_choices": choices,
        "suggested_arguments": ["--solver", "vbd"] if "vbd" in choices else [],
        "mode_review": "REQUIRED: static discovery does not establish active runtime path; coupled demos may have non-VBD components",
        "reference_status": "NOT_RUN",
        "model_status": "NOT_IMPLEMENTED",
        "comparison_status": "NOT_RUN",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--newton-root", type=Path, default=Path("/home/oem/code/engine/newton"))
    parser.add_argument("--output", type=Path, default=ROOT / "configs/vbd_demo_inventory.json")
    args = parser.parse_args()
    root = args.newton_root.resolve()
    examples = []
    for path in sorted((root / "newton/examples").rglob("example_*.py")):
        item = inspect_example(path, root)
        if item is not None:
            examples.append(item)
    data = {
        "schema_version": 1,
        "newton_root": str(root),
        "newton_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "acceptance_spec": "docs/acceptance_v1.md",
        "discovery": "AST references to SolverVBD, including directly imported aliases; comments and filenames alone do not qualify",
        "coverage_limit": "Static candidate inventory, not an exhaustive solver-mode list or proof of actual VBD execution. Indirect wrappers require manual review; nothing is silently marked out of scope.",
        "candidate_count": len(examples),
        "categories": dict(sorted(Counter(item["category"] for item in examples).items())),
        "examples": examples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({"candidate_count": len(examples), "categories": data["categories"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
