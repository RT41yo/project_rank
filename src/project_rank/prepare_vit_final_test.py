"""Freeze the official-test evaluation set from completed validation studies; no evaluation."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from project_rank.prepare_vit_grid import METHODS, RANDOM_SEEDS
from project_rank.prepare_vit_p060 import config_sha256, file_sha256
from project_rank.run_vit_study import run_complete
from project_rank.utils import load_json, save_json
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters

BUDGETS = ("p090", "p080", "p070", "p060", "p050", "p040", "p035")
STEPS = (("p080", "p060"), ("p060", "p040"), ("p040", "p035"))
DEFAULT = Path("configs/vit/final_test/manifest.json")


class EvaluationSet:
    """A checkpoint is measured once; comparison rows refer to its evaluation ID."""

    def __init__(self, spec: ViTSpec) -> None:
        self.spec = spec
        self.points: dict[str, dict[str, Any]] = {}
        self.paths: dict[Path, str] = {}

    def add(self, row: dict[str, Any], *, initial: bool = False) -> str:
        result = Path(row["result_dir"])
        path = Path(row["initial_checkpoint"]) if initial else result / "best.pt"
        expected_hash = row["initial_sha256"] if initial else row.get("best_sha256", row.get("reused_best_sha256"))
        frozen_path = path.resolve()
        if frozen_path in self.paths:
            key = self.paths[frozen_path]
            point = self.points[key]
            if (point["config_sha256"] != row["config_sha256"] or point["kind"] != ("initial" if initial else "best")
                    or point["inner_widths"] != row["inner_widths"]
                    or point["mode"] != row["mode"] or point["parameters"] != row["parameters"]
                    or point["macs_per_image"] != row["macs_per_image"]
                    or (expected_hash is not None and expected_hash != point["checkpoint_sha256"])):
                raise ValueError(f"Inconsistent repeated reference to {path}")
            return key
        config = load_json(row["config"])
        widths = row["inner_widths"]
        digest = file_sha256(path)
        if (config_sha256(config) != row["config_sha256"] or config["output_dir"] != row["result_dir"]
                or config["dataset"] != "cifar10" or config["model_spec"] != self.spec.to_dict()
                or config["inner_widths"] != widths or config["epochs"] != row["epochs"]
                or config.get("overwrite") or bool(config.get("resume_from")) != (row["mode"] == "finetune")
                or (expected_hash is not None and expected_hash != digest)
                or row["parameters"] != count_vit_parameters(widths, self.spec)
                or row["macs_per_image"] != count_vit_macs(widths, self.spec)
                or not run_complete(config)):
            raise ValueError(f"Incompatible or incomplete frozen run: {row['name']}")
        if initial:
            validation = load_json(row["initial_validation"])
            metrics = validation["metrics"]
            if (config["resume_from"] != str(path) or validation["initial_sha256"] != digest
                    or validation["config_sha256"] != row["config_sha256"] or metrics["split"] != "validation"
                    or metrics["samples"] != 5000):
                raise ValueError(f"Initial evaluation provenance mismatch: {row['name']}")
            epoch = 0
        else:
            best = max(load_json(result / "history.json"), key=lambda r: r["validation"]["accuracy"])
            epoch, metrics = best["epoch"], best["validation"]
        if not 0 <= metrics["accuracy"] <= 1 or not math.isfinite(metrics["loss"]):
            raise ValueError(f"Invalid validation reference for {row['name']}")
        key = f"{row['name']}:{'initial' if initial else 'best'}"
        if key in self.points:
            raise ValueError(f"Duplicate evaluation ID: {key}")
        self.paths[frozen_path] = key
        self.points[key] = {
            "id": key, "kind": "initial" if initial else "best", "mode": row["mode"], "config": row["config"],
            "config_sha256": row["config_sha256"], "checkpoint": str(path), "checkpoint_sha256": digest,
            "checkpoint_epoch": epoch, "train_seed": config["seed"], "inner_widths": widths,
            "parameters": row["parameters"], "macs_per_image": row["macs_per_image"],
            "validation_accuracy": metrics["accuracy"], "validation_loss": metrics["loss"],
        }
        return key

    def matched(self, left: str, right: str) -> None:
        a, b = (self.points[k] for k in (left, right))
        if a["inner_widths"] != b["inner_widths"] or a["train_seed"] != b["train_seed"]:
            raise ValueError(f"Comparison requires identical widths and seed: {left}, {right}")


def _logical_points(evaluations: EvaluationSet, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for run in manifest["experiments"]:
        key = evaluations.add(run)
        seed = run.get("train_seed", manifest.get("train_seed"))
        if seed != evaluations.points[key]["train_seed"] or run["mode"] != "scratch":
            raise ValueError(f"Expected scratch for the declared seed: {run['name']}")
        rows.extend({**alias, "budget": run.get("budget", manifest["budget"]), "train_seed": seed, "evaluation": key}
                    for alias in run["aliases"])
    keys = [(r["budget"], r["method"], r["architecture_seed"], r["train_seed"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate logical comparison point")
    return rows


def freeze(config_root: Path) -> dict[str, Any]:
    inputs: list[dict[str, str]] = []

    def read(relative: str, schema: str, *, anchor: dict[str, Any] | None = None) -> dict[str, Any]:
        path = config_root / relative / "manifest.json"
        doc = load_json(path)
        if (doc["schema"] != schema or doc["test_policy"] not in (
            "validation_only", "validation_only_until_experiment_design_frozen",
        ) or (anchor and any(doc[key] != anchor[key] for key in (
            "source_sha256", "source_checkpoint", "protocol_id", "model_spec", "calibration_samples",
        )))):
            raise ValueError(f"Unexpected source study: {path}")
        inputs.append({"path": str(path), "sha256": file_sha256(path)})
        return doc

    anchor = read("p090_grid_seed1", "vit_scratch_grid_v1")
    if anchor["calibration_samples"] != 5000 or anchor["model_spec"]["type"] != "vit_tiny_cifar":
        raise ValueError("Expected the ViT/CIFAR-10 study")
    spec = ViTSpec(**{k: v for k, v in anchor["model_spec"].items() if k != "type"})
    evaluation = EvaluationSet(spec)
    grid = []
    expected = {(method, None) for method in METHODS} | {("random", seed) for seed in RANDOM_SEEDS}
    for budget in BUDGETS:
        doc = anchor if budget == "p090" else read(f"{budget}_grid_seed1", "vit_scratch_grid_v1", anchor=anchor)
        rows = _logical_points(evaluation, doc)
        if doc["budget"] != budget or {(r["method"], r["architecture_seed"]) for r in rows} != expected or any(
            r["train_seed"] != 1 or r["budget"] != budget for r in rows
        ):
            raise ValueError(f"Incomplete or incompatible full grid at {budget}")
        grid.extend(rows)
    grid_index = {(row["budget"], row["method"], row["architecture_seed"]): row["evaluation"] for row in grid}

    repeats = {}
    baseline_ids: dict[int, str] = {}
    for budget, methods in (
        ("p060", {*METHODS, "random", "baseline"}), ("p050", {"erank_per_image", "uniform", "random", "baseline"}),
    ):
        doc = read(f"{budget}_repeats", "vit_seed_repeats_v1", anchor=anchor)
        rows = _logical_points(evaluation, doc)
        expected_repeats = {("full" if method == "baseline" else budget, method, 1001 if method == "random" else None, seed)
                            for method in methods for seed in (1, 2, 3)}
        if {(r["budget"], r["method"], r["architecture_seed"], r["train_seed"]) for r in rows} != expected_repeats:
            raise ValueError(f"Unexpected repeat coverage at {budget}")
        for r in rows:
            key, seed, method = r["evaluation"], r["train_seed"], r["method"]
            if method == "baseline":
                if (baseline_ids.setdefault(seed, key) != key
                        or tuple(evaluation.points[key]["inner_widths"]) != spec.default_widths):
                    raise ValueError("Repeat studies must use the same full baseline per seed")
            else:
                ref = grid_index[budget, method, r["architecture_seed"]]
                if (evaluation.points[key]["inner_widths"] != evaluation.points[ref]["inner_widths"]
                        or (seed == 1 and key != ref)):
                    raise ValueError("Repeats must reuse the seed-1 architecture")
        repeats[budget] = rows
    baseline = evaluation.points[baseline_ids[1]]
    if baseline["checkpoint_sha256"] != anchor["source_sha256"] or baseline["checkpoint"] != anchor["source_checkpoint"]:
        raise ValueError("Expected the same full seed-1 baseline as the grid")

    masks = []
    for budget, relative, schema in (
        ("p060", "p060_stage_d_seed1", "vit_stage_d_v1"), ("p035", "p035_transfer_seed1", "vit_fixed_width_transfer_v1"),
    ):
        doc = read(relative, schema, anchor=anchor)
        runs = [run for run in doc["experiments"] if run["mode"] == "finetune"]
        if len(runs) != 3 or {run["transfer_method"] for run in runs} != {"l1", "random", "erank_subspace"}:
            raise ValueError(f"Expected the three fixed-width mask controls at {budget}")
        scratch = grid_index[budget, "erank_per_image", None]
        for run in runs:
            if (run["budget"] != budget or run["width_rule"] != "erank_per_image"
                    or run["mask_seed"] != (2001 if run["transfer_method"] == "random" else None)):
                raise ValueError("Unexpected mask setup")
            best, initial = evaluation.add(run), evaluation.add(run, initial=True)
            evaluation.matched(scratch, best)
            masks.append({"budget": budget, "method": run["transfer_method"], "mask_seed": run["mask_seed"],
                          "scratch": scratch, "initial": initial, "best": best, "baseline": baseline_ids[1]})

    pairs = []
    doc = read("scratch_vs_finetune_seed1", "vit_scratch_vs_finetune_v1", anchor=anchor)
    for run in doc["experiments"]:
        budget, method, seed = (run[key] for key in ("budget", "width_rule", "architecture_seed"))
        scratch = grid_index[budget, method, seed]
        if run["mode"] != "finetune" or run["transfer_method"] != "l1" or run["mask_seed"] is not None:
            raise ValueError("Expected the frozen L1 fine-tune pairs")
        best, initial = evaluation.add(run), evaluation.add(run, initial=True)
        evaluation.matched(scratch, best)
        pairs.append({"budget": budget, "method": method, "architecture_seed": seed,
                      "scratch": scratch, "initial": initial, "best": best})
    expected_pairs = {(b, m, 1001 if m == "random" else None) for b in ("p080", "p060")
                      for m in ("erank_per_image", "erank_pooled", "uniform", "random")}
    if len(pairs) != len(expected_pairs) or {(r["budget"], r["method"], r["architecture_seed"]) for r in pairs} != expected_pairs:
        raise ValueError("Incomplete scratch/L1 pairs")

    iterative = []
    parent = grid_index["p080", "erank_per_image", None]
    for source, target in STEPS:
        doc = read(f"iterative_seed1/step_{source}_to_{target}", "vit_iterative_step_v1", anchor=anchor)
        if (doc["source_budget"] != source or doc["budget"] != target or doc["criterion"] != "erank_per_image"
                or evaluation.add(doc["parent_scratch"]) != parent):
            raise ValueError("Invalid iterative scratch lineage")
        scratch_run, = [r for r in doc["experiments"] if r["mode"] == "scratch"]
        tune_run, = [r for r in doc["experiments"] if r["mode"] == "finetune"]
        one_shot = grid_index[target, "erank_per_image", None]
        if evaluation.add(doc["one_shot_scratch"]) != one_shot:
            raise ValueError("Wrong one-shot control")
        scratch = evaluation.add(scratch_run)
        best, initial = evaluation.add(tune_run), evaluation.add(tune_run, initial=True)
        evaluation.matched(scratch, best)
        if any(evaluation.points[scratch][key] != evaluation.points[one_shot][key]
               for key in ("parameters", "macs_per_image", "train_seed")):
            raise ValueError("The completed iterative models must match one-shot counts at every budget")
        iterative.append({"source_budget": source, "budget": target, "parent_scratch": parent,
                          "one_shot_scratch": one_shot, "scratch": scratch, "initial": initial, "best": best})
        parent = scratch

    return {
        "schema": "vit_final_test_manifest_v1", "dataset": "cifar10", "split": "test", "expected_samples": 10000,
        "protocol_id": anchor["protocol_id"], "model_spec": spec.to_dict(), "input_manifests": inputs,
        "policy": {
            "selection": "fixed completed studies and validation-best epochs; no choice based on test",
            "metrics": ["accuracy", "loss"], "accuracy_delta_unit": "percentage_points",
            "baseline_pairing": "same train_seed", "best_checkpoint_tie": "first validation-accuracy maximum",
            "grid_random_summary": "mean/sample SD/min/max across ten architecture seeds, not training variability",
            "repeat_summary": "paired deltas by train_seed with mean and sample SD; same official test images",
            "repeat_controls": ["full_baseline", "random_arch1001", "uniform"],
            "p050_practical_tolerance_pp": 0.5,
            "tolerance_interpretation": "descriptive threshold, not statistical equivalence or test-based selection",
            "fixed_width_mask_primary": "erank_subspace minus random, before and after fine-tune; L1 control",
            "iterative_primary": "iterative scratch minus one-shot scratch at equal parameter and MAC budget",
            "excluded_validation_only": ["sgd_pilot", "layer_sensitivity", "rank_dynamics"],
            "benchmark": "synthetic inputs; reuse measured speed, no test-derived profile selection",
        },
        "comparisons": {"full_baselines": {str(k): v for k, v in baseline_ids.items()}, "grid": grid, "repeats": repeats,
                        "fixed_width_masks": masks, "scratch_vs_finetune": pairs, "iterative": iterative},
        "evaluations": list(evaluation.points.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze ViT test evaluations and comparisons without opening test")
    parser.add_argument("--config-root", type=Path, default=Path("configs/vit"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--verify", action="store_true", help="Verify the frozen manifest without changing it")
    args = parser.parse_args()
    if not args.verify and args.output.exists():
        parser.error("Destination exists; use --verify instead of overwriting")
    manifest = freeze(args.config_root)
    if args.verify:
        if load_json(args.output) != manifest:
            raise ValueError("Frozen final manifest does not match the completed studies")
    else:
        save_json(manifest, args.output)
    print(f"{'Verified' if args.verify else 'Frozen'} {len(manifest['evaluations'])} evaluations: {args.output}. No test loaded.")


if __name__ == "__main__":
    main()
