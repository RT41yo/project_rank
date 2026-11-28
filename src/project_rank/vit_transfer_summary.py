"""Validation comparison of three neuron masks at one frozen ViT profile."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from project_rank.utils import load_json, save_json

SCHEMA = "vit_fixed_width_transfer_v1"
BUDGET = "p035"
WIDTH_RULE = "erank_per_image"
METHODS = ("l1", "random", "erank_subspace")
MASK_SEED = 2001


def mask_seed(method: str) -> int | None:
    return MASK_SEED if method == "random" else None


def summarize_transfer(manifest: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    scratch = manifest["scratch"]
    history = load_json(Path(scratch["result_dir"]) / "history.json")
    best = max(history, key=lambda row: row["validation"]["accuracy"])
    scratch_acc = best["validation"]["accuracy"]
    baseline_acc = manifest["source_validation_accuracy"]
    random = next(run for run in runs if run["transfer_method"] == "random")
    rows = []
    for run in runs:
        initial, tuned = run["initial_validation"], run["validation_accuracy"]
        rows.append({
            "transfer_method": run["transfer_method"], "mask_seed": run["mask_seed"],
            "parameters": run["parameters"], "macs_per_image": run["macs_per_image"],
            "initial_accuracy": initial["accuracy"], "initial_loss": initial["loss"],
            "finetune_accuracy": tuned, "finetune_loss": run["validation_loss"],
            "finetune_best_epoch": run["best_epoch"], "finetune_epochs": run["epochs_completed"],
            "scratch_accuracy": scratch_acc, "baseline_accuracy": baseline_acc,
            "finetune_minus_initial_pp": 100 * (tuned - initial["accuracy"]),
            "initial_minus_random_mask_pp": 100 * (initial["accuracy"] - random["initial_validation"]["accuracy"]),
            "finetune_minus_random_mask_pp": 100 * (tuned - random["validation_accuracy"]),
            "finetune_minus_scratch_pp": 100 * (tuned - scratch_acc),
            "finetune_minus_baseline_pp": 100 * (tuned - baseline_acc),
        })
    return {
        "schema": "vit_fixed_width_transfer_validation_v1", "test_evaluated": False,
        **{key: manifest[key] for key in (
            "budget", "width_rule", "inner_widths", "protocol_id", "train_seed", "validation_samples",
            "calibration_excludes_cls", "source_checkpoint", "source_sha256", "source_validation_accuracy",
        )},
        "scratch": {**scratch, "validation_accuracy": scratch_acc, "validation_loss": best["validation"]["loss"],
                    "best_epoch": best["epoch"]},
        "physical_finetunes": runs, "methods": rows,
    }


def write_transfer_summary(summary: dict[str, Any], destination: Path) -> Path:
    path = destination / f"{summary['budget']}_transfer_validation.json"
    save_json(summary, path)
    rows = summary["methods"]
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path
