"""Paired validation results for scratch and L1 fine-tune at fixed ViT widths."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from project_rank.prepare_vit_p060 import training_recipe
from project_rank.utils import load_json, save_json

SCHEMA = "vit_scratch_vs_finetune_v1"
BUDGETS = ("p080", "p060")
PROFILES = (("erank_per_image", None), ("erank_pooled", None), ("uniform", None), ("random", 1001))
REUSED_PAIR = ("p060", "erank_per_image", None)


def finetune_recipe(base: dict[str, Any], manifest: dict[str, Any], initialization: str) -> dict[str, Any]:
    return {
        **training_recipe(base), "resume_from": initialization, "epochs": manifest["fine_tune_epochs"],
        "learning_rate": base["learning_rate"] * manifest["fine_tune_lr_ratio"],
        "warmup_epochs": manifest["fine_tune_warmup_epochs"],
    }


def summarize_finetunes(manifest: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = []
    baseline = manifest["source_validation_accuracy"]
    for run in runs:
        scratch = run["scratch"]
        history = load_json(Path(scratch["result_dir"]) / "history.json")
        best = max(history, key=lambda row: row["validation"]["accuracy"])
        initial = run["initial_validation"]
        scratch_acc, tuned_acc = best["validation"]["accuracy"], run["validation_accuracy"]
        pairs.append({
            "budget": run["budget"], "method": run["width_rule"], "architecture_seed": run["architecture_seed"],
            "inner_widths": run["inner_widths"], "parameters": run["parameters"], "macs_per_image": run["macs_per_image"],
            "scratch_run": scratch["name"], "finetune_run": run["name"],
            "reused_finetune": run["reused_from_stage_d"], "initial_accuracy": initial["accuracy"],
            "initial_loss": initial["loss"], "scratch_accuracy": scratch_acc,
            "scratch_loss": best["validation"]["loss"], "scratch_best_epoch": best["epoch"],
            "scratch_epochs": len(history), "scratch_training_seconds": sum(r["train"]["seconds"] for r in history),
            "finetune_accuracy": tuned_acc, "finetune_loss": run["validation_loss"],
            "finetune_best_epoch": run["best_epoch"], "finetune_epochs": run["epochs_completed"],
            "finetune_training_seconds": run["training_seconds"],
            "finetune_minus_initial_pp": 100 * (tuned_acc - initial["accuracy"]),
            "finetune_minus_scratch_pp": 100 * (tuned_acc - scratch_acc),
            "scratch_minus_baseline_pp": 100 * (scratch_acc - baseline),
            "finetune_minus_baseline_pp": 100 * (tuned_acc - baseline),
        })
    return {
        "schema": "vit_scratch_vs_finetune_validation_v1", "train_seed": manifest["train_seed"],
        "protocol_id": manifest["protocol_id"], "test_evaluated": False,
        "validation_samples": manifest["validation_samples"],
        "source_checkpoint": manifest["source_checkpoint"], "source_sha256": manifest["source_sha256"],
        "baseline_validation_accuracy": baseline, "physical_finetunes": runs, "pairs": pairs,
    }


def write_finetune_summary(summary: dict[str, Any], destination: Path) -> Path:
    path = destination / "scratch_vs_finetune_validation.json"
    save_json(summary, path)
    pairs = summary["pairs"]
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows({**row, "inner_widths": " ".join(map(str, row["inner_widths"]))} for row in pairs)
    return path
