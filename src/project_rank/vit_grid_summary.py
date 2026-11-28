"""Validation-only aggregation: one row per logical method/architecture seed."""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from project_rank.utils import save_json


def summarize_grid(manifest: dict[str, Any], physical_runs: list[dict[str, Any]]) -> dict[str, Any]:
    points = [
        {
            **alias, "run": run["name"], "inner_widths": run["inner_widths"],
            **{key: run[key] for key in (
                "parameters", "macs_per_image", "best_epoch", "validation_accuracy",
                "validation_loss", "training_seconds", "reused_from_stage_d",
            )},
        }
        for run in physical_runs for alias in run["aliases"]
    ]
    identities = {(p["method"], p["architecture_seed"]) for p in points}
    if len(points) != manifest["logical_points"] or len(identities) != len(points):
        raise ValueError("Logical grid coverage differs from manifest")
    random = [p["validation_accuracy"] for p in points if p["method"] == "random"]
    random_mean = mean(random)
    for point in points:
        point["delta_vs_random_mean_pp"] = 100 * (point["validation_accuracy"] - random_mean)
        point["delta_vs_full_baseline_pp"] = 100 * (
            point["validation_accuracy"] - manifest["source_validation_accuracy"]
        )
    return {
        "schema": "vit_scratch_grid_validation_v1", "budget": manifest["budget"],
        "protocol_id": manifest["protocol_id"], "train_seed": manifest["train_seed"],
        "source_checkpoint": manifest["source_checkpoint"], "source_sha256": manifest["source_sha256"],
        "reference_parameters": manifest["reference_parameters"], "test_evaluated": False,
        "validation_samples": manifest["calibration_samples"],
        "baseline": {"validation_accuracy": manifest["source_validation_accuracy"],
                     "parameters": manifest["full_parameters"], "macs_per_image": manifest["full_macs_per_image"]},
        "random_summary": {"count": len(random), "mean_accuracy": random_mean,
                           "sample_std_accuracy": stdev(random), "min_accuracy": min(random),
                           "max_accuracy": max(random)},
        "physical_runs": physical_runs, "logical_points": points,
    }


def write_grid_summary(summary: dict[str, Any], destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    stem = f"{summary['budget']}_grid_validation"
    summary_path = destination / f"{stem}.json"
    save_json(summary, summary_path)
    points = summary["logical_points"]
    with (destination / f"{stem}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows({**point, "inner_widths": " ".join(map(str, point["inner_widths"]))}
                         for point in points)
    return summary_path
