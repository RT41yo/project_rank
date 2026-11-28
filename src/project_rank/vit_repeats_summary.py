"""Summarize validation variability for fixed ViT profiles across training seeds."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from project_rank.utils import save_json


def summarize_repeats(manifest: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    seeds = manifest["train_seeds"]
    profiles = [(p["method"], p["architecture_seed"]) for p in manifest["logical_profiles"]]
    points = {}
    for run in runs:
        for alias in run["aliases"]:
            key = (alias["method"], alias["architecture_seed"], run["train_seed"])
            if key in points:
                raise ValueError(f"Duplicate repeat point: {key}")
            points[key] = run
    if set(points) != {(method, arch, seed) for method, arch in profiles for seed in seeds}:
        raise ValueError("Incomplete repeat coverage")
    baseline = [points["baseline", None, seed]["validation_accuracy"] for seed in seeds]
    random = [points["random", 1001, seed]["validation_accuracy"] for seed in seeds]
    tolerance = manifest.get("practical_tolerance_pp")
    table = []
    for method, arch in profiles:
        rows = [points[method, arch, seed] for seed in seeds]
        if len({tuple(row["inner_widths"]) for row in rows}) != 1:
            raise ValueError(f"Widths changed between repeats: {method}, {arch}")
        accuracies = [row["validation_accuracy"] for row in rows]
        entry = {
            "method": method, "architecture_seed": arch,
            "parameters": rows[0]["parameters"], "macs_per_image": rows[0]["macs_per_image"],
            "inner_widths": rows[0]["inner_widths"],
            "by_seed": {str(seed): {key: row[key] for key in (
                "name", "best_epoch", "validation_accuracy", "validation_loss",
            )} for seed, row in zip(seeds, rows, strict=True)},
            "mean_accuracy": mean(accuracies), "sample_std_accuracy": stdev(accuracies),
            "mean_paired_delta_vs_baseline_pp": 100 * mean(a - b for a, b in zip(accuracies, baseline, strict=True)),
            "mean_paired_delta_vs_random_arch1001_pp": 100 * mean(a - b for a, b in zip(accuracies, random, strict=True)),
        }
        if tolerance is not None:
            for seed, accuracy, reference, control in zip(seeds, accuracies, baseline, random, strict=True):
                delta = 100 * (accuracy - reference)
                entry["by_seed"][str(seed)].update(
                    delta_vs_baseline_pp=delta,
                    delta_vs_random_arch1001_pp=100 * (accuracy - control),
                    within_practical_tolerance=delta >= -tolerance or math.isclose(
                        delta, -tolerance, rel_tol=0, abs_tol=1e-10,
                    ),
                )
        table.append(entry)
    return {
        "schema": "vit_seed_repeats_validation_v1", "budget": manifest["budget"],
        "protocol_id": manifest["protocol_id"], "train_seeds": seeds, "source_grid": manifest["source_grid"],
        "data_split_changes_with_seed": manifest["data_split_changes_with_seed"],
        "fixed_profiles": True, "validation_samples_per_seed": manifest["calibration_samples"],
        "test_evaluated": False, "physical_runs": runs, "profiles": table,
        **({"practical_tolerance_pp": tolerance} if tolerance is not None else {}),
    }


def write_repeats_summary(summary: dict[str, Any], destination: Path) -> Path:
    stem = f"{summary['budget']}_repeats_validation"
    summary_path = destination / f"{stem}.json"
    save_json(summary, summary_path)
    table = []
    for profile in summary["profiles"]:
        row = {
            "method": profile["method"], "architecture_seed": profile["architecture_seed"],
            "parameters": profile["parameters"], "macs_per_image": profile["macs_per_image"],
            **{f"seed{seed}_accuracy": point["validation_accuracy"] for seed, point in profile["by_seed"].items()},
            **{key: profile[key] for key in (
                "mean_accuracy", "sample_std_accuracy", "mean_paired_delta_vs_baseline_pp",
                "mean_paired_delta_vs_random_arch1001_pp",
            )},
        }
        if "practical_tolerance_pp" in summary:
            row["practical_tolerance_pp"] = summary["practical_tolerance_pp"]
            for seed, point in profile["by_seed"].items():
                row.update({f"seed{seed}_{key}": point[key] for key in (
                    "delta_vs_baseline_pp", "delta_vs_random_arch1001_pp", "within_practical_tolerance",
                )})
        table.append(row)
    with (destination / f"{stem}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return summary_path
