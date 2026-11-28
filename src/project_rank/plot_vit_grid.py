"""Combine the frozen ViT seed-1 summaries and plot validation accuracy vs size."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from project_rank.plot_grid_results import COLORS, _pyplot, _save
from project_rank.prepare_vit_grid import METHODS, RANDOM_SEEDS
from project_rank.utils import load_json, save_json

BUDGETS = ("p035", "p040", "p050", "p060", "p070", "p080", "p090")


def collect_curves(data_dir: Path) -> dict[str, Any]:
    tables = []
    baseline = None
    provenance = None
    expected = {(m, None) for m in METHODS} | {("random", seed) for seed in RANDOM_SEEDS}
    for budget in BUDGETS:
        summary = load_json(data_dir / f"{budget}_grid_validation.json")
        source = tuple(summary[k] for k in (
            "protocol_id", "train_seed", "source_checkpoint", "source_sha256", "validation_samples",
        ))
        if (summary["budget"] != budget or summary["schema"] != "vit_scratch_grid_validation_v1"
                or source[1] != 1 or summary["test_evaluated"] is not False):
            raise ValueError(f"Unexpected study or split for {budget}")
        if baseline is None:
            baseline, provenance = summary["baseline"], source
        elif (baseline, provenance) != (summary["baseline"], source):
            raise ValueError(f"Inconsistent baseline or recipe for {budget}")
        points = summary["logical_points"]
        by_method = {(p["method"], p["architecture_seed"]): p for p in points}
        if set(by_method) != expected or len(points) != len(expected):
            raise ValueError(f"Incomplete or duplicate method coverage for {budget}")
        if any(not 0 <= p["validation_accuracy"] <= 1 for p in points):
            raise ValueError(f"Invalid validation accuracy for {budget}")
        random = [by_method["random", seed] for seed in RANDOM_SEEDS]
        random_scores = [p["validation_accuracy"] for p in random]
        for name in (*METHODS, "random"):
            selected = random if name == "random" else [by_method[name, None]]
            accuracy = mean(p["validation_accuracy"] for p in selected)
            tables.append({
                "budget": budget, "method": name, "architecture_count": len(selected),
                "parameters": mean(p["parameters"] for p in selected),
                "macs_per_image": mean(p["macs_per_image"] for p in selected),
                "validation_accuracy": accuracy,
                "validation_accuracy_std": stdev(random_scores) if name == "random" else None,
                "delta_vs_full_baseline_pp": 100 * (accuracy - baseline["validation_accuracy"]),
                "delta_vs_random_mean_pp": 100 * (accuracy - mean(random_scores)),
            })
    return {
        "schema": "vit_seed1_validation_curves_v1", "train_seed": 1,
        "protocol_id": provenance[0], "source_checkpoint": provenance[2],
        "source_sha256": provenance[3], "validation_samples": provenance[4],
        "test_evaluated": False, "baseline": baseline, "budgets": list(BUDGETS), "points": tables,
    }


def write_curves(curves: dict[str, Any], data_dir: Path, figures_dir: Path) -> None:
    points, baseline = curves["points"], curves["baseline"]
    plt = _pyplot()
    for metric, title, filename in (
        ("parameters", "Параметры, % полной модели", "quality_parameters_validation.png"),
        ("macs_per_image", "MACs на изображение, % полной модели", "quality_macs_validation.png"),
    ):
        fig, ax = plt.subplots(figsize=(9.4, 5.7))
        try:
            for method in (*METHODS, "random"):
                rows = [p for p in points if p["method"] == method]
                x = [100 * p[metric] / baseline[metric] for p in rows]
                y = [100 * p["validation_accuracy"] for p in rows]
                label = "random (среднее ± SD)" if method == "random" else method
                ax.plot(x, y, marker="o", linewidth=1.8, label=label, color=COLORS[method])
                if method == "random":
                    sd = [100 * p["validation_accuracy_std"] for p in rows]
                    ax.fill_between(x, [a - s for a, s in zip(y, sd, strict=True)],
                                    [a + s for a, s in zip(y, sd, strict=True)],
                                    color=COLORS[method], alpha=.17, linewidth=0)
            full_accuracy = 100 * baseline["validation_accuracy"]
            ax.axhline(full_accuracy, color=COLORS["baseline"], linestyle="--", linewidth=1)
            ax.scatter(100, full_accuracy, color=COLORS["baseline"], marker="D", label="Полная ViT", zorder=4)
            ax.set(xlabel=title, ylabel="Точность на validation, %",
                   title="ViT-Tiny/CIFAR-10: одношаговое сжатие MLP, seed 1")
            ax.grid(True)
            ax.legend(ncol=2)
            _save(fig, figures_dir / filename)
        finally:
            plt.close(fig)
    save_json(curves, data_dir / "grid_curves_validation.json")
    with (data_dir / "grid_curves_validation.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the complete ViT validation scratch grid without training")
    parser.add_argument("--data-dir", type=Path, default=Path("reports/data/vit"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures/vit"))
    args = parser.parse_args()
    curves = collect_curves(args.data_dir)
    write_curves(curves, args.data_dir, args.figures_dir)
    print(f"Published complete grid curves: {args.data_dir}/grid_curves_validation.* and {args.figures_dir}")


if __name__ == "__main__":
    main()
