"""Aggregate the frozen final-test comparisons without loading data or weights."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from project_rank.plot_grid_results import COLORS, _pyplot, _save
from project_rank.prepare_vit_final_test import BUDGETS, DEFAULT, METHODS
from project_rank.prepare_vit_p060 import file_sha256
from project_rank.run_vit_final_test import validate_record
from project_rank.utils import load_json, save_json


def load_results(manifest_path: Path, digest: str, directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if file_sha256(manifest_path) != digest:
        raise ValueError("Frozen manifest hash mismatch")
    manifest = load_json(manifest_path)
    completed = load_json(directory / "completed.json")
    samples = manifest["expected_samples"]
    points = manifest["evaluations"]
    if (manifest["schema"] != "vit_final_test_manifest_v1" or manifest["split"] != "test" or samples != 10000
            or completed["manifest_sha256"] != digest or completed["split"] != "test"
            or completed["samples_per_evaluation"] != samples or completed["evaluations"] != len(points)
            or len(list(directory.glob("*.json"))) != len(points) + 1):
        raise ValueError("Final test run is incomplete or has different provenance")
    rows = []
    for i, point in enumerate(points, start=1):
        record = load_json(directory / f"{i:03}.json")
        validate_record(record, point, digest, samples)
        metrics = record["metrics"]
        rows.append({**point, "test_accuracy": metrics["accuracy"], "test_loss": metrics["loss"],
                     "test_samples": int(metrics["samples"]), "test_seconds": metrics["seconds"]})
    return manifest, rows


def summarize(manifest: dict[str, Any], rows: list[dict[str, Any]], digest: str) -> dict[str, Any]:
    comparison = manifest["comparisons"]
    points = {p["id"]: p for p in rows}
    if len(points) != len(rows) or set(points) != {p["id"] for p in manifest["evaluations"]}:
        raise ValueError("Incomplete or duplicate final test coverage")
    base = comparison["full_baselines"]

    def acc(key: str) -> float:
        return points[key]["test_accuracy"]

    def pp(key: str, ref: str) -> float:
        return round(100 * (acc(key) - acc(ref)), 10)

    def metrics(key: str, *fields: str) -> dict[str, Any]:
        return {field: points[key][field] for field in fields}

    size_fields = ("parameters", "macs_per_image")
    baseline_rows = [{"train_seed": int(seed), "evaluation": key,
                      **metrics(key, *size_fields, "test_accuracy", "test_loss")} for seed, key in base.items()]
    grid, grid_curves, random_stats = [], [], []
    for budget in BUDGETS:
        group = [p for p in comparison["grid"] if p["budget"] == budget]
        seed_controls = [p["evaluation"] for p in group if p["method"] == "random"]
        scores = [acc(k) for k in seed_controls]
        stats = {
            "budget": budget, "architecture_count": len(scores), "mean_accuracy": mean(scores),
            "sample_std_accuracy": stdev(scores), "min_accuracy": min(scores), "max_accuracy": max(scores),
        }
        random_stats.append(stats)
        for p in group:
            k = p["evaluation"]
            grid.append({**p, **metrics(k, *size_fields, "test_accuracy", "test_loss", "validation_accuracy"),
                         "delta_vs_full_pp": pp(k, base["1"]),
                         "delta_vs_random_mean_pp": 100 * (acc(k) - stats["mean_accuracy"])})
        for method in (*METHODS, "random"):
            profile = [p for p in grid if p["budget"] == budget and p["method"] == method]
            profile_accuracy = mean(p["test_accuracy"] for p in profile)
            grid_curves.append({
                "budget": budget, "method": method, "architecture_count": len(profile), "test_accuracy": profile_accuracy,
                "sample_std_accuracy": stats["sample_std_accuracy"] if method == "random" else None,
                **{key: mean(p[key] for p in profile) for key in size_fields},
                "delta_vs_full_pp": 100 * (profile_accuracy - acc(base["1"])),
                "delta_vs_random_mean_pp": 100 * (profile_accuracy - stats["mean_accuracy"]),
            })

    repeat_points, repeat_profiles = [], []
    for budget, group in comparison["repeats"].items():
        index = {(p["method"], p["train_seed"]): p["evaluation"] for p in group}
        tolerance = manifest["policy"]["p050_practical_tolerance_pp"] if budget == "p050" else None
        for p in group:
            seed, k = p["train_seed"], p["evaluation"]
            delta = pp(k, base[str(seed)])
            repeat_points.append({
                **p, "study_budget": budget, **metrics(k, *size_fields, "test_accuracy", "test_loss"),
                "delta_vs_full_pp": delta, "delta_vs_random_arch1001_pp": pp(k, index["random", seed]),
                "delta_vs_uniform_pp": pp(k, index["uniform", seed]),
                "within_p050_tolerance_vs_full": delta >= -tolerance if tolerance is not None else None,
            })
        for method in dict.fromkeys(p["method"] for p in group):
            profile = [p for p in repeat_points if p["study_budget"] == budget and p["method"] == method]
            entry = {"budget": budget, "method": method,
                     "architecture_seed": profile[0]["architecture_seed"], "train_seeds": len(profile),
                     **{key: profile[0][key] for key in size_fields},
                     "within_p050_tolerance_count": sum(p["within_p050_tolerance_vs_full"] for p in profile)
                     if tolerance is not None else None}
            for field in ("test_accuracy", "delta_vs_full_pp", "delta_vs_random_arch1001_pp", "delta_vs_uniform_pp"):
                values = [p[field] for p in profile]
                entry[f"mean_{field}"], entry[f"sample_std_{field}"] = mean(values), stdev(values)
            repeat_profiles.append(entry)

    masks = []
    random = {p["budget"]: p for p in comparison["fixed_width_masks"] if p["method"] == "random"}
    for p in comparison["fixed_width_masks"]:
        r = random[p["budget"]]
        masks.append({**p, **metrics(p["best"], *size_fields),
                      "full_test_accuracy": acc(p["baseline"]), "scratch_test_accuracy": acc(p["scratch"]),
                      "initial_test_accuracy": acc(p["initial"]), "finetune_test_accuracy": acc(p["best"]),
                      "initial_minus_random_mask_pp": pp(p["initial"], r["initial"]),
                      "finetune_minus_random_mask_pp": pp(p["best"], r["best"]),
                      "finetune_minus_scratch_pp": pp(p["best"], p["scratch"])})
    pairs = [{
        **p, **metrics(p["best"], *size_fields),
        "initial_test_accuracy": acc(p["initial"]), "scratch_test_accuracy": acc(p["scratch"]),
        "finetune_test_accuracy": acc(p["best"]), "finetune_minus_initial_pp": pp(p["best"], p["initial"]),
        "finetune_minus_scratch_pp": pp(p["best"], p["scratch"]),
    } for p in comparison["scratch_vs_finetune"]]
    iterative = [{
        **p, **metrics(p["scratch"], *size_fields), "parent_test_accuracy": acc(p["parent_scratch"]),
        "one_shot_scratch_test_accuracy": acc(p["one_shot_scratch"]), "iterative_scratch_test_accuracy": acc(p["scratch"]),
        "initial_test_accuracy": acc(p["initial"]), "iterative_finetune_test_accuracy": acc(p["best"]),
        "iterative_scratch_minus_one_shot_pp": pp(p["scratch"], p["one_shot_scratch"]),
        "iterative_finetune_minus_iterative_scratch_pp": pp(p["best"], p["scratch"]),
    } for p in comparison["iterative"]]
    return {
        "schema": "vit_final_test_summary_v1", "split": "test", "manifest_sha256": digest,
        "test_samples_per_checkpoint": manifest["expected_samples"], "policy": manifest["policy"],
        "evaluations": rows, "full_baselines": baseline_rows, "grid": grid, "grid_curves": grid_curves,
        "grid_random": random_stats, "repeat_points": repeat_points, "repeat_profiles": repeat_profiles,
        "fixed_width_masks": masks, "scratch_vs_finetune": pairs, "iterative": iterative,
    }


def attach_benchmark(summary: dict[str, Any], benchmark_path: Path) -> None:
    benchmark = load_json(benchmark_path)
    points = {r["checkpoint_sha256"]: r for r in summary["evaluations"] if r["kind"] == "best"}
    rows = []
    for bench in benchmark["points"]:
        point = points[bench["checkpoint_sha256"]]
        if any(bench[key] != point[key] for key in ("parameters", "macs_per_image", "inner_widths")):
            raise ValueError(f"Benchmark dimensions disagree for {point['id']}")
        rows.append({**bench, "evaluation": point["id"], "test_accuracy": point["test_accuracy"]})
    summary["benchmark_sha256"] = file_sha256(benchmark_path)
    summary["accuracy_latency"] = rows


def plot(summary: dict[str, Any], directory: Path) -> None:
    plt = _pyplot()
    baseline = next(p for p in summary["full_baselines"] if p["train_seed"] == 1)
    for metric, title, filename in (
        ("parameters", "Параметры, % полной ViT", "quality_parameters_test.png"),
        ("macs_per_image", "MACs на изображение, % полной ViT", "quality_macs_test.png"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        try:
            for method in (*METHODS, "random"):
                profile = [p for p in summary["grid_curves"] if p["method"] == method]
                x = [100 * p[metric] / baseline[metric] for p in profile]
                y = [100 * p["test_accuracy"] for p in profile]
                ax.plot(x, y, marker="o", label=method if method != "random" else "random (среднее ± SD)",
                        color=COLORS[method])
                if method == "random":
                    sd = [100 * p["sample_std_accuracy"] for p in profile]
                    ax.fill_between(x, [a - s for a, s in zip(y, sd, strict=True)],
                                    [a + s for a, s in zip(y, sd, strict=True)], color=COLORS[method], alpha=.16)
            ax.axhline(100 * baseline["test_accuracy"], color=COLORS["baseline"], linestyle="--", linewidth=1)
            ax.scatter(100, 100 * baseline["test_accuracy"], marker="D", color=COLORS["baseline"], label="Полная ViT")
            ax.set(xlabel=title, ylabel="Точность на официальном test, %",
                   title="ViT-Tiny/CIFAR-10: одношаговое сжатие, seed 1")
            ax.grid(True, alpha=.3)
            ax.legend(ncol=2)
            _save(fig, directory / filename)
        finally:
            plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        rows = [r for r in summary["accuracy_latency"] if r["mode"] == "fp32_batch128"]
        for budget in dict.fromkeys(r["budget"] for r in rows):
            profile = [r for r in rows if r["budget"] == budget]
            ax.scatter([r["latency_median_ms"] for r in profile], [100 * r["test_accuracy"] for r in profile], label=budget)
        ax.set(xlabel="Медианная задержка батча, мс", ylabel="Точность на официальном test, %",
               title="ViT-Tiny: качество и скорость FP32 / batch 128")
        ax.grid(True, alpha=.3)
        ax.legend()
        _save(fig, directory / "quality_latency_test.png")
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize complete, frozen ViT official-test evaluations")
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--results", type=Path, default=Path("results/vit/final_test_queue/evaluations"))
    parser.add_argument("--publish-dir", type=Path, default=Path("reports/data/vit/final_test"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures/vit"))
    parser.add_argument("--benchmark", type=Path, default=Path("reports/data/vit/inference_benchmark.json"))
    args = parser.parse_args()
    manifest, rows = load_results(args.manifest, args.manifest_sha256, args.results)
    summary = summarize(manifest, rows, args.manifest_sha256)
    attach_benchmark(summary, args.benchmark)
    save_json(summary, args.publish_dir / "summary.json")
    for key, table in summary.items():
        if isinstance(table, list) and table:
            with (args.publish_dir / f"{key}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    plot(summary, args.figures_dir)
    print(f"Published all frozen test comparisons: {args.publish_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
