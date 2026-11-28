"""Evaluate single-block ViT narrowing on validation without training."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from project_rank.build_pruning_architectures import read_pruning_scores
from project_rank.data import build_loaders
from project_rank.layer_sensitivity import _low_score_fraction, _reduced_width, spearman_correlation
from project_rank.models.factory import model_from_checkpoint
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.plot_grid_results import _pyplot, _save
from project_rank.prepare_vit_p060 import config_sha256, file_sha256
from project_rank.train import _run_epoch
from project_rank.utils import load_json, resolve_device, save_json, seed_everything
from project_rank.vit_spec import count_vit_macs, count_vit_parameters
from project_rank.vit_transfer import select_vit_neurons, transfer_vit_neurons

REDUCTIONS = (.25, .50)
RANK_COLUMNS = {
    "erank_per_image_ratio": "mean_per_image_effective_rank",
    "erank_pooled_ratio": "pooled_effective_rank",
    "erank_weight_ratio": "weight_effective_rank",
}
SCORE_COLUMNS = {"l1_removed_score_fraction": "l1_weight", "taylor_removed_score_fraction": "taylor"}
STEM = "layer_sensitivity_validation"


def analyze_vit_sensitivity(
    source: ViTTinyCIFAR, loader: Any, device: torch.device, ranks: list[dict[str, str]],
    scores: dict[str, list[list[float]]], *, samples: int, amp_enabled: bool,
) -> dict[str, Any]:
    spec, full = source.spec, source.inner_widths
    if full != spec.default_widths or len(loader.dataset) != samples or spec.depth < 2:
        raise ValueError("Expected full-width ViT and the complete validation split")
    if [r["block"] for r in ranks] != [f"block{i + 1}" for i in range(spec.depth)]:
        raise ValueError("Ranks must cover every block in model order")
    for r, width in zip(ranks, full, strict=True):
        if (int(r["channels"]) != width or int(r["images"]) != samples
                or int(r["observations"]) != samples * spec.patch_tokens
                or any(not 0 < float(r[key]) <= width for key in RANK_COLUMNS.values())):
            raise ValueError(f"Invalid rank metadata or values: {r['block']}")
    for method in SCORE_COLUMNS.values():
        if len(scores[method]) != spec.depth or any(
            len(values) != width or any(not math.isfinite(v) or v < 0 for v in values)
            for values, width in zip(scores[method], full, strict=True)
        ):
            raise ValueError(f"Invalid score shape or values for {method}")

    criterion = nn.CrossEntropyLoss()

    def evaluate(model: ViTTinyCIFAR) -> dict[str, float]:
        metrics = _run_epoch(model.to(device), loader, criterion, device,
                             optimizer=None, scaler=None, amp_enabled=amp_enabled)
        if (metrics["samples"] != samples or not 0 <= metrics["accuracy"] <= 1
                or not math.isfinite(metrics["loss"])):
            raise ValueError("Invalid or incomplete validation evaluation")
        return metrics

    baseline = evaluate(source)
    source.cpu()
    full_p, full_macs = count_vit_parameters(full, spec), count_vit_macs(full, spec)
    points, correlations = [], []
    for ratio in REDUCTIONS:
        group = []
        for i, width in enumerate(full):
            widths = list(full)
            widths[i] = _reduced_width(width, ratio)
            removed = width - widths[i]
            target = ViTTinyCIFAR(widths, spec)
            transfer_vit_neurons(source, target, select_vit_neurons(source, widths, "l1"))
            validation = evaluate(target)
            del target
            params, macs = count_vit_parameters(widths, spec), count_vit_macs(widths, spec)
            point = {
                "block": ranks[i]["block"], "reduction_ratio": ratio,
                "base_width": width, "reduced_width": widths[i], "removed_neurons": removed,
                "parameters": params, "parameters_removed": full_p - params,
                "macs_per_image": macs, "macs_removed_per_image": full_macs - macs,
                "validation_accuracy": validation["accuracy"], "validation_loss": validation["loss"],
                "validation_samples": int(validation["samples"]),
                "accuracy_drop_pp": 100 * (baseline["accuracy"] - validation["accuracy"]),
                **{key: float(ranks[i][column]) / width for key, column in RANK_COLUMNS.items()},
                **{key: _low_score_fraction(scores[method][i], removed) for key, method in SCORE_COLUMNS.items()},
            }
            group.append(point)
            print(f"{point['block']} −{ratio:.0%}: {point['validation_accuracy']:.2%} validation", flush=True)
        points.extend(group)
        drops = [row["accuracy_drop_pp"] for row in group]
        correlations.extend({
            "reduction_ratio": ratio, "predictor": key, "blocks": len(group),
            "spearman_vs_accuracy_drop": spearman_correlation([row[key] for row in group], drops),
        } for key in (*RANK_COLUMNS, *SCORE_COLUMNS))
    return {
        "schema": "vit_layer_sensitivity_validation_v1", "split": "validation", "test_evaluated": False,
        "transfer_method": "fc1_l1", "fine_tuning": False, "amp_enabled": amp_enabled,
        "baseline": {**baseline, "parameters": full_p, "macs_per_image": full_macs},
        "points": points, "correlations": correlations,
    }


def plot_sensitivity(result: dict[str, Any], figure_path: Path) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(10, 4.9))
    try:
        for ratio, color, offset in zip(REDUCTIONS, ("#4c78a8", "#f58518"), (-.19, .19), strict=True):
            rows = [point for point in result["points"] if point["reduction_ratio"] == ratio]
            xs = list(range(1, len(rows) + 1))
            ax.bar([x + offset for x in xs], [row["accuracy_drop_pp"] for row in rows], width=.36,
                   color=color, label=f"−{ratio:.0%} ширины MLP")
            ax.set_xticks(xs)
        ax.axhline(0, color="#555555", linewidth=.8)
        ax.set(xlabel="Номер блока ViT", ylabel="Падение accuracy, п.п.",
               title="Сужение одного блока ViT: L1-перенос без дообучения")
        ax.grid(axis="y", alpha=.3)
        ax.legend()
        _save(fig, figure_path)
    finally:
        plt.close(fig)


def write_sensitivity(result: dict[str, Any], directory: Path) -> None:
    save_json(result, directory / f"{STEM}.json")
    for key, filename in (("points", f"{STEM}.csv"), ("correlations", f"{STEM}_spearman.csv")):
        rows = result[key]
        with (directory / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_sensitivity(
    grid_path: Path, ranks_path: Path, metadata_path: Path, scores_path: Path,
) -> dict[str, Any]:
    grid = load_json(grid_path)
    base = load_json(grid["source_config"])
    checkpoint_path = Path(grid["source_checkpoint"])
    inputs = {
        name: {"path": str(path), "sha256": file_sha256(path)}
        for name, path in (("grid", grid_path), ("checkpoint", checkpoint_path), ("ranks", ranks_path),
                           ("rank_metadata", metadata_path), ("pruning_scores", scores_path))
    }
    if (grid["schema"] != "vit_scratch_grid_v1" or grid["train_seed"] != 1
            or grid["test_policy"] != "validation_only" or base["seed"] != 1 or base["optimizer"] != "adamw"
            or config_sha256(base) != grid["source_config_sha256"]
            or inputs["checkpoint"]["sha256"] != grid["source_sha256"]
            or checkpoint_path.resolve() != (Path(base["output_dir"]) / "best.pt").resolve()):
        raise ValueError("Expected the frozen seed-1 AdamW baseline from the scratch grid")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = model_from_checkpoint(checkpoint)
    if (not isinstance(source, ViTTinyCIFAR) or source.spec.to_dict() != grid["model_spec"]
            or checkpoint["config"] != base or checkpoint["validation_accuracy"] != grid["source_validation_accuracy"]):
        raise ValueError("Incompatible full ViT checkpoint")
    samples = grid["calibration_samples"]
    meta, score_data = load_json(metadata_path), load_json(scores_path)
    if (meta["model_spec"] != grid["model_spec"] or meta["exclude_cls"] is not True
            or meta["spectrum"] != "singular_values"
            or any(Path(data["checkpoint"]).resolve() != checkpoint_path.resolve()
                   or data["samples"] != samples for data in (meta, score_data))):
        raise ValueError("Rank and score inputs must originate from the baseline and same validation calibration")
    with ranks_path.open(encoding="utf-8", newline="") as file:
        ranks = list(csv.DictReader(file))
    scores = read_pruning_scores(score_data, depth=source.spec.depth)
    seed_everything(base["seed"])
    device = resolve_device(base["device"])
    train_loader, loader = build_loaders(base)
    del train_loader
    result = analyze_vit_sensitivity(source, loader, device, ranks, scores, samples=samples,
                                     amp_enabled=bool(base["amp"]) and device.type == "cuda")
    return {**result, "inputs": inputs, "train_seed": base["seed"], "model_spec": grid["model_spec"],
            "source_config_sha256": grid["source_config_sha256"],
            "checkpoint_validation_accuracy": checkpoint["validation_accuracy"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one-block ViT sensitivity on validation only")
    parser.add_argument("--grid", type=Path, default=Path("configs/vit/p035_grid_seed1/manifest.json"))
    parser.add_argument("--ranks", type=Path,
                        default=Path("reports/data/vit/rank_analysis_adamw_pilot_seed1/ranks.csv"))
    parser.add_argument("--metadata", type=Path,
                        default=Path("reports/data/vit/rank_analysis_adamw_pilot_seed1/analysis_metadata.json"))
    parser.add_argument("--scores", type=Path,
                        default=Path("results/vit/rank_analysis_adamw_pilot_seed1/pruning_scores.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/vit/layer_sensitivity_seed1"))
    parser.add_argument("--publish-dir", type=Path, default=Path("reports/data/vit"))
    parser.add_argument("--figure", type=Path, default=Path(f"reports/figures/vit/{STEM}.png"))
    parser.add_argument("--plot-from", type=Path, help="Regenerate the figure from a saved summary without evaluation")
    args = parser.parse_args()
    if args.plot_from:
        plot_sensitivity(load_json(args.plot_from), args.figure)
        return
    outputs = [args.figure, *(d / f"{STEM}{suffix}" for d in (args.output_dir, args.publish_dir)
                              for suffix in (".json", ".csv", "_spearman.csv"))]
    if any(path.exists() for path in outputs):
        parser.error("Output already exists; use fresh destinations or --plot-from")
    result = run_sensitivity(args.grid, args.ranks, args.metadata, args.scores)
    for directory in (args.output_dir, args.publish_dir):
        write_sensitivity(result, directory)
    plot_sensitivity(result, args.figure)
    print(f"Published {len(result['points'])} validation cases and {len(result['correlations'])} correlations.")


if __name__ == "__main__":
    main()
