"""Offline ERank trajectories on a fixed subset of the seed-1 validation split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Subset

from project_rank.data import build_loaders
from project_rank.effective_rank import collect_activation_ranks, collect_weight_ranks
from project_rank.models.factory import model_from_checkpoint
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.plot_grid_results import _pyplot, _save
from project_rank.prepare_vit_p060 import config_sha256, file_sha256
from project_rank.utils import load_json, resolve_device, save_json, seed_everything

EPOCHS = (0, 1, 10, 40, 80, 120, 160)
SAMPLES = 1000
STEM = "rank_dynamics_validation"
METRICS = {
    "mean_per_image_effective_rank": "ERank per-image",
    "pooled_effective_rank": "ERank pooled",
    "weight_effective_rank": "ERank weight",
}


def collect_dynamics(
    config: dict[str, Any], candidates: list[tuple[str, Path, int | None]],
    loader: Any, device: torch.device, samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < samples <= len(loader.dataset):
        raise ValueError("The fixed subset must fit within the validation split")
    # Verify the identity of every checkpoint before the expensive rank passes.
    checkpoints = []
    for label, path, expected_epoch in candidates:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        epoch = ckpt["epoch"]
        if (ckpt["config"] != config or ckpt["inner_widths"] != config["inner_widths"]
                or ckpt["model_spec"] != config["model_spec"]
                or (expected_epoch is not None and epoch != expected_epoch)):
            raise ValueError(f"Incompatible checkpoint: {path}")
        checkpoints.append({"label": label, "epoch": epoch, "path": str(path), "sha256": file_sha256(path)})
    checkpoints.sort(key=lambda item: (item["epoch"], item["label"] == "best"))
    rows = []
    for entry in checkpoints:
        print(f"Collecting ERank at {entry['label']} (epoch {entry['epoch']}; {samples} validation images)", flush=True)
        ckpt = torch.load(entry["path"], map_location="cpu", weights_only=False)
        model = model_from_checkpoint(ckpt)
        if not isinstance(model, ViTTinyCIFAR) or model.inner_widths != model.spec.default_widths:
            raise ValueError("Rank dynamics requires full ViT at every epoch")
        model.to(device)
        activations = collect_activation_ranks(model, loader, device, max_samples=samples)
        weights = collect_weight_ranks(model)
        for i, width in enumerate(model.inner_widths, start=1):
            block = f"block{i}"
            act = activations[block]
            ranks = {
                "mean_per_image_effective_rank": act["mean_per_image_effective_rank"],
                "pooled_effective_rank": act["pooled_effective_rank"],
                "weight_effective_rank": weights[block],
            }
            ceilings = (min(model.spec.patch_tokens - 1, width), width, min(model.spec.embed_dim, width))
            if (act["channels"] != width or act["images"] != samples
                    or act["observations"] != samples * model.spec.patch_tokens
                    or any(not math.isfinite(rank) or not 0 <= rank <= limit + 1e-8
                           for rank, limit in zip(ranks.values(), ceilings, strict=True))):
                raise ValueError(f"Invalid rank statistics at {entry['label']}/{block}")
            rows.append({"checkpoint": entry["label"], "epoch": entry["epoch"], "block": i,
                         "channels": width, "images": samples, "observations": act["observations"], **ranks})
        del model
    return checkpoints, rows


def plot_dynamics(summary: dict[str, Any], path: Path) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 5), sharey=True, layout="constrained")
    try:
        labels = [c["label"] if c["label"] != "best" else f"best\n({c['epoch']})" for c in summary["checkpoints"]]
        depth = summary["model_spec"]["depth"]
        points = {(p["checkpoint"], p["block"]): p for p in summary["points"]}
        for ax, (key, title) in zip(axes, METRICS.items(), strict=True):
            values = [[points[c["label"], block][key] for c in summary["checkpoints"]]
                      for block in range(1, depth + 1)]
            mesh = ax.imshow(values, aspect="auto", cmap="viridis", interpolation="nearest")
            ax.set_xticks(range(len(labels)), labels)
            ax.set_yticks(range(depth), range(1, depth + 1))
            ax.set(title=title, xlabel="Эпоха сохранения")
            fig.colorbar(mesh, ax=ax, shrink=.82)
        axes[0].set_ylabel("Блок ViT")
        fig.suptitle("Динамика рангов полной ViT на фиксированной validation-подвыборке")
        _save(fig, path)
    finally:
        plt.close(fig)


def run(grid_path: Path) -> dict[str, Any]:
    from project_rank.run_vit_study import run_complete

    grid = load_json(grid_path)
    base = load_json(grid["source_config"])
    path = Path(grid["source_checkpoint"])
    if (grid["schema"] != "vit_scratch_grid_v1" or grid["test_policy"] != "validation_only"
            or grid["train_seed"] != base["seed"] or base["seed"] != 1 or base["optimizer"] != "adamw"
            or base["rank_checkpoint_epochs"] != list(EPOCHS)
            or config_sha256(base) != grid["source_config_sha256"]
            or path.resolve() != (Path(base["output_dir"]) / "best.pt").resolve()
            or file_sha256(path) != grid["source_sha256"] or not run_complete(base)):
        raise ValueError("Expected the frozen full seed-1 AdamW baseline and scheduled checkpoints")
    seed_everything(base["seed"])
    device = resolve_device(base["device"])
    train_loader, loader = build_loaders(base)
    del train_loader
    if not isinstance(loader.dataset, Subset) or len(loader.dataset) != grid["calibration_samples"]:
        raise ValueError("Expected the original ordered CIFAR-10 validation split")
    indices = list(loader.dataset.indices[:SAMPLES])
    if len(indices) != SAMPLES or len(set(indices)) != SAMPLES:
        raise ValueError("The fixed subset must contain 1000 unique validation images")
    candidates = [(str(e), path.parent / f"epoch_{e:03}.pt", e) for e in EPOCHS] + [("best", path, None)]
    checkpoints, points = collect_dynamics(base, candidates, loader, device, SAMPLES)
    return {
        "schema": "vit_rank_dynamics_validation_v1", "split": "validation", "test_evaluated": False,
        "train_seed": base["seed"], "model_spec": base["model_spec"],
        "source_config": grid["source_config"], "source_config_sha256": grid["source_config_sha256"],
        "subset": {"selection": "first_1000_in_original_validation_order", "samples": SAMPLES,
                   "cifar10_train_indices": indices,
                   "indices_sha256": hashlib.sha256(json.dumps(indices).encode()).hexdigest()},
        "rank_protocol": {"exclude_cls": True, "spectrum": "singular_values", "statistics_dtype": "float64",
                          "amp_enabled": False, "device": str(device)},
        "checkpoints": checkpoints, "points": points,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the frozen ViT baseline checkpoints; validation only")
    parser.add_argument("--grid", type=Path, default=Path("configs/vit/p080_grid_seed1/manifest.json"))
    parser.add_argument("--publish-dir", type=Path, default=Path("reports/data/vit"))
    parser.add_argument("--figure", type=Path, default=Path(f"reports/figures/vit/{STEM}.png"))
    parser.add_argument("--plot-from", type=Path)
    args = parser.parse_args()
    if args.plot_from:
        plot_dynamics(load_json(args.plot_from), args.figure)
        return
    json_path, csv_path = (args.publish_dir / f"{STEM}{suffix}" for suffix in (".json", ".csv"))
    if any(path.exists() for path in (json_path, csv_path, args.figure)):
        parser.error("Output exists; use fresh destinations or --plot-from")
    summary = run(args.grid)
    save_json(summary, json_path)
    with csv_path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary["points"][0]))
        writer.writeheader()
        writer.writerows(summary["points"])
    plot_dynamics(summary, args.figure)
    print(f"Published {len(summary['points'])} checkpoint/block points to {json_path}", flush=True)


if __name__ == "__main__":
    main()
