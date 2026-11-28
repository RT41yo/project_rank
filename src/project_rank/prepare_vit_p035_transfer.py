"""Freeze the three p035 fine-tunes without changing the scratch widths."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from project_rank.data import build_loaders
from project_rank.models.factory import model_from_checkpoint
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.prepare_vit_p060 import config_sha256, file_sha256, training_recipe
from project_rank.run_vit_study import run_complete
from project_rank.transfer import collect_activation_covariances
from project_rank.utils import load_json, resolve_device, save_json, seed_everything
from project_rank.vit_finetune_summary import finetune_recipe
from project_rank.vit_spec import count_vit_macs, count_vit_parameters
from project_rank.vit_transfer import select_vit_neurons, transfer_vit_neurons
from project_rank.vit_transfer_summary import BUDGET, MASK_SEED, METHODS, SCHEMA, WIDTH_RULE, mask_seed


def prepare_transfer(
    grid_path: str | Path, stage_d_path: str | Path, config_dir: str | Path, result_root: str | Path,
) -> dict[str, Any]:
    config_dir, result_root = Path(config_dir), Path(result_root)
    for directory in (config_dir, result_root):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Nonempty destination: {directory}; reuse the frozen manifest")
    grid, stage_d = map(load_json, (grid_path, stage_d_path))
    shared = ("protocol_id", "source_checkpoint", "source_sha256", "source_validation_accuracy",
              "model_spec", "train_seed", "calibration_samples")
    base = load_json(grid["source_config"])
    source_path = Path(grid["source_checkpoint"])
    if (grid["schema"] != "vit_scratch_grid_v1" or grid["budget"] != BUDGET
            or grid["test_policy"] != "validation_only" or grid["train_seed"] != 1
            or stage_d["schema"] != "vit_stage_d_v1" or stage_d["calibration_excludes_cls"] is not True
            or any(stage_d[key] != grid[key] for key in shared)
            or base["seed"] != 1 or base["optimizer"] != "adamw" or base.get("resume_from") or base.get("overwrite")
            or source_path.resolve() != (Path(base["output_dir"]) / "best.pt").resolve()
            or config_sha256(base) != grid["source_config_sha256"] or not run_complete(base)
            or file_sha256(source_path) != grid["source_sha256"]
            or file_sha256(grid["architectures"]) != grid["architectures_sha256"]):
        raise ValueError("Expected matching p035 grid, full AdamW baseline and p060 transfer protocol")
    scratch, = [row for row in grid["experiments"]
                if {"method": WIDTH_RULE, "architecture_seed": None} in row["aliases"]]
    scratch_config = load_json(scratch["config"])
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    source = model_from_checkpoint(checkpoint)
    if (not isinstance(source, ViTTinyCIFAR) or source.inner_widths != source.spec.default_widths
            or source.spec.to_dict() != grid["model_spec"]
            or checkpoint["validation_accuracy"] != grid["source_validation_accuracy"]):
        raise ValueError("Expected the full ViT validation-best checkpoint")
    widths, spec = scratch["inner_widths"], source.spec
    if (scratch["mode"] != "scratch" or scratch["initial_checkpoint"]
            or config_sha256(scratch_config) != scratch["config_sha256"]
            or training_recipe(scratch_config) != training_recipe(base)
            or scratch_config["protocol_id"] != grid["protocol_id"] or scratch_config["inner_widths"] != widths
            or scratch_config["output_dir"] != scratch["result_dir"] or scratch_config["epochs"] != scratch["epochs"]
            or scratch["parameters"] != count_vit_parameters(widths, spec)
            or scratch["macs_per_image"] != count_vit_macs(widths, spec) or not run_complete(scratch_config)):
        raise ValueError("Expected the completed p035 erank_per_image scratch result")
    samples = grid["calibration_samples"]
    manifest = {
        "schema": SCHEMA, "result_root": str(result_root), "test_policy": "validation_only",
        "budget": BUDGET, "width_rule": WIDTH_RULE, "inner_widths": widths,
        **{key: grid[key] for key in (*shared, "source_config", "source_config_sha256")},
        **{key: stage_d[key] for key in ("fine_tune_epochs", "fine_tune_lr_ratio", "fine_tune_warmup_epochs")},
        "calibration_excludes_cls": True, "validation_samples": samples,
        "input_manifests": [{"path": str(p), "sha256": file_sha256(p)} for p in (grid_path, stage_d_path)],
        "scratch": {
            **{key: scratch[key] for key in ("name", "config", "config_sha256", "result_dir", "epochs")},
            "best_sha256": file_sha256(Path(scratch["result_dir"]) / "best.pt"),
        },
        "experiments": [],
    }
    if base["dataset"] == "cifar10" and (
        base["epochs"], samples, manifest["fine_tune_epochs"], manifest["fine_tune_lr_ratio"],
        manifest["fine_tune_warmup_epochs"],
    ) != (160, 5000, 30, .1, 5):
        raise ValueError("Unexpected CIFAR-10 calibration size or training schedule")
    seed_everything(1)
    device = resolve_device(base["device"])
    train_loader, loader = build_loaders(base)
    del train_loader
    if len(loader.dataset) != samples:
        raise ValueError("Subspace calibration requires the whole validation split")
    print(f"Collecting covariance on {samples} validation images (excluding CLS)", flush=True)
    covariances = collect_activation_covariances(source.to(device), loader, device, samples)
    source.cpu()
    selections = {method: select_vit_neurons(source, widths, method, seed=MASK_SEED, covariances=covariances)
                  for method in METHODS}

    for method, selected in selections.items():
        name = f"{BUDGET}_{method}_finetune_seed1"
        target = ViTTinyCIFAR(widths, spec)
        transfer_vit_neurons(source, target, selected)
        init = result_root / "initializations" / f"{name}.pt"
        init.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch": 0, "model_state": target.state_dict(), "model_spec": spec.to_dict(), "inner_widths": widths,
            "num_classes": spec.num_classes, "source_checkpoint": str(source_path), "source_sha256": grid["source_sha256"],
            "transfer_method": method, "mask_seed": mask_seed(method), "selected_neurons": selected,
        }, init)
        experiment = {
            "family": "vit_p035_transfer", "budget": BUDGET, "mode": "finetune", "width_rule": WIDTH_RULE,
            "transfer_method": method, "architecture_seed": None, "mask_seed": mask_seed(method),
        }
        config = {
            **base, **finetune_recipe(base, manifest, str(init)), "protocol_id": grid["protocol_id"],
            "output_dir": str(result_root / name), "inner_widths": widths, "rank_checkpoint_epochs": [],
            "experiment": experiment,
        }
        config_path = config_dir / f"{name}.json"
        save_json(config, config_path)
        manifest["experiments"].append({
            "name": name, **experiment, "config": str(config_path), "config_sha256": config_sha256(config),
            "result_dir": config["output_dir"], "epochs": config["epochs"], "inner_widths": widths,
            "parameters": scratch["parameters"], "macs_per_image": scratch["macs_per_image"],
            "initial_checkpoint": str(init), "initial_sha256": file_sha256(init),
            "initial_validation": str(result_root / f"{name}_initial_validation.json"),
        })
    selection_path = result_root / "selected_neurons.json"
    save_json(selections, selection_path)
    manifest["selections"] = {"path": str(selection_path), "sha256": file_sha256(selection_path)}
    save_json(manifest, config_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the p035 fixed-width transfer study; no training")
    parser.add_argument("--grid", default="configs/vit/p035_grid_seed1/manifest.json")
    parser.add_argument("--stage-d", default="configs/vit/p060_stage_d_seed1/manifest.json")
    parser.add_argument("--config-dir", default="configs/vit/p035_transfer_seed1")
    parser.add_argument("--result-root", default="results/vit/p035_transfer_seed1")
    args = parser.parse_args()
    manifest = prepare_transfer(args.grid, args.stage_d, args.config_dir, args.result_root)
    print(f"Prepared {len(manifest['experiments'])} fine-tunes at one fixed {BUDGET} profile.")


if __name__ == "__main__":
    main()
