"""Freeze the eight seed-1 scratch/fine-tune pairs using only L1 transfer."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from project_rank.models.factory import model_from_checkpoint
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.prepare_vit_p060 import config_sha256, file_sha256, training_recipe
from project_rank.run_vit_study import run_complete
from project_rank.utils import load_json, save_json
from project_rank.vit_finetune_summary import BUDGETS, PROFILES, REUSED_PAIR, SCHEMA, finetune_recipe
from project_rank.vit_spec import count_vit_macs, count_vit_parameters
from project_rank.vit_transfer import select_vit_neurons, transfer_vit_neurons


def prepare_finetunes(
    grid_paths: dict[str, str | Path], stage_d_path: str | Path,
    config_dir: str | Path, result_root: str | Path,
) -> dict[str, Any]:
    config_dir, result_root = Path(config_dir), Path(result_root)
    for directory in (config_dir, result_root):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Nonempty destination: {directory}; reuse the frozen manifest")
    if set(grid_paths) != set(BUDGETS):
        raise ValueError("Expected p080 and p060 seed-1 scratch grids")
    grids = {budget: load_json(grid_paths[budget]) for budget in BUDGETS}
    stage_d = load_json(stage_d_path)
    seed_keys = ("protocol_id", "source_checkpoint", "source_sha256", "model_spec", "train_seed",
                 "source_validation_accuracy", "calibration_samples")
    anchor = grids["p060"]
    base = load_json(anchor["source_config"])
    source_path = Path(anchor["source_checkpoint"])
    if (stage_d["schema"] != "vit_stage_d_v1" or anchor["train_seed"] != 1
            or any(stage_d[key] != anchor[key] for key in seed_keys)
            or base["optimizer"] != "adamw" or base["seed"] != 1
            or base.get("resume_from") or base.get("overwrite")
            or source_path.resolve() != (Path(base["output_dir"]) / "best.pt").resolve()
            or file_sha256(source_path) != anchor["source_sha256"] or not run_complete(base)):
        raise ValueError("Expected the completed AdamW baseline and matching stage-D manifest")
    for budget, grid in grids.items():
        if (grid["schema"] != "vit_scratch_grid_v1" or grid["budget"] != budget
                or grid["test_policy"] != "validation_only"
                or any(grid[key] != anchor[key] for key in seed_keys)
                or config_sha256(load_json(grid["source_config"])) != grid["source_config_sha256"]
                or grid["source_config_sha256"] != config_sha256(base)
                or file_sha256(grid["architectures"]) != grid["architectures_sha256"]):
            raise ValueError(f"Invalid or incompatible grid: {budget}")
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    source = model_from_checkpoint(checkpoint)
    if (not isinstance(source, ViTTinyCIFAR) or source.inner_widths != source.spec.default_widths
            or source.spec.to_dict() != anchor["model_spec"]
            or checkpoint["validation_accuracy"] != anchor["source_validation_accuracy"]):
        raise ValueError("Expected the full ViT validation-best checkpoint")
    spec = source.spec
    manifest = {
        "schema": SCHEMA, "result_root": str(result_root), "test_policy": "validation_only",
        **{key: anchor[key] for key in (*seed_keys, "source_config", "source_config_sha256")},
        **{key: stage_d[key] for key in ("fine_tune_epochs", "fine_tune_lr_ratio", "fine_tune_warmup_epochs")},
        "validation_samples": anchor["calibration_samples"],
        "input_manifests": [
            {"path": str(path), "sha256": file_sha256(path)}
            for path in (stage_d_path, *(grid_paths[b] for b in BUDGETS))
        ],
        "experiments": [],
    }
    reused, = [row for row in stage_d["experiments"] if
               (row["budget"], row["width_rule"], row["architecture_seed"]) == REUSED_PAIR
               and row["mode"] == "finetune" and row["transfer_method"] == "l1" and row["mask_seed"] is None]
    new_configs, selections = {}, {}
    for budget, grid in grids.items():
        for method, arch_seed in PROFILES:
            alias = {"method": method, "architecture_seed": arch_seed}
            scratch, = [row for row in grid["experiments"] if alias in row["aliases"]]
            config = load_json(scratch["config"])
            widths = scratch["inner_widths"]
            if (scratch["mode"] != "scratch" or scratch["initial_checkpoint"]
                    or config_sha256(config) != scratch["config_sha256"] or training_recipe(config) != training_recipe(base)
                    or config["protocol_id"] != grid["protocol_id"] or config["inner_widths"] != widths
                    or config["output_dir"] != scratch["result_dir"] or config["epochs"] != scratch["epochs"]
                    or scratch["parameters"] != count_vit_parameters(widths, spec)
                    or scratch["macs_per_image"] != count_vit_macs(widths, spec)
                    or not run_complete(config)):
                raise ValueError(f"Invalid or incomplete scratch result: {scratch['name']}")
            scratch_hash = file_sha256(Path(scratch["result_dir"]) / "best.pt")
            if scratch["reused_from_stage_d"] and scratch_hash != scratch["reused_best_sha256"]:
                raise ValueError(f"Reused scratch checkpoint changed: {scratch['name']}")
            selected = select_vit_neurons(source, widths, "l1")
            is_reused = (budget, method, arch_seed) == REUSED_PAIR
            if is_reused:
                row = dict(reused)
                prior = load_json(row["config"])
                init = row["initial_checkpoint"]
                if (config_sha256(prior) != row["config_sha256"]
                        or row["inner_widths"] != widths or prior["inner_widths"] != widths
                        or prior["protocol_id"] != grid["protocol_id"] or prior["rank_checkpoint_epochs"]
                        or prior["output_dir"] != row["result_dir"]
                        or row["epochs"] != manifest["fine_tune_epochs"]
                        or any(row[key] != scratch[key] for key in ("parameters", "macs_per_image"))
                        or training_recipe(prior) != finetune_recipe(base, manifest, init)
                        or file_sha256(init) != row["initial_sha256"] or not run_complete(prior)):
                    raise ValueError("Existing p060 L1 fine-tune differs from the paired protocol")
                target = ViTTinyCIFAR(widths, spec)
                transfer_vit_neurons(source, target, selected)
                saved_init = torch.load(init, map_location="cpu", weights_only=False)
                state = target.state_dict()
                if (saved_init["source_sha256"] != manifest["source_sha256"]
                        or saved_init["selected_neurons"] != selected or saved_init["transfer_method"] != "l1"
                        or saved_init["epoch"] != 0 or saved_init["model_spec"] != spec.to_dict()
                        or saved_init["inner_widths"] != widths or saved_init["model_state"].keys() != state.keys()
                        or any(not torch.equal(tensor, saved_init["model_state"][key]) for key, tensor in state.items())):
                    raise ValueError("Reused initialization is not the L1 transfer of the frozen baseline")
                row["reused_best_sha256"] = file_sha256(Path(row["result_dir"]) / "best.pt")
                row["reused_initial_validation_sha256"] = file_sha256(row["initial_validation"])
            else:
                label = method if arch_seed is None else f"{method}_arch{arch_seed}"
                name = f"{budget}_{label}_l1_finetune_seed1"
                init = str(result_root / "initializations" / f"{name}.pt")
                config_path = config_dir / f"{name}.json"
                experiment = {
                    "family": "vit_scratch_vs_finetune", "budget": budget, "mode": "finetune",
                    "width_rule": method, "transfer_method": "l1", "architecture_seed": arch_seed, "mask_seed": None,
                }
                config = {
                    **base, **finetune_recipe(base, manifest, init), "protocol_id": grid["protocol_id"],
                    "output_dir": str(result_root / name), "inner_widths": widths,
                    "rank_checkpoint_epochs": [], "experiment": experiment,
                }
                new_configs[config_path] = config
                row = {
                    "name": name, **experiment, "config": str(config_path), "config_sha256": config_sha256(config),
                    "result_dir": config["output_dir"], "epochs": config["epochs"], "inner_widths": widths,
                    "parameters": scratch["parameters"], "macs_per_image": scratch["macs_per_image"],
                    "initial_checkpoint": init,
                    "initial_validation": str(result_root / f"{name}_initial_validation.json"),
                }
            selections[row["name"]] = selected
            manifest["experiments"].append({
                **row, "reused_from_stage_d": is_reused, "scratch": {
                    **{key: scratch[key] for key in ("name", "config", "config_sha256", "result_dir", "epochs")},
                    "best_sha256": scratch_hash,
                },
            })

    # Write only after all completed sources have been validated.
    for row in manifest["experiments"]:
        if row["reused_from_stage_d"]:
            continue
        init = Path(row["initial_checkpoint"])
        init.parent.mkdir(parents=True, exist_ok=True)
        target = ViTTinyCIFAR(row["inner_widths"], spec)
        selected = selections[row["name"]]
        transfer_vit_neurons(source, target, selected)
        torch.save({
            "epoch": 0, "model_state": target.state_dict(), "model_spec": spec.to_dict(),
            "inner_widths": row["inner_widths"], "num_classes": spec.num_classes,
            "source_checkpoint": str(source_path), "source_sha256": manifest["source_sha256"],
            "transfer_method": "l1", "mask_seed": None, "selected_neurons": selected,
        }, init)
        row["initial_sha256"] = file_sha256(init)
    for path, config in new_configs.items():
        save_json(config, path)
    save_json(selections, result_root / "selected_neurons.json")
    save_json(manifest, config_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze matching-width ViT scratch/fine-tune pairs; no training")
    for budget in BUDGETS:
        parser.add_argument(f"--{budget}-grid", default=f"configs/vit/{budget}_grid_seed1/manifest.json")
    parser.add_argument("--stage-d", default="configs/vit/p060_stage_d_seed1/manifest.json")
    parser.add_argument("--config-dir", default="configs/vit/scratch_vs_finetune_seed1")
    parser.add_argument("--result-root", default="results/vit/scratch_vs_finetune_seed1")
    args = parser.parse_args()
    manifest = prepare_finetunes({b: getattr(args, f"{b}_grid") for b in BUDGETS},
                                 args.stage_d, args.config_dir, args.result_root)
    runs = manifest["experiments"]
    reused = sum(row["reused_from_stage_d"] for row in runs)
    print(f"Prepared {len(runs)} matched pairs ({reused} reused fine-tune, {len(runs) - reused} new).")


if __name__ == "__main__":
    main()
