"""Build a frozen single-budget scratch grid, optionally reusing stage-D runs."""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from project_rank.prepare_vit_p060 import config_sha256, file_sha256, training_recipe
from project_rank.run_vit_study import run_complete
from project_rank.utils import load_json, save_json
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters

METHODS = ("erank_per_image", "erank_pooled", "erank_weight", "l1_weight", "taylor", "uniform")
RANDOM_SEEDS = tuple(range(1001, 1011))
SCHEMA = "vit_scratch_grid_v1"


def label(point: dict[str, Any]) -> str:
    return f"random_arch{point['architecture_seed']}" if point["name"] == "random" else point["name"]


def prepare_grid(
    base_config_path: str | Path, architectures_path: str | Path, stage_d_path: str | Path,
    config_dir: str | Path, result_root: str | Path,
    *, budget_label: str = "p060",
) -> dict[str, Any]:
    if not re.fullmatch(r"p(0[0-9]{2}|100)", budget_label) or budget_label == "p000":
        raise ValueError("Expected a budget label such as p050")
    target_ratio = int(budget_label[1:]) / 100
    config_dir, result_root = Path(config_dir), Path(result_root)
    for directory in (config_dir, result_root):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Nonempty destination: {directory}; reuse the frozen manifest")
    base, report, prior = map(load_json, (base_config_path, architectures_path, stage_d_path))
    if report["schema"] != "vit_mlp_architectures_v1" or prior["schema"] != "vit_stage_d_v1":
        raise ValueError("Expected ViT architecture report and verified stage-D manifest")
    model_spec = base["model_spec"]
    if (model_spec["type"] != "vit_tiny_cifar" or report["model_spec"] != model_spec
            or prior["model_spec"] != model_spec or report["protocol_id"] != base["protocol_id"]):
        raise ValueError("Model specification or protocol mismatch")
    if (base["optimizer"] != "adamw" or base["seed"] != 1 or prior["train_seed"] != 1
            or base.get("resume_from") or base.get("overwrite")):
        raise ValueError("Expected the frozen AdamW seed-1 scratch recipe")
    spec = ViTSpec(**{k: v for k, v in model_spec.items() if k != "type"})
    if tuple(base["inner_widths"]) != spec.default_widths:
        raise ValueError("Baseline must use all full MLP widths")
    checkpoint = Path(prior["source_checkpoint"])
    if checkpoint.resolve() != (Path(base["output_dir"]) / "best.pt").resolve():
        raise ValueError("Stage-D source does not match baseline config")
    if not run_complete(base) or file_sha256(checkpoint) != prior["source_sha256"]:
        raise ValueError("Baseline result is missing or differs from stage D")
    metadata = report["analysis_metadata"]
    if (Path(metadata["checkpoint"]).resolve() != checkpoint.resolve()
            or metadata["samples"] != prior["calibration_samples"] or not metadata["exclude_cls"]):
        raise ValueError("Expected the same validation rank source as stage D")
    full_parameters = count_vit_parameters(spec=spec)
    if report["full_parameters"] != full_parameters:
        raise ValueError("Full parameter count mismatch")
    budgets = [item for item in report["budgets"] if item["label"] == budget_label]
    if len(budgets) != 1:
        raise ValueError(f"Expected exactly one entry for {budget_label}")
    budget = budgets[0]
    reference = budget["reference_parameters"]
    points = {label(point): point for point in budget["architectures"]}
    order = [*METHODS, *(f"random_arch{seed}" for seed in RANDOM_SEEDS)]
    if len(budget["architectures"]) != len(order) or set(points) != set(order):
        raise ValueError("Expected six methods and exactly the ten planned random seeds")
    if reference != points["erank_pooled"]["parameters"] or abs(reference / full_parameters - target_ratio) > .003:
        raise ValueError("Unexpected reference budget")

    reused = {
        label({"name": run["width_rule"], "architecture_seed": run["architecture_seed"]}): run
        for run in prior["experiments"] if run["mode"] == "scratch"
    }
    if budget_label != "p060":
        reused = {}
    elif set(reused) != {"erank_per_image", "random_arch1001"}:
        raise ValueError("Expected the two stage-D scratch runs")
    groups: dict[tuple[int, ...], list[str]] = {}
    for key in order:
        point = points[key]
        widths = spec.widths(point["inner_widths"])
        p, macs = count_vit_parameters(widths, spec), count_vit_macs(widths, spec)
        if any(w < 4 or w > cap or (key != "uniform" and w % 2)
               for w, cap in zip(widths, spec.default_widths, strict=True)):
            raise ValueError(f"Invalid width in {key}")
        if p != point["parameters"] or macs != point["macs_per_image"] or abs(p / reference - 1) > .005:
            raise ValueError(f"Counts or parameter budget mismatch: {key}")
        if (point["name"] == "random" and p != reference
                or point["name"] != "random" and point["architecture_seed"] is not None):
            raise ValueError(f"Unexpected budget or seed: {key}")
        groups.setdefault(widths, []).append(key)
    if len({tuple(points[key]["inner_widths"]) for key in order if key.startswith("random_arch")}) != len(RANDOM_SEEDS):
        raise ValueError("Duplicate random profiles")

    configs, experiments = {}, []
    for widths, aliases in groups.items():
        old_labels = [key for key in aliases if key in reused]
        if len(old_labels) > 1:
            raise ValueError("Two existing runs share one profile; cannot reuse both")
        key = (old_labels or aliases)[0]
        point = points[key]
        name = f"{budget_label}_{key}_scratch_seed1"
        old = reused.get(key)
        if old is not None:
            config_path = Path(old["config"])
            config = load_json(config_path)
            if (config_sha256(config) != old["config_sha256"]
                    or config["protocol_id"] != prior["protocol_id"]
                    or config["output_dir"] != old["result_dir"]
                    or training_recipe(config) != training_recipe(base)
                    or tuple(config["inner_widths"]) != widths
                    or not run_complete(config)):
                raise ValueError(f"Cannot safely reuse {name}")
        else:
            config_path = config_dir / f"{name}.json"
            config = {
                **base, "protocol_id": prior["protocol_id"], "inner_widths": list(widths),
                "output_dir": str(result_root / name), "rank_checkpoint_epochs": [],
                "experiment": {
                    "family": "vit_scratch_grid", "budget": budget_label, "mode": "scratch",
                    "width_rule": point["name"], "architecture_seed": point["architecture_seed"],
                },
            }
            configs[config_path] = config
        experiments.append({
            "name": name, "mode": "scratch", "config": str(config_path),
            "config_sha256": config_sha256(config), "result_dir": config["output_dir"],
            "epochs": config["epochs"], "inner_widths": list(widths),
            "parameters": point["parameters"], "macs_per_image": point["macs_per_image"],
            "aliases": [{"method": points[a]["name"], "architecture_seed": points[a]["architecture_seed"]}
                        for a in aliases],
            "reused_from_stage_d": old is not None,
            **({"reused_best_sha256": file_sha256(Path(config["output_dir"]) / "best.pt")} if old else {}),
            "initial_checkpoint": None, "initial_validation": None,
        })
    manifest = {
        "schema": SCHEMA, "protocol_id": prior["protocol_id"], "train_seed": base["seed"],
        "result_root": str(result_root), "source_checkpoint": str(checkpoint),
        "source_sha256": prior["source_sha256"], "source_config": str(base_config_path),
        "source_config_sha256": config_sha256(base), "architectures": str(architectures_path),
        "architectures_sha256": file_sha256(architectures_path),
        "source_validation_accuracy": prior["source_validation_accuracy"],
        "calibration_samples": prior["calibration_samples"],
        "model_spec": model_spec, "budget": budget_label, "reference_parameters": reference,
        "full_parameters": full_parameters, "full_macs_per_image": count_vit_macs(spec=spec),
        "logical_points": len(order), "test_policy": "validation_only",
        "experiments": experiments,
    }
    for path, config in configs.items():
        save_json(config, path)
    save_json(manifest, config_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze a ViT scratch grid without training")
    parser.add_argument("--base-config", default="configs/vit/baseline_adamw_pilot.json")
    parser.add_argument("--budget", default="p060")
    parser.add_argument("--architectures")
    parser.add_argument("--stage-d", default="configs/vit/p060_stage_d_seed1/manifest.json")
    parser.add_argument("--config-dir")
    parser.add_argument("--result-root")
    args = parser.parse_args()
    budget = args.budget
    manifest = prepare_grid(
        args.base_config, args.architectures or f"reports/data/vit/architectures_{budget}_grid.json",
        args.stage_d, args.config_dir or f"configs/vit/{budget}_grid_seed1",
        args.result_root or f"results/vit/{budget}_grid_seed1", budget_label=budget,
    )
    runs = manifest["experiments"]
    reused = sum(run["reused_from_stage_d"] for run in runs)
    print(f"Frozen grid: {manifest['logical_points']} logical points, {len(runs)} physical runs "
          f"({reused} reused, {len(runs) - reused} new). No training started.")


if __name__ == "__main__":
    main()
