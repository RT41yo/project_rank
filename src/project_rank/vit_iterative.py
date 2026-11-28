"""Prepare and verify one validation-only ViT ERank transition."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Callable

import torch

from project_rank.architectures import Architecture
from project_rank.data import build_loaders
from project_rank.effective_rank import collect_activation_ranks
from project_rank.models.factory import model_from_checkpoint
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.prepare_vit_p060 import config_sha256, file_sha256, training_recipe
from project_rank.utils import load_json, resolve_device, save_json, seed_everything
from project_rank.vit_architectures import scaled_vit_architecture
from project_rank.vit_finetune_summary import finetune_recipe
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters
from project_rank.vit_transfer import select_vit_neurons, transfer_vit_neurons

SCHEMA = "vit_iterative_step_v1"
TRANSITIONS = {"p060": "p080", "p040": "p060", "p035": "p040"}
WIDTH_RULE = "erank_per_image"
RANK_COLUMN = "mean_per_image_effective_rank"
SHARED = ("protocol_id", "train_seed", "model_spec", "source_checkpoint", "source_sha256",
          "source_validation_accuracy", "calibration_samples")
SETTINGS = ("fine_tune_epochs", "fine_tune_lr_ratio", "fine_tune_warmup_epochs")


def summary_stem(manifest: dict[str, Any]) -> str:
    return f"iterative_{manifest['source_budget']}_to_{manifest['budget']}_validation"


def _step_dir(source: str, target: str) -> str:
    return f"step_{source}_to_{target}"


def _profile(grid: dict[str, Any]) -> dict[str, Any]:
    row, = [row for row in grid["experiments"]
            if {"method": WIDTH_RULE, "architecture_seed": None} in row["aliases"]]
    return row


def _parent_profile(source: dict[str, Any], budget: str) -> dict[str, Any]:
    if budget == "p080":
        if source["schema"] != "vit_scratch_grid_v1" or source["budget"] != budget:
            raise ValueError("First transition requires the one-shot p080 scratch grid")
        return _profile(source)
    if (source["schema"] != SCHEMA or source["budget"] != budget or source["criterion"] != WIDTH_RULE
            or source["source_budget"] != TRANSITIONS[budget]):
        raise ValueError(f"Expected the previous iterative step ending at {budget}")
    scratch, = [row for row in source["experiments"] if row["mode"] == "scratch"]
    if (scratch["budget"] != budget or scratch["width_rule"] != WIDTH_RULE
            or scratch["inner_widths"] != source["inner_widths"] or scratch["initial_checkpoint"]):
        raise ValueError("Invalid previous iterative scratch branch")
    return scratch


def _best_path(run: dict[str, Any]) -> Path:
    return Path(run["result_dir"]) / "best.pt"


def _check_reference(
    run: dict[str, Any], base: dict[str, Any], protocol: str, spec: ViTSpec,
    run_complete: Callable[[dict[str, Any]], bool],
) -> None:
    cfg = load_json(run["config"])
    widths = run["inner_widths"]
    checkpoint_hash = run.get("best_sha256", run.get("reused_best_sha256"))
    if (run["mode"] != "scratch" or cfg.get("resume_from") or cfg.get("overwrite")
            or cfg["inner_widths"] != widths or cfg["output_dir"] != run["result_dir"]
            or cfg["epochs"] != run["epochs"] or cfg["protocol_id"] != protocol
            or config_sha256(cfg) != run["config_sha256"] or training_recipe(cfg) != training_recipe(base)
            or count_vit_parameters(widths, spec) != run["parameters"]
            or count_vit_macs(widths, spec) != run["macs_per_image"] or not run_complete(cfg)
            or (checkpoint_hash and file_sha256(_best_path(run)) != checkpoint_hash)):
        raise ValueError(f"Invalid or modified scratch reference: {run['name']}")


def _architecture(rank_data: dict[str, Any], spec: ViTSpec, parent: dict[str, Any], samples: int,
                  requested: int) -> Architecture:
    names = [f"block{i + 1}" for i in range(spec.depth)]
    blocks = rank_data["blocks"]
    source_widths = parent["inner_widths"]
    if (rank_data["source_sha256"] != parent["best_sha256"]
            or rank_data["source_checkpoint"] != str(_best_path(parent))
            or rank_data["split"] != "validation" or rank_data["samples"] != samples
            or rank_data["exclude_cls"] is not True or rank_data["spectrum"] != "singular_values"
            or set(blocks) != set(names)
            or any(blocks[name]["channels"] != width or blocks[name]["images"] != samples
                   or blocks[name]["observations"] != samples * spec.patch_tokens
                   for name, width in zip(names, source_widths, strict=True))):
        raise ValueError("Rank sample or parent provenance mismatch")
    return scaled_vit_architecture([blocks[name][RANK_COLUMN] for name in names], requested, spec,
                                   base_widths=source_widths, name=WIDTH_RULE)


def prepare_step(
    parent_path: Path, target_grid_path: Path, stage_path: Path, config_dir: Path, result_root: Path,
) -> dict[str, Any]:
    from project_rank.run_vit_study import run_complete

    for directory in (config_dir, result_root):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Nonempty destination: {directory}; use the frozen manifest")
    parent_doc, target_grid, stage = map(load_json, (parent_path, target_grid_path, stage_path))
    target_budget = target_grid["budget"]
    source_budget = TRANSITIONS.get(target_budget)
    if (source_budget is None or target_grid["schema"] != "vit_scratch_grid_v1"
            or target_grid["train_seed"] != 1 or target_grid["test_policy"] != "validation_only"
            or parent_doc["test_policy"] != "validation_only"
            or any(parent_doc[key] != target_grid[key] for key in (*SHARED, "source_config_sha256"))):
        raise ValueError("Expected a matching parent and seed-1 one-shot target grid")
    if stage["schema"] != "vit_stage_d_v1" or any(stage[key] != target_grid[key] for key in SHARED):
        raise ValueError("Stage D recipe and scratch grids differ")
    base = load_json(target_grid["source_config"])
    spec = ViTSpec(**{k: v for k, v in target_grid["model_spec"].items() if k != "type"})
    baseline = Path(target_grid["source_checkpoint"])
    if (base["optimizer"] != "adamw" or base["seed"] != 1 or base.get("resume_from") or base.get("overwrite")
            or tuple(base["inner_widths"]) != spec.default_widths or base["model_spec"] != spec.to_dict()
            or config_sha256(base) != target_grid["source_config_sha256"]
            or baseline.resolve() != (Path(base["output_dir"]) / "best.pt").resolve()
            or file_sha256(baseline) != target_grid["source_sha256"] or not run_complete(base)):
        raise ValueError("Expected the frozen full AdamW baseline")
    parent, reference = dict(_parent_profile(parent_doc, source_budget)), dict(_profile(target_grid))
    for run in (parent, reference):
        _check_reference(run, base, target_grid["protocol_id"], spec, run_complete)
        run["best_sha256"] = file_sha256(_best_path(run))
    full = count_vit_parameters(spec=spec)
    requested = round(full * (int(target_budget[1:]) / 100))
    samples = target_grid["calibration_samples"]
    settings = {key: stage[key] for key in SETTINGS}
    if requested >= parent["parameters"] or (base["dataset"] == "cifar10" and (
        base["epochs"], samples, *settings.values(),
    ) != (160, 5000, 30, .1, 5)):
        raise ValueError("Invalid target budget or CIFAR-10 recipe")
    seed_everything(base["seed"])
    device = resolve_device(base["device"])
    previous = torch.load(_best_path(parent), map_location="cpu", weights_only=False)
    source = model_from_checkpoint(previous)
    if not isinstance(source, ViTTinyCIFAR):
        raise ValueError("Expected a ViT parent checkpoint")
    train_loader, loader = build_loaders(base)
    del train_loader
    if len(loader.dataset) != samples:
        raise ValueError("Expected the entire original validation split")
    print(f"Recomputing ERank on {samples} validation images from {_best_path(parent)}", flush=True)
    blocks = collect_activation_ranks(source.to(device), loader, device, max_samples=samples)
    source.cpu()
    rank_data = {"source_checkpoint": str(_best_path(parent)), "source_sha256": parent["best_sha256"],
                 "samples": samples, "split": "validation", "exclude_cls": True,
                 "spectrum": "singular_values", "blocks": blocks}
    target = _architecture(rank_data, spec, parent, samples, requested)
    widths = list(target.inner_widths)
    if abs(target.parameters - reference["parameters"]) / reference["parameters"] > .005:
        raise ValueError("Iterative and one-shot budgets differ by more than 0.5%")
    ranks_path = result_root / "ranks.json"
    save_json(rank_data, ranks_path)
    selected = select_vit_neurons(source, widths, "l1")
    compact = ViTTinyCIFAR(widths, spec)
    transfer_vit_neurons(source, compact, selected)
    init = result_root / "initializations" / "l1.pt"
    init.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": 0, "model_spec": spec.to_dict(), "inner_widths": widths, "num_classes": spec.num_classes,
        "model_state": compact.state_dict(), "source_checkpoint": str(_best_path(parent)),
        "source_sha256": parent["best_sha256"], "selected_neurons": selected, "transfer_method": "l1",
    }, init)
    manifest = {
        "schema": SCHEMA, "result_root": str(result_root), "test_policy": "validation_only",
        **{key: target_grid[key] for key in (*SHARED, "source_config", "source_config_sha256")},
        **settings, "validation_samples": samples, "source_budget": source_budget, "budget": target_budget,
        "criterion": WIDTH_RULE, "full_parameters": full, "requested_parameters": requested, "inner_widths": widths,
        "parent_scratch": parent, "one_shot_scratch": reference,
        "ranks": {"path": str(ranks_path), "sha256": file_sha256(ranks_path)},
        "input_manifests": [{"path": str(p), "sha256": file_sha256(p)}
                            for p in (parent_path, target_grid_path, stage_path)],
        "experiments": [],
    }
    for mode in ("scratch", "finetune"):
        if mode == "scratch" and widths == reference["inner_widths"]:
            manifest["experiments"].append({
                **reference, "name": f"{target_budget}_iterative_scratch_seed1", "budget": target_budget,
                "width_rule": WIDTH_RULE, "transfer_method": None, "reused_from_one_shot": True,
            })
            continue
        tune = mode == "finetune"
        name = f"{target_budget}_iterative_{mode}_seed1"
        experiment = {"family": "vit_iterative", "mode": mode, "budget": target_budget,
                      "width_rule": WIDTH_RULE, "transfer_method": "l1" if tune else None}
        cfg = {**base, **(finetune_recipe(base, manifest, str(init)) if tune else {}),
               "protocol_id": manifest["protocol_id"], "inner_widths": widths, "rank_checkpoint_epochs": [],
               "output_dir": str(result_root / name), "experiment": experiment}
        config_path = config_dir / f"{name}.json"
        save_json(cfg, config_path)
        manifest["experiments"].append({
            "name": name, **experiment, "inner_widths": widths, "parameters": target.parameters,
            "macs_per_image": count_vit_macs(widths, spec), "result_dir": cfg["output_dir"], "epochs": cfg["epochs"],
            "config": str(config_path), "config_sha256": config_sha256(cfg),
            "initial_checkpoint": str(init) if tune else None,
            "initial_sha256": file_sha256(init) if tune else None,
            "initial_validation": str(result_root / f"{name}_initial_validation.json") if tune else None,
        })
    save_json(manifest, config_dir / "manifest.json")
    return manifest


def check_step(
    manifest: dict[str, Any], base: dict[str, Any], spec: ViTSpec, run_complete: Callable[[dict[str, Any]], bool],
) -> None:
    budget, source_budget = manifest["budget"], manifest["source_budget"]
    if (budget not in TRANSITIONS or source_budget != TRANSITIONS[budget]
            or manifest["criterion"] != WIDTH_RULE or manifest["validation_samples"] != manifest["calibration_samples"]
            or manifest["full_parameters"] != count_vit_parameters(spec=spec)
            or manifest["requested_parameters"] != round(manifest["full_parameters"] * (int(budget[1:]) / 100))
            or sorted(run["mode"] for run in manifest["experiments"]) != ["finetune", "scratch"]):
        raise ValueError("Unexpected iterative transition or branches")
    parent, reference = (manifest[key] for key in ("parent_scratch", "one_shot_scratch"))
    parent_input, target_input, stage_input = manifest["input_manifests"]
    parent_doc, target_doc, stage = (load_json(row["path"]) for row in (parent_input, target_input, stage_input))
    if (target_doc["schema"] != "vit_scratch_grid_v1" or target_doc["budget"] != budget
            or stage["schema"] != "vit_stage_d_v1" or any(manifest[key] != stage[key] for key in SETTINGS)
            or any(manifest[key] != doc[key] for doc in (parent_doc, target_doc, stage) for key in SHARED)):
        raise ValueError("Iterative step no longer matches the frozen source manifests")
    for run, frozen in ((parent, _parent_profile(parent_doc, source_budget)), (reference, _profile(target_doc))):
        if not run.get("best_sha256") or any(run.get(key) != value for key, value in frozen.items()):
            raise ValueError("Iterative reference must match the frozen scratch branch")
        _check_reference(run, base, manifest["protocol_id"], spec, run_complete)
    ranks_ref = manifest["ranks"]
    if file_sha256(ranks_ref["path"]) != ranks_ref["sha256"]:
        raise ValueError("Frozen iterative ranks changed after preparation")
    target = _architecture(load_json(ranks_ref["path"]), spec, parent, manifest["validation_samples"],
                           manifest["requested_parameters"])
    if (list(target.inner_widths) != manifest["inner_widths"]
            or target.parameters >= parent["parameters"]
            or abs(target.parameters / reference["parameters"] - 1) > .005):
        raise ValueError("Iterative widths differ from the frozen rank allocation")


def check_branch(manifest: dict[str, Any], run: dict[str, Any], cfg: dict[str, Any],
                 base: dict[str, Any], spec: ViTSpec) -> None:
    tuned = run["mode"] == "finetune"
    init = run["initial_checkpoint"]
    initial_eval = run["initial_validation"]
    widths = manifest["inner_widths"]
    root = Path(manifest["result_root"]).resolve()
    reference = manifest["one_shot_scratch"]
    reuse = not tuned and widths == reference["inner_widths"]
    if (run["inner_widths"] != widths or run["budget"] != manifest["budget"] or run["width_rule"] != WIDTH_RULE
            or run["parameters"] != count_vit_parameters(widths, spec)
            or run["macs_per_image"] != count_vit_macs(widths, spec)
            or cfg["protocol_id"] != manifest["protocol_id"] or (not reuse and cfg["rank_checkpoint_epochs"])
            or run.get("reused_from_one_shot", False) != reuse
            or (not reuse and Path(run["result_dir"]).resolve().parent != root)
            or (reuse and any(run.get(key) != reference[key]
                              for key in ("config", "result_dir", "config_sha256", "best_sha256")))
            or run["transfer_method"] != ("l1" if tuned else None)
            or bool(init) != tuned or bool(initial_eval) != tuned
            or training_recipe(cfg) != (finetune_recipe(base, manifest, init) if tuned else training_recipe(base))):
        raise ValueError("Incompatible iterative branch")
    if tuned:
        if (Path(init).resolve().parent != root / "initializations"
                or Path(initial_eval).resolve().parent != root):
            raise ValueError("Iterative initialization artifacts must stay within result root")
        ckpt = torch.load(init, map_location="cpu", weights_only=False)
        parent = manifest["parent_scratch"]
        if (ckpt["source_sha256"] != parent["best_sha256"] or ckpt["source_checkpoint"] != str(_best_path(parent))
                or ckpt["model_spec"] != spec.to_dict() or ckpt["inner_widths"] != widths
                or ckpt["transfer_method"] != "l1" or ckpt["epoch"] != 0):
            raise ValueError("Fine-tune must initialize from the prior scratch model by L1 transfer")


def write_summary(
    manifest: dict[str, Any], summary: dict[str, Any], directory: Path, *, publish_dir: Path | None = None,
) -> dict[str, Any]:
    reference = manifest["one_shot_scratch"]
    best = max(load_json(Path(reference["result_dir"]) / "history.json"),
               key=lambda row: row["validation"]["accuracy"])
    scratch_acc = best["validation"]["accuracy"]
    comparisons = [{
        "variant": "one_shot_scratch", "parameters": reference["parameters"],
        "macs_per_image": reference["macs_per_image"], "validation_accuracy": scratch_acc,
        "validation_loss": best["validation"]["loss"], "best_epoch": best["epoch"],
        "epochs": reference["epochs"], "initial_accuracy": None, "delta_vs_one_shot_scratch_pp": 0.,
    }]
    for run in summary["experiments"]:
        comparisons.append({
            "variant": f"iterative_{run['mode']}", "parameters": run["parameters"],
            "macs_per_image": run["macs_per_image"], "validation_accuracy": run["validation_accuracy"],
            "validation_loss": run["validation_loss"], "best_epoch": run["best_epoch"],
            "epochs": run["epochs_completed"],
            "initial_accuracy": run["initial_validation"]["accuracy"] if run["initial_validation"] else None,
            "delta_vs_one_shot_scratch_pp": 100 * (run["validation_accuracy"] - scratch_acc),
        })
    if any(run.get("reused_from_one_shot") for run in summary["experiments"]):
        for row, run in zip(comparisons, ({}, *summary["experiments"]), strict=True):
            row["reused_from_one_shot"] = run.get("reused_from_one_shot", False)
    result = {**summary, "schema": "vit_iterative_validation_v1", "comparisons": comparisons,
              **{key: manifest[key] for key in ("source_budget", "budget", "requested_parameters", "criterion",
                                                "parent_scratch", "one_shot_scratch", "inner_widths", "ranks")}}
    for destination in (directory, publish_dir):
        if destination is None:
            continue
        path = destination / f"{summary_stem(manifest)}.json"
        save_json(result, path)
        with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze one ViT iterative transition, without training")
    parser.add_argument("--target-budget", default="p060", choices=TRANSITIONS)
    parser.add_argument("--source-manifest", "--source-grid", type=Path)
    parser.add_argument("--target-grid", type=Path)
    parser.add_argument("--stage-d", type=Path, default=Path("configs/vit/p060_stage_d_seed1/manifest.json"))
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--result-root", type=Path)
    args = parser.parse_args()
    target, configs = args.target_budget, Path("configs/vit")
    source = TRANSITIONS[target]
    iterative = configs / "iterative_seed1"
    parent = (configs / f"{source}_grid_seed1" if source == "p080"
              else iterative / _step_dir(TRANSITIONS[source], source))
    target_grid = args.target_grid or configs / f"{target}_grid_seed1" / "manifest.json"
    if load_json(target_grid)["budget"] != target:
        parser.error("--target-grid must match --target-budget")
    step = _step_dir(source, target)
    manifest = prepare_step(
        args.source_manifest or parent / "manifest.json", target_grid, args.stage_d,
        args.config_dir or iterative / step, args.result_root or Path("results/vit/iterative_seed1") / step,
    )
    print(f"Prepared {len(manifest['experiments'])} matched-width branches: {manifest['inner_widths']}")


if __name__ == "__main__":
    main()
