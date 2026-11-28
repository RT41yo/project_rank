"""Sequential validation-only runner for frozen ViT manifests (Linux)."""
from __future__ import annotations

import argparse
import fcntl
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from project_rank.evaluate import evaluate_checkpoint
from project_rank.prepare_vit_p060 import config_sha256, file_sha256, training_recipe
from project_rank.utils import load_json, save_json
from project_rank.vit_finetune_summary import (
    BUDGETS, PROFILES, REUSED_PAIR, SCHEMA as FINETUNE_SCHEMA,
    finetune_recipe, summarize_finetunes, write_finetune_summary,
)
from project_rank.vit_grid_summary import summarize_grid, write_grid_summary
from project_rank.vit_iterative import (
    SCHEMA as ITERATIVE_SCHEMA, check_branch, check_step, summary_stem as iterative_stem,
    write_summary as write_iterative,
)
from project_rank.vit_repeats_summary import summarize_repeats, write_repeats_summary
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters
from project_rank.vit_transfer_summary import (
    BUDGET as TRANSFER_BUDGET, METHODS as TRANSFER_METHODS, SCHEMA as TRANSFER_SCHEMA,
    WIDTH_RULE as TRANSFER_WIDTH_RULE, mask_seed, summarize_transfer, write_transfer_summary,
)


def run_complete(config: dict[str, Any]) -> bool:
    """Only untouched or fully validated runs are resumable; never overwrite partials."""
    output = Path(config["output_dir"])
    names = ("config.json", "history.json", "best.pt", "last.pt")
    files = [output / name for name in names]
    if not any(p.exists() for p in files) and not list(output.glob("*.pt")):
        return False
    if not all(p.exists() for p in files):
        raise RuntimeError(f"Partial run in {output}; no automatic overwrite/restart")
    if load_json(files[0]) != config:
        raise ValueError(f"Result/config mismatch in {output}")
    history = load_json(files[1])
    epochs = int(config["epochs"])
    if [r["epoch"] for r in history] != list(range(1, epochs + 1)):
        raise RuntimeError(f"Incomplete epoch history in {output}")
    for row in history:
        for split in ("train", "validation"):
            if not math.isfinite(row[split]["loss"]) or not 0 <= row[split]["accuracy"] <= 1:
                raise ValueError(f"Invalid metrics in {output}")
            if config["dataset"] == "cifar10":
                expected = 50_000 - config.get("val_size", 5000) if split == "train" else config.get("val_size", 5000)
            else:
                expected = config.get("synthetic_train_size", 64) if split == "train" else config.get("synthetic_val_size", 32)
            if row[split]["samples"] != expected:
                raise ValueError(f"Unexpected {split} sample count in {output}")
    # train.py saves the FIRST maximum validation accuracy.
    best_row = max(history, key=lambda row: row["validation"]["accuracy"])
    for path, epoch in ((files[2], best_row["epoch"]), (files[3], epochs)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if (checkpoint["epoch"] != epoch or checkpoint["config"] != config
                or checkpoint["inner_widths"] != config["inner_widths"]
                or checkpoint["model_spec"] != config["model_spec"]
                or checkpoint["validation_accuracy"] != history[epoch - 1]["validation"]["accuracy"]):
            raise ValueError(f"Checkpoint/history mismatch: {path}")
    return True


def run_study(manifest_path: str | Path, *, publish_dir: Path | None = None) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    # A second runner cannot race the first even before the first epoch is saved.
    with manifest_path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This study already has an active runner") from exc
        return _run_locked(manifest_path, publish_dir=publish_dir)


def _check_finetune_pair(
    manifest: dict[str, Any], experiment: dict[str, Any], config: dict[str, Any],
    base: dict[str, Any], spec: ViTSpec, completed: bool,
) -> None:
    widths = experiment["inner_widths"]
    initial = experiment["initial_checkpoint"]
    fixed_width = manifest["schema"] == TRANSFER_SCHEMA
    method = experiment["transfer_method"]
    allowed = TRANSFER_METHODS if fixed_width else ("l1",)
    if (experiment["mode"] != "finetune" or method not in allowed or experiment["mask_seed"] != mask_seed(method)
            or not initial or not experiment["initial_validation"]
            or config["protocol_id"] != manifest["protocol_id"] or config["rank_checkpoint_epochs"]
            or config.get("overwrite") or training_recipe(config) != finetune_recipe(base, manifest, initial)
            or count_vit_parameters(widths, spec) != experiment["parameters"]
            or count_vit_macs(widths, spec) != experiment["macs_per_image"]):
        raise ValueError(f"Incompatible fine-tune pair: {experiment['name']}")
    scratch = manifest["scratch"] if fixed_width else experiment["scratch"]
    prior = load_json(scratch["config"])
    if (config_sha256(prior) != scratch["config_sha256"] or training_recipe(prior) != training_recipe(base)
            or prior["protocol_id"] != manifest["protocol_id"] or prior["inner_widths"] != widths
            or prior["output_dir"] != scratch["result_dir"] or prior["epochs"] != scratch["epochs"]
            or not run_complete(prior) or file_sha256(Path(prior["output_dir"]) / "best.pt") != scratch["best_sha256"]):
        raise ValueError(f"Incompatible or modified scratch reference: {scratch['name']}")
    if not fixed_width and experiment["reused_from_stage_d"]:
        if (not completed or file_sha256(Path(config["output_dir"]) / "best.pt") != experiment["reused_best_sha256"]
                or file_sha256(experiment["initial_validation"]) != experiment["reused_initial_validation_sha256"]):
            raise ValueError("Reused fine-tune result changed after preparation")
    else:
        root = Path(manifest["result_root"]).resolve()
        if (Path(config["output_dir"]).resolve().parent != root
                or Path(experiment["initial_validation"]).resolve().parent != root
                or Path(initial).resolve().parent != root / "initializations"):
            raise ValueError("New fine-tune artifacts must stay within the study result root")


def _check_transfer_design(manifest: dict[str, Any], experiments: list[dict[str, Any]], spec: ViTSpec) -> None:
    widths = manifest["inner_widths"]
    methods = [e["transfer_method"] for e in experiments]
    if (manifest["budget"] != TRANSFER_BUDGET or manifest["width_rule"] != TRANSFER_WIDTH_RULE
            or manifest["calibration_excludes_cls"] is not True
            or manifest["validation_samples"] != manifest["calibration_samples"]
            or len(methods) != len(TRANSFER_METHODS) or set(methods) != set(TRANSFER_METHODS)
            or any(e["budget"] != TRANSFER_BUDGET or e["width_rule"] != TRANSFER_WIDTH_RULE
                   or e["architecture_seed"] is not None or e["inner_widths"] != widths for e in experiments)):
        raise ValueError("Expected three masks on the same frozen p035 profile")
    reference = manifest["selections"]
    if file_sha256(reference["path"]) != reference["sha256"]:
        raise ValueError("Frozen neuron selections changed after preparation")
    selections = load_json(reference["path"])
    if set(selections) != set(TRANSFER_METHODS):
        raise ValueError("Missing fixed-width transfer masks")
    for e in experiments:
        selected = selections[e["transfer_method"]]
        if set(selected) != {f"block{i + 1}" for i in range(spec.depth)}:
            raise ValueError("Mask must cover every ViT block")
        for i, (width, cap) in enumerate(zip(widths, spec.default_widths, strict=True), start=1):
            indices = selected[f"block{i}"]
            if len(indices) != width or indices != sorted(set(indices)) or any(
                type(j) is not int or not 0 <= j < cap for j in indices
            ):
                raise ValueError(f"Invalid number or indices of selected neurons in block{i}")


def _check_initial_validation(initial: dict[str, Any], experiment: dict[str, Any], *, samples: int | None) -> None:
    metrics = initial["metrics"]
    if (initial["initial_sha256"] != experiment["initial_sha256"]
            or initial["config_sha256"] != experiment["config_sha256"]
            or metrics["split"] != "validation"
            or (samples is not None and (
                metrics["samples"] != samples or not math.isfinite(metrics["loss"])
                or not 0 <= metrics["accuracy"] <= 1
            ))):
        raise ValueError("Initial evaluation has different provenance or invalid validation metrics")


def _run_locked(manifest_path: Path, *, publish_dir: Path | None = None) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    is_grid = manifest.get("schema") == "vit_scratch_grid_v1"
    is_repeats = manifest.get("schema") == "vit_seed_repeats_v1"
    is_finetunes = manifest.get("schema") == FINETUNE_SCHEMA
    is_transfer = manifest.get("schema") == TRANSFER_SCHEMA
    is_iterative = manifest.get("schema") == ITERATIVE_SCHEMA
    verified_transfer = is_finetunes or is_transfer
    validated_design = verified_transfer or is_iterative
    scratch_only = is_grid or is_repeats
    if not (scratch_only or validated_design) and manifest.get("schema") != "vit_stage_d_v1":
        raise ValueError("Unsupported study manifest")
    if publish_dir is not None and not (scratch_only or validated_design):
        raise ValueError("Publishing is not supported for stage D")
    if file_sha256(manifest["source_checkpoint"]) != manifest["source_sha256"]:
        raise ValueError("Baseline checkpoint changed after preparation")
    experiments = manifest["experiments"]
    roots = {Path(e["result_dir"]).parent for e in experiments}
    if scratch_only:
        result_root = Path(manifest["result_root"])
        base = load_json(manifest["source_config"])
        source_key = "architectures" if is_grid else "source_grid"
        if (config_sha256(base) != manifest["source_config_sha256"]
                or file_sha256(manifest[source_key]) != manifest[f"{source_key}_sha256"]
                or not run_complete(base)):
            raise ValueError("Scratch study inputs changed or baseline is incomplete")
        if is_repeats and "baseline_repeats_manifest" in manifest:
            if file_sha256(manifest["baseline_repeats_manifest"]) != manifest["baseline_repeats_sha256"]:
                raise ValueError("Baseline repeats manifest changed after preparation")
    elif validated_design:
        result_root = Path(manifest["result_root"])
        base = load_json(manifest["source_config"])
        spec = ViTSpec(**{k: v for k, v in manifest["model_spec"].items() if k != "type"})
        if (manifest["test_policy"] != "validation_only" or manifest["train_seed"] != 1 or base["seed"] != 1
                or base["model_spec"] != manifest["model_spec"] or base["optimizer"] != "adamw"
                or base.get("resume_from") or base.get("overwrite")
                or Path(manifest["source_checkpoint"]).resolve() != (Path(base["output_dir"]) / "best.pt").resolve()
                or config_sha256(base) != manifest["source_config_sha256"]
                or any(file_sha256(m["path"]) != m["sha256"] for m in manifest["input_manifests"])
                or not run_complete(base)):
            raise ValueError("Study inputs changed or are incomplete")
        if is_transfer:
            _check_transfer_design(manifest, experiments, spec)
        elif is_iterative:
            check_step(manifest, base, spec, run_complete)
        else:
            pairs = [(e["budget"], e["width_rule"], e["architecture_seed"]) for e in experiments]
            expected = {(budget, method, seed) for budget in BUDGETS for method, seed in PROFILES}
            if (len(pairs) != len(expected) or set(pairs) != expected
                    or any(e["reused_from_stage_d"] != (pair == REUSED_PAIR)
                           for pair, e in zip(pairs, experiments, strict=True))):
                raise ValueError("Unexpected scratch/fine-tune pair coverage")
    elif len(roots) != 1:
        raise ValueError("Stage-D runs must share one result root")
    else:
        result_root = next(iter(roots))
    if len({e["name"] for e in experiments}) != len(experiments):
        raise ValueError("Duplicate run names")
    if len({Path(e["result_dir"]).resolve() for e in experiments}) != len(experiments):
        raise ValueError("Duplicate result directories")
    configs = {}
    completed = {}
    # Preflight ALL runs before starting expensive work.
    for experiment in experiments:
        config = load_json(experiment["config"])
        if config_sha256(config) != experiment["config_sha256"]:
            raise ValueError(f"Frozen configuration changed: {experiment['config']}")
        if (config["output_dir"] != experiment["result_dir"]
                or config["inner_widths"] != experiment["inner_widths"]
                or config["epochs"] != experiment["epochs"]):
            raise ValueError("Manifest and configuration differ")
        if experiment["initial_checkpoint"]:
            if config.get("resume_from") != experiment["initial_checkpoint"]:
                raise ValueError("Fine-tune initialization path mismatch")
            if file_sha256(experiment["initial_checkpoint"]) != experiment["initial_sha256"]:
                raise ValueError("Fine-tune initialization changed after preparation")
        configs[experiment["name"]] = config
        completed[experiment["name"]] = run_complete(config)
        if scratch_only:
            reused = experiment["reused_from_stage_d"] if is_grid else experiment["reused_from_seed1"]
            reused_baseline = is_repeats and experiment.get("reused_baseline", False)
            expected_protocol = manifest["protocol_id"]
            if is_repeats and reused and experiment["budget"] == "full":
                expected_protocol = base["protocol_id"]
            if (config.get("resume_from") or config.get("overwrite")
                    or config["model_spec"] != manifest["model_spec"]
                    or config["protocol_id"] != expected_protocol
                    or experiment["mode"] != "scratch" or experiment["initial_checkpoint"]):
                raise ValueError("Study must contain only compatible scratch runs")
            if is_repeats and (
                config["seed"] != experiment["train_seed"] or config["seed"] not in manifest["train_seeds"]
                or reused != (config["seed"] == 1)
                or (reused_baseline and (
                    "baseline_repeats_manifest" not in manifest or experiment["budget"] != "full" or reused
                ))
                or (manifest["budget"] == "p050" and experiment["budget"] == "full"
                    and not (reused or reused_baseline))
            ):
                raise ValueError("Repeat seed or reuse flag mismatch")
            if reused or reused_baseline:
                if (not completed[experiment["name"]] or file_sha256(Path(config["output_dir"]) / "best.pt")
                        != experiment["reused_best_sha256"]):
                    raise ValueError(f"Reused result changed: {experiment['name']}")
            elif Path(config["output_dir"]).parent != result_root:
                raise ValueError("New scratch run must stay within the study result root")
        elif verified_transfer:
            _check_finetune_pair(manifest, experiment, config, base, spec, completed[experiment["name"]])
        elif is_iterative:
            check_branch(manifest, experiment, config, base, spec)
    status_path = result_root / "run_status.json"
    status = {"manifest": str(manifest_path), "test_evaluated": False, "runs": {}}

    def record(name: str, state: str, **extra: Any) -> None:
        status["runs"][name] = {"state": state, **extra}
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_json(status, status_path)

    # Record the fixed masks' initial accuracy BEFORE any fine-tune.
    for experiment in experiments:
        name, config = experiment["name"], configs[experiment["name"]]
        record(name, "complete" if completed[name] else "pending")
        if not experiment["initial_checkpoint"]:
            continue
        initial_path = Path(experiment["initial_validation"])
        samples = manifest["validation_samples"] if validated_design else None
        if initial_path.exists():
            _check_initial_validation(load_json(initial_path), experiment, samples=samples)
        else:
            print(f"Initial validation: {name}", flush=True)
            metrics = evaluate_checkpoint(config, experiment["initial_checkpoint"], split="validation")
            initial = {"initial_sha256": experiment["initial_sha256"],
                       "config_sha256": experiment["config_sha256"], "metrics": metrics}
            _check_initial_validation(initial, experiment, samples=samples)
            save_json(initial, initial_path)
    for experiment in experiments:
        name, config = experiment["name"], configs[experiment["name"]]
        if completed[name]:
            print(f"Verified complete; skipping {name}", flush=True)
            continue
        output = Path(config["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        log_path = output / "train.log"
        record(name, "training", log=str(log_path))
        print(f"Training {name}; log: {log_path}", flush=True)
        try:
            with log_path.open("x") as log:
                subprocess.run([sys.executable, "-u", "-m", "project_rank.train",
                                "--config", experiment["config"]], stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            if not run_complete(config):
                raise RuntimeError(f"Training returned without complete artifacts: {name}")
        except Exception as exc:
            record(name, "failed", error=str(exc), log=str(log_path))
            raise
        record(name, "complete", log=str(log_path))
    summary = {
        "schema": "vit_stage_d_validation_summary_v1", "manifest": str(manifest_path),
        "protocol_id": manifest["protocol_id"], "train_seed": manifest.get("train_seed"),
        "source_checkpoint": manifest["source_checkpoint"], "source_sha256": manifest["source_sha256"],
        "baseline_validation_accuracy": manifest["source_validation_accuracy"],
        "test_evaluated": False, "experiments": [],
    }
    for experiment in experiments:
        history = load_json(Path(experiment["result_dir"]) / "history.json")
        best = max(history, key=lambda row: row["validation"]["accuracy"])
        initial = load_json(experiment["initial_validation"])["metrics"] if experiment["initial_validation"] else None
        summary["experiments"].append({
            **experiment, "epochs_completed": len(history), "best_epoch": best["epoch"],
            "validation_accuracy": best["validation"]["accuracy"],
            "validation_loss": best["validation"]["loss"], "initial_validation": initial,
            "training_seconds": sum(row["train"]["seconds"] for row in history),
        })
    if is_grid:
        summary = summarize_grid(manifest, summary["experiments"])
        summary["manifest"] = str(manifest_path)
        summary_path = write_grid_summary(summary, result_root)
        if publish_dir is not None:
            write_grid_summary(summary, publish_dir)
        print(f"Completed scratch grid; summary: {summary_path}", flush=True)
    elif is_repeats:
        summary = summarize_repeats(manifest, summary["experiments"])
        summary["manifest"] = str(manifest_path)
        summary_path = write_repeats_summary(summary, result_root)
        if publish_dir is not None:
            write_repeats_summary(summary, publish_dir)
        print(f"Completed repeats; summary: {summary_path}", flush=True)
    elif is_finetunes:
        summary = summarize_finetunes(manifest, summary["experiments"])
        summary["manifest"] = str(manifest_path)
        summary_path = write_finetune_summary(summary, result_root)
        if publish_dir is not None:
            write_finetune_summary(summary, publish_dir)
        print(f"Completed paired fine-tunes; summary: {summary_path}", flush=True)
    elif is_transfer:
        summary = summarize_transfer(manifest, summary["experiments"])
        summary["manifest"] = str(manifest_path)
        summary_path = write_transfer_summary(summary, result_root)
        if publish_dir is not None:
            write_transfer_summary(summary, publish_dir)
        print(f"Completed fixed-width transfer; summary: {summary_path}", flush=True)
    elif is_iterative:
        summary = write_iterative(manifest, summary, result_root, publish_dir=publish_dir)
        print(f"Completed iterative step; summary: {result_root / (iterative_stem(manifest) + '.json')}", flush=True)
    else:
        save_json(summary, result_root / "validation_summary.json")
        print(f"Completed {len(experiments)} runs; summary: {result_root / 'validation_summary.json'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a frozen ViT study sequentially; validation only")
    parser.add_argument("--manifest", default="configs/vit/p060_stage_d_seed1/manifest.json")
    parser.add_argument("--publish-dir", type=Path, help="Also write verified comparison JSON/CSV here")
    args = parser.parse_args()
    run_study(args.manifest, publish_dir=args.publish_dir)


if __name__ == "__main__":
    main()
