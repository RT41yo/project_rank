"""Evaluate exactly the hash-pinned final ViT manifest on official CIFAR-10 test."""
from __future__ import annotations

import argparse
import fcntl
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from project_rank.data import build_test_loader
from project_rank.models.factory import model_from_checkpoint
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.prepare_vit_final_test import DEFAULT
from project_rank.prepare_vit_p060 import config_sha256, file_sha256
from project_rank.train import _run_epoch
from project_rank.utils import environment_summary, load_json, resolve_device, save_json
from project_rank.vit_spec import count_vit_macs

EVAL_KEYS = ("dataset", "data_dir", "num_classes", "batch_size", "num_workers", "device", "amp")


def preflight(manifest_path: Path, digest: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if file_sha256(manifest_path) != digest:
        raise ValueError("Final manifest SHA-256 does not match the frozen evaluation set")
    manifest = load_json(manifest_path)
    if (manifest["schema"] != "vit_final_test_manifest_v1" or manifest["dataset"] != "cifar10"
            or manifest["split"] != "test" or manifest["expected_samples"] != 10000):
        raise ValueError("Expected the official CIFAR-10 final test manifest")
    if any(file_sha256(row["path"]) != row["sha256"] for row in manifest["input_manifests"]):
        raise ValueError("One or more study manifests changed after freezing")
    points = manifest["evaluations"]
    if not points or len({p["id"] for p in points}) != len(points) or len({
        Path(p["checkpoint"]).resolve() for p in points
    }) != len(points):
        raise ValueError("Missing or duplicate physical evaluation points")
    settings = None
    for p in points:
        config = load_json(p["config"])
        profile = {key: config[key] for key in EVAL_KEYS}
        if (config_sha256(config) != p["config_sha256"] or config["inner_widths"] != p["inner_widths"]
                or config["seed"] != p["train_seed"] or config["model_spec"] != manifest["model_spec"]
                or profile["dataset"] != "cifar10" or config.get("pin_memory") is not None
                or (p["kind"] == "initial" and (p["checkpoint_epoch"] != 0 or p["checkpoint"] != config.get("resume_from")))
                or (p["kind"] == "best" and Path(p["checkpoint"]).resolve() !=
                    (Path(config["output_dir"]) / "best.pt").resolve())
                or p["kind"] not in ("initial", "best")
                or file_sha256(p["checkpoint"]) != p["checkpoint_sha256"]):
            raise ValueError(f"Frozen evaluation inputs changed: {p['id']}")
        if settings is None:
            settings = profile
        elif settings != profile:
            raise ValueError(f"Inconsistent official-test settings: {p['id']}")
    return manifest, settings


def _record_provenance(point: dict[str, Any], digest: str) -> dict[str, Any]:
    return {"manifest_sha256": digest, "id": point["id"], "checkpoint_sha256": point["checkpoint_sha256"],
            "config_sha256": point["config_sha256"]}


def validate_record(record: dict[str, Any], point: dict[str, Any], digest: str, samples: int) -> None:
    metrics = record["metrics"]
    if (any(record.get(key) != value for key, value in _record_provenance(point, digest).items())
            or metrics["split"] != "test" or metrics["samples"] != samples
            or not (0 <= metrics["accuracy"] <= 1 and math.isfinite(metrics["loss"]) and metrics["loss"] >= 0)
            or not math.isclose(metrics["accuracy"] * samples, round(metrics["accuracy"] * samples),
                                rel_tol=0., abs_tol=1e-8)):
        raise ValueError(f"Invalid or mismatched final test result: {point['id']}")


def run(manifest_path: Path, digest: str, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, config = preflight(manifest_path, digest)
        if set(output.glob("*.json")) - {
            *(output / f"{i:03}.json" for i in range(1, len(manifest["evaluations"]) + 1)), output / "completed.json",
        }:
            raise ValueError("Unexpected records in the final test directory")
        pending, samples = [], manifest["expected_samples"]
        for i, point in enumerate(manifest["evaluations"], start=1):
            path = output / f"{i:03}.json"
            if path.exists():
                validate_record(load_json(path), point, digest, samples)
            else:
                pending.append((i, point, path))
        completed_path = output / "completed.json"
        status = {"manifest": str(manifest_path), "manifest_sha256": digest, "split": "test",
                  "samples_per_evaluation": samples, "evaluations": len(manifest["evaluations"])}
        if completed_path.exists():
            complete = load_json(completed_path)
            if pending or any(complete.get(k) != v for k, v in status.items()):
                raise ValueError("Inconsistent existing test completion record")
            return complete
        if pending:
            print(f"Preflight passed; {len(pending)} evaluations on the official CIFAR-10 test split", flush=True)
            device = resolve_device(config["device"])
            loader = build_test_loader(config)
            if len(loader.dataset) != samples:
                raise ValueError(f"Expected {samples} official test samples")
            criterion = nn.CrossEntropyLoss()
            amp = bool(config["amp"]) and device.type == "cuda"
            for i, point, path in pending:
                print(f"{i}/{len(manifest['evaluations'])}: {point['id']}", flush=True)
                ckpt = torch.load(point["checkpoint"], map_location="cpu", weights_only=False)
                model = model_from_checkpoint(ckpt)
                if (not isinstance(model, ViTTinyCIFAR) or ckpt["epoch"] != point["checkpoint_epoch"]
                        or model.spec.to_dict() != manifest["model_spec"] or list(model.inner_widths) != point["inner_widths"]
                        or sum(p.numel() for p in model.parameters()) != point["parameters"]
                        or count_vit_macs(model.inner_widths, model.spec) != point["macs_per_image"]
                        or (point["kind"] == "best" and config_sha256(ckpt["config"]) != point["config_sha256"])):
                    raise ValueError(f"Loaded checkpoint disagrees with frozen metadata: {point['id']}")
                metrics = _run_epoch(model.to(device), loader, criterion, device,
                                     optimizer=None, scaler=None, amp_enabled=amp)
                record = {**_record_provenance(point, digest), "metrics": {"split": "test", **metrics}}
                validate_record(record, point, digest, samples)
                temp = path.with_suffix(".tmp")
                save_json(record, temp)
                temp.replace(path)
                del model, ckpt
        complete = {**status, "settings": config, "environment": environment_summary()}
        save_json(complete, completed_path)
        return complete


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate only the frozen ViT official-test manifest")
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.manifest, args.manifest_sha256, args.output_dir)
    print(f"Verified {result['evaluations']} complete test evaluations in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
