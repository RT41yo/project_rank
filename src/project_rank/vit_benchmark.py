"""Benchmark frozen ViT checkpoints with synthetic inputs; no dataset is loaded."""
from __future__ import annotations

import argparse
import csv
import math
import subprocess
from pathlib import Path
from typing import Any

import torch

from project_rank.benchmark import benchmark
from project_rank.models.factory import model_from_checkpoint
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.plot_grid_results import _pyplot, _save
from project_rank.prepare_vit_grid import METHODS
from project_rank.prepare_vit_p060 import config_sha256, file_sha256
from project_rank.run_vit_study import run_complete
from project_rank.utils import environment_summary, load_json, resolve_device, save_json
from project_rank.vit_spec import count_vit_macs, count_vit_parameters

STEM = "inference_benchmark"
MODES = (("fp32_batch128", 128, torch.float32), ("fp16_batch1", 1, torch.float16))
WARMUP, ITERATIONS = 50, 200


def _grid_references(grid: dict[str, Any]) -> list[dict[str, Any]]:
    expected = {(method, None) for method in METHODS} | {("random", 1001)}
    if grid["budget"] == "p035":
        expected = {("erank_per_image", None)}
    covered = []
    references = []
    for run in grid["experiments"]:
        aliases = [(a["method"], a["architecture_seed"]) for a in run["aliases"]
                   if (a["method"], a["architecture_seed"]) in expected]
        if not aliases:
            continue
        covered.extend(aliases)
        labels = [method if seed is None else f"{method}_arch{seed}" for method, seed in aliases]
        references.append({**run, "budget": grid["budget"], "profile": " / ".join(labels)})
    if len(covered) != len(expected) or set(covered) != expected:
        raise ValueError(f"Incomplete or duplicate benchmark profile coverage: {grid['budget']}")
    return references


def collect_references(config_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grids = [load_json(config_root / f"{budget}_grid_seed1/manifest.json") for budget in ("p080", "p060", "p035")]
    anchor = grids[0]
    base = load_json(anchor["source_config"])
    ckpt = Path(base["output_dir"]) / "best.pt"
    if (base["seed"] != 1 or base["optimizer"] != "adamw" or not run_complete(base)
            or config_sha256(base) != anchor["source_config_sha256"]
            or ckpt.resolve() != Path(anchor["source_checkpoint"]).resolve()
            or file_sha256(ckpt) != anchor["source_sha256"]):
        raise ValueError("Expected the completed frozen baseline")
    refs = [{
        "name": "baseline", "budget": "full", "profile": "baseline", "config": anchor["source_config"],
        "config_sha256": anchor["source_config_sha256"], "result_dir": base["output_dir"],
        "inner_widths": base["inner_widths"], "parameters": anchor["full_parameters"],
        "macs_per_image": anchor["full_macs_per_image"], "best_sha256": anchor["source_sha256"],
    }]
    for grid, budget in zip(grids, ("p080", "p060", "p035"), strict=True):
        if (grid["schema"] != "vit_scratch_grid_v1" or grid["budget"] != budget
                or grid["test_policy"] != "validation_only" or grid["train_seed"] != 1
                or any(grid[k] != anchor[k] for k in ("source_sha256", "source_config_sha256", "model_spec"))):
            raise ValueError(f"Incompatible scratch grid: {budget}")
        refs.extend(_grid_references(grid))
    for source, budget in (("p080", "p060"), ("p060", "p040"), ("p040", "p035")):
        step = load_json(config_root / "iterative_seed1" / f"step_{source}_to_{budget}/manifest.json")
        if (step["schema"] != "vit_iterative_step_v1" or step["test_policy"] != "validation_only"
                or step["source_budget"] != source or step["budget"] != budget
                or step["source_sha256"] != anchor["source_sha256"]):
            raise ValueError(f"Incompatible iterative step: {source} → {budget}")
        run, = [e for e in step["experiments"] if e["mode"] == "scratch"]
        if run.get("reused_from_one_shot"):
            continue
        refs.append({**run, "budget": budget, "profile": "iterative_erank_per_image"})
    for ref in refs:
        path = Path(ref["result_dir"]) / "best.pt"
        cfg = load_json(ref["config"])
        digest = file_sha256(path)
        if (digest != ref.get("best_sha256", ref.get("reused_best_sha256", digest))
                or cfg["output_dir"] != ref["result_dir"] or cfg["model_spec"] != base["model_spec"]
                or cfg["inner_widths"] != ref["inner_widths"] or cfg.get("resume_from") or cfg["seed"] != 1
                or config_sha256(cfg) != ref["config_sha256"] or not run_complete(cfg)):
            raise ValueError(f"Invalid benchmark reference: {ref['name']}")
        ref.update(checkpoint=str(path), checkpoint_sha256=digest)
    if len({ref["checkpoint"] for ref in refs}) != len(refs):
        raise ValueError("Duplicate physical benchmark checkpoint")
    return base["model_spec"], refs


def _gpu_activity() -> dict[str, Any]:
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used",
                             "--format=csv,noheader"], capture_output=True, text=True, check=True)
    return {"gpu_name_driver_utilization_memory": result.stdout.strip().splitlines()}


def run(config_root: Path) -> dict[str, Any]:
    spec, refs = collect_references(config_root)
    device = resolve_device("cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = _gpu_activity()
    modes, rows = [], []
    for mode, batch, dtype in MODES:
        modes.append({"mode": mode, "batch_size": batch, "dtype": str(dtype),
                      "warmup": WARMUP, "iterations": ITERATIONS})
        baseline = None
        for ref in refs:
            print(f"Benchmark {mode} {ref['name']}", flush=True)
            torch.manual_seed(1)
            ckpt = torch.load(ref["checkpoint"], map_location="cpu", weights_only=False)
            model = model_from_checkpoint(ckpt)
            if not isinstance(model, ViTTinyCIFAR) or model.spec.to_dict() != spec:
                raise ValueError("Unexpected benchmark model or specification")
            model.to(device=device, dtype=dtype)
            metrics = benchmark(model, device, batch, WARMUP, ITERATIONS, dtype=dtype)
            count = count_vit_macs(model.inner_widths, model.spec)
            seconds = metrics["latency_median_ms"]
            if (metrics["parameters"] != ref["parameters"]
                    or ref["parameters"] != count_vit_parameters(model.inner_widths, model.spec)
                    or metrics["macs_per_batch"] != batch * count or count != ref["macs_per_image"]
                    or not math.isfinite(seconds) or seconds <= 0
                    or metrics["latency_p90_ms"] < seconds or metrics["peak_cuda_memory_bytes"] <= 0):
                raise ValueError(f"Invalid metrics or exact count mismatch: {ref['name']}")
            if ref["name"] == "baseline":
                baseline = seconds
            rows.append({
                "mode": mode, "name": ref["name"], "budget": ref["budget"], "profile": ref["profile"],
                **metrics, "macs_per_image": count, "speedup_vs_full": baseline / seconds,
                "checkpoint": ref["checkpoint"], "checkpoint_sha256": ref["checkpoint_sha256"],
                "inner_widths": ref["inner_widths"], "validation_accuracy": ckpt["validation_accuracy"],
            })
            del model
    return {
        "schema": "vit_inference_benchmark_v1", "test_evaluated": False, "input": "synthetic_cuda_resident",
        "synchronized_each_iteration": True, "tf32": False, "environment": environment_summary(),
        "gpu_before": start, "gpu_after": _gpu_activity(), "model_spec": spec, "modes": modes, "points": rows,
    }


def plot_benchmark(summary: dict[str, Any], path: Path) -> None:
    rows = [r for r in summary["points"] if r["mode"] == "fp32_batch128"]
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    try:
        for budget in dict.fromkeys(row["budget"] for row in rows):
            subset = [r for r in rows if r["budget"] == budget]
            latency = [r["latency_median_ms"] for r in subset]
            axes[0].scatter([r["macs_per_image"] / 1e6 for r in subset], latency, label=budget)
            axes[1].scatter(latency, [100 * r["validation_accuracy"] for r in subset], label=budget)
        axes[0].set(xlabel="MACs на изображение, млн", ylabel="Медианная задержка батча, мс")
        axes[1].set(xlabel="Медианная задержка батча, мс", ylabel="Точность на validation, %")
        for ax in axes:
            ax.grid(True, alpha=.25)
        axes[1].legend()
        fig.suptitle("ViT-Tiny: скорость инференса, FP32 / batch 128")
        _save(fig, path)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark frozen ViT layouts; no evaluation or training")
    parser.add_argument("--config-root", type=Path, default=Path("configs/vit"))
    parser.add_argument("--publish-dir", type=Path, default=Path("reports/data/vit"))
    parser.add_argument("--figure", type=Path, default=Path(f"reports/figures/vit/{STEM}.png"))
    parser.add_argument("--plot-from", type=Path)
    args = parser.parse_args()
    if args.plot_from:
        plot_benchmark(load_json(args.plot_from), args.figure)
        return
    json_path, csv_path = (args.publish_dir / f"{STEM}{suffix}" for suffix in (".json", ".csv"))
    if any(path.exists() for path in (json_path, csv_path, args.figure)):
        parser.error("Output exists; use fresh destinations or --plot-from")
    summary = run(args.config_root)
    save_json(summary, json_path)
    rows = summary["points"]
    with csv_path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**r, "inner_widths": " ".join(map(str, r["inner_widths"]))} for r in rows)
    plot_benchmark(summary, args.figure)
    print(f"Published {len(rows)} measurements to {json_path}", flush=True)


if __name__ == "__main__":
    main()
