"""Freeze seed-2/3 scratch repeats of the selected seed-1 ViT profiles."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from project_rank.prepare_vit_grid import METHODS, training_recipe
from project_rank.prepare_vit_p060 import config_sha256, file_sha256
from project_rank.run_vit_study import run_complete
from project_rank.utils import load_json, save_json
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters

SEEDS = (1, 2, 3)
PROFILES = {
    "p060": ("baseline", *METHODS, "random"),
    "p050": ("baseline", "erank_per_image", "uniform", "random"),
}
P050_TOLERANCE_PP = 0.5


def _baseline_references(
    path: str | Path, grid: dict[str, Any], base: dict[str, Any],
) -> dict[int, dict[str, Any]]:
    source = load_json(path)
    if ((source["schema"], source["budget"], source["train_seeds"]) != ("vit_seed_repeats_v1", "p060", list(SEEDS))
            or any(source[key] != grid[key] for key in (
                "protocol_id", "source_sha256", "source_config_sha256", "model_spec",
            ))):
        raise ValueError("Expected matching baseline repeats from the p060 study")
    references = {}
    for seed in SEEDS[1:]:
        rows = [row for row in source["experiments"]
                if row["budget"] == "full" and row["train_seed"] == seed
                and row["aliases"] == [{"method": "baseline", "architecture_seed": None}]]
        if len(rows) != 1:
            raise ValueError(f"Expected one previously trained full baseline for seed {seed}")
        row = rows[0]
        config = load_json(row["config"])
        if (config_sha256(config) != row["config_sha256"]
                or config["output_dir"] != row["result_dir"]
                or config["inner_widths"] != row["inner_widths"]):
            raise ValueError(f"Frozen baseline config mismatch for seed {seed}")
        if (row["mode"] != "scratch" or config["inner_widths"] != base["inner_widths"]
                or config["protocol_id"] != grid["protocol_id"]
                or training_recipe(config) != {**training_recipe(base), "seed": seed}
                or not run_complete(config)):
            raise ValueError(f"Incompatible or incomplete full baseline for seed {seed}")
        references[seed] = row
    return references


def prepare_repeats(
    grid_path: str | Path, config_dir: str | Path, result_root: str | Path,
    *, baseline_repeats_path: str | Path | None = None,
) -> dict[str, Any]:
    config_dir, result_root = Path(config_dir), Path(result_root)
    for directory in (config_dir, result_root):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Nonempty destination: {directory}; reuse the frozen manifest")
    grid = load_json(grid_path)
    budget_label = grid["budget"]
    if (grid["schema"], grid["train_seed"]) != ("vit_scratch_grid_v1", 1) or budget_label not in PROFILES:
        raise ValueError("Expected a frozen seed-1 p050 or p060 scratch grid")
    if (budget_label == "p050") != (baseline_repeats_path is not None):
        raise ValueError("p050 requires the completed p060 baseline repeats; p060 does not take this input")
    base_path = grid["source_config"]
    base = load_json(base_path)
    if (base["seed"] != 1 or base["optimizer"] != "adamw"
            or base["model_spec"] != grid["model_spec"]
            or config_sha256(base) != grid["source_config_sha256"]
            or Path(grid["source_checkpoint"]).resolve() != (Path(base["output_dir"]) / "best.pt").resolve()
            or file_sha256(grid["source_checkpoint"]) != grid["source_sha256"]
            or file_sha256(grid["architectures"]) != grid["architectures_sha256"]):
        raise ValueError("Grid inputs or baseline recipe changed")
    spec = ViTSpec(**{k: v for k, v in base["model_spec"].items() if k != "type"})
    if tuple(base["inner_widths"]) != spec.default_widths:
        raise ValueError("Expected the full baseline")
    profiles = [(m, 1001 if m == "random" else None) for m in PROFILES[budget_label]]
    expected = set(profiles)
    references = _baseline_references(baseline_repeats_path, grid, base) if baseline_repeats_path else {}
    covered = set()
    groups = []
    baseline = {"config": base_path, "config_sha256": grid["source_config_sha256"],
                "inner_widths": base["inner_widths"], "result_dir": base["output_dir"],
                "aliases": [{"method": "baseline", "architecture_seed": None}]}
    for row in [baseline, *grid["experiments"]]:
        aliases = [a for a in row["aliases"] if (a["method"], a["architecture_seed"]) in expected]
        if not aliases:
            continue
        config = load_json(row["config"])
        widths = spec.widths(row["inner_widths"])
        if (config_sha256(config) != row["config_sha256"] or config["inner_widths"] != list(widths)
                or config["output_dir"] != row["result_dir"] or training_recipe(config) != training_recipe(base)
                or config.get("resume_from") or config.get("overwrite") or not run_complete(config)):
            raise ValueError(f"Incompatible or incomplete seed-1 run: {row['config']}")
        if any((a["method"], a["architecture_seed"]) in covered for a in aliases):
            raise ValueError("Duplicate method in selected seed-1 profiles")
        covered.update((a["method"], a["architecture_seed"]) for a in aliases)
        groups.append((row, config, widths, aliases))
    if covered != expected or len({widths for _, _, widths, _ in groups}) != len(groups):
        raise ValueError("Missing methods or duplicate physical profiles in seed-1 sources")

    configs, experiments = {}, []
    for seed in SEEDS:
        for row, original, widths, aliases in groups:
            first = aliases[0]
            method = f"random_arch{first['architecture_seed']}" if first["method"] == "random" else first["method"]
            budget = "full" if method == "baseline" else budget_label
            name = f"{budget}_{method}_scratch_seed{seed}"
            reused_baseline = budget == "full" and seed in references
            if seed == 1:
                config_path, config = row["config"], original
            elif reused_baseline:
                config_path = references[seed]["config"]
                config = load_json(config_path)
            else:
                config_path = config_dir / f"{name}.json"
                config = {
                    **original, "seed": seed, "output_dir": str(result_root / name),
                    "rank_checkpoint_epochs": [], "protocol_id": grid["protocol_id"],
                    "experiment": {"family": "vit_seed_repeats", "budget": budget,
                                   "mode": "scratch", "fixed_profile": row["config"]},
                }
                configs[config_path] = config
            experiment = {
                "name": name, "mode": "scratch", "train_seed": seed, "budget": budget,
                "aliases": aliases, "inner_widths": list(widths), "epochs": config["epochs"],
                "config": str(config_path), "config_sha256": config_sha256(config),
                "result_dir": config["output_dir"], "parameters": count_vit_parameters(widths, spec),
                "macs_per_image": count_vit_macs(widths, spec), "reused_from_seed1": seed == 1,
                "initial_checkpoint": None, "initial_validation": None,
            }
            if reused_baseline:
                experiment["reused_baseline"] = True
            if seed == 1 or reused_baseline:
                experiment["reused_best_sha256"] = file_sha256(Path(config["output_dir"]) / "best.pt")
            experiments.append(experiment)
    manifest = {
        "schema": "vit_seed_repeats_v1", "protocol_id": grid["protocol_id"], "budget": budget_label,
        "result_root": str(result_root), "source_grid": str(grid_path), "source_grid_sha256": file_sha256(grid_path),
        "train_seeds": list(SEEDS), "fixed_profiles": True, "data_split_changes_with_seed": True,
        "logical_profiles": [{"method": m, "architecture_seed": a} for m, a in profiles],
        **{key: grid[key] for key in (
            "model_spec", "source_checkpoint", "source_sha256", "source_config",
            "source_config_sha256", "source_validation_accuracy", "calibration_samples",
        )},
        "test_policy": "validation_only", "experiments": experiments,
    }
    if baseline_repeats_path:
        manifest.update(
            baseline_repeats_manifest=str(baseline_repeats_path),
            baseline_repeats_sha256=file_sha256(baseline_repeats_path),
            practical_tolerance_pp=P050_TOLERANCE_PP,
        )
    for path, config in configs.items():
        save_json(config, path)
    save_json(manifest, config_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the selected ViT repeats without training")
    parser.add_argument("--budget", choices=PROFILES, default="p060")
    parser.add_argument("--grid")
    parser.add_argument("--config-dir")
    parser.add_argument("--result-root")
    parser.add_argument("--baseline-repeats", help="Previously completed p060 repeats manifest (used by p050)")
    args = parser.parse_args()
    budget = args.budget
    grid = args.grid or f"configs/vit/{budget}_grid_seed1/manifest.json"
    if load_json(grid)["budget"] != budget:
        parser.error("--grid must match --budget")
    prior = args.baseline_repeats or ("configs/vit/p060_repeats/manifest.json" if budget == "p050" else None)
    manifest = prepare_repeats(
        grid, args.config_dir or f"configs/vit/{budget}_repeats",
        args.result_root or f"results/vit/{budget}_repeats", baseline_repeats_path=prior,
    )
    runs = manifest["experiments"]
    reused = sum(run["reused_from_seed1"] or run.get("reused_baseline", False) for run in runs)
    print(f"Frozen repeats: {len(runs)} physical runs ({reused} reused, {len(runs) - reused} new).")


if __name__ == "__main__":
    main()
