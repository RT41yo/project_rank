from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("torch")

from project_rank.architectures import make_pruning_architecture
from project_rank.prepare_vit_grid import METHODS, prepare_grid
from project_rank.prepare_vit_p060 import config_sha256, file_sha256
from project_rank.prepare_vit_repeats import prepare_repeats
from project_rank.run_vit_study import run_study
from project_rank.train import train_from_config
from project_rank.utils import load_json, save_json
from project_rank.vit_architectures import random_vit_architecture
from project_rank.vit_repeats_summary import summarize_repeats
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters


def test_vit_pruning_uses_layer_normalized_group_scores_and_vit_budget():
    spec = ViTSpec(embed_dim=6, depth=2, num_heads=3)
    base = (8, 8)
    target = count_vit_parameters((6, 8), spec)
    scores = [[.01] * 2 + [1.] * 6, [100.] * 8]
    result = make_pruning_architecture(
        scores, target, "l1_weight", base_widths=base,
        count_parameters=lambda widths: count_vit_parameters(widths, spec),
    )
    assert result.inner_widths == (6, 8)
    assert result.parameters == target


def test_grid_deduplicates_profiles_reuses_stage_d_and_writes_summary(tmp_path):
    spec = ViTSpec(embed_dim=24, depth=4, num_heads=3)
    base = {
        "model_spec": spec.to_dict(), "inner_widths": list(spec.default_widths),
        "protocol_id": "synthetic_pilot", "optimizer": "adamw", "learning_rate": .0003,
        "seed": 1, "dataset": "synthetic", "device": "cpu", "amp": False,
        "synthetic_train_size": 2, "synthetic_val_size": 2,
        "num_workers": 0, "batch_size": 2, "epochs": 1,
        "output_dir": str(tmp_path / "baseline"),
    }
    baseline = train_from_config(base)
    full = count_vit_parameters(spec=spec)
    random = [random_vit_architecture(round(full * .60), seed, spec) for seed in range(1001, 1011)]
    assert len({a.inner_widths for a in random}) == 10
    entries = [
        {**a.to_dict(), "architecture_seed": seed, "macs_per_image": count_vit_macs(a.inner_widths, spec)}
        for seed, a in enumerate(random, start=1001)
    ]
    # All six methods happen to match random_arch1002: they share its physical run.
    entries.extend({**entries[1], "name": method, "architecture_seed": None} for method in METHODS)
    old_runs = []
    for method, seed, architecture in (
        ("erank_per_image", None, random[1]), ("random", 1001, random[0]),
    ):
        config = {**base, "inner_widths": list(architecture.inner_widths),
                  "protocol_id": "synthetic_grid", "output_dir": str(tmp_path / f"old_{method}")}
        train_from_config(config)
        config_path = tmp_path / f"{method}.json"
        save_json(config, config_path)
        old_runs.append({"mode": "scratch", "width_rule": method, "architecture_seed": seed,
                         "config": str(config_path), "result_dir": config["output_dir"],
                         "config_sha256": config_sha256(config)})
    base_config, architectures, stage_d = (tmp_path / name for name in ("base.json", "arch.json", "prior.json"))
    save_json(base, base_config)
    save_json({
        "schema": "vit_mlp_architectures_v1", "model_spec": spec.to_dict(),
        "protocol_id": base["protocol_id"], "full_parameters": full,
        "analysis_metadata": {"checkpoint": baseline["checkpoint"], "samples": 2, "exclude_cls": True},
        "budgets": [{"label": "p060", "reference_parameters": random[0].parameters, "architectures": entries}],
    }, architectures)
    save_json({
        "schema": "vit_stage_d_v1", "model_spec": spec.to_dict(), "train_seed": 1,
        "protocol_id": "synthetic_grid", "source_checkpoint": baseline["checkpoint"],
        "source_sha256": file_sha256(baseline["checkpoint"]), "calibration_samples": 2,
        "source_validation_accuracy": baseline["best_validation_accuracy"], "experiments": old_runs,
    }, stage_d)
    config_dir, result_root = tmp_path / "grid_configs", tmp_path / "grid_results"
    manifest = prepare_grid(base_config, architectures, stage_d, config_dir, result_root)
    runs = manifest["experiments"]
    assert len(runs) == 10 and manifest["logical_points"] == 16
    assert sum(r["reused_from_stage_d"] for r in runs) == 2
    assert len(runs[0]["aliases"]) == 7 and runs[0]["reused_from_stage_d"]
    before = [file_sha256(Path(r["result_dir"]) / "best.pt") for r in runs if r["reused_from_stage_d"]]
    for run in runs:
        if not run["reused_from_stage_d"]:
            train_from_config(load_json(run["config"]))
    summary = run_study(config_dir / "manifest.json", publish_dir=tmp_path / "public")
    assert summary["random_summary"]["count"] == 10
    assert len(summary["logical_points"]) == 16 and len(summary["physical_runs"]) == 10
    assert not summary["test_evaluated"]
    assert (tmp_path / "public/p060_grid_validation.csv").is_file()
    assert before == [file_sha256(Path(r["result_dir"]) / "best.pt") for r in runs if r["reused_from_stage_d"]]
    assert not list(tmp_path.rglob("test.json"))

    repeats_config, repeats_results = tmp_path / "repeats_configs", tmp_path / "repeats_results"
    repeats = prepare_repeats(config_dir / "manifest.json", repeats_config, repeats_results)
    assert len(repeats["experiments"]) == 9  # Baseline + two compact profiles for each seed.
    assert sum(run["reused_from_seed1"] for run in repeats["experiments"]) == 3
    for run in repeats["experiments"]:
        config = load_json(run["config"])
        assert config["seed"] == run["train_seed"]
        assert config["learning_rate"] == base["learning_rate"] and not config.get("resume_from")
        if not run["reused_from_seed1"]:
            train_from_config(config)
    result = run_study(repeats_config / "manifest.json", publish_dir=tmp_path / "public")
    assert len(result["profiles"]) == 8 and len(result["physical_runs"]) == 9
    assert result["train_seeds"] == [1, 2, 3] and result["data_split_changes_with_seed"]
    assert not result["test_evaluated"]
    assert (tmp_path / "public/p060_repeats_validation.csv").is_file()
    repeat_profiles = {p["method"]: p for p in result["profiles"]}
    assert repeat_profiles["erank_weight"]["by_seed"] == repeat_profiles["erank_per_image"]["by_seed"]
    assert repeat_profiles["baseline"]["mean_paired_delta_vs_baseline_pp"] == 0
    assert repeat_profiles["random"]["mean_paired_delta_vs_random_arch1001_pp"] == 0
    assert not list(tmp_path.rglob("test.json"))

    # A different budget must not reuse stage-D weights or overwrite p060 tables.
    other_random = [random_vit_architecture(round(full * .50), seed, spec) for seed in range(1001, 1011)]
    other_entries = [
        {**a.to_dict(), "architecture_seed": seed, "macs_per_image": count_vit_macs(a.inner_widths, spec)}
        for seed, a in enumerate(other_random, start=1001)
    ]
    matching = {"erank_per_image": 1, "uniform": 2}
    other_entries.extend(
        {**other_entries[matching.get(method, 0)], "name": method, "architecture_seed": None}
        for method in METHODS
    )
    report = load_json(architectures)
    report["budgets"].append({
        "label": "p050", "reference_parameters": other_random[0].parameters, "architectures": other_entries,
    })
    other_architectures = tmp_path / "other_arch.json"
    save_json(report, other_architectures)
    other_config, other_results = tmp_path / "other_config", tmp_path / "other_results"
    other = prepare_grid(base_config, other_architectures, stage_d, other_config, other_results, budget_label="p050")
    assert other["budget"] == "p050"
    for run in other["experiments"]:
        assert run["name"].startswith("p050_") and not run["reused_from_stage_d"]
        train_from_config(load_json(run["config"]))
    other_summary = run_study(other_config / "manifest.json", publish_dir=tmp_path / "public")
    assert other_summary["budget"] == "p050" and len(other_summary["logical_points"]) == 16
    assert (tmp_path / "public/p050_grid_validation.csv").is_file()
    assert load_json(tmp_path / "public/p060_grid_validation.json") == summary
    assert not list(tmp_path.rglob("test.json"))

    p050_config, p050_results = tmp_path / "p050_config", tmp_path / "p050_results"
    baseline_repeats = repeats_config / "manifest.json"
    with pytest.raises(ValueError, match="p050 requires"):
        prepare_repeats(other_config / "manifest.json", p050_config, p050_results)
    p050 = prepare_repeats(other_config / "manifest.json", p050_config, p050_results,
                           baseline_repeats_path=baseline_repeats)
    assert p050["practical_tolerance_pp"] == .5 and len(p050["experiments"]) == 12
    assert len(list(p050_config.glob("*scratch*.json"))) == 6
    reused_baselines = [run for run in p050["experiments"] if run.get("reused_baseline")]
    assert {run["train_seed"] for run in reused_baselines} == {2, 3}
    for run in reused_baselines:
        assert next(old for old in repeats["experiments"] if old["name"] == run["name"])["config"] == run["config"]
    for run in p050["experiments"]:
        if not run.get("reused_baseline") and not run["reused_from_seed1"]:
            assert run["budget"] == "p050" and run["train_seed"] in (2, 3)
            train_from_config(load_json(run["config"]))
    p050_result = run_study(p050_config / "manifest.json", publish_dir=tmp_path / "public")
    assert (tmp_path / "public/p050_repeats_validation.csv").is_file()
    assert load_json(tmp_path / "public/p060_repeats_validation.json") == result
    assert not p050_result["test_evaluated"]
    assert not list(tmp_path.rglob("test.json"))

    # The comparison is paired by seed, not against the mean full-model accuracy.
    runs = deepcopy(p050_result["physical_runs"])
    accuracies = {
        "baseline": (.80, .90, .84), "erank_per_image": (.795, .894, .841),
        "uniform": (.80, .90, .84), "random": (.792, .895, .836),
    }
    for run in runs:
        run["validation_accuracy"] = accuracies[run["aliases"][0]["method"]][run["train_seed"] - 1]
    erank = next(row for row in summarize_repeats(p050, runs)["profiles"] if row["method"] == "erank_per_image")
    assert [p["within_practical_tolerance"] for p in erank["by_seed"].values()] == [True, False, True]
    assert erank["by_seed"]["2"]["delta_vs_baseline_pp"] == pytest.approx(-.6)
    assert erank["by_seed"]["3"]["delta_vs_random_arch1001_pp"] == pytest.approx(.5)
