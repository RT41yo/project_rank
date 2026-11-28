import json
from collections import Counter
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from project_rank.models import ViTTinyCIFAR
from project_rank.models.factory import model_from_checkpoint
from project_rank.prepare_vit_finetunes import prepare_finetunes
from project_rank.prepare_vit_p035_transfer import prepare_transfer
from project_rank.prepare_vit_p060 import config_sha256, file_sha256, prepare_study
from project_rank.run_vit_study import run_complete, run_study
from project_rank.train import train_from_config
from project_rank.utils import load_json, save_json
from project_rank.vit_finetune_summary import BUDGETS, PROFILES
from project_rank import vit_iterative
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters
from project_rank.vit_transfer import select_vit_neurons


@pytest.fixture
def study_inputs(tmp_path):
    spec = ViTSpec(embed_dim=12, depth=2)
    model = ViTTinyCIFAR(spec=spec)
    config = {
        "model_spec": spec.to_dict(), "inner_widths": list(spec.default_widths),
        "num_classes": 10, "protocol_id": "synthetic_pilot", "dataset": "synthetic",
        "seed": 1, "device": "cpu", "amp": False, "optimizer": "adamw",
        "learning_rate": .0003, "weight_decay": .05, "exclude_bias_norm_tokens_from_weight_decay": True,
        "scheduler": "cosine", "warmup_epochs": 0, "epochs": 1,
        "batch_size": 2, "num_workers": 0, "synthetic_train_size": 4, "synthetic_val_size": 3,
        "rank_checkpoint_epochs": [0, 1], "output_dir": str(tmp_path / "baseline"),
    }
    checkpoint = tmp_path / "source.pt"
    torch.save({"config": config, "model_state": model.state_dict(), "model_spec": spec.to_dict(),
                "inner_widths": list(spec.default_widths), "num_classes": 10,
                "validation_accuracy": .5, "epoch": 1}, checkpoint)
    architectures = {
        "model_spec": spec.to_dict(), "full_parameters": count_vit_parameters(spec=spec),
        "analysis_metadata": {"checkpoint": str(checkpoint), "samples": 3},
        "budgets": [{"label": "p060", "architectures": [
            {"name": "erank_per_image", "inner_widths": [8, 10], "parameters": count_vit_parameters([8, 10], spec)},
            {"name": "random", "architecture_seed": 1001, "inner_widths": [6, 12],
             "parameters": count_vit_parameters([6, 12], spec)},
        ]}],
    }
    covariance = {f"block{i + 1}": torch.diag(torch.arange(48, dtype=torch.float64)) for i in range(2)}
    return config, architectures, checkpoint, covariance


def prepare(tmp_path, inputs):
    return prepare_study(*inputs, tmp_path / "configs", tmp_path / "results",
                         fine_tune_epochs=1, fine_tune_warmup_epochs=0, calibration_samples=3)


def test_preparation_freezes_five_equal_budget_runs(tmp_path, study_inputs):
    manifest = prepare(tmp_path, study_inputs)
    runs = manifest["experiments"]
    assert len(runs) == 5
    assert len({r["parameters"] for r in runs}) == 1
    assert len({r["macs_per_image"] for r in runs}) == 1
    ft = [r for r in runs if r["mode"] == "finetune"]
    assert {r["transfer_method"] for r in ft} == {"l1", "random", "erank_subspace"}
    for r in runs:
        config = load_json(r["config"])
        assert config_sha256(config) == r["config_sha256"]
        assert config["seed"] == 1 and not config.get("overwrite")
        if r["mode"] == "scratch":
            assert "resume_from" not in config
            assert config["learning_rate"] == .0003
        else:
            assert config["learning_rate"] == pytest.approx(.00003)
            assert config["rank_checkpoint_epochs"] == []
            checkpoint = torch.load(r["initial_checkpoint"], weights_only=False)
            model = model_from_checkpoint(checkpoint)
            assert list(model.inner_widths) == [8, 10]
    with pytest.raises(FileExistsError):
        prepare(tmp_path, study_inputs)


def test_prepare_rejects_parameter_mismatch_before_writes(tmp_path, study_inputs):
    study_inputs[1]["budgets"][0]["architectures"][1]["parameters"] += 1
    with pytest.raises(ValueError, match="parameter count"):
        prepare(tmp_path, study_inputs)
    assert not (tmp_path / "configs").exists()


def test_partial_run_is_not_complete(tmp_path):
    config = {"output_dir": str(tmp_path), "epochs": 160}
    assert not run_complete(config)
    (tmp_path / "history.json").write_text('[{"epoch": 1}]')
    with pytest.raises(RuntimeError, match="Partial run"):
        run_complete(config)


def test_synthetic_end_to_end_and_reuse(tmp_path, study_inputs):
    manifest = prepare(tmp_path, study_inputs)
    path = tmp_path / "configs" / "manifest.json"
    summary = run_study(path)
    assert not summary["test_evaluated"]
    assert len(summary["experiments"]) == 5
    assert all(e["epochs_completed"] == 1 for e in summary["experiments"])
    assert all(e["initial_validation"]["split"] == "validation"
               for e in summary["experiments"] if e["mode"] == "finetune")
    for e in manifest["experiments"]:
        assert run_complete(load_json(e["config"]))
        assert not (Path(e["result_dir"]) / "test.json").exists()
    before = {e["name"]: (Path(e["result_dir"]) / "best.pt").stat().st_mtime_ns
              for e in manifest["experiments"]}
    repeated = run_study(path)
    assert [e["validation_accuracy"] for e in repeated["experiments"]] == [
        e["validation_accuracy"] for e in summary["experiments"]]
    assert before == {e["name"]: (Path(e["result_dir"]) / "best.pt").stat().st_mtime_ns
                      for e in manifest["experiments"]}
    config_path = Path(manifest["experiments"][0]["config"])
    changed = load_json(config_path)
    changed["learning_rate"] = .1
    config_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Frozen configuration"):
        run_study(path)


def test_paired_finetunes_use_only_seven_new_runs(tmp_path, study_inputs):
    base, architectures, _, covariance = study_inputs
    baseline = train_from_config(base)
    checkpoint = baseline["checkpoint"]
    architectures["analysis_metadata"]["checkpoint"] = checkpoint
    stage = prepare(tmp_path, (base, architectures, checkpoint, covariance))
    stage_path = tmp_path / "configs/manifest.json"
    run_study(stage_path)

    spec = model_from_checkpoint(torch.load(checkpoint, weights_only=False)).spec
    base_path, arch_path = tmp_path / "base.json", tmp_path / "architectures.json"
    save_json(base, base_path)
    save_json(architectures, arch_path)
    grids = {}
    for budget, widths in zip(BUDGETS, (
        ([20, 22], [18, 24], [21, 21], [16, 26]),
        ([8, 10], [4, 14], [9, 9], [6, 12]),
    ), strict=True):
        rows = []
        for (method, arch_seed), width in zip(PROFILES, widths, strict=True):
            original = next((r for r in stage["experiments"] if budget == "p060"
                             and r["mode"] == "scratch" and r["width_rule"] == method), None)
            output = tmp_path / f"{budget}_{method}_scratch"
            config_path = output.with_suffix(".json")
            config = {**base, "protocol_id": stage["protocol_id"], "output_dir": str(output), "inner_widths": width}
            if original is None:
                save_json(config, config_path)
                train_from_config(config)
            else:
                config_path = Path(original["config"])
                config = load_json(config_path)
            rows.append({
                "name": Path(config["output_dir"]).name, "mode": "scratch", "config": str(config_path),
                "config_sha256": config_sha256(config), "result_dir": config["output_dir"], "epochs": config["epochs"],
                "inner_widths": width, "initial_checkpoint": None, "initial_validation": None,
                "parameters": count_vit_parameters(width, spec), "macs_per_image": count_vit_macs(width, spec),
                "aliases": [{"method": method, "architecture_seed": arch_seed}],
                "reused_from_stage_d": original is not None,
                "reused_best_sha256": file_sha256(Path(config["output_dir"]) / "best.pt"),
            })
        grids[budget] = tmp_path / f"{budget}_grid.json"
        save_json({
            **{key: stage[key] for key in ("protocol_id", "source_checkpoint", "source_sha256",
                                          "model_spec", "train_seed", "source_validation_accuracy", "calibration_samples")},
            "schema": "vit_scratch_grid_v1", "test_policy": "validation_only", "budget": budget,
            "source_config": str(base_path), "source_config_sha256": config_sha256(base),
            "architectures": str(arch_path), "architectures_sha256": file_sha256(arch_path),
            "experiments": rows,
        }, grids[budget])

    config_dir, root = tmp_path / "paired_configs", tmp_path / "paired_results"
    manifest = prepare_finetunes(grids, stage_path, config_dir, root)
    assert len(manifest["experiments"]) == 8
    assert len(list((root / "initializations").glob("*.pt"))) == 7
    reused, = [r for r in manifest["experiments"] if r["reused_from_stage_d"]]
    assert reused["name"] == "p060_l1_finetune_seed1"
    old_paths = [Path(reused["result_dir"]) / "best.pt", Path(reused["initial_validation"])]
    old_mtimes = [p.stat().st_mtime_ns for p in old_paths]

    scratch_best = Path(reused["scratch"]["result_dir"]) / "best.pt"
    before = scratch_best.read_bytes()
    scratch_best.write_bytes(before + b"changed")
    path = config_dir / "manifest.json"
    with pytest.raises(ValueError, match="modified scratch reference"):
        run_study(path)
    assert not (root / "run_status.json").exists()
    scratch_best.write_bytes(before)
    summary = run_study(path, publish_dir=tmp_path / "public")
    assert not summary["test_evaluated"] and not list(tmp_path.rglob("test.json"))
    assert Counter(row["budget"] for row in summary["pairs"]) == {"p080": 4, "p060": 4}
    assert len(list(root.glob("*/train.log"))) == 7
    assert old_mtimes == [p.stat().st_mtime_ns for p in old_paths]
    for row in summary["pairs"]:
        assert row["scratch_epochs"] == row["finetune_epochs"] == 1
        assert row["finetune_minus_scratch_pp"] == pytest.approx(100 * (row["finetune_accuracy"] - row["scratch_accuracy"]))
    assert (tmp_path / "public/scratch_vs_finetune_validation.csv").is_file()
    with pytest.raises(FileExistsError):
        prepare_finetunes(grids, stage_path, config_dir, root)


def test_fixed_width_transfer_freezes_three_masks_and_reuses_scratch(tmp_path, study_inputs):
    base, architectures, _, covariance = study_inputs
    baseline = train_from_config(base)
    checkpoint = baseline["checkpoint"]
    architectures["analysis_metadata"]["checkpoint"] = checkpoint
    stage = prepare(tmp_path, (base, architectures, checkpoint, covariance))
    stage_path = tmp_path / "configs/manifest.json"
    source = model_from_checkpoint(torch.load(checkpoint, weights_only=False))
    widths = [4, 6]
    scratch = {**base, "protocol_id": stage["protocol_id"], "output_dir": str(tmp_path / "scratch"),
               "inner_widths": widths}
    scratch_result = train_from_config(scratch)
    base_path, scratch_path, arch_path = (tmp_path / p for p in ("base.json", "scratch.json", "arch.json"))
    save_json(base, base_path)
    save_json(scratch, scratch_path)
    save_json(architectures, arch_path)
    grid_path = tmp_path / "p035_grid.json"
    save_json({
        **{key: stage[key] for key in ("protocol_id", "source_checkpoint", "source_sha256", "model_spec",
                                      "train_seed", "source_validation_accuracy", "calibration_samples")},
        "schema": "vit_scratch_grid_v1", "test_policy": "validation_only", "budget": "p035",
        "source_config": str(base_path), "source_config_sha256": config_sha256(base),
        "architectures": str(arch_path), "architectures_sha256": file_sha256(arch_path),
        "experiments": [{
            "name": "p035_scratch", "mode": "scratch", "config": str(scratch_path),
            "config_sha256": config_sha256(scratch), "result_dir": scratch["output_dir"],
            "epochs": 1, "inner_widths": widths, "initial_checkpoint": None,
            "parameters": count_vit_parameters(widths, source.spec),
            "macs_per_image": count_vit_macs(widths, source.spec),
            "aliases": [{"method": "erank_per_image", "architecture_seed": None}],
        }],
    }, grid_path)
    config_dir, root = tmp_path / "transfer_configs", tmp_path / "transfer_results"
    manifest = prepare_transfer(grid_path, stage_path, config_dir, root)
    assert len(manifest["experiments"]) == 3 and manifest["inner_widths"] == widths
    masks_path = root / "selected_neurons.json"
    masks = load_json(masks_path)
    assert masks["random"] == select_vit_neurons(source, widths, "random", seed=2001)
    assert masks["l1"] == select_vit_neurons(source, widths, "l1")
    for run in manifest["experiments"]:
        init = torch.load(run["initial_checkpoint"], weights_only=False)
        selected = masks[run["transfer_method"]]
        assert init["selected_neurons"] == selected and init["source_sha256"] == manifest["source_sha256"]
        assert [len(selected[f"block{i + 1}"]) for i in range(2)] == widths
        assert torch.equal(init["model_state"]["blocks.0.fc1.weight"], source.blocks[0].fc1.weight[selected["block1"]])

    frozen = masks_path.read_bytes()
    masks_path.write_bytes(frozen + b" ")
    path = config_dir / "manifest.json"
    with pytest.raises(ValueError, match="Frozen neuron selections"):
        run_study(path)
    masks_path.write_bytes(frozen)
    reused_mtime = Path(scratch_result["checkpoint"]).stat().st_mtime_ns
    result = run_study(path, publish_dir=tmp_path / "public")
    assert not result["test_evaluated"] and not list(tmp_path.rglob("test.json"))
    assert len(list(root.glob("*/train.log"))) == 3
    assert reused_mtime == Path(scratch_result["checkpoint"]).stat().st_mtime_ns
    assert result["scratch"]["validation_accuracy"] == scratch_result["best_validation_accuracy"]
    methods = {row["transfer_method"]: row for row in result["methods"]}
    assert set(methods) == {"l1", "random", "erank_subspace"}
    assert {row["finetune_epochs"] for row in methods.values()} == {1}
    assert {row["parameters"] for row in methods.values()} == {count_vit_parameters(widths, source.spec)}
    assert methods["erank_subspace"]["finetune_minus_random_mask_pp"] == pytest.approx(
        100 * (methods["erank_subspace"]["finetune_accuracy"] - methods["random"]["finetune_accuracy"]))
    assert (tmp_path / "public/p035_transfer_validation.csv").is_file()


def test_iterative_step_uses_parent_scratch_and_shares_target_widths(tmp_path, study_inputs, monkeypatch):
    base, _, _, _ = study_inputs
    spec = ViTSpec(embed_dim=48, depth=4)
    base = {**base, "model_spec": spec.to_dict(), "inner_widths": list(spec.default_widths)}
    baseline = train_from_config(base)
    checkpoint = baseline["checkpoint"]
    base_path = tmp_path / "baseline.json"
    save_json(base, base_path)
    shared = {
        "model_spec": spec.to_dict(), "protocol_id": "synthetic_grid", "train_seed": 1,
        "source_checkpoint": checkpoint, "source_sha256": file_sha256(checkpoint),
        "source_config": str(base_path), "source_config_sha256": config_sha256(base),
        "source_validation_accuracy": baseline["best_validation_accuracy"], "calibration_samples": 3,
    }
    stage_path = tmp_path / "stage_d.json"
    save_json({**shared, "schema": "vit_stage_d_v1", "fine_tune_epochs": 1,
               "fine_tune_lr_ratio": .1, "fine_tune_warmup_epochs": 0}, stage_path)
    grids = {}
    for budget, widths in (("p080", [130] * 4), ("p060", [110, 82, 56, 28]), ("p040", [12, 8, 6, 4])):
        path = tmp_path / f"{budget}_scratch.json"
        cfg = {**base, "protocol_id": shared["protocol_id"], "output_dir": str(path.with_suffix("")),
               "inner_widths": widths}
        save_json(cfg, path)
        train_from_config(cfg)
        grids[budget] = tmp_path / f"{budget}_grid.json"
        save_json({
            **shared, "schema": "vit_scratch_grid_v1", "budget": budget, "test_policy": "validation_only",
            "experiments": [{
                "name": path.stem, "mode": "scratch", "config": str(path), "config_sha256": config_sha256(cfg),
                "result_dir": cfg["output_dir"], "epochs": cfg["epochs"], "inner_widths": widths,
                "parameters": count_vit_parameters(widths, spec), "macs_per_image": count_vit_macs(widths, spec),
                "aliases": [{"method": "erank_per_image", "architecture_seed": None}],
            }],
        }, grids[budget])

    rank_sources = []

    def ranks(model, validation_loader, device, *, max_samples):
        rank_sources.append(model.inner_widths)
        assert len(validation_loader.dataset) == max_samples == 3
        return {f"block{i}": {"channels": channels, "images": max_samples,
                              "observations": max_samples * spec.patch_tokens,
                              vit_iterative.RANK_COLUMN: float(i)}
                for i, channels in enumerate(model.inner_widths, start=1)}

    monkeypatch.setattr(vit_iterative, "collect_activation_ranks", ranks)
    configs, results = tmp_path / "iterative_configs", tmp_path / "iterative_results"
    manifest = vit_iterative.prepare_step(grids["p080"], grids["p060"], stage_path, configs, results)
    scratch, tune = manifest["experiments"]
    assert scratch["inner_widths"] == tune["inner_widths"] == [28, 56, 82, 110]
    assert rank_sources == [(130,) * 4]
    assert scratch["parameters"] == tune["parameters"] == manifest["one_shot_scratch"]["parameters"]
    assert not load_json(scratch["config"]).get("resume_from")
    init = torch.load(tune["initial_checkpoint"], weights_only=False)
    parent_path = tmp_path / "p080_scratch/best.pt"
    assert init["source_checkpoint"] == str(parent_path) and init["source_sha256"] == file_sha256(parent_path)
    parent = model_from_checkpoint(torch.load(parent_path, weights_only=False))
    assert init["selected_neurons"] == select_vit_neurons(parent, scratch["inner_widths"], "l1")
    rank_path = Path(manifest["ranks"]["path"])
    before = rank_path.read_bytes()
    rank_path.write_bytes(before + b" ")
    path = configs / "manifest.json"
    with pytest.raises(ValueError, match="Frozen iterative ranks"):
        run_study(path)
    assert not (results / "run_status.json").exists()
    rank_path.write_bytes(before)
    summary = run_study(path, publish_dir=tmp_path / "public")
    assert not summary["test_evaluated"] and not list(tmp_path.rglob("test.json"))
    assert len(list(results.glob("*/train.log"))) == 2
    assert [row["variant"] for row in summary["comparisons"]] == [
        "one_shot_scratch", "iterative_scratch", "iterative_finetune",
    ]
    assert summary["experiments"][1]["initial_validation"]["samples"] == 3
    first_csv = tmp_path / "public" / f"{vit_iterative.summary_stem(manifest)}.csv"
    first_contents = first_csv.read_bytes()

    next_configs, next_results = tmp_path / "next_configs", tmp_path / "next_results"
    with pytest.raises(ValueError, match="previous iterative step"):
        vit_iterative.prepare_step(grids["p060"], grids["p040"], stage_path, next_configs, next_results)
    followup = vit_iterative.prepare_step(path, grids["p040"], stage_path, next_configs, next_results)
    assert rank_sources[-1] == tuple(scratch["inner_widths"])
    assert followup["parent_scratch"]["config"] == scratch["config"] != tune["config"]
    assert followup["parent_scratch"]["best_sha256"] == file_sha256(Path(scratch["result_dir"]) / "best.pt")
    assert followup["inner_widths"] == [4, 6, 8, 12] and followup["requested_parameters"] == round(
        count_vit_parameters(spec=spec) * .40)
    next_summary = run_study(next_configs / "manifest.json", publish_dir=tmp_path / "public")
    assert next_summary["source_budget"] == "p060" and next_summary["budget"] == "p040"
    assert all(row["parameters"] == followup["one_shot_scratch"]["parameters"] for row in next_summary["comparisons"])
    assert first_csv.read_bytes() == first_contents
    assert (tmp_path / "public" / "iterative_p060_to_p040_validation.csv").is_file()
    assert not list(tmp_path.rglob("test.json"))


def test_final_iterative_step_reuses_identical_one_shot_scratch(tmp_path, study_inputs, monkeypatch):
    base, _, _, _ = study_inputs
    spec = ViTSpec(embed_dim=192, depth=4)
    base = {**base, "model_spec": spec.to_dict(), "inner_widths": list(spec.default_widths)}
    baseline = train_from_config(base)
    source = baseline["checkpoint"]
    base_path = tmp_path / "base.json"
    save_json(base, base_path)
    shared = {
        "model_spec": spec.to_dict(), "protocol_id": "synthetic_grid", "train_seed": 1,
        "source_checkpoint": source, "source_sha256": file_sha256(source),
        "source_config": str(base_path), "source_config_sha256": config_sha256(base),
        "source_validation_accuracy": baseline["best_validation_accuracy"], "calibration_samples": 3,
        "test_policy": "validation_only",
    }
    stage_path = tmp_path / "stage.json"
    save_json({**shared, "schema": "vit_stage_d_v1", "fine_tune_epochs": 1,
               "fine_tune_lr_ratio": .1, "fine_tune_warmup_epochs": 0}, stage_path)
    parent_widths = [66] * spec.depth
    ranks = [float(i) for i in range(1, spec.depth + 1)]
    target = vit_iterative.scaled_vit_architecture(ranks, round(count_vit_parameters(spec=spec) * .35),
                                                  spec, base_widths=parent_widths)

    def scratch_run(budget, widths):
        config_path = tmp_path / f"{budget}.json"
        config = {**base, "protocol_id": shared["protocol_id"], "output_dir": str(config_path.with_suffix("")),
                  "inner_widths": widths, "rank_checkpoint_epochs": []}
        save_json(config, config_path)
        train_from_config(config)
        return {"name": budget, "budget": budget, "mode": "scratch", "width_rule": "erank_per_image",
                "config": str(config_path), "config_sha256": config_sha256(config), "epochs": config["epochs"],
                "result_dir": config["output_dir"], "inner_widths": widths,
                "initial_checkpoint": None, "initial_validation": None,
                "parameters": count_vit_parameters(widths, spec), "macs_per_image": count_vit_macs(widths, spec)}

    parent, ref = scratch_run("p040", parent_widths), scratch_run("p035", list(target.inner_widths))
    ref["aliases"] = [{"method": "erank_per_image", "architecture_seed": None}]
    parent_path, grid_path = tmp_path / "parent.json", tmp_path / "grid.json"
    save_json({**shared, "schema": vit_iterative.SCHEMA, "source_budget": "p060", "budget": "p040",
               "inner_widths": parent_widths, "criterion": "erank_per_image", "experiments": [parent]}, parent_path)
    save_json({**shared, "schema": "vit_scratch_grid_v1", "budget": "p035", "experiments": [ref]}, grid_path)

    def collect(model, loader, device, *, max_samples):
        assert list(model.inner_widths) == parent_widths and len(loader.dataset) == max_samples == 3
        return {f"block{i}": {"channels": width, "images": max_samples,
                              "observations": max_samples * spec.patch_tokens, vit_iterative.RANK_COLUMN: rank}
                for i, (width, rank) in enumerate(zip(model.inner_widths, ranks, strict=True), start=1)}

    monkeypatch.setattr(vit_iterative, "collect_activation_ranks", collect)
    configs, results = tmp_path / "configs035", tmp_path / "results035"
    manifest = vit_iterative.prepare_step(parent_path, grid_path, stage_path, configs, results)
    scratch, tune = manifest["experiments"]
    assert scratch["reused_from_one_shot"] and scratch["config"] == ref["config"]
    assert len(list(configs.glob("*.json"))) == 2  # manifest + one new fine-tune config
    best = Path(ref["result_dir"]) / "best.pt"
    mtime = best.stat().st_mtime_ns
    summary = run_study(configs / "manifest.json", publish_dir=tmp_path / "public")
    assert len(list(results.glob("*/train.log"))) == 1 and best.stat().st_mtime_ns == mtime
    assert summary["comparisons"][1]["reused_from_one_shot"]
    assert summary["comparisons"][1]["delta_vs_one_shot_scratch_pp"] == 0.
    assert tune["inner_widths"] == list(target.inner_widths) and not summary["test_evaluated"]
