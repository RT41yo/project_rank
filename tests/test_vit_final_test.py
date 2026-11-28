from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from project_rank import prepare_vit_final_test as prepare
from project_rank import run_vit_final_test as runner
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.utils import save_json
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters


def test_freeze_deduplicates_aliases_and_requires_frozen_initialization(tmp_path, monkeypatch):
    spec = ViTSpec(embed_dim=12, depth=2)
    widths = [12, 16]
    root = tmp_path / "finetune"
    root.mkdir()
    best, initial = root / "best.pt", root / "initial.pt"
    best.write_bytes(b"validation-best")
    initial.write_bytes(b"before-training")
    cfg = {"model_spec": spec.to_dict(), "inner_widths": widths, "output_dir": str(root),
           "dataset": "cifar10", "epochs": 3, "seed": 1, "resume_from": str(initial)}
    config = tmp_path / "config.json"
    save_json(cfg, config)
    metrics = {"accuracy": .8, "loss": .5}
    save_json([{"epoch": 2, "validation": metrics}, {"epoch": 3, "validation": metrics}], root / "history.json")
    initial_metrics = root / "initial_validation.json"
    row = {
        "name": "finetune", "mode": "finetune", "result_dir": str(root), "config": str(config),
        "config_sha256": prepare.config_sha256(cfg), "epochs": 3, "inner_widths": widths,
        "parameters": count_vit_parameters(widths, spec), "macs_per_image": count_vit_macs(widths, spec),
        "initial_checkpoint": str(initial), "initial_sha256": prepare.file_sha256(initial),
        "initial_validation": str(initial_metrics),
    }
    save_json({
        "initial_sha256": row["initial_sha256"], "config_sha256": row["config_sha256"],
        "metrics": {"accuracy": .6, "loss": .9, "split": "validation", "samples": 5000},
    }, initial_metrics)
    checked = []
    monkeypatch.setattr(prepare, "run_complete", lambda cfg: checked.append(cfg) or True)
    plan = prepare.EvaluationSet(spec)
    final = plan.add(row)
    assert plan.add({**row, "name": "other_comparison"}) == final
    assert len(checked) == 1 and plan.points[final]["checkpoint_epoch"] == 2
    before = plan.add(row, initial=True)
    assert before != final and plan.points[before]["checkpoint_epoch"] == 0
    plan.matched(before, final)
    with pytest.raises(ValueError, match="Inconsistent repeated reference"):
        plan.add({**row, "initial_sha256": "changed"}, initial=True)
    initial.write_bytes(b"modified initialization")
    with pytest.raises(ValueError, match="incomplete frozen run"):
        prepare.EvaluationSet(spec).add(row, initial=True)


def test_runner_verifies_all_inputs_before_opening_test_and_reuses_results(tmp_path, monkeypatch):
    spec = ViTSpec(embed_dim=12, depth=2)
    model = ViTTinyCIFAR(spec=spec)
    output = tmp_path / "source"
    output.mkdir()
    config = {"dataset": "cifar10", "data_dir": "data", "num_classes": 10, "batch_size": 128,
              "num_workers": 0, "device": "cpu", "amp": False, "seed": 1, "model_spec": spec.to_dict(),
              "inner_widths": list(model.inner_widths), "output_dir": str(output)}
    cfg_path, best = tmp_path / "config.json", output / "best.pt"
    save_json(config, cfg_path)
    torch.save({"epoch": 1, "config": config, "model_state": model.state_dict(), "model_spec": config["model_spec"],
                "inner_widths": config["inner_widths"], "num_classes": 10}, best)
    point = {
        "id": "model:best", "kind": "best", "checkpoint_epoch": 1, "train_seed": 1,
        "inner_widths": config["inner_widths"], "checkpoint": str(best), "checkpoint_sha256": runner.file_sha256(best),
        "config": str(cfg_path), "config_sha256": runner.config_sha256(config),
        "parameters": count_vit_parameters(spec=spec), "macs_per_image": count_vit_macs(spec=spec),
    }
    manifest = tmp_path / "manifest.json"
    save_json({"schema": "vit_final_test_manifest_v1", "dataset": "cifar10", "split": "test",
               "expected_samples": 10000, "input_manifests": [], "model_spec": spec.to_dict(),
               "evaluations": [point]}, manifest)
    digest = runner.file_sha256(manifest)
    calls = []
    monkeypatch.setattr(runner, "build_test_loader", lambda _: calls.append("loaded") or
                        SimpleNamespace(dataset=range(10000)))

    def fake_epoch(*_, optimizer, scaler, amp_enabled):
        assert optimizer is None and scaler is None and not amp_enabled
        return {"accuracy": .8123, "loss": 1.1, "samples": 10000, "seconds": .01}

    monkeypatch.setattr(runner, "_run_epoch", fake_epoch)
    results = tmp_path / "test_output"
    with pytest.raises(ValueError, match="SHA-256"):
        runner.run(manifest, "not-the-hash", results)
    save_json({**config, "seed": 2}, cfg_path)
    with pytest.raises(ValueError, match="Frozen evaluation inputs changed"):
        runner.run(manifest, digest, results)
    assert calls == []
    save_json(config, cfg_path)
    complete = runner.run(manifest, digest, results)
    assert runner.run(manifest, digest, results) == complete
    assert calls == ["loaded"] and complete["evaluations"] == 1
    (results / "001.json").unlink()
    with pytest.raises(ValueError, match="completion record"):
        runner.run(manifest, digest, results)
    assert calls == ["loaded"]
