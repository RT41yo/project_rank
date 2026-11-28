import pytest

torch = pytest.importorskip("torch")

from project_rank.benchmark import benchmark
from project_rank.data import build_loaders
from project_rank.models.vit_tiny import ViTTinyCIFAR
from project_rank.prepare_vit_grid import METHODS
from project_rank.vit_benchmark import _grid_references
from project_rank.vit_rank_dynamics import collect_dynamics, plot_dynamics
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters


def test_rank_dynamics_checks_epochs_and_records_each_block(tmp_path):
    spec = ViTSpec(embed_dim=12, depth=2, patch_size=8)
    model = ViTTinyCIFAR(spec=spec)
    cfg = {"inner_widths": list(model.inner_widths), "model_spec": spec.to_dict()}
    ckpt = {
        "model_state": model.state_dict(), "inner_widths": cfg["inner_widths"], "model_spec": cfg["model_spec"],
        "num_classes": spec.num_classes, "config": cfg,
    }
    first = tmp_path / "epoch_000.pt"
    best = tmp_path / "best.pt"
    torch.save({**ckpt, "epoch": 0}, first)
    torch.save({**ckpt, "epoch": 2}, best)
    _, val = build_loaders({"dataset": "synthetic", "synthetic_val_size": 3, "num_workers": 0})
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        collect_dynamics(cfg, [("0", first, 1)], val, cpu, 2)
    checkpoints, points = collect_dynamics(cfg, [("best", best, None), ("0", first, 0)], val, cpu, 2)
    assert [c["epoch"] for c in checkpoints] == [0, 2]
    assert [(row["checkpoint"], row["block"]) for row in points] == [
        ("0", 1), ("0", 2), ("best", 1), ("best", 2),
    ]
    assert all(row["images"] == 2 and row["observations"] == 2 * spec.patch_tokens for row in points)
    assert all(row["mean_per_image_effective_rank"] <= spec.patch_tokens - 1 for row in points)
    plot = tmp_path / "ranks.png"
    plot_dynamics({"model_spec": spec.to_dict(), "checkpoints": checkpoints, "points": points}, plot)
    assert plot.stat().st_size > 0


def test_benchmark_keeps_grid_aliases_but_selects_only_frozen_random_profile():
    aliases = [{"method": method, "architecture_seed": None} for method in METHODS]
    selected = {"method": "random", "architecture_seed": 1001}
    ignored = {"method": "random", "architecture_seed": 1002}
    grid = {"budget": "p080", "experiments": [
        {"name": "aliased", "aliases": aliases}, {"name": "random1001", "aliases": [selected]},
        {"name": "random1002", "aliases": [ignored]},
    ]}
    rows = _grid_references(grid)
    assert [r["name"] for r in rows] == ["aliased", "random1001"]
    assert rows[0]["profile"] == " / ".join(METHODS) and rows[1]["profile"] == "random_arch1001"
    grid["experiments"][1]["aliases"] = [ignored]
    with pytest.raises(ValueError, match="coverage"):
        _grid_references(grid)


def test_fp16_benchmark_uses_matching_input_dtype():
    spec = ViTSpec(embed_dim=12, depth=2, patch_size=8)
    model = ViTTinyCIFAR([12, 16], spec).half()
    result = benchmark(model, torch.device("cpu"), batch_size=1, warmup=0, iterations=2, dtype=torch.float16)
    assert result["parameters"] == count_vit_parameters(model.inner_widths, spec)
    assert result["macs_per_batch"] == count_vit_macs(model.inner_widths, spec)
    assert 0 < result["latency_median_ms"] <= result["latency_p90_ms"]
