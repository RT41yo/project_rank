import csv

import pytest

torch = pytest.importorskip("torch")

from project_rank import vit_layer_sensitivity as sensitivity
from project_rank.data import build_loaders
from project_rank.models import ViTTinyCIFAR
from project_rank.utils import load_json
from project_rank.vit_spec import ViTSpec, count_vit_macs, count_vit_parameters
from project_rank.vit_transfer import select_vit_neurons


def test_vit_sensitivity_changes_one_mlp_and_evaluates_without_training(tmp_path, monkeypatch):
    spec = ViTSpec(embed_dim=12, depth=3)
    source = ViTTinyCIFAR(spec=spec)
    _, loader = build_loaders({"dataset": "synthetic", "synthetic_val_size": 3, "num_workers": 0})
    device = torch.device("cpu")
    full = spec.default_widths
    ranks = [{
        "block": f"block{i + 1}", "channels": str(width), "images": "3",
        "observations": str(3 * spec.patch_tokens),
        **{column: str(i + 1) for column in sensitivity.RANK_COLUMNS.values()},
    } for i, width in enumerate(full)]
    scores = {key: [list(range(1, width + 1)) for width in full] for key in ("l1_weight", "taylor")}
    seen = []
    state = {name: value.clone() for name, value in source.state_dict().items()}
    run_epoch = sensitivity._run_epoch

    def evaluate(model, validation_loader, criterion, device, *, optimizer, scaler, amp_enabled):
        assert validation_loader is loader and optimizer is None and scaler is None and not amp_enabled
        changed = [i for i, (before, after) in enumerate(zip(full, model.inner_widths)) if before != after]
        if changed:
            i, = changed
            chosen = select_vit_neurons(source, model.inner_widths, "l1")[f"block{i + 1}"]
            prefix = f"blocks.{i}."
            for name, tensor in model.state_dict().items():
                expected = state[name]
                if name in (prefix + "fc1.weight", prefix + "fc1.bias"):
                    expected = expected[chosen]
                elif name == prefix + "fc2.weight":
                    expected = expected[:, chosen]
                assert torch.equal(tensor, expected)
        seen.append(model.inner_widths)
        return run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp_enabled=False)

    monkeypatch.setattr(sensitivity, "_run_epoch", evaluate)
    with pytest.raises(ValueError, match="ranks|Ranks"):
        sensitivity.analyze_vit_sensitivity(source, loader, device, ranks[::-1], scores, samples=3, amp_enabled=False)
    assert not seen
    result = sensitivity.analyze_vit_sensitivity(source, loader, device, ranks, scores, samples=3, amp_enabled=False)
    assert seen[0] == full and len(seen) == 1 + 2 * spec.depth
    assert result["split"] == "validation" and not result["test_evaluated"] and not result["fine_tuning"]
    assert all(torch.equal(value, state[name]) for name, value in source.state_dict().items())
    for row, widths in zip(result["points"], seen[1:], strict=True):
        assert row["validation_samples"] == 3
        assert row["reduced_width"] == full[0] * (1 - row["reduction_ratio"])
        assert row["parameters"] == count_vit_parameters(widths, spec)
        assert row["macs_per_image"] == count_vit_macs(widths, spec)
        assert row["accuracy_drop_pp"] == 100 * (result["baseline"]["accuracy"] - row["validation_accuracy"])
        assert row["taylor_removed_score_fraction"] == sum(range(1, row["removed_neurons"] + 1)) / sum(scores["taylor"][0])
    assert len(result["correlations"]) == 10
    assert all(row["spearman_vs_accuracy_drop"] is None for row in result["correlations"]
               if row["predictor"].endswith("score_fraction"))
    sensitivity.write_sensitivity(result, tmp_path)
    assert load_json(tmp_path / f"{sensitivity.STEM}.json") == result
    with (tmp_path / f"{sensitivity.STEM}.csv").open() as csv_file:
        assert len(list(csv.DictReader(csv_file))) == 2 * spec.depth
    figure = tmp_path / "sensitivity.png"
    sensitivity.plot_sensitivity(result, figure)
    assert figure.stat().st_size > 0
