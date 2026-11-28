import copy

import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from project_rank.plot_vit_grid import BUDGETS, METHODS, RANDOM_SEEDS, collect_curves, write_curves
from project_rank.utils import save_json


def test_complete_vit_curves_use_actual_counts_and_reject_mixed_protocol(tmp_path):
    for budget in BUDGETS:
        percent = int(budget[1:])
        summary = {
            "schema": "vit_scratch_grid_validation_v1", "budget": budget, "train_seed": 1,
            "test_evaluated": False, "protocol_id": "adamw_v1", "validation_samples": 5000,
            "source_checkpoint": "baseline.pt", "source_sha256": "hash",
            "baseline": {"validation_accuracy": .82, "parameters": 1000, "macs_per_image": 2000},
            "logical_points": [
                {"method": method, "architecture_seed": seed, "validation_accuracy": .5 + i * .01,
                 "parameters": percent * 10 + (method == "uniform"), "macs_per_image": percent * 20 + 5}
                for i, (method, seed) in enumerate([
                    *((method, None) for method in METHODS), *(("random", seed) for seed in RANDOM_SEEDS),
                ])
            ],
        }
        save_json(summary, tmp_path / f"{budget}_grid_validation.json")
    curves = collect_curves(tmp_path)
    assert len(curves["points"]) == 49 and curves["test_evaluated"] is False
    uniform = next(p for p in curves["points"] if p["method"] == "uniform")
    random = next(p for p in curves["points"] if p["method"] == "random")
    assert uniform["parameters"] == 351 and uniform["validation_accuracy_std"] is None
    assert random["architecture_count"] == 10 and random["validation_accuracy_std"] > 0
    write_curves(curves, tmp_path, tmp_path / "figures")
    assert (tmp_path / "grid_curves_validation.csv").is_file()
    assert (tmp_path / "figures/quality_parameters_validation.png").stat().st_size > 0
    assert (tmp_path / "figures/quality_macs_validation.png").stat().st_size > 0

    incompatible = copy.deepcopy(summary)
    incompatible["baseline"]["validation_accuracy"] = .81
    save_json(incompatible, tmp_path / f"{BUDGETS[-1]}_grid_validation.json")
    with pytest.raises(ValueError, match="Inconsistent baseline"):
        collect_curves(tmp_path)

    incomplete = copy.deepcopy(summary)
    incomplete["logical_points"].pop()
    save_json(incomplete, tmp_path / f"{BUDGETS[-1]}_grid_validation.json")
    with pytest.raises(ValueError, match="Incomplete or duplicate"):
        collect_curves(tmp_path)
