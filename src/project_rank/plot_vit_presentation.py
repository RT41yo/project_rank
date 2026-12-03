"""Render the additional ViT presentation panels from the published test summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from project_rank.plot_grid_results import COLORS, _pyplot, _save


def _number(value, *, signed=False):
    text = f"{value:+.2f}" if signed else f"{value:.2f}"
    return text.replace(".", ",").replace("-", "−")


def _grid_y(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ",").replace("-", "−"))


def _width_profiles(ax, grid):
    for method, label in (
        ("erank_per_image", "ERank per-image"),
        ("erank_pooled", "ERank pooled"),
        ("l1_weight", "L1"),
    ):
        widths = grid["p060", method]["inner_widths"]
        blocks = range(1, len(widths) + 1)
        ax.plot(blocks, widths, marker="o", linewidth=2, color=COLORS[method], label=label)
    ax.set(
        title="Ширины MLP при бюджете p060",
        xlabel="Блок ViT",
        ylabel="Нейронов в MLP",
        xticks=list(blocks),
    )
    ax.margins(y=0.2)
    _grid_y(ax)
    ax.legend(loc="upper left", ncol=3, fontsize=11, columnspacing=1)


def _repeats_vs_full(ax, repeats):
    budgets = ("p060", "p050")
    seeds = (1, 2, 3)
    positions = range(len(budgets))
    for seed, offset, marker, color in zip(
        seeds,
        (-0.22, -0.07, 0.08),
        ("o", "s", "^"),
        (COLORS["erank_per_image"], COLORS["erank_pooled"], COLORS["l1_weight"]),
        strict=True,
    ):
        ax.scatter(
            [x + offset for x in positions],
            [repeats[budget, seed]["delta_vs_full_pp"] for budget in budgets],
            marker=marker, color=color, s=60, zorder=3, label=f"Seed {seed}",
        )
    averages = [mean(repeats[budget, seed]["delta_vs_full_pp"] for seed in seeds) for budget in budgets]
    mean_positions = [x + 0.24 for x in positions]
    ax.scatter(mean_positions, averages, marker="D", color=COLORS["baseline"], s=45, zorder=3, label="Среднее")
    for x, average in zip(mean_positions, averages, strict=True):
        ax.annotate(_number(average), (x, average), xytext=(8, 0),
                    textcoords="offset points", va="center", fontweight="bold")
    ax.axhline(0, color=COLORS["baseline"], linewidth=1)
    ax.set(
        title="ERank per-image: потеря точности",
        xlabel="Бюджет параметров",
        ylabel="Разница с полной ViT, п.п.",
        xticks=list(positions), xticklabels=budgets,
        xlim=(-0.48, 1.53), ylim=(-2.18, 0.38),
    )
    _grid_y(ax)
    ax.legend(loc="upper center", ncol=4, fontsize=10.5, columnspacing=1)


def _repeats_vs_controls(ax, repeats):
    seeds = (1, 2, 3)
    width = 0.32
    for field, offset, color, label in (
        ("delta_vs_uniform_pp", -width / 2, COLORS["uniform"], "Uniform"),
        ("delta_vs_random_arch1001_pp", width / 2, COLORS["random"], "Фиксированный random"),
    ):
        values = [repeats["p060", seed][field] for seed in seeds]
        bars = ax.bar([seed + offset for seed in seeds], values, width, color=color, label=label)
        ax.bar_label(bars, labels=[_number(value, signed=True) for value in values], padding=3, fontsize=11)
    ax.axhline(0, color=COLORS["baseline"], linewidth=1)
    ax.set(
        title="ERank per-image против контролей: p060",
        ylabel="ERank per-image − контроль, п.п.",
        xticks=seeds, xticklabels=[f"Seed {seed}" for seed in seeds],
        ylim=(-0.54, 0.86),
    )
    _grid_y(ax)
    ax.legend(loc="upper center", ncol=2, fontsize=10.5)


def _transfer(ax, masks, field, title):
    budgets = ("p060", "p035")
    positions = range(len(budgets))
    width = 0.25
    for method, offset, label, color in (
        ("l1", -width, "L1", COLORS["l1_weight"]),
        ("random", 0, "Случайная маска", COLORS["random"]),
        ("erank_subspace", width, "ERank-subspace", COLORS["erank_per_image"]),
    ):
        values = [100 * masks[budget, method][field] for budget in budgets]
        bars = ax.bar([x + offset for x in positions], values, width, color=color, label=label)
        ax.bar_label(bars, labels=[_number(value) for value in values], padding=3, fontsize=11)
    ax.set(
        title=title, xlabel="Бюджет параметров", ylabel="Точность на test, %",
        xticks=list(positions), xticklabels=budgets,
        yticks=range(0, 101, 20), ylim=(0, 104),
    )
    _grid_y(ax)
    ax.legend(loc="upper center", ncol=3, fontsize=10.5, columnspacing=1)


def _iterative_gain(ax, steps):
    values = [step["iterative_scratch_minus_one_shot_pp"] for step in steps]
    colors = [COLORS["erank_per_image"] if value >= 0 else COLORS["random"] for value in values]
    bars = ax.bar([step["budget"] for step in steps], values, width=0.5, color=colors)
    ax.bar_label(bars, labels=[_number(value, signed=True) for value in values],
                 padding=4, fontsize=12, fontweight="bold")
    ax.axhline(0, color=COLORS["baseline"], linewidth=1)
    ax.set(
        title="Что дал пересчёт ERank?",
        xlabel="Бюджет параметров",
        ylabel="Разница с одношаговым ERank, п.п.",
    )
    ax.margins(y=0.16)
    _grid_y(ax)


def _iterative_widths(ax, one_shot, iterative):
    changed = [a != b for a, b in zip(one_shot, iterative, strict=True)]
    colors = ["#D8E9FC" if differs else "#EEF0F2" for differs in changed]
    table = ax.table(
        cellText=[one_shot, iterative],
        colLabels=list(range(1, len(one_shot) + 1)),
        rowLabels=["Одношаговый", "Итеративный"],
        cellColours=[colors, colors],
        cellLoc="center", rowLoc="right",
        bbox=(0.24, 0.34, 0.75, 0.43),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(1.5)
        if row > 0 and column >= 0 and changed[column]:
            cell.set_text_props(weight="bold", color=COLORS["erank_per_image"])
    ax.set_title("Как изменились ширины при p035")
    ax.text(0.62, 0.82, "Номер блока ViT", transform=ax.transAxes, ha="center")
    ax.text(0.5, 0.23, "Цветом отмечены изменившиеся блоки", transform=ax.transAxes, ha="center")
    ax.text(0.5, 0.13, f"Сумма ширин у обоих профилей: {sum(iterative)}",
            transform=ax.transAxes, ha="center", color=COLORS["baseline"])
    ax.set_axis_off()


def _inference_speedup(ax, benchmark, evaluation_ids):
    for mode, offset, label, color in (
        ("fp32_batch128", -0.16, "FP32 / batch 128", COLORS["erank_per_image"]),
        ("fp16_batch1", 0.16, "FP16 / batch 1", COLORS["erank_pooled"]),
    ):
        positions = [x + offset for x in range(len(evaluation_ids))]
        values = [benchmark[mode, evaluation_id]["speedup_vs_full"] for evaluation_id in evaluation_ids]
        ax.vlines(positions, 1, values, color=color, linewidth=2)
        ax.scatter(positions, values, color=color, s=55, zorder=3, label=label)
        for x, value in zip(positions, values, strict=True):
            ax.annotate(f"{_number(value)}×", (x, value), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontweight="bold")
    ax.axhline(1, color=COLORS["baseline"], linestyle="--", linewidth=1)
    ax.set(
        title="Ускорение относительно полной ViT",
        ylabel="Ускорение, ×",
        xticks=[0, 1], xticklabels=["p060\nодношаговая", "p035\nитеративная"],
        xlim=(-0.46, 1.46), ylim=(0.92, 1.98),
    )
    _grid_y(ax)
    ax.legend(loc="upper center", ncol=2, fontsize=10.5)


def plot(summary, output_dir):
    if summary["schema"] != "vit_final_test_summary_v1" or summary["split"] != "test":
        raise ValueError("Expected the published ViT final-test summary")
    evaluations = {point["id"]: point for point in summary["evaluations"]}
    grid = {
        (point["budget"], point["method"]): evaluations[point["evaluation"]]
        for point in summary["grid"] if point["method"] != "random"
    }
    repeats = {
        (point["study_budget"], point["train_seed"]): point
        for point in summary["repeat_points"] if point["method"] == "erank_per_image"
    }
    masks = {(point["budget"], point["method"]): point for point in summary["fixed_width_masks"]}
    steps = sorted(summary["iterative"], key=lambda step: step["budget"], reverse=True)
    p035 = next(step for step in steps if step["budget"] == "p035")
    benchmark = {(point["mode"], point["evaluation"]): point for point in summary["accuracy_latency"]}

    charts = (
        ("width_profiles_p060_test.png", _width_profiles, (grid,)),
        ("repeat_compression_loss_test.png", _repeats_vs_full, (repeats,)),
        ("repeat_vs_controls_p060_test.png", _repeats_vs_controls, (repeats,)),
        ("transfer_before_finetune_test.png", _transfer, (masks, "initial_test_accuracy", "Сразу после переноса")),
        ("transfer_after_finetune_test.png", _transfer, (masks, "finetune_test_accuracy", "После 30 эпох fine-tune")),
        ("iterative_accuracy_gain_test.png", _iterative_gain, (steps,)),
        ("iterative_width_profiles_p035.png", _iterative_widths,
         (evaluations[p035["one_shot_scratch"]]["inner_widths"], evaluations[p035["scratch"]]["inner_widths"])),
        ("inference_speedup_by_mode.png", _inference_speedup,
         (benchmark, (grid["p060", "erank_per_image"]["id"], p035["scratch"]))),
    )
    plt = _pyplot()
    with plt.rc_context({"font.size": 11.5, "axes.titlesize": 15, "axes.labelsize": 12}):
        for filename, draw, args in charts:
            fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
            try:
                draw(ax, *args)
                _save(fig, output_dir / filename)
            finally:
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("reports/data/vit/final_test/summary.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures/vit"))
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8") as file:
        plot(json.load(file), args.output_dir)


if __name__ == "__main__":
    main()
