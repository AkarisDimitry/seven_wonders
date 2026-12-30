"""Visualize a real seeded game and a seat-rotated strategy tournament."""

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

from harbor_cities import run_tournament, simulate
from harbor_cities.projects import CATEGORIES, RESOURCES

PALETTE = ["#a8e7d1", "#a9d6f5", "#c7b9f3", "#f8b3d1", "#ffc7ad", "#f2e1a4"]


def main():
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    game = simulate(31)
    tournament = run_tournament(240, seed=31)
    names = game.strategies
    scores = np.array([snapshot.scores for snapshot in game.history])
    prices = np.array([snapshot.prices for snapshot in game.history])
    purchases = np.array([snapshot.purchases for snapshot in game.history])
    stock = np.array([snapshot.resources for snapshot in game.history])
    completion = np.array([snapshot.completed for snapshot in game.history])
    observed_scores = {
        name: [
            score
            for result in tournament.results
            for strategy, score in zip(result.strategies, result.scores, strict=True)
            if strategy == name
        ]
        for name in names
    }
    (output / "tournament.json").write_text(
        json.dumps(
            {
                "game": asdict(game),
                "tournament_statistics": [asdict(stat) for stat in tournament.statistics],
                "seed_start": 31,
                "games": len(tournament.results),
            },
            indent=2,
        )
        + "\n"
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": "#edf1ff",
            "axes.facecolor": "#29384f",
            "axes.labelcolor": "#edf1ff",
            "axes.edgecolor": "#54647c",
            "xtick.color": "#cad8ee",
            "ytick.color": "#cad8ee",
            "grid.color": "#54647c",
            "figure.facecolor": "#202b3e",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8), layout="constrained")
    fig.suptitle(
        "Harbor Cities Lab | resource drafting and strategy", fontsize=23, fontweight="bold"
    )
    lines = []
    for i, name in enumerate(names):
        (line,) = axes[0, 0].plot([], [], color=PALETTE[i], marker="o", ms=4, label=name.title())
        lines.append(line)
    axes[0, 0].set(
        xlim=(1, len(scores)),
        ylim=(0, scores.max() * 1.13),
        xlabel="Turn",
        ylabel="Score",
        title="Seeded game | cumulative score",
    )
    axes[0, 0].legend(ncol=2, fontsize=9, facecolor="#29384f", labelcolor="#edf1ff")
    axes[0, 0].grid(alpha=0.2)

    heat_ax = axes[0, 1]
    cmap = LinearSegmentedColormap.from_list("stock", ["#1c293a", "#a9d6f5", "#a8e7d1", "#f2e1a4"])
    heat = heat_ax.imshow(stock[0], cmap=cmap, vmin=0, vmax=9, aspect="auto")
    heat_ax.set_xticks(range(3), [resource.title() for resource in RESOURCES])
    heat_ax.set_yticks(range(4), [name.title() for name in names])
    heat_ax.set_title("Resource inventories")
    for i in range(4):
        for j in range(3):
            heat_ax.text(j, i, "", ha="center", va="center", color="#edf1ff", fontsize=13)
    fig.colorbar(heat, ax=heat_ax, fraction=0.04, label="Units")

    market = axes[0, 2]
    market_lines = []
    for i, resource in enumerate(RESOURCES):
        (line,) = market.plot(
            [], [], color=PALETTE[i + 2], marker="s", ms=4, label=resource.title()
        )
        market_lines.append(line)
    market.set(
        xlim=(1, len(scores)),
        ylim=(0, max(6, prices.max() + 1)),
        xlabel="Turn",
        ylabel="Market price (credits)",
        title="Market response to purchases",
    )
    market.legend(fontsize=9, facecolor="#29384f", labelcolor="#edf1ff")
    market.grid(alpha=0.2)

    projects = axes[1, 0]
    groups = np.arange(len(names))
    width = 0.19
    project_bars = []
    for i, category in enumerate(CATEGORIES):
        project_bars.append(
            projects.bar(
                groups + (i - 1.5) * width,
                completion[0, :, i],
                width=width,
                color=PALETTE[i],
                label=category.title(),
            )
        )
    projects.set_xticks(groups, [name.title() for name in names], rotation=17)
    projects.set_ylim(0, completion.max() + 1)
    projects.set_ylabel("Projects completed")
    projects.set_title("City specialization")
    projects.legend(ncol=2, fontsize=9, facecolor="#29384f", labelcolor="#edf1ff")

    wins = axes[1, 1]
    stats = tournament.statistics
    bars = wins.barh(
        [s.strategy.title() for s in stats],
        [100 * s.win_share for s in stats],
        color=PALETTE[: len(stats)],
    )
    for bar, stat in zip(bars, stats, strict=True):
        wins.text(
            bar.get_width() + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{stat.win_share:.1%}",
            va="center",
            fontsize=10,
        )
    wins.set(
        xlim=(0, max(100, max(bar.get_width() for bar in bars) + 8)),
        xlabel="Share of game wins (%)",
        title="240 games | rotated player seats",
    )
    wins.grid(axis="x", alpha=0.2)

    distribution = axes[1, 2]
    violin = distribution.violinplot(
        [observed_scores[name] for name in names], showmeans=True, showextrema=False
    )
    for body, color in zip(violin["bodies"], PALETTE, strict=False):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.75)
    violin["cmeans"].set_color("#edf1ff")
    distribution.set_xticks(range(1, 5), [name.title() for name in names], rotation=17)
    distribution.set(ylabel="Final score", title="Tournament score distributions")
    distribution.grid(axis="y", alpha=0.2)

    def update(turn):
        n = turn + 1
        for i, line in enumerate(lines):
            line.set_data(np.arange(1, n + 1), scores[:n, i])
        heat.set_data(stock[turn])
        for i in range(4):
            for j in range(3):
                text = heat_ax.texts[i * 3 + j]
                text.set_text(str(stock[turn, i, j]))
                text.set_color("#202b3e" if stock[turn, i, j] > 4 else "#edf1ff")
        for i, line in enumerate(market_lines):
            line.set_data(np.arange(1, n + 1), prices[:n, i])
        market.set_title(f"Market prices | {purchases[turn].sum()} units purchased")
        for i, bars in enumerate(project_bars):
            for j, bar in enumerate(bars):
                bar.set_height(completion[turn, j, i])
        fig.suptitle(
            f"Harbor Cities Lab | season {game.history[turn].season} / turn {n}",
            fontsize=23,
            fontweight="bold",
        )

    update(len(scores) - 1)
    fig.savefig(output / "harbor_strategy.png", dpi=110)
    animation = FuncAnimation(fig, update, frames=len(scores), interval=240)
    animation.save(output / "harbor_strategy.gif", writer=PillowWriter(fps=5), dpi=80)
    plt.close(fig)
    print([(stat.strategy, round(stat.mean_score, 1), round(stat.win_share, 3)) for stat in stats])


if __name__ == "__main__":
    main()
