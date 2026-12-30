# Harbor Cities Lab

An original coastal-city resource-drafting simulator and reproducible strategy laboratory. The project refactors the repository's computational experiments into a clean, independent engine with configurable strategies, validated actions, original scenarios and animated numerical results.

[Documentation](https://akarisdimitry.github.io/seven_wonders/) · [Simulation gallery](https://akarisdimitry.github.io/seven_wonders/gallery.html)

![Recorded city strategy simulation](examples/results/harbor_strategy.gif)

## Installation

```bash
pip install git+https://github.com/AkarisDimitry/seven_wonders.git
harbor-cities --seed 31 --output game.json
harbor-cities --games 240 --workers 4 --output tournament.json
```

The source checkout supports `python main.py`.

## API

```python
from harbor_cities import DraftGame, simulate, run_tournament

game = DraftGame(strategies=("balanced", "research", "economy"), seed=31)
snapshot = game.step()
print(snapshot.scores, snapshot.prices)

result = simulate(seed=31)
tournament = run_tournament(games=100, seed=42, workers=2)
for stats in tournament.statistics:
    print(stats.strategy, stats.mean_score, stats.win_share)
```

## Original scenario

Cities manage three resources — materials, energy and water — and choose infrastructure, research, community or commercial projects. Four seasons of four draft turns define the default experiment. All cities harvest simultaneously, evaluate construction costs at common market prices, build or recycle one project, and pass the remaining choices. Demand determines next-turn prices. Final scores use project points, research, community, diversity and treasury.

The six policy agents are balanced, growth, research, economy, community and random. Use custom groups of two to eight cities, and configure the number of seasons and hand size.

## Strategy analysis

![Recorded tournament and single-game dashboard](examples/results/harbor_strategy.png)

The included demonstration records all 16 turns of a seeded four-city simulation. Its tournament evaluates 240 independently seeded games and rotates policy positions between games. Victories are shared among tied winners. The observed research-policy win share is 71.9% under the configured synthetic scenario and scoring rules.

## Development

```bash
pip install -e ".[dev,docs,examples]"
pytest
ruff check src tests examples main.py
python examples/render_gallery.py
sphinx-build -W -b html docs/source docs/_build/html
```

Core logic uses the Python standard library. Process-pool tournaments return identical seeded results to serial execution, and one final JSON report is published atomically to the chosen path.

The historical repository files are preserved in `legacy/`. The active simulation and documentation use original Harbor Cities content and graphics.
