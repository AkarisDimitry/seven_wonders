"""Independent seeded games, deterministic tournament reduction and report export."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, pstdev
from tempfile import NamedTemporaryFile

from .engine import DraftGame, Snapshot


@dataclass(frozen=True)
class GameResult:
    seed: int
    strategies: tuple[str, ...]
    scores: tuple[int, ...]
    winners: tuple[int, ...]
    breakdowns: tuple[dict[str, int], ...]
    history: tuple[Snapshot, ...]


@dataclass(frozen=True)
class StrategyStats:
    strategy: str
    games: int
    mean_score: float
    std_score: float
    win_share: float


@dataclass(frozen=True)
class Tournament:
    results: tuple[GameResult, ...]
    statistics: tuple[StrategyStats, ...]


def simulate(
    seed=42, strategies=("balanced", "growth", "research", "economy"), seasons=4, hand_size=4
):
    """Produce one repeatable result and its full turn history."""
    game = DraftGame(strategies, seed, seasons, hand_size)
    scores = game.play()
    winners = tuple(i for i, score in enumerate(scores) if score == max(scores))
    return GameResult(
        seed,
        tuple(game.strategies),
        scores,
        winners,
        tuple(city.score_breakdown() for city in game.cities),
        tuple(game.history),
    )


def _run(arguments):
    return simulate(*arguments)


def run_tournament(
    games=100,
    seed=42,
    strategies=("balanced", "growth", "research", "economy"),
    workers=1,
    seasons=4,
    hand_size=4,
):
    """Run independent seeds with identical serial and process-pool results."""
    if games < 1 or workers < 1:
        raise ValueError("games and workers must be positive")
    strategies = tuple(strategies)
    if not strategies:
        raise ValueError("At least two strategies are required")
    jobs = [
        (
            seed + i,
            strategies[i % len(strategies) :] + strategies[: i % len(strategies)],
            seasons,
            hand_size,
        )
        for i in range(games)
    ]
    if workers == 1:
        results = tuple(_run(job) for job in jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = tuple(executor.map(_run, jobs))
    statistics = []
    for strategy in dict.fromkeys(strategies):
        scores = [
            score
            for result in results
            for name, score in zip(result.strategies, result.scores, strict=True)
            if name == strategy
        ]
        share = sum(
            sum(result.strategies[i] == strategy for i in result.winners) / len(result.winners)
            for result in results
        )
        statistics.append(
            StrategyStats(strategy, games, mean(scores), pstdev(scores), share / games)
        )
    return Tournament(results, tuple(statistics))


def write_report(result, output):
    """Write a JSON result to a caller-selected path."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(asdict(result), file, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
