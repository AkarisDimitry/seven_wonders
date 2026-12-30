"""Run local single-game or tournament experiments."""

import argparse

from .engine import STRATEGIES
from .simulation import run_tournament, simulate, write_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Harbor Cities Lab resource-drafting simulator.")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=["balanced", "growth", "research", "economy"],
    )
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seasons", type=int, default=4)
    parser.add_argument("--hand-size", type=int, default=4)
    parser.add_argument("--output", default="harbor_results.json")
    args = parser.parse_args(argv)
    try:
        if args.games == 1:
            result = simulate(args.seed, args.strategies, args.seasons, args.hand_size)
            print("Scores:", list(zip(args.strategies, result.scores, strict=True)))
            print("Winners:", result.winners)
        else:
            result = run_tournament(
                args.games, args.seed, args.strategies, args.workers, args.seasons, args.hand_size
            )
            for stats in result.statistics:
                print(
                    f"{stats.strategy:12s} mean={stats.mean_score:.1f} win share={stats.win_share:.1%}"
                )
        write_report(result, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"harbor-cities: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
