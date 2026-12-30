import json
from dataclasses import asdict

import pytest

from harbor_cities import Action, DraftGame, run_tournament, simulate, write_report


def test_game_determinism_and_invariants():
    a, b = simulate(seed=18), simulate(seed=18)
    assert a == b
    assert len(a.history) == 16
    assert all(sum(breakdown.values()) == score for breakdown, score in zip(a.breakdowns, a.scores))
    assert a.winners
    for snapshot in a.history:
        assert all(0 <= amount <= 9 for resources in snapshot.resources for amount in resources)
        assert all(0 <= amount <= 4 for production in snapshot.production for amount in production)
        assert all(credit >= 0 for credit in snapshot.credits)
        assert all(2 <= price <= 5 for price in snapshot.prices)


def test_invalid_turn_is_atomic():
    game = DraftGame(seed=42)
    original_cities = [asdict(city) for city in game.cities]
    original_hands = [hand.copy() for hand in game.hands]
    with pytest.raises(ValueError):
        game.step([Action(99)] * 4)
    assert game.turn == 0 and game.hands == original_hands
    assert [asdict(city) for city in game.cities] == original_cities


def test_draft_rotation_and_recycling():
    game = DraftGame(seed=8, seasons=2, hand_size=3)
    before = [hand.copy() for hand in game.hands]
    game.step([Action(0, False)] * 4)
    assert game.hands[0] == before[-1][1:]
    assert all(city.recycled == 1 for city in game.cities)
    game.play()
    assert game.finished and game.turn == 6
    with pytest.raises(RuntimeError):
        game.step()


def test_tournament_is_reproducible_and_exported(tmp_path):
    serial = run_tournament(5, seed=11, workers=1)
    parallel = run_tournament(5, seed=11, workers=2)
    assert serial == parallel
    assert abs(sum(stats.win_share for stats in serial.statistics) - 1) < 1e-10
    output = tmp_path / "result.json"
    write_report(serial, output)
    assert len(json.loads(output.read_text())["results"]) == 5
