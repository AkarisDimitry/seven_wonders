"""Original resource-drafting simulation with atomic turn resolution."""

import random
from collections import Counter
from dataclasses import dataclass, field

from .projects import CATEGORIES, RESOURCES, create_deck

STRATEGIES = ("balanced", "growth", "research", "economy", "community", "random")

WEIGHTS = {
    "balanced": (1.0, 2.5, 2.3, 1.8, 1.9),
    "growth": (0.8, 4.0, 1.1, 1.2, 1.7),
    "research": (1.0, 1.8, 4.0, 1.2, 1.1),
    "economy": (1.0, 1.9, 1.2, 1.0, 4.5),
    "community": (1.2, 1.8, 1.5, 4.2, 1.1),
}


@dataclass
class City:
    strategy: str
    resources: list[int] = field(default_factory=lambda: [2, 2, 2])
    production: list[int] = field(default_factory=lambda: [1, 1, 1])
    credits: int = 6
    income: int = 2
    points: int = 0
    research: int = 0
    community: int = 0
    completed: Counter = field(default_factory=Counter)
    recycled: int = 0
    trade_spent: int = 0

    def harvest(self):
        self.resources = [
            min(9, value + gain)
            for value, gain in zip(self.resources, self.production, strict=True)
        ]
        self.credits += self.income

    def quote(self, project, prices):
        missing = tuple(
            max(0, cost - available)
            for cost, available in zip(project.cost, self.resources, strict=True)
        )
        cost = project.credits + sum(
            quantity * price for quantity, price in zip(missing, prices, strict=True)
        )
        return missing, cost

    def score_breakdown(self):
        return {
            "projects": self.points,
            "research": 2 * self.research + min(self.research, self.community),
            "community": 3 * self.community,
            "diversity": 2 * len(self.completed),
            "treasury": self.credits // 4,
        }

    @property
    def score(self):
        return sum(self.score_breakdown().values())


@dataclass(frozen=True)
class Action:
    index: int
    build: bool = True


@dataclass(frozen=True)
class Snapshot:
    turn: int
    season: int
    scores: tuple[int, ...]
    credits: tuple[int, ...]
    production: tuple[tuple[int, ...], ...]
    resources: tuple[tuple[int, ...], ...]
    prices: tuple[int, ...]
    purchases: tuple[int, ...]
    completed: tuple[tuple[int, ...], ...]
    decisions: tuple[str, ...]


class DraftGame:
    """Run four seasons of original city-project drafting by default.

    Each turn starts with simultaneous harvesting. Each city chooses one
    project to build or recycle, buys missing materials at the same market
    prices, and passes its remaining projects to a neighbor.
    """

    def __init__(
        self,
        strategies=("balanced", "growth", "research", "economy"),
        seed=42,
        seasons=4,
        hand_size=4,
    ):
        strategies = tuple(strategies)
        if not 2 <= len(strategies) <= 8 or any(s not in STRATEGIES for s in strategies):
            raise ValueError("Choose 2–8 valid strategies")
        if not 1 <= seasons <= 12 or not 2 <= hand_size <= 8:
            raise ValueError("Choose 1–12 seasons and a hand size of 2–8")
        self.strategies = strategies
        self.rng = random.Random(seed)
        self.seed = seed
        self.seasons, self.hand_size = seasons, hand_size
        self.cities = [City(strategy) for strategy in strategies]
        self.season, self.turn = 0, 0
        self.prices = (2, 2, 2)
        self.history = []
        self.hands = []
        self._deal()

    @property
    def finished(self):
        return self.turn >= self.seasons * self.hand_size

    def _deal(self):
        deck = create_deck(len(self.cities), self.hand_size, self.season, self.rng)
        self.hands = [
            deck[i * self.hand_size : (i + 1) * self.hand_size] for i in range(len(self.cities))
        ]

    def _after_harvest(self, city):
        # Choosing actions and validating them must not mutate live state.
        preview = City(city.strategy)
        preview.resources = [
            min(9, stock + production)
            for stock, production in zip(city.resources, city.production, strict=True)
        ]
        preview.credits = city.credits + city.income
        preview.production = city.production.copy()
        preview.income = city.income
        preview.completed = city.completed.copy()
        return preview

    def choose_action(self, player):
        """Choose a valid action using the city's assigned strategy and current hand."""
        city = self._after_harvest(self.cities[player])
        hand = self.hands[player]
        feasible = [
            i
            for i, project in enumerate(hand)
            if city.quote(project, self.prices)[1] <= city.credits
        ]
        if not feasible:
            return Action(self.rng.randrange(len(hand)), False)
        if city.strategy == "random":
            return Action(self.rng.choice(feasible))
        weights = WEIGHTS[city.strategy]
        horizon = 1.0 - self.turn / (self.seasons * self.hand_size)

        def value(i):
            project = hand[i]
            _, expense = city.quote(project, self.prices)
            benefits = (
                project.points * weights[0]
                + sum(project.production) * weights[1] * (1 + 3 * horizon)
                + project.research * weights[2]
                + project.community * weights[3]
                + project.income * weights[4] * (1 + 2 * horizon)
            )
            diversity = 1.2 if not city.completed[project.category] else 0
            return benefits + diversity - 0.5 * expense

        best = max(feasible, key=value)
        return Action(best, value(best) >= 0)

    def step(self, actions=None):
        """Resolve a complete simultaneous turn or reject invalid inputs atomically."""
        if self.finished:
            raise RuntimeError("The simulation is complete")
        actions = (
            tuple(self.choose_action(i) for i in range(len(self.cities)))
            if actions is None
            else tuple(actions)
        )
        if len(actions) != len(self.cities):
            raise ValueError("Provide exactly one action per city")

        quotes = []
        for city, hand, action in zip(self.cities, self.hands, actions, strict=True):
            if not 0 <= action.index < len(hand):
                raise ValueError("Project index is outside the current hand")
            project = hand[action.index]
            preview = self._after_harvest(city)
            missing, expense = preview.quote(project, self.prices)
            if action.build and expense > preview.credits:
                raise ValueError("The selected project is not affordable")
            quotes.append((project, missing, expense))

        purchases = [0, 0, 0]
        decisions = []
        for city, hand, action, (project, missing, expense) in zip(
            self.cities, self.hands, actions, quotes, strict=True
        ):
            city.harvest()
            hand.pop(action.index)
            if action.build:
                city.credits -= expense
                city.trade_spent += expense - project.credits
                city.resources = [
                    max(0, stock - cost)
                    for stock, cost in zip(city.resources, project.cost, strict=True)
                ]
                city.production = [
                    min(4, value + gain)
                    for value, gain in zip(city.production, project.production, strict=True)
                ]
                city.points += project.points
                city.research += project.research
                city.community += project.community
                city.income += project.income
                city.completed[project.category] += 1
                for j, units in enumerate(missing):
                    purchases[j] += units
                decisions.append(project.name)
            else:
                city.credits += 3
                lowest = min(range(len(RESOURCES)), key=lambda i: city.resources[i])
                city.resources[lowest] = min(9, city.resources[lowest] + 1)
                city.recycled += 1
                decisions.append("Recycle " + project.name)
        self.turn += 1
        used_prices = self.prices
        self.prices = tuple(
            min(5, 2 + amount // max(1, len(self.cities) // 2)) for amount in purchases
        )
        snapshot = Snapshot(
            self.turn,
            self.season + 1,
            tuple(city.score for city in self.cities),
            tuple(city.credits for city in self.cities),
            tuple(tuple(city.production) for city in self.cities),
            tuple(tuple(city.resources) for city in self.cities),
            used_prices,
            tuple(purchases),
            tuple(
                tuple(city.completed[category] for category in CATEGORIES) for city in self.cities
            ),
            tuple(decisions),
        )
        self.history.append(snapshot)
        if self.turn % self.hand_size == 0:
            self.season += 1
            if not self.finished:
                self._deal()
        elif self.season % 2 == 0:
            self.hands = self.hands[-1:] + self.hands[:-1]
        else:
            self.hands = self.hands[1:] + self.hands[:1]
        return snapshot

    def play(self):
        """Run all remaining turns and return the final immutable scores."""
        while not self.finished:
            self.step()
        return tuple(city.score for city in self.cities)
