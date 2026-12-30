"""Original project templates for an experimental coastal-city economy."""

from dataclasses import dataclass, replace

RESOURCES = ("materials", "energy", "water")
CATEGORIES = ("supply", "research", "community", "commerce")


@dataclass(frozen=True)
class Project:
    name: str
    category: str
    cost: tuple[int, int, int]
    credits: int = 0
    production: tuple[int, int, int] = (0, 0, 0)
    points: int = 0
    research: int = 0
    community: int = 0
    income: int = 0


TEMPLATES = (
    Project("Driftwood Depot", "supply", (1, 0, 1), production=(1, 0, 0), points=1),
    Project("Sunstream Panels", "supply", (2, 0, 0), production=(0, 1, 0), points=1),
    Project("Raincatch Garden", "supply", (0, 1, 1), production=(0, 0, 1), community=1),
    Project("Tidal Battery", "supply", (1, 1, 1), credits=1, production=(0, 1, 1), points=2),
    Project("Pelagic Observatory", "research", (1, 2, 1), points=2, research=2),
    Project("Salinity Studio", "research", (0, 1, 2), credits=1, research=2, community=1),
    Project("Floating Workshop", "research", (2, 1, 1), production=(1, 0, 0), research=1),
    Project("Greenhouse Pier", "community", (1, 1, 2), points=3, community=2),
    Project("Lantern Commons", "community", (2, 1, 0), points=4, community=1),
    Project("Coastal Clinic", "community", (1, 2, 0), credits=1, points=3, community=2),
    Project("Market Raft", "commerce", (1, 1, 0), points=2, income=1),
    Project("Repair Exchange", "commerce", (2, 0, 1), credits=1, points=2, income=1),
    Project("Waterway Terminal", "commerce", (1, 2, 1), points=3, income=2),
    Project("Civic Archive", "research", (1, 1, 1), points=3, research=1, community=1),
    Project("Reed Park", "community", (0, 1, 2), points=3, production=(0, 0, 1), community=1),
    Project("Cooperative Dock", "commerce", (2, 1, 1), points=3, income=1, community=1),
)


def create_deck(players, hand_size, season, rng):
    """Generate a shuffle of original templates with modest seasonal progression."""
    count = players * hand_size
    copies = (count + len(TEMPLATES) - 1) // len(TEMPLATES)
    pool = list(TEMPLATES) * copies
    rng.shuffle(pool)
    deck = []
    for project in pool[:count]:
        adjustment = season // 2
        cost = tuple(
            value + (adjustment if value and i == 0 else 0) for i, value in enumerate(project.cost)
        )
        deck.append(replace(project, cost=cost, points=project.points + season))
    return deck
