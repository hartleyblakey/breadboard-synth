from component import Jumper
from component import Led
from component import MetroMini
from component import Resistor
from random import Random
from collections.abc import Callable
from board import distance_weights
from board import UNIFORM_WEIGHTS
from dataclasses import dataclass
import numpy as np

def uniform_weights(rng: Random) -> np.ndarray:
    return UNIFORM_WEIGHTS.copy()

def scene_default_weights(rng: Random) -> np.ndarray:
    options = [
        UNIFORM_WEIGHTS.copy(), # uniformly random
        distance_weights(np.array([rng.random() * 10 - 5, 0.5])), # weak left/right clustering
        np.power(0.01, distance_weights(np.array([rng.random(), rng.random()]))), # sharper clusering
    ]

    option_weights = [5, 5, 5]

    placement_weights = rng.choices(options, weights=option_weights)[0]
    placement_weights /= np.sum(placement_weights)
    return placement_weights

def metro_mini_weights(rng: Random) -> np.ndarray:
    weights = np.power(distance_weights(np.array([0.5, 0.5])), 3)
    weights /= np.sum(weights)
    return weights

@dataclass(frozen=True)
class ComponentPlacement:
    name: str
    count: tuple[int, int]
    prob: float = 1.0
    override_weights: Callable[[Random], np.ndarray] | None = None

PLACEMENT_CONFIGS = [                      
    ComponentPlacement("metro-mini", (1, 2), 0.5, metro_mini_weights),
    ComponentPlacement("resistor",   (1, 9), 1.0),
    ComponentPlacement("jumper",     (1, 6), 0.75),
    ComponentPlacement("led",        (1, 6), 0.75),
]

PLACEMENT_CONFIG_TABLE = {
    config.name: config for config in PLACEMENT_CONFIGS
}

ALL_COMPONENTS_LIST = [
    Resistor(),
    MetroMini(),
    Led(),
    Jumper(),
]

ALL_COMPONENTS = {
    c.name: c for c in ALL_COMPONENTS_LIST
}