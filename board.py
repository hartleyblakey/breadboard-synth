from dataclasses import dataclass
from random import Random
import numpy as np

BB_SIZE_PINS = np.array([65.1, 21.25])

# bb_size_meters = np.array([11.5,3.88,0.682])
BB_SIZE_METERS = np.array([65.1 / 6,21.25 / 6,0.682])

BB_NAME = "wb-102-eyeball"

TOTAL_PINS = 830

@dataclass(frozen=True)
class Placement:
    pin_positions: np.ndarray # world space
    pin_indices: np.ndarray
    occluded_indices: np.ndarray

def grid_points(x, y):
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.stack([X, Y], axis=-1).reshape(-1, 2)

# copied from the breadboard-normalizer repo
def base_pin_holes() -> tuple[np.array, list[tuple[str, int, int]]]:
    """
    A rough manually tuned grid.
    Made by visually aligning the points to a stacked image of the training data with pinhole detections highlighted.

    Returns a (points, labels) pair, where each label is itself a (grid_name, x, y) pair.

    There are 4 grids for the 4 connected grids on the breadboard (The center grid halves are not connected to each other):
    - rail_top 50x2
    - rail_bot 50x2
    - base_top 63x5
    - base_bot 63x5

    This is a terrible function and in need of refactoring
    """
    labels = []

    center_pos = np.array([1.525, 5.15])
    center_base = grid_points(np.arange(63), np.arange(5)).astype(float)
    center_labels = []
    for i, (x, y) in enumerate(center_base):
        center_labels.append(("base_top", 63 - int(x) - 1, int(y)))
    center_base += center_pos

    rail_pos = np.array([3.525, 1.35])
    rail_x = np.zeros((50, 1))
    for i in range(59):
        rail_x[i - i // 6] = i

    rail_base = grid_points(rail_x, np.arange(2)) + rail_pos
    rail_labels = []
    for x, _ in enumerate(rail_x):
        for y in range(2):
            rail_labels.append(("rail_top", len(rail_x) - x - 1, y))

    pts = np.concatenate((rail_base, center_base), axis=0)
    labels = rail_labels + center_labels

    points_reflected = np.copy(pts)
    points_reflected[:, 1] = BB_SIZE_PINS[1] - points_reflected[:, 1]

    labels_reflected = labels.copy()
    for i in range(len(labels_reflected)):
        name, x, y = labels_reflected[i]
        if name == "base_top":
            labels_reflected[i] = ("base_bot", x, y)
        if name == "rail_top":
            labels_reflected[i] = ("rail_bot", x, y)

    pts = np.concatenate((pts, points_reflected), axis=0)

    labels = labels + labels_reflected

    return pts / BB_SIZE_PINS, labels

GRID_INDICES = {
    "rail_top": list(range(0, 100)),
    "base_top": list(range(100, 415)),
    "rail_bot": list(range(415, 515)),
    "base_bot": list(range(515, 830)),
}

RAIL_INDICES = GRID_INDICES["rail_bot"] + GRID_INDICES["rail_top"]
BASE_INDICES = GRID_INDICES["base_bot"] + GRID_INDICES["base_top"]

ALL_INDICES = np.array(list(range(TOTAL_PINS)))

GRID_MASKS = {
    name: np.array([
                i >= GRID_INDICES[name][0] and i <= GRID_INDICES[name][-1] for i in range(TOTAL_PINS)
            ]) for name in GRID_INDICES.keys()
}

RAIL_MASK = GRID_MASKS["rail_top"] | GRID_MASKS["rail_bot"]

BASE_MASK = GRID_MASKS["base_top"] | GRID_MASKS["base_bot"]

UNIFORM_WEIGHTS = np.ones((TOTAL_PINS,), dtype=float) / TOTAL_PINS

PINS, LABELS = base_pin_holes()

def pin_at(p):
    diff = PINS - p
    diff *= diff
    dst_sqr = np.sum(diff, axis=1)
    i = np.argmin(dst_sqr)
    return i, np.sqrt(max(dst_sqr[i], 0))

def distance_weights(center):
    return np.linalg.norm(PINS - center, axis=1)

def rev_distance_weights(center):
    dst = -distance_weights(center)
    dst += np.min(dst)
    return dst

def box_mask(offset, footprint):
    return np.array([
        all(p < offset + footprint) and all(p > offset) for p in PINS
    ])

def sample_pins(rng: Random, weights):
    cumsum = weights.cumsum()
    total = cumsum[-1]
    if total > 0:
        i = ALL_INDICES[np.searchsorted(cumsum, rng.random() * total)]
    else:
        i = rng.choice(ALL_INDICES)
    return i

def sample_pins_cumulative(rng: Random, cumsum):
    total = cumsum[-1]
    if total > 0:
        i = ALL_INDICES[np.searchsorted(cumsum, rng.random() * total)]
    else:
        i = rng.choice(ALL_INDICES)
    return i

def weighted_shuffle_pins(rng: Random,  weights, indices=None):

    keys = [
        -np.log(1.0 - rng.random()) / wi if wi > 0 else np.inf
        for wi in weights
    ]
    if indices is not None:
        return indices[np.argsort(keys)]
    else:
        return np.argsort(keys).astype(int)


def place_line_component(rng: Random, occupied, min_radius, max_radius, aa_prob = 0, weights=UNIFORM_WEIGHTS) -> Placement:
    """Find an opening in the breadboard for 2 pins separated by some radius

    Only marks the start and end as occupied. Chooses a location for the first pin and gives up if there is no 
    valid placement for the second pin. So there may still be valid placements if it returns None.

    Returns:
        A tuple ``(positions, indices)`` of the two pins in local space and
        their pin index, or ``None`` if no valid placement was found.
    """
    
    i = sample_pins(rng, weights * (~occupied))

    pin1 = np.append(PINS[i], 0)

    dist = np.linalg.norm((pin1[:2] - PINS) * BB_SIZE_PINS, axis=1)

    aa_mask = None
    if rng.random() < aa_prob:
        aa_mask = np.any(np.abs(PINS - pin1[:2]) < 0.005, axis=1)

    w = weights * (~occupied)
    w *= (dist <= max_radius)
    w *= (dist >= min_radius)
    w[i] = 0
    if aa_mask is not None:
        w *= aa_mask

    if not w.any():
        return None

    j = sample_pins(rng, w)
    pin2 = np.append(PINS[j], 0)

    occupied[i] = True
    occupied[j] = True

    indices = np.array([i, j])
    return Placement(np.array([pin1, pin2]), indices, indices)


def _is_footprint_clear(occupied, pins, footprint: np.ndarray, offset: np.ndarray):
    fp = footprint / BB_SIZE_PINS
    mn = offset + fp[0]
    mx = offset + fp[1]

    # check if anything is outside the bounds of the breadboard
    if any(mn < 0) or any(mx > 1):
        return False

    o_p = pins[occupied]

    in_mask = np.all((o_p > mn) & (o_p < mx), axis=1)

    return not np.any(in_mask)

def pins_in_footprint(pins, offset, footprint):
    fp = footprint / BB_SIZE_PINS
    arr = [
        i for i, p in enumerate(pins) if all(p < offset + fp[1]) and all(p > offset + fp[0])
    ]

    return np.array(arr)

def _set_footprint_rect(occupied, pins, offset, footprint, value):
    fp = footprint / BB_SIZE_PINS
    for idx, p in enumerate(pins):
        if all(p < offset + fp[1]) and all(p > offset + fp[0]):
            occupied[idx] = value