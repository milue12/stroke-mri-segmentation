"""Build sparse fixed-radius masks on the original DWI grid."""
from itertools import product
import math

import numpy as np


SIZE = 256
NEIGHBORS = tuple(p for p in product((-1, 0, 1), repeat=2) if p != (0, 0))
OFFSETS = {
    r: [(dx, dy) for dx, dy in product(range(-r, r + 1), repeat=2)
        if dx * dx + dy * dy <= r * r]
    for r in (3, 5)
}


def components(pixels):
    remaining = set(map(tuple, pixels))
    for origin in sorted(remaining):
        if origin not in remaining:
            continue
        remaining.remove(origin)
        component = [origin]
        for x, y in component:
            for dx, dy in NEIGHBORS:
                neighbor = (x + dx, y + dy)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.append(neighbor)
        yield component


def representative(component):
    """Use rounded centroid or the exact Euclidean distance-transform maximum."""
    coords = np.asarray(component, dtype=np.int64)
    centroid = coords.mean(axis=0)
    rounded = tuple(map(int, np.floor(centroid + .5)))
    foreground = set(component)
    if rounded in foreground:
        return rounded, False
    low = coords.min(axis=0) - 1
    high = coords.max(axis=0) + 1
    mask = np.zeros(tuple(high - low + 1), dtype=bool)
    mask[tuple((coords - low).T)] = True
    background = np.argwhere(~mask) + low
    # Only component pixels are queried. Chunk the exact distance transform.
    distances = np.concatenate([
        ((chunk[:, None, :] - background) ** 2).sum(axis=2).min(axis=1)
        for chunk in np.array_split(coords, math.ceil(len(coords) / 32))
    ])
    candidates = coords[distances == distances.max()]
    chosen = min(map(tuple, candidates),
                 key=lambda p: (sum((p - centroid) ** 2), p[1], p[0]))
    return tuple(map(int, chosen)), True


def disk_union(centers, radius):
    return sorted({(x + dx, y + dy)
                   for x, y in centers for dx, dy in OFFSETS[radius]
                   if 0 <= x + dx < SIZE and 0 <= y + dy < SIZE})


def preflight():
    ring = [(x, y) for x, y in product(range(3), repeat=2) if (x, y) != (1, 1)]
    tests = [
        ([], 0, 0),
        ([(255, 255)], 1, 0),
        ([(3, 3), (4, 4), (100, 99)], 2, 0),
        (ring, 1, 1),
    ]
    for points, count, fallbacks in tests:
        parts = list(components(points))
        centers = [representative(part) for part in parts]
        assert len(parts) == count and sum(flag for _, flag in centers) == fallbacks
        assert all(center in part for part, (center, _) in zip(parts, centers))
    assert representative(ring) == ((1, 0), True)
    for radius, area in [(3, 29), (5, 81)]:
        assert len(disk_union([(100, 100)], radius)) == area
        assert not disk_union([], radius)
        centers = [(0, 0), (2, 1), (255, 255)]
        actual = set(disk_union(centers, radius))
        expected = {(x, y) for x, y in product(range(SIZE), repeat=2)
                    if any((x - cx)**2 + (y - cy)**2 <= radius**2 for cx, cy in centers)}
        assert actual == expected
