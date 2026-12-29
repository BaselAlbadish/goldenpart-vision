"""Rim check for chipped edges, which the network confuses with bolt holes."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates, median_filter, uniform_filter1d

from .parts import SIZE

ANGLES = np.linspace(0, 2 * np.pi, 360, endpoint=False)
RIM = 52.0
_Y, _X = np.mgrid[0:SIZE, 0:SIZE]


def rim_gap(image: np.ndarray) -> float:
    """Darkest few degrees of the rim compared with the rim next to them."""
    metal = image > 0.5 * np.quantile(image, 0.8)
    cy, cx = _Y[metal].mean(), _X[metal].mean()
    rows = [
        map_coordinates(image, [cy + r * np.sin(ANGLES), cx + r * np.cos(ANGLES)], order=1, mode="nearest")
        for r in (RIM - 3.5, RIM - 2.5, RIM - 1.5)
    ]
    profile = uniform_filter1d(np.mean(rows, 0), 3, mode="wrap")
    return float(np.max(1 - profile / median_filter(profile, 61, mode="wrap")))


def rim_gaps(images: np.ndarray) -> np.ndarray:
    return np.array([rim_gap(x) for x in images])
