"""Combines network and gauge."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .gauge import rim_gaps
from .model import score

Maps = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Limits:
    surface: float
    surface_scale: float
    outline: float
    outline_scale: float


@dataclass
class Station:
    maps: Maps
    limits: Limits

    @classmethod
    def calibrate(cls, maps: Maps, good_parts: np.ndarray, false_rejects: float = 0.01) -> Station:
        """Calibrate on good parts, half of the allowed false rejects per check."""
        surface, outline = score(maps(good_parts)), rim_gaps(good_parts)
        q = 1 - false_rejects / 2
        return cls(
            maps,
            Limits(
                float(np.quantile(surface, q, method="higher")),
                float(surface.std()),
                float(np.quantile(outline, q, method="higher")),
                float(outline.std()),
            ),
        )

    def scores(self, images: np.ndarray, heat: np.ndarray | None = None) -> np.ndarray:
        """Greater of the two checks. Above zero means reject."""
        lim = self.limits
        surface = (score(self.maps(images) if heat is None else heat) - lim.surface) / lim.surface_scale
        return np.maximum(surface, (rim_gaps(images) - lim.outline) / lim.outline_scale)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self.limits), indent=2) + "\n")

    @classmethod
    def load(cls, maps: Maps, path: Path) -> Station:
        return cls(maps, Limits(**json.loads(path.read_text())))
