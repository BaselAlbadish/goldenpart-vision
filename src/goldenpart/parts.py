"""Draws flanges with and without defects. Training only uses ``good``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

SIZE = 128
DEFECTS = ("scratch", "dent", "crack", "stain", "blocked hole", "chipped edge")
_Y, _X = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)


@dataclass(frozen=True)
class Camera:
    """Camera settings. Defaults are the training conditions."""

    light: float = 1.0
    noise: float = 0.012
    blur: float = 0.0
    shift: float = 2.0


@dataclass(frozen=True)
class Pose:
    cx: float
    cy: float
    angle: float
    outer: float = 52.0
    inner: float = 17.0
    ring: float = 35.0
    hole: float = 5.2

    def polar(self) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = _X - self.cx, _Y - self.cy
        return np.hypot(dx, dy), np.arctan2(dy, dx)

    def holes(self) -> list[tuple[float, float]]:
        a = self.angle + np.arange(6) * np.pi / 3
        return [(self.cx + self.ring * np.cos(t), self.cy + self.ring * np.sin(t)) for t in a]


def _edge(distance: np.ndarray) -> np.ndarray:
    """Anti-aliased edge: 1 inside, 0 outside."""
    return np.clip(0.5 - distance, 0, 1)


def _draw(rng: np.random.Generator, cam: Camera) -> tuple[np.ndarray, np.ndarray, Pose]:
    pose = Pose(
        64 + rng.uniform(-cam.shift, cam.shift), 64 + rng.uniform(-cam.shift, cam.shift), rng.uniform(0, np.pi / 3)
    )
    r, theta = pose.polar()
    grooves = 0.035 * np.sin(r * 2.1 + rng.uniform(0, 6)) + 0.02 * np.sin(r * 5.3 + rng.uniform(0, 6))
    sheen = 0.07 * np.cos(2 * (theta - rng.uniform(0, np.pi)))
    metal = 0.62 + grooves + sheen
    body = _edge(r - pose.outer) * _edge(pose.inner - r)
    for hx, hy in pose.holes():
        body = body * _edge(pose.hole - np.hypot(_X - hx, _Y - hy))
    bed = 0.13 + 0.015 * gaussian_filter(rng.standard_normal((SIZE, SIZE)), 3) * 6
    return bed * (1 - body) + metal * body, body, pose


def _photograph(image: np.ndarray, rng: np.random.Generator, cam: Camera) -> np.ndarray:
    a = rng.uniform(0, 2 * np.pi)
    ramp = 1 + 0.07 * (np.cos(a) * (_X - 64) + np.sin(a) * (_Y - 64)) / 64
    image = image * ramp * cam.light * rng.uniform(0.95, 1.05)
    if cam.blur:
        image = gaussian_filter(image, cam.blur)
    return np.clip(image + rng.normal(0, cam.noise, image.shape), 0, 1).astype(np.float32)


def good(rng: np.random.Generator, cam: Camera | None = None) -> np.ndarray:
    cam = cam or Camera()
    image, _, _ = _draw(rng, cam)
    return _photograph(image, rng, cam)


def _stroke(points: np.ndarray, width: float) -> np.ndarray:
    """Coverage of a polyline."""
    best = np.full((SIZE, SIZE), np.inf, dtype=np.float32)
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:], strict=True):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((_X - x0) * dx + (_Y - y0) * dy) / (dx * dx + dy * dy + 1e-6), 0, 1)
        best = np.minimum(best, np.hypot(_X - x0 - t * dx, _Y - y0 - t * dy))
    return np.clip(width / 2 + 0.5 - best, 0, 1)


def bad(
    rng: np.random.Generator, kind: str, size: float | None = None, cam: Camera | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Defective part and mask. ``size`` goes from 0 to 1."""
    cam = cam or Camera()
    s = rng.uniform(0.15, 1) if size is None else size
    image, body, pose = _draw(rng, cam)
    a, rad = rng.uniform(0, 2 * np.pi), rng.uniform(23, 45)
    x, y = pose.cx + rad * np.cos(a), pose.cy + rad * np.sin(a)

    if kind == "scratch":
        length, turn = 8 + 26 * s, rng.uniform(0, 2 * np.pi)
        end = (x + length * np.cos(turn), y + length * np.sin(turn))
        alpha = _stroke(np.array([(x, y), end]), 0.8 + 0.8 * s) * body
        image = image + alpha * (0.12 + 0.2 * s)
    elif kind == "dent":
        d = np.hypot(_X - x, _Y - y) / (2.5 + 5 * s)
        shade = np.exp(-d * d) * ((_X - x) * 0.7 + (_Y - y) * 0.7) / (2.5 + 5 * s)
        alpha = np.exp(-d * d) * body
        image = image + shade * body * (0.25 + 0.35 * s)
    elif kind == "crack":
        n, step = 5, 1.5 + 4 * s
        turns = np.cumsum(rng.normal(0, 0.6, n)) + rng.uniform(0, 2 * np.pi)
        pts = np.vstack(
            [(x, y), np.column_stack([x + np.cumsum(step * np.cos(turns)), y + np.cumsum(step * np.sin(turns))])]
        )
        alpha = _stroke(pts, 0.7 + 0.6 * s) * body
        image = image - alpha * (0.2 + 0.25 * s)
    elif kind == "stain":
        blob = gaussian_filter(rng.standard_normal((SIZE, SIZE)), 3)
        d = np.hypot(_X - x, _Y - y) / (4 + 8 * s) + blob * 3
        alpha = np.clip(1.3 - d, 0, 1) * body
        image = image * (1 - alpha * (0.12 + 0.2 * s))
    elif kind == "blocked hole":
        hx, hy = pose.holes()[rng.integers(6)]
        alpha = _edge(np.hypot(_X - hx, _Y - hy) - pose.hole) * (0.35 + 0.65 * s)
        image = image * (1 - alpha) + 0.55 * alpha
    elif kind == "chipped edge":
        ex, ey = pose.cx + pose.outer * np.cos(a), pose.cy + pose.outer * np.sin(a)
        alpha = _edge(np.hypot(_X - ex, _Y - ey) - (1.8 + 4.5 * s)) * body
        image = image * (1 - alpha) + 0.13 * alpha
    else:
        raise ValueError(kind)
    return _photograph(image, rng, cam), alpha > 0.3
