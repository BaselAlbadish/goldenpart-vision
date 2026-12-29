"""Plots for the README."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .bench import bads
from .export import OnnxInspector
from .parts import DEFECTS
from .plotstyle import ACCENT, CONTEXT, INK, MUTED, figure, hbars, save
from .station import Station


def caught(result: dict, out: Path) -> None:
    rows = {n: b["network"] for n, b in result["baselines"].items()}
    rows |= {"Network alone": result["mean"]["network"], "Network + outline gauge": result["mean"]["station"]}
    fig, ax = figure(
        "Defects caught by method",
        "At about 1% false rejects. 360 defective and 800 good test parts.",
        left=0.24,
        bottom=0.05,
    )
    hbars(ax, list(rows), [100 * r["caught"] for r in rows.values()], highlight=(3,), fmt="{:.1f}%", xmax=100)
    save(fig, out / "caught.png")


def by_defect(result: dict, out: Path) -> None:
    net, station = result["mean"]["network"]["by_defect"], result["mean"]["station"]["by_defect"]
    names = sorted(DEFECTS, key=lambda k: -station[k])
    fig, ax = figure(
        "Defects caught by type",
        "Mean of three training runs.",
        left=0.15,
        bottom=0.05,
        top=0.76,
    )
    y = np.arange(len(names))
    ax.barh(y - 0.17, [100 * net[k] for k in names], height=0.27, color=CONTEXT, label="Network alone")
    ax.barh(y + 0.17, [100 * station[k] for k in names], height=0.27, color=ACCENT, label="Network + outline gauge")
    for i, k in enumerate(names):
        ax.text(100 * station[k] + 1.2, i + 0.17, f"{100 * station[k]:.0f}%", va="center", color=INK)
    ax.set_yticks(y, [k.capitalize() for k in names], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2)
    save(fig, out / "by-defect.png")


def conditions(result: dict, out: Path) -> None:
    rows = {"Normal conditions": result["mean"]["station"], **result["mean"]["shifts"]}
    fig, ax = figure(
        "False rejects after camera changes",
        "Good parts rejected without recalibration.",
        left=0.2,
        bottom=0.05,
    )
    hbars(ax, list(rows), [100 * r["false_rejects"] for r in rows.values()], highlight=(0,), fmt="{:.1f}%", xmax=108)
    save(fig, out / "conditions.png")


def gallery(station: Station, out: Path) -> None:
    images, _, kinds = bads(8, 301)
    picks = [int(np.flatnonzero(kinds == k)[np.argmax(station.scores(images[kinds == k]))]) for k in DEFECTS]
    fig, axes = figure(
        "Test parts and heatmaps",
        "Test parts above, the network's heatmap below. Chipped edges are "
        "found by the gauge, so their heatmap can stay dark.",
        nrows=2,
        ncols=6,
        size=(14, 6.4),
        left=0.035,
        right=0.965,
        bottom=0.03,
        top=0.77,
        wspace=0.05,
        hspace=0.05,
    )
    maps = station.maps(images[picks])
    for col, (i, heat) in enumerate(zip(picks, maps, strict=True)):
        axes[0, col].imshow(images[i], cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(kinds[i].capitalize(), color=MUTED, fontsize=13)
        axes[1, col].imshow(1 / (1 + np.exp(-(heat - station.limits.surface))), cmap="inferno", vmin=0, vmax=1)
        for ax in axes[:, col]:
            ax.set_axis_off()
    save(fig, out / "gallery.png")


def write(root: Path, result: dict) -> None:
    out = root / "docs/assets"
    caught(result, out)
    by_defect(result, out)
    conditions(result, out)
    models = root / "models"
    gallery(Station.load(OnnxInspector(models / "inspector.onnx").maps, models / "limits.json"), out)
