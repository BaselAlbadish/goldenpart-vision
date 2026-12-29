"""Train, calibrate on good parts, evaluate.

Test seeds are 1xx. Seeds 9xx were used during development.
"""

from __future__ import annotations

import base64
import io
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from .export import OnnxInspector, to_int8, to_onnx
from .gauge import rim_gap
from .model import Inspector, damage, heatmaps, score, train_autoencoder, train_inspector
from .parts import DEFECTS, Camera, bad, good
from .station import Maps, Station

SEEDS = (1, 2, 3)
FALSE_REJECTS = 0.01  # target false reject rate
SHIFTS = {
    "20% darker": Camera(light=0.8),
    "20% brighter": Camera(light=1.2),
    "Twice the noise": Camera(noise=0.024),
    "Out of focus": Camera(blur=0.8),
    "6 px off centre": Camera(shift=6.0),
}


def goods(n: int, seed: int, cam: Camera | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([good(rng, cam) for _ in range(n)])


def bads(n_each: int, seed: int, cam: Camera | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = [(*bad(rng, kind, cam=cam), kind) for kind in DEFECTS for _ in range(n_each)]
    return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.array([r[2] for r in rows])


def _draw(job: tuple[str, str, int, int, Camera | None]) -> None:
    path, what, n, seed, cam = job
    if what == "good":
        np.savez(path, ok=goods(n, seed, cam))
    else:
        ng, masks, kinds = bads(n, seed, cam)
        np.savez(path, ng=ng, masks=masks, kinds=kinds)


def drawing_jobs(folder: Path) -> list[tuple[str, str, int, int, Camera | None]]:
    jobs = [
        (str(folder / "calibration.npz"), "good", 800, 101, None),
        (str(folder / "good.npz"), "good", 800, 102, None),
        (str(folder / "bad.npz"), "bad", 60, 103, None),
    ]
    for i, cam in enumerate(SHIFTS.values()):
        jobs += [
            (str(folder / f"good-{i}.npz"), "good", 300, 110 + i, cam),
            (str(folder / f"bad-{i}.npz"), "bad", 20, 120 + i, cam),
        ]
    return jobs


def evaluate(maps: Maps, folder: Path, *, shifts: bool = False) -> dict:
    """Score one model with and without the gauge."""
    calibration, ok = np.load(folder / "calibration.npz")["ok"], np.load(folder / "good.npz")["ok"]
    b = np.load(folder / "bad.npz")
    ng, masks, kinds = b["ng"], b["masks"], b["kinds"]
    ok_maps, ng_maps = maps(ok), maps(ng)
    area = masks.reshape(len(masks), -1).sum(1)
    truth = np.concatenate([masks[:, ::2, ::2].ravel(), np.zeros(ok_maps[:100, ::2, ::2].size, bool)])
    pixels = np.concatenate([ng_maps[:, ::2, ::2].ravel(), ok_maps[:100, ::2, ::2].ravel()])

    def summary(s_ok: np.ndarray, s_ng: np.ndarray) -> dict:
        caught = s_ng > 0
        return {
            "auroc": float(roc_auc_score([0] * len(s_ok) + [1] * len(s_ng), np.concatenate([s_ok, s_ng]))),
            "false_rejects": float((s_ok > 0).mean()),
            "caught": float(caught.mean()),
            "by_defect": {k: float(caught[kinds == k].mean()) for k in DEFECTS},
            "by_area": {name: float(caught[(area >= lo) & (area < hi)].mean()) for name, lo, hi in AREAS},
        }

    surface = score(maps(calibration))
    limit = float(np.quantile(surface, 1 - FALSE_REJECTS, method="higher"))
    station = Station.calibrate(maps, calibration, FALSE_REJECTS)
    out = {
        "auroc_pixel": float(roc_auc_score(truth, pixels)),
        "network": summary(score(ok_maps) - limit, score(ng_maps) - limit),
        "station": summary(station.scores(ok, ok_maps), station.scores(ng, ng_maps)),
    }
    if shifts:
        out["shifts"] = {}
        for i, name in enumerate(SHIFTS):
            s_ok = station.scores(np.load(folder / f"good-{i}.npz")["ok"])
            s_ng = station.scores(np.load(folder / f"bad-{i}.npz")["ng"])
            out["shifts"][name] = {"false_rejects": float((s_ok > 0).mean()), "caught": float((s_ng > 0).mean())}
    return out


AREAS = (
    ("under 15", 0, 15),
    ("15 to 30", 15, 30),
    ("30 to 60", 30, 60),
    ("60 to 120", 60, 120),
    ("over 120", 120, 10**6),
)


def template_maps(images: np.ndarray) -> np.ndarray:
    """Baseline: per-pixel distance from the mean good part."""
    ref = goods(300, 100)
    mean, std = ref.mean(0), ref.std(0) + 0.02
    return np.stack([gaussian_filter(np.abs(x - mean) / std, 1.0) for x in images]).astype(np.float32)


def one_seed(seed: int, folder: Path) -> dict:
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    model = train_inspector(seed)
    took = time.perf_counter() - t0
    torch.save(model.state_dict(), folder / f"inspector-{seed}.pt")
    return {"train_seconds": took, **evaluate(lambda x: heatmaps(model, x), folder, shifts=True)}


def one_baseline(name: str, folder: Path) -> dict:
    torch.set_num_threads(2)
    if name == "Average-part template":
        return evaluate(template_maps, folder)
    auto = train_autoencoder(1)
    return evaluate(lambda x: heatmaps(auto, x), folder)


def edge(folder: Path, kind: str, models: Path) -> dict:
    """Size, single-thread latency and accuracy of one export format."""
    torch.set_num_threads(1)
    model = Inspector()
    model.load_state_dict(torch.load(folder / "inspector-1.pt"))
    path = to_onnx(model.eval(), folder / f"{kind}.onnx")
    if kind != "float32":
        images = goods(200, 104)
        if kind == "int8, calibrated on damaged parts":
            rng = np.random.default_rng(105)
            images = np.stack([damage(x, images[i - 1], rng)[0] for i, x in enumerate(images)])
        path = to_int8(path, folder / f"{kind}.int8.onnx", images)
    engine = OnnxInspector(path)
    if kind == "float32":
        (models / "inspector.onnx").write_bytes(path.read_bytes())
        Station.calibrate(engine.maps, np.load(folder / "calibration.npz")["ok"]).save(models / "limits.json")
    return {"kilobytes": path.stat().st_size / 1024, **evaluate(engine.maps, folder)["station"]}


def _png(image: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def demo(station: Station) -> dict:
    ok, (ng, _, kinds) = goods(300, 201), bads(30, 202)
    images, names = np.concatenate([ok, ng]), ["good"] * len(ok) + list(kinds)
    maps = station.maps(images)
    s = station.scores(images, maps)
    cards = []
    for i in [i for k in ("good", *DEFECTS) for i in [j for j, n in enumerate(names) if n == k][:4]]:
        heat = 1 / (1 + np.exp(-(maps[i] - station.limits.surface)))
        rgba = np.zeros((*heat.shape, 4), np.uint8)
        rgba[..., :3] = (255, 179, 21)
        rgba[..., 3] = (heat * 210).astype(np.uint8)
        cards.append(
            {
                "kind": names[i],
                "score": round(float(s[i]), 3),
                "img": _png((images[i] * 255).astype(np.uint8)),
                "heat": _png(rgba),
            }
        )
    return {"cards": cards, "scores": [[n, round(float(v), 3)] for n, v in zip(names, s, strict=True)]}


def _mean(rows: list):
    if isinstance(rows[0], dict):
        return {k: _mean([r[k] for r in rows]) for k in rows[0]}
    return float(np.mean(rows))


def run(root: Path) -> dict:
    folder, models = root / "artifacts", root / "models"
    for d in (folder, models, root / "results"):
        d.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(_draw, drawing_jobs(folder)))
        seeds = list(pool.map(one_seed, SEEDS, [folder] * 3))
        names = ("Average-part template", "Autoencoder")
        kinds = ("float32", "int8, calibrated on good parts", "int8, calibrated on damaged parts")
        base = [pool.submit(one_baseline, n, folder) for n in names]
        formats = [pool.submit(edge, folder, k, models) for k in kinds]
        baselines = {n: f.result() for n, f in zip(names, base, strict=True)}
        edges = {k: f.result() for k, f in zip(kinds, formats, strict=True)}
    for kind in kinds:  # run alone to get stable timings
        path = folder / (f"{kind}.onnx" if kind == "float32" else f"{kind}.int8.onnx")
        edges[kind].update(OnnxInspector(path).latency())
    x = goods(1, 1)[0]
    t0 = time.perf_counter()
    for _ in range(200):
        rim_gap(x)
    result = {
        "mean": _mean(seeds),
        "seeds": seeds,
        "baselines": baselines,
        "edge": edges,
        "gauge_ms": 1000 * (time.perf_counter() - t0) / 200,
        "parameters": sum(p.numel() for p in Inspector().parameters()),
    }
    (root / "results/metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    station = Station.load(OnnxInspector(models / "inspector.onnx").maps, models / "limits.json")
    (root / "docs/demo.js").write_text("window.DEMO = " + json.dumps(demo(station)) + ";\n")
    return result
