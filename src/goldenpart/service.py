"""HTTP service: ``uvicorn goldenpart.service:app``. POST a PNG or JPEG to /inspect."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from PIL import Image, UnidentifiedImageError

from .export import OnnxInspector
from .parts import SIZE
from .station import Station

app = FastAPI(title="GoldenPart")
ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 5_000_000


@lru_cache(maxsize=1)
def station(root: Path = ROOT) -> Station:
    models = root / "models"
    return Station.load(OnnxInspector(models / "inspector.onnx").maps, models / "limits.json")


def inspect(data: bytes, root: Path = ROOT) -> dict:
    try:
        image = Image.open(io.BytesIO(data)).convert("L")
    except (UnidentifiedImageError, Image.DecompressionBombError) as err:
        raise ValueError("not a readable image") from err
    if image.size != (SIZE, SIZE):
        raise ValueError(f"expected a {SIZE}x{SIZE} image, got {image.size[0]}x{image.size[1]}")
    x = np.asarray(image, dtype=np.float32)[None] / 255
    if x.mean() < 0.02:
        raise ValueError("the image is almost black, check the camera")
    unit = station(root)
    heat = unit.maps(x)
    margin = float(unit.scores(x, heat)[0])
    y, col = np.unravel_index(int(heat[0].argmax()), heat[0].shape)
    # heatmap position only applies to the network check
    surface = float(heat[0].max()) > unit.limits.surface
    return {
        "verdict": "reject" if margin > 0 else "pass",
        "margin": round(margin, 3),
        "look_at": {"x": int(col), "y": int(y)} if margin > 0 and surface else None,
    }


@app.post("/inspect")
async def inspect_route(request: Request) -> dict:
    data = await request.body()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image too large")
    try:
        return inspect(data)
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
