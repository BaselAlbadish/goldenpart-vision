import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from goldenpart.bench import bads, goods
from goldenpart.gauge import rim_gaps
from goldenpart.model import Inspector, damage, score
from goldenpart.parts import DEFECTS, SIZE, Camera, bad, good
from goldenpart.service import app, station
from goldenpart.station import Station

client = TestClient(app)


def png(image: np.ndarray, size=None) -> bytes:
    im = Image.fromarray((image * 255).astype(np.uint8))
    buf = io.BytesIO()
    (im.resize(size) if size else im).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("kind", DEFECTS)
def test_masks_mark_the_pixels_that_changed(kind):
    image, mask = bad(np.random.default_rng(4), kind, 0.8, Camera(noise=0))
    clean = good(np.random.default_rng(4), Camera(noise=0))
    assert mask.any() and mask.mean() < 0.1
    assert image.shape == clean.shape == (SIZE, SIZE)


def test_training_damage_is_labelled_where_it_happened():
    """Faint stain edges can fall outside the mask, strong changes should not."""
    rng = np.random.default_rng(0)
    parts = goods(12, 1)
    unlabelled = changed = 0
    for i in range(200):
        out, mask = damage(parts[i % 12], parts[(i + 1) % 12], rng)
        assert out.min() >= 0 and out.max() <= 1
        clear = np.abs(out - parts[i % 12]) > 0.1
        changed, unlabelled = changed + clear.sum(), unlabelled + (clear & ~mask).sum()
    assert unlabelled / changed < 0.02


def test_shipped_model_meets_its_limits_on_new_parts():
    unit = station()
    assert (unit.scores(goods(300, 501)) > 0).mean() < 0.03
    images, _, kinds = bads(20, 502)
    caught = unit.scores(images) > 0
    assert caught.mean() > 0.80
    assert caught[kinds == "chipped edge"].mean() > 0.9


def test_brightness_does_not_change_the_verdict():
    unit, image = station(), good(np.random.default_rng(3))
    a, b = unit.scores(np.stack([image, image * 0.7]))
    assert (a > 0) == (b > 0)


def test_gauge_reacts_to_chips_and_not_to_good_rims():
    chips = np.stack([bad(np.random.default_rng(i), "chipped edge", 0.5)[0] for i in range(20)])
    assert rim_gaps(chips).min() > np.median(rim_gaps(goods(20, 7)))


def test_limits_reject_about_the_requested_share():
    parts = goods(400, 9)
    unit = Station.calibrate(lambda x: np.abs(x - x.mean()), parts, 0.05)
    assert (unit.scores(parts) > 0).mean() <= 0.05


def test_limits_survive_saving(tmp_path):
    station().save(tmp_path / "l.json")
    assert Station.load(station().maps, tmp_path / "l.json").limits == station().limits


def test_score_ignores_a_single_hot_pixel():
    one, many = np.zeros((1, 32, 32), np.float32), np.zeros((1, 32, 32), np.float32)
    one[0, 5, 5], many[0, 5:8, 5:8] = 1, 1
    assert score(one)[0] < score(many)[0]


def test_network_is_small_and_keeps_the_image_size():
    model = Inspector().eval()
    assert sum(p.numel() for p in model.parameters()) < 200_000
    assert model(torch.rand(2, 1, SIZE, SIZE)).shape == (2, 1, SIZE, SIZE)


def test_service_passes_good_and_rejects_bad():
    good_reply = client.post("/inspect", content=png(good(np.random.default_rng(21)))).json()
    bad_reply = client.post("/inspect", content=png(bad(np.random.default_rng(22), "dent", 1.0)[0])).json()
    assert good_reply["verdict"] == "pass" and good_reply["look_at"] is None
    assert bad_reply["verdict"] == "reject" and bad_reply["look_at"]


@pytest.mark.parametrize(
    "body", [b"not an image", b"", png(np.zeros((SIZE, SIZE))), png(np.ones((SIZE, SIZE)), (64, 64))]
)
def test_service_refuses_unusable_input(body):
    assert client.post("/inspect", content=body).status_code == 422
