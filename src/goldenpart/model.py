"""U-Net trained on good parts with synthetic damage, plus an autoencoder baseline."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn
from torch.nn import functional as F

from .parts import SIZE, Camera, good

_YY, _XX = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)


def _block(a: int, b: int, convs: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(convs):
        layers += [nn.Conv2d(a if i == 0 else b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class Inspector(nn.Module):
    """Works at half resolution, about 4x faster per step on CPU."""

    def __init__(self, w: tuple[int, ...] = (16, 24, 40, 56)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(2, w[0], 4, 2, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True))
        self.down = nn.ModuleList([_block(w[0], w[0], 1), _block(w[0], w[1]), _block(w[1], w[2]), _block(w[2], w[3])])
        self.up = nn.ModuleList([_block(w[3] + w[2], w[2]), _block(w[2] + w[1], w[1]), _block(w[1] + w[0], w[0], 1)])
        self.head = nn.ConvTranspose2d(w[0], 1, 4, 2, 1)
        radius = np.hypot(_YY - SIZE / 2, _XX - SIZE / 2) / (SIZE / 2) - 0.6
        self.register_buffer("radius", torch.from_numpy(radius)[None, None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalise by the image mean to remove lamp brightness.
        x = x / x.mean((2, 3), keepdim=True) - 1
        # A chip looks like a bolt hole, so the network also gets the distance from the centre.
        x = self.stem(torch.cat([x, self.radius.expand(x.shape[0], -1, -1, -1)], 1))
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for block, skip in zip(self.up, reversed(skips[:-1]), strict=True):
            x = block(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), skip], 1))
        return self.head(x)


class AutoEncoder(nn.Module):
    """Baseline: reconstruction error."""

    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = []
        for a, b in ((1, 16), (16, 32), (32, 48), (48, 48)):
            layers += [nn.Conv2d(a, b, 4, 2, 1), nn.ReLU(inplace=True)]
        for a, b in ((48, 48), (48, 32), (32, 16)):
            layers += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers, nn.ConvTranspose2d(16, 1, 4, 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _spot(rng: np.random.Generator) -> tuple[float, float]:
    """Random point on the part, not on the background."""
    r, a = rng.uniform(16, 54), rng.uniform(0, 2 * np.pi)
    return SIZE / 2 + r * np.sin(a), SIZE / 2 + r * np.cos(a)


def _blob(rng: np.random.Generator) -> np.ndarray:
    """Irregular blob, roughly 10 to a few hundred pixels."""
    cy, cx = _spot(rng)
    reach = np.exp(rng.uniform(np.log(2.0), np.log(14.0)))
    cloud = gaussian_filter(rng.standard_normal((48, 48)), max(1.0, reach / 3))
    cloud = np.pad(cloud / cloud.std(), ((0, SIZE - 48), (0, SIZE - 48)))
    cloud = np.roll(cloud, (int(cy) - 24, int(cx) - 24), (0, 1))
    return np.hypot(_YY - cy, _XX - cx) < reach * (1 + 0.35 * cloud)


def damage(image: np.ndarray, donor: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Damage part of a good image. Returns the image and the mask."""
    out = image.copy()
    kind = rng.integers(3)
    if kind == 0:  # blob removed or copied from another part
        mask = _blob(rng)
        if rng.random() < 0.5:
            out[mask] = donor[:12, :12].mean() + rng.normal(0, 0.012, mask.sum())
        else:
            moved = np.roll(donor, rng.integers(-60, 60, 2), (0, 1))
            out[mask] = moved[mask] + rng.uniform(-0.08, 0.08)
        # smooth first, otherwise sensor noise counts as change
        return np.clip(out, 0, 1), mask & (np.abs(gaussian_filter(out - image, 1.0)) > 0.04)
    if kind == 1:  # thin sliver, any angle
        (cy, cx), t = _spot(rng), rng.uniform(0, np.pi)
        along = (_XX - cx) * np.cos(t) + (_YY - cy) * np.sin(t)
        across = (_YY - cy) * np.cos(t) - (_XX - cx) * np.sin(t)
        change = ((np.abs(along) < rng.uniform(3, 16)) & (np.abs(across) < rng.uniform(0.5, 1.6))).astype(np.float32)
    else:  # soft brightness change
        change = gaussian_filter(_blob(rng).astype(np.float32), rng.uniform(0.6, 3.0))
    change = change * rng.choice([-1, 1]) * rng.uniform(0.07, 0.4)
    return np.clip(out + change, 0, 1), np.abs(change) > 0.03


def wobble(rng: np.random.Generator) -> Camera:
    """Small random changes of light, noise and position."""
    return Camera(light=rng.uniform(0.9, 1.1), noise=rng.uniform(0.008, 0.02), blur=rng.uniform(0, 0.5), shift=3.0)


def train_inspector(seed: int, steps: int = 600, batch: int = 10, pool: int = 400) -> Inspector:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts = [good(rng, wobble(rng)) for _ in range(pool)]
    model = Inspector().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
    model.train()
    for _ in range(steps):
        xs, ys = [], []
        for i in rng.integers(pool, size=batch):
            x, y = parts[i], np.zeros((SIZE, SIZE), bool)
            for _ in range(rng.integers(4)):  # some samples stay clean
                x, changed = damage(x, parts[rng.integers(pool)], rng)
                y = y | changed
            xs.append(x)
            ys.append(y)
        x = torch.from_numpy(np.stack(xs))[:, None].to(memory_format=torch.channels_last)
        y = torch.from_numpy(np.stack(ys)).float()[:, None]
        logit = model(x)
        p = torch.sigmoid(logit)
        dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(4.0)) + dice
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


def train_autoencoder(seed: int, steps: int = 300, batch: int = 24, pool: int = 400) -> AutoEncoder:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts = torch.from_numpy(np.stack([good(rng) for _ in range(pool)]))[:, None]
    model = AutoEncoder()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(steps):
        x = parts[torch.from_numpy(rng.integers(pool, size=batch))]
        loss = F.mse_loss(model(x), x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def heatmaps(model: nn.Module, images: np.ndarray) -> np.ndarray:
    out = []
    for i in range(0, len(images), 32):
        x = torch.from_numpy(images[i : i + 32])[:, None]
        y = model(x)
        out.append((torch.abs(y - x) if isinstance(model, AutoEncoder) else y)[:, 0].numpy())
    return np.concatenate(out)


def score(maps: np.ndarray) -> np.ndarray:
    """Part score: strongest 3x3 patch in the heatmap."""
    t = torch.from_numpy(np.ascontiguousarray(maps))[:, None]
    return F.avg_pool2d(t, 3, 1).flatten(1).max(1).values.numpy()
