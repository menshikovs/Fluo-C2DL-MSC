import json

import numpy as np
import pytest
import torch

from cellroi.inference import PACKAGE_DIR
from cellroi.normalize import normalize
from cellroi.tiling import aggregate, origins, tile_outputs
from cellroi.unet import UNet


def make_model():
    torch.manual_seed(0)
    return UNet(1, 24, 4, {"fg": 1}).eval()


def test_parameter_counts():
    n = sum(p.numel() for p in make_model().parameters())
    assert n == 4_367_641
    assert 3 * n == 13_102_923


@pytest.mark.parametrize("shape", [(64, 64), (65, 97), (101, 78)])
def test_output_shape_matches_odd_input(shape):
    with torch.no_grad():
        out = make_model()(torch.zeros(1, 1, *shape))["fg"]
    assert out.shape == (1, 1, *shape)


def test_normalisation():
    raw = np.arange(0, 40000, 4, dtype=np.uint16).reshape(100, 100)
    x = normalize(raw)
    a = raw.astype(np.float32)
    expected = (a - np.median(a)) / (np.percentile(a, 99.5) - np.median(a))
    assert x.dtype == np.float32
    np.testing.assert_allclose(x, expected, rtol=1e-6)
    assert np.all(normalize(np.full((8, 8), 500, np.uint16)) == 0)  # floor of the scale avoids division by zero


def test_tile_origins_cover_the_image():
    for n in (320, 321, 832, 1200):
        o = origins(n, 320, 160)
        assert o[0] == 0 and o[-1] == n - 320
        assert max(b - a for a, b in zip(o, o[1:])) <= 160 if len(o) > 1 else True


class Constant(torch.nn.Module):
    def forward(self, x):
        return {"fg": torch.full_like(x, 2.0)}


@pytest.mark.parametrize("shape", [(200, 180), (401, 517)])
def test_blending_of_a_constant_prediction(shape):
    image = np.zeros(shape, np.float32)
    tiles, padded = tile_outputs(Constant(), image, 320, 160, 0, device="cpu", batch=8, heads=("fg",))
    p = aggregate(tiles, padded, shape, 320, "hann", "prob")["P"]
    assert p.shape == shape
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-2.0)), rtol=1e-5)


def test_release_configuration():
    cfg = json.loads((PACKAGE_DIR / "config" / "release.json").read_text())
    assert (cfg["tile"], cfg["stride"], cfg["foi_margin"]) == (320, 160, 50)
    assert cfg["adaptive_f2"] == {"seed": 0.575, "low": 0.35, "level": 3}
    assert cfg["size_floor"]["floor"] == 1265.08 and cfg["size_floor"]["typical"] == 11239.0
