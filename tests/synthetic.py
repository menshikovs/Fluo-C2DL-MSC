"""Small synthetic inputs shared by the tests (no dataset material)."""
import numpy as np
import tifffile


def disk(shape, centre, radius):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= radius ** 2


def write_sequence(directory, n=3, shape=(151, 173), seed=0):
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    for t in range(n):
        image = rng.normal(1000, 30, shape)
        image[disk(shape, (75, 70 + 3 * t), 25)] += 4000
        tifffile.imwrite(directory / f"t{t:03d}.tif", image.clip(0, 65535).astype(np.uint16))
    return directory
