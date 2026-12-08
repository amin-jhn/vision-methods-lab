import numpy as np
import pytest

from fusion import fuse_images


def test_identical_odd_sized_inputs_roundtrip():
    image = np.random.default_rng(42).integers(0, 256, (33, 35), dtype=np.uint8)
    assert np.array_equal(fuse_images(image, image), image)


def test_strong_negative_detail_is_retained():
    first = np.tile(np.array([[0], [254]], np.uint8), (8, 16))
    second = np.full(first.shape, 128, np.uint8)
    revised = fuse_images(first, second, "haar", 1, "magnitude")
    original = fuse_images(first, second, "haar", 1, "signed")
    assert np.ptp(revised) >= 250
    assert np.ptp(original) == 0


def test_unaligned_sizes_are_rejected():
    with pytest.raises(ValueError, match="identical shapes"):
        fuse_images(np.zeros((16, 16), np.uint8), np.zeros((16, 17), np.uint8))
