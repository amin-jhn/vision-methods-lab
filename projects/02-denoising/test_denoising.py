import numpy as np

from benchmark import corrupt, load_domain, scores, split_images


def test_splits_are_disjoint():
    images = [(str(i), np.zeros((8, 8), np.uint8)) for i in range(15)]
    splits = split_images(images, 42)
    names = [name for group in splits.values() for name, _ in group]
    assert len(set(names)) == len(names) == len(images)
    assert splits.keys() == {"train", "validation", "test"}


def test_metrics_have_fixed_range_for_constant_prediction():
    reference = np.full((16, 16), 100, np.uint8)
    prediction = np.full((16, 16), 99, np.uint8)
    result = scores(reference, prediction)
    assert np.isfinite(result["ssim"])
    assert result["psnr_db"] > 40


def test_poisson_noise_saturates_instead_of_wrapping():
    image = np.full((256, 256), 255, np.uint8)
    noisy = corrupt(image, "RS", np.random.default_rng(4))
    assert noisy.dtype == np.uint8
    assert float(noisy.mean()) > 230


def test_decoded_duplicates_are_removed(tmp_path):
    import cv2
    for i in range(8):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((16, 16), i, np.uint8))
    cv2.imwrite(str(tmp_path / "duplicate.png"), np.zeros((16, 16), np.uint8))
    images, duplicates = load_domain(tmp_path)
    assert len(images) == 8
    assert len(duplicates) == 1
