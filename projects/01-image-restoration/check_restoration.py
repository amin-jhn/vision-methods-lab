"""Check reconstruction regressions and benchmark impulse filtering."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from restore import impulse_filter, load, periodic_filter, reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path,
                        help="Image used as a known clean target for synthetic corruption.")
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic-check.json"))
    args = parser.parse_args()
    layers = [np.full((32, 32), 100, np.uint8), np.full((16, 16), 100, np.uint8),
              np.full((8, 8), 124, np.uint8)]
    assert np.all(reconstruct(layers, detail_offset=100, residual_offset=100) == 24)
    assert np.all(reconstruct(layers, detail_offset=100, residual_offset=0) == 124)
    assert periodic_filter(np.full((63, 65), 42, np.uint8)).shape == (63, 65)
    clean = cv2.resize(load(args.reference, gray=True), (384, 384), interpolation=cv2.INTER_AREA)
    noisy = clean.copy()
    random = np.random.default_rng(42).random(clean.shape)
    noisy[random < .175] = 0
    noisy[random > .825] = 255
    baseline = cv2.bilateralFilter(cv2.medianBlur(noisy, 15), 9, 75, 75)
    adaptive = impulse_filter(cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR))
    metrics = {"seed": 42, "salt_pepper_density": .35, "image_shape": [384, 384],
               "noisy_psnr_db": cv2.PSNR(clean, noisy),
               "original_psnr_db": cv2.PSNR(clean, baseline),
               "adaptive_psnr_db": cv2.PSNR(clean, adaptive)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
