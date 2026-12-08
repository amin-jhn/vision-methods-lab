"""Fuse aligned grayscale image pairs and compare signed wavelet rules."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pywt
from skimage.metrics import structural_similarity


def load_gray(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def fuse_images(first, second, wavelet="db2", level=1, rule="magnitude"):
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("Inputs must be aligned grayscale images with identical shapes.")
    limit = pywt.dwtn_max_level(first.shape, wavelet)
    if level < 1 or level > limit:
        raise ValueError(f"Wavelet level must be between 1 and {limit}.")
    a = pywt.wavedec2(first.astype(np.float32), wavelet, level=level)
    b = pywt.wavedec2(second.astype(np.float32), wavelet, level=level)
    coefficients = [(a[0] + b[0]) / 2]
    for details_a, details_b in zip(a[1:], b[1:]):
        if rule == "magnitude":
            details = tuple(np.where(np.abs(x) >= np.abs(y), x, y)
                            for x, y in zip(details_a, details_b))
        elif rule == "signed":
            details = tuple(np.maximum(x, y) for x, y in zip(details_a, details_b))
        else:
            raise ValueError("Unknown fusion rule.")
        coefficients.append(details)
    reconstructed = pywt.waverec2(coefficients, wavelet)
    height, width = first.shape
    return np.rint(reconstructed[:height, :width]).clip(0, 255).astype(np.uint8)


def mutual_information(first, second):
    histogram = np.histogram2d(first.ravel(), second.ravel(), bins=64,
                              range=((0, 256), (0, 256)))[0]
    joint = histogram / histogram.sum()
    marginal = joint.sum(axis=1)[:, None] * joint.sum(axis=0)[None, :]
    nonzero = joint > 0
    return float(np.sum(joint[nonzero] * np.log2(joint[nonzero] / marginal[nonzero])))


def metrics(first, second, output):
    return {
        "ssim_source_1": float(structural_similarity(first, output, data_range=255)),
        "ssim_source_2": float(structural_similarity(second, output, data_range=255)),
        "mutual_information_sum_bits": mutual_information(first, output) + mutual_information(second, output),
        "gradient_mean": float(np.hypot(*np.gradient(output.astype(np.float32))).mean()),
    }


def save(path, image):
    success, buffer = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"Cannot encode output: {path}")
    buffer.tofile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fusion"))
    parser.add_argument("--wavelet", default="db2")
    parser.add_argument("--level", type=int, default=1)
    args = parser.parse_args()
    pairs = sorted(args.input_dir.glob("*_1.tif"))
    if not pairs:
        parser.error("No *_1.tif image pairs found in the input directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    preview = None
    for first_path in pairs:
        prefix = first_path.name.removesuffix("_1.tif")
        second_path = first_path.with_name(prefix + "_2.tif")
        if not second_path.is_file():
            raise ValueError(f"Missing paired image: {second_path.name}")
        first, second = load_gray(first_path), load_gray(second_path)
        baseline = fuse_images(first, second, "haar", 1, "signed")
        signed = fuse_images(first, second, args.wavelet, args.level, "signed")
        improved = fuse_images(first, second, args.wavelet, args.level, "magnitude")
        for name, result in (("baseline_haar_signed", baseline),
                             ("multiscale_signed", signed),
                             ("multiscale_magnitude", improved)):
            rows.append({"pair": prefix, "method": name, **metrics(first, second, result)})
        save(args.output_dir / (prefix + "_fused.png"), improved)
        if preview is None:
            panels = []
            for label, image in (("Source 1", first), ("Source 2", second),
                                 ("Original rule", baseline), ("Magnitude rule", improved)):
                tile = cv2.cvtColor(cv2.resize(image, (256, 256)), cv2.COLOR_GRAY2BGR)
                tile = cv2.copyMakeBorder(tile, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(245, 245, 245))
                cv2.putText(tile, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
                panels.append(tile)
            preview = np.hstack(panels)
    with (args.output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"pair_count": len(pairs), "wavelet": args.wavelet, "level": args.level, "methods": {}}
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        summary["methods"][method] = {
            metric: float(np.mean([row[metric] for row in group])) for metric in list(rows[0])[2:]
        }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save(args.output_dir / "comparison.png", preview)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
