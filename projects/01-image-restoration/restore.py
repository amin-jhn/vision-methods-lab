"""Restore the four damaged Da Vinci image pieces and assemble the result."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load(path, gray=False):
    flags = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def save(path, image):
    success, data = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"Cannot encode output: {path}")
    data.tofile(path)


def impulse_filter(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    repaired = gray.copy()
    pending = (gray < 12) | (gray > 243)
    for window in (3, 5, 7, 9, 11, 15):
        median = cv2.medianBlur(gray, window)
        valid = pending & (median > 12) & (median < 243)
        repaired[valid] = median[valid]
        pending[valid] = False
    repaired[pending] = median[pending]
    return cv2.fastNlMeansDenoising(cv2.medianBlur(repaired, 3), None, 6, 7, 21)


def periodic_filter(image, cutoff=55):
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    height, width = image.shape
    yy, xx = np.ogrid[:height, :width]
    distance = np.hypot(yy - height // 2, xx - width // 2)
    inner = cutoff * 0.8
    phase = np.clip((distance - inner) / (cutoff - inner), 0, 1)
    mask = 0.5 * (1 + np.cos(np.pi * phase))
    output = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
    lower, upper = np.percentile(output, (0.5, 99.5))
    if upper > lower:
        output = (output - lower) * (255 / (upper - lower))
    return np.rint(output).clip(0, 255).astype(np.uint8)


def reconstruct(layers, detail_offset=100, residual_offset=100):
    # These defaults reproduce the course notebook's encoding assumption.
    # Explicit offsets support material with known encoding metadata.
    output = layers[-1].astype(np.float32) - residual_offset
    for layer in reversed(layers[:-1]):
        output = cv2.pyrUp(output, dstsize=(layer.shape[1], layer.shape[0]))
        output += layer.astype(np.float32) - detail_offset
    return np.rint(output).clip(0, 255).astype(np.uint8)


def color_balance(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    # Use the same cast correction as the course baseline, then reduce
    # isolated artifacts and enhance local luminance contrast gently.
    lab[..., 1] = cv2.add(lab[..., 1], 30)
    gray = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(cv2.medianBlur(gray, 3), 7, 30, 30)
    return cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8)).apply(denoised)


def assemble(pieces):
    height, width = pieces[0].shape[:2]
    tiles = []
    for image in pieces:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        tiles.append(image)
    return np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/restoration"))
    parser.add_argument("--detail-offset", "--pyramid-offset", default=100, type=float,
                        help="Offset subtracted from each detail layer. Course default is 100.")
    parser.add_argument("--residual-offset", default=100, type=float,
                        help="Offset subtracted from the coarsest residual. Course default is 100.")
    parser.add_argument("--frequency-cutoff", default=55, type=float)
    args = parser.parse_args()
    if not np.isfinite(args.frequency_cutoff) or args.frequency_cutoff <= 0:
        parser.error("--frequency-cutoff must be positive.")
    if not np.isfinite(args.detail_offset) or not np.isfinite(args.residual_offset):
        parser.error("Pyramid encoding offsets must be finite.")
    source = args.input_dir
    if not (source / "processed_img_part_1.jpg").is_file():
        source = source / "Q1"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    part1 = load(source / "processed_img_part_1.jpg")
    part2 = load(source / "processed_img_part_2.jpg", gray=True)
    layers = [load(source / f"processed_img_part_3_Level_{level}.jpg", gray=True) for level in range(5)]
    part4 = load(source / "processed_img_part_4.jpg")
    first = impulse_filter(part1)
    second = periodic_filter(part2, args.frequency_cutoff)
    third = reconstruct(layers, args.detail_offset, args.residual_offset)
    fourth = color_balance(part4)
    restored = [first, second, third, fourth]
    for index, piece in enumerate(restored, 1):
        save(args.output_dir / f"piece-{index}.png", piece)
    save(args.output_dir / "restored.png", assemble(restored))
    # Reproduce the original operations for a direct, reproducible comparison.
    gray1 = cv2.cvtColor(part1, cv2.COLOR_BGR2GRAY)
    baseline1 = cv2.bilateralFilter(cv2.medianBlur(gray1, 15), 9, 75, 75)
    spectrum = np.fft.fftshift(np.fft.fft2(part2))
    mask = np.zeros(part2.shape, np.uint8)
    cv2.circle(mask, (part2.shape[1] // 2, part2.shape[0] // 2), 55, 1, -1)
    filtered = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * mask)))
    baseline2 = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    baseline3 = reconstruct(layers, 100, 100)
    lab = cv2.cvtColor(part4, cv2.COLOR_BGR2LAB)
    lab[..., 1] = cv2.add(lab[..., 1], 30)
    corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    baseline4 = cv2.cvtColor(cv2.bilateralFilter(corrected, 9, 75, 75), cv2.COLOR_BGR2GRAY)
    baseline = [baseline1, baseline2, baseline3, baseline4]
    original = assemble(baseline)
    improved = assemble(restored)
    preview = np.hstack((cv2.resize(original, (480, 718)), cv2.resize(improved, (480, 718))))
    preview = cv2.copyMakeBorder(preview, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(245, 245, 245))
    for label, x in (("Original notebook operations", 10), ("Revised restoration", 490)):
        cv2.putText(preview, label, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
    save(args.output_dir / "comparison.jpg", preview)
    def description(image):
        return {"mean": float(image.mean()), "black_pixel_fraction": float(np.mean(image == 0)),
                "white_pixel_fraction": float(np.mean(image == 255))}
    summary = {
        "pyramid_detail_offset": args.detail_offset,
        "pyramid_residual_offset": args.residual_offset,
        "pyramid_encoding_metadata_available": False,
        "frequency_cutoff": args.frequency_cutoff,
        "pyramid_baseline": description(baseline3),
        "pyramid_revised": description(third),
        "part2_baseline": description(baseline2),
        "part2_revised": description(second),
        "ground_truth_available": False,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
