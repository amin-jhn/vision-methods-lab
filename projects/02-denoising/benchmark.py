"""Compare denoisers on a duplicate-free, deterministic held-out image split."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_domain(folder, size=256):
    """Use decoded image content to keep duplicate files in the same split."""
    images = []
    seen = {}
    duplicates = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            continue
        raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise ValueError(f"Unreadable image: {path}")
        digest = hashlib.sha256(raw.tobytes() + str(raw.shape).encode()).hexdigest()
        if digest in seen:
            duplicates.append({"file": path.name, "duplicate_of": seen[digest]})
            continue
        seen[digest] = path.name
        image = cv2.resize(raw, (size, size), interpolation=cv2.INTER_AREA)
        images.append((path.name, image))
    if len(images) < 8:
        raise ValueError(f"Need at least eight distinct images in {folder}.")
    return images, duplicates


def split_images(images, seed):
    order = np.random.default_rng(seed).permutation(len(images))
    test_count = max(2, round(len(images) * 0.2))
    val_count = max(2, round(len(images) * 0.15))
    return {
        "test": [images[i] for i in order[:test_count]],
        "validation": [images[i] for i in order[test_count:test_count + val_count]],
        "train": [images[i] for i in order[test_count + val_count:]],
    }


def corrupt(image, domain, rng):
    """Match the notebook's mixed noise in float before saturation to uint8."""
    values = image.astype(np.float32)
    if domain == "Agricultural":
        values += values * rng.normal(0, 0.2, values.shape)
    elif domain == "RS":
        values = rng.poisson(values).astype(np.float32)
    else:
        raise ValueError(f"Unknown domain {domain}")
    values += rng.normal(0, 30, values.shape)
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)


def stable_noise(image, name, domain, seed):
    digest = hashlib.sha256(f"{domain}/{name}/{seed}".encode()).digest()
    return corrupt(image, domain, np.random.default_rng(int.from_bytes(digest[:8], "little")))


def scores(clean, prediction):
    return {
        "psnr_db": float(peak_signal_noise_ratio(clean, prediction, data_range=255)),
        "ssim": float(structural_similarity(clean, prediction, data_range=255)),
    }


def methods(domain):
    kernel = 3 if domain == "Agricultural" else 5
    diameter = 8 if domain == "Agricultural" else 7
    return {
        "noisy": lambda image: image,
        "original_mean": lambda image: cv2.blur(image, (kernel, kernel)),
        "original_median": lambda image: cv2.medianBlur(image, 5),
        "original_gaussian": lambda image: cv2.GaussianBlur(image, (5 if domain == "Agricultural" else 7,) * 2, 0),
        "original_bilateral": lambda image: cv2.bilateralFilter(image, diameter, 75, 75),
        "original_hybrid": lambda image: cv2.medianBlur(cv2.bilateralFilter(image, diameter, 50, 50), 3 if domain == "Agricultural" else 5),
        **{
            f"nlm_h{strength}": lambda image, h=strength: cv2.fastNlMeansDenoising(image, None, h, 7, 21)
            for strength in (12, 18, 24, 30, 36)
        },
        **{
            f"bilateral_c{color}": lambda image, c=color: cv2.bilateralFilter(image, 7, c, 50)
            for color in (30, 45, 60, 90)
        },
        **{
            f"gaussian_k{size}": lambda image, k=size: cv2.GaussianBlur(image, (k, k), 0)
            for size in (3, 5, 7)
        },
    }


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["method"], []).append(row)
    return {
        method: {
            key: float(np.mean([item[key] for item in group]))
            for key in ("psnr_db", "ssim", "seconds")
        }
        for method, group in groups.items()
    }


def run_domain(folder, domain, seed, output):
    images, duplicates = load_domain(folder)
    splits = split_images(images, seed)
    denoisers = methods(domain)
    validation = {}
    for name, denoiser in denoisers.items():
        if name != "noisy":
            validation[name] = float(np.mean([
                scores(image, denoiser(stable_noise(image, file, domain, seed)))["psnr_db"]
                for file, image in splits["validation"]
            ]))
    chosen = max(validation, key=validation.get)
    nlm_choice = max((name for name in validation if name.startswith("nlm_")), key=validation.get)
    evaluate = list(denoisers)
    rows = []
    first_preview = None
    for file, image in splits["test"]:
        noisy = stable_noise(image, file, domain, seed)
        previews = {"clean": image}
        for name in evaluate:
            start = time.perf_counter()
            predicted = denoisers[name](noisy)
            elapsed = time.perf_counter() - start
            rows.append({"file": file, "method": name, **scores(image, predicted), "seconds": elapsed})
            previews[name] = predicted
        if first_preview is None:
            first_preview = previews
    # Store only one compact comparison panel, keeping all raw inputs external.
    labels = ["clean", "noisy", chosen, nlm_choice]
    tiles = []
    for label in labels:
        tile = cv2.cvtColor(first_preview[label], cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tile, (0, 0), (255, 25), (255, 255, 255), -1)
        cv2.putText(tile, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1)
        tiles.append(tile)
    encoded, buffer = cv2.imencode(".jpg", np.hstack(tiles))
    if not encoded:
        raise OSError("Could not encode denoising preview.")
    (output / f"{domain.lower()}-comparison.jpg").write_bytes(buffer.tobytes())
    return {
        "size": [256, 256], "seed": seed, "unique_images": len(images),
        "duplicates_removed": duplicates,
        "splits": {key: [item[0] for item in value] for key, value in splits.items()},
        "validation_psnr": validation, "selected_method": chosen, "nlm_validation_selected": nlm_choice,
        "test_summary": summarize(rows), "test_per_image": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Q2 directory containing Agricultural and RS")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/denoising"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    result = {domain: run_domain(args.input_dir / domain, domain, args.seed, args.output_dir)
              for domain in ("Agricultural", "RS")}
    result["environment"] = {"opencv": cv2.__version__, "numpy": np.__version__}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for domain in ("Agricultural", "RS"):
        print(domain, json.dumps(result[domain]["test_summary"], indent=2))


if __name__ == "__main__":
    main()
