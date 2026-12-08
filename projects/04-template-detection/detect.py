"""Locate rotated and scaled templates with masked normalized correlation."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


@dataclass
class Detection:
    x: int
    y: int
    width: int
    height: int
    score: float
    angle: float
    scale: float


def transform_template(template, angle, scale):
    """Expand the output canvas and carry an alpha/validity mask with the image."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Template scale must be finite and positive.")
    height, width = template.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    output_width = max(1, int(np.ceil(abs(matrix[0, 0]) * width + abs(matrix[0, 1]) * height - 1e-9)))
    output_height = max(1, int(np.ceil(abs(matrix[0, 1]) * width + abs(matrix[0, 0]) * height - 1e-9)))
    matrix[:, 2] += ((output_width - width) / 2, (output_height - height) / 2)
    gray = cv2.cvtColor(template[:, :, :3], cv2.COLOR_BGR2GRAY)
    alpha = template[:, :, 3].astype(np.float32) / 255 if template.shape[2] == 4 else np.ones(gray.shape, np.float32)
    mask = cv2.warpAffine(alpha, matrix, (output_width, output_height))
    premultiplied = cv2.warpAffine(gray.astype(np.float32) * alpha, matrix, (output_width, output_height))
    transformed = np.divide(premultiplied, mask, out=np.zeros_like(mask), where=mask > 1e-6)
    return transformed, mask


def weighted_correlation(scene, template, mask):
    """Normalized, zero-mean correlation over valid template pixels only."""
    scene = scene.astype(np.float32)
    template = template.astype(np.float32)
    mask = mask.astype(np.float32)
    mass = float(mask.sum())
    if mass < 2:
        raise ValueError("Template must contain at least two valid pixels.")
    centered = (template - float((template * mask).sum()) / mass) * mask
    template_energy = float(((template - float((template * mask).sum()) / mass) ** 2 * mask).sum())
    if template_energy <= 1e-5:
        raise ValueError("Constant templates cannot be matched with normalized correlation.")
    numerator = cv2.matchTemplate(scene, centered, cv2.TM_CCORR)
    total = cv2.matchTemplate(scene, mask, cv2.TM_CCORR)
    squared = cv2.matchTemplate(scene * scene, mask, cv2.TM_CCORR)
    scene_energy = np.maximum(squared - total * total / mass, 0)
    denominator = np.sqrt(template_energy * scene_energy)
    response = np.divide(numerator, denominator, out=np.full_like(numerator, -1), where=denominator > 1e-5)
    return np.clip(response, -1, 1)


def peak_locations(response, threshold, limit):
    maxima = cv2.dilate(response, np.ones((5, 5), np.uint8))
    rows, cols = np.where((response >= threshold) & (response == maxima))
    if not len(rows):
        return []
    scores = response[rows, cols]
    order = np.argsort(-scores, kind="stable")[:limit]
    return [(int(cols[i]), int(rows[i]), float(scores[i])) for i in order]


def suppress_overlaps(detections, iou_threshold=0.3):
    """Greedy NMS ranks by confidence and computes symmetric box IoU."""
    kept = []
    for candidate in sorted(detections, key=lambda item: item.score, reverse=True):
        retain = True
        for selected in kept:
            width = max(0, min(candidate.x + candidate.width, selected.x + selected.width) - max(candidate.x, selected.x))
            height = max(0, min(candidate.y + candidate.height, selected.y + selected.height) - max(candidate.y, selected.y))
            intersection = width * height
            union = candidate.width * candidate.height + selected.width * selected.height - intersection
            if intersection / union > iou_threshold:
                retain = False
                break
        if retain:
            kept.append(candidate)
    return kept


def search(scene, template, angles, scales, threshold=0.55, downsample=0.5, max_peaks=20):
    if not 0 < downsample <= 1:
        raise ValueError("The search downsample must be in (0, 1].")
    if not 0 < threshold <= 1 or max_peaks < 1:
        raise ValueError("The threshold must be in (0, 1] and max-peaks must be positive.")
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    coarse = cv2.resize(gray, None, fx=downsample, fy=downsample, interpolation=cv2.INTER_AREA)
    detections = []
    for angle in angles:
        for scale in scales:
            full_template, full_mask = transform_template(template, angle, scale)
            height, width = full_template.shape
            if height > gray.shape[0] or width > gray.shape[1]:
                continue
            coarse_template = cv2.resize(full_template, None, fx=downsample, fy=downsample, interpolation=cv2.INTER_AREA)
            coarse_mask = cv2.resize(full_mask, (coarse_template.shape[1], coarse_template.shape[0]), interpolation=cv2.INTER_AREA)
            if min(coarse_template.shape) < 2 or coarse_template.shape[0] > coarse.shape[0] or coarse_template.shape[1] > coarse.shape[1]:
                continue
            response = weighted_correlation(coarse, coarse_template, coarse_mask)
            proposal_threshold = threshold if downsample == 1 else max(0.1, threshold * 0.5)
            for x, y, score in peak_locations(response, proposal_threshold, max_peaks):
                if downsample < 1:
                    expected_x, expected_y = round(x / downsample), round(y / downsample)
                    radius = int(np.ceil(3 / downsample))
                    left, top = max(0, expected_x - radius), max(0, expected_y - radius)
                    right = min(gray.shape[1], expected_x + width + radius)
                    bottom = min(gray.shape[0], expected_y + height + radius)
                    refined = weighted_correlation(gray[top:bottom, left:right], full_template, full_mask)
                    _, score, _, (dx, dy) = cv2.minMaxLoc(refined)
                    x, y = left + dx, top + dy
                if score >= threshold:
                    detections.append(Detection(x, y, width, height, float(score), angle, scale))
    return suppress_overlaps(detections)


def original_search(scene, template):
    """Reproduce the original first notebook cell for a controlled comparison."""
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template[:, :, :3], cv2.COLOR_BGR2GRAY)
    height, width = template_gray.shape
    boxes = []
    for angle in range(0, 360, 45):
        for scale in (1.0, 1.5):
            matrix = cv2.getRotationMatrix2D((width // 2, height // 2), angle, scale)
            transformed = cv2.warpAffine(template_gray, matrix, (width, height))
            response = cv2.matchTemplate(gray, transformed, cv2.TM_CCOEFF_NORMED)
            rows, cols = np.where(response >= 0.4)
            boxes.extend((int(x), int(y), int(x + width * scale), int(y + height * scale)) for x, y in zip(cols, rows))
    if not boxes:
        return []
    values = np.asarray(boxes)
    x1, y1, x2, y2 = values.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    indices = np.argsort(y2)
    kept = []
    while indices.size:
        chosen = indices[-1]
        kept.append(values[chosen].tolist())
        rest = indices[:-1]
        width = np.maximum(0, np.minimum(x2[chosen], x2[rest]) - np.maximum(x1[chosen], x1[rest]) + 1)
        height = np.maximum(0, np.minimum(y2[chosen], y2[rest]) - np.maximum(y1[chosen], y1[rest]) + 1)
        indices = rest[width * height / areas[rest] <= 0.3]
    return kept


def compare(scene, template, angles, scales, threshold):
    metrics = {"image_size": [int(scene.shape[1]), int(scene.shape[0])], "threshold": threshold,
               "angles": angles, "scales": scales, "max_peaks_per_transform": 20,
               "opencv_version": cv2.__version__, "numpy_version": np.__version__,
               "timing_scope": "search only, excluding decode and output writing; one run per algorithm"}
    started = perf_counter()
    baseline = original_search(scene, template)
    metrics["original"] = {"seconds": perf_counter() - started, "count": len(baseline), "boxes": baseline}
    outputs = {}
    for name, downsample in (("full_resolution", 1.0), ("coarse_to_fine", 0.5)):
        started = perf_counter()
        found = search(scene, template, angles, scales, threshold, downsample)
        metrics[name] = {"seconds": perf_counter() - started, "count": len(found), "detections": [asdict(item) for item in found]}
        outputs[name] = found
    full_boxes = {(item.x, item.y, item.width, item.height) for item in outputs["full_resolution"]}
    fast_boxes = {(item.x, item.y, item.width, item.height) for item in outputs["coarse_to_fine"]}
    metrics["agreement"] = {"identical_boxes": len(full_boxes & fast_boxes),
                            "full_only": len(full_boxes - fast_boxes),
                            "fast_only": len(fast_boxes - full_boxes)}
    return metrics, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/template-detection"))
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--scales", nargs="+", type=float, default=[1.0, 1.5])
    parser.add_argument("--angles", nargs="+", type=float, default=list(range(0, 360, 45)))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        scene = cv2.imdecode(np.frombuffer(args.scene.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        template = cv2.imdecode(np.frombuffer(args.template.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    except OSError as error:
        parser.error(str(error))
    if scene is None or template is None:
        parser.error("The scene and template must be readable images.")
    if template.ndim != 3 or template.shape[2] not in (3, 4):
        parser.error("The template must be RGB or RGBA.")
    metrics, outputs = compare(scene, template, args.angles, args.scales, args.threshold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for name, detections in outputs.items():
        annotated = scene.copy()
        for item in detections:
            cv2.rectangle(annotated, (item.x, item.y), (item.x + item.width, item.y + item.height), (0, 0, 255), 3)
            cv2.putText(annotated, f"{item.score:.2f}", (item.x, max(14, item.y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        ratio = min(1, 1280 / annotated.shape[1])
        preview = cv2.resize(annotated, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        encoded, buffer = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 83])
        if not encoded:
            raise OSError("Could not save detection preview.")
        (args.output_dir / f"{name}.jpg").write_bytes(buffer.tobytes())
    print(json.dumps({key: {k: v for k, v in val.items() if k in ("seconds", "count")} for key, val in metrics.items() if isinstance(val, dict)}, indent=2))


if __name__ == "__main__":
    main()
