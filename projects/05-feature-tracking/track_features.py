"""Compare SIFT, ORB, and Harris tracks on an ordered image sequence."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


METHODS = ("SIFT", "ORB", "HARRIS")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def read_gray(path):
    # imdecode supports Unicode paths on Windows.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def detector(method, profile):
    if method == "SIFT":
        threshold = 0.18 if profile == "baseline" else 0.04
        return cv2.SIFT_create(nfeatures=0 if profile == "baseline" else 2000,
                               contrastThreshold=threshold, edgeThreshold=10)
    if method == "ORB":
        return cv2.ORB_create(nfeatures=2000,
                              fastThreshold=25 if profile == "baseline" else 12)
    return cv2.ORB_create(nfeatures=2000)


def detect(gray, method, profile, extractor):
    if method != "HARRIS":
        return extractor.detectAndCompute(gray, None)
    if profile == "baseline":
        response = cv2.dilate(cv2.cornerHarris(gray, 2, 3, 0.04), None)
        positions = np.argwhere(response > 0.0005 * response.max())
        strengths = response[positions[:, 0], positions[:, 1]]
        positions = positions[np.argsort(strengths)[::-1][:3000]]
        points = [cv2.KeyPoint(float(x), float(y), 3) for y, x in positions]
    else:
        corners = cv2.goodFeaturesToTrack(
            gray, maxCorners=2000, qualityLevel=0.01, minDistance=6,
            blockSize=3, useHarrisDetector=True, k=0.04,
        )
        if corners is None:
            return [], None
        points = []
        for x, y in corners.reshape(-1, 2):
            x_int, y_int = int(round(x)), int(round(y))
            patch = gray[y_int - 15:y_int + 16, x_int - 15:x_int + 16]
            if patch.shape != (31, 31):
                continue
            moments = cv2.moments(patch)
            angle = np.degrees(np.arctan2(
                moments["m01"] - 15 * moments["m00"],
                moments["m10"] - 15 * moments["m00"],
            )) % 360
            points.append(cv2.KeyPoint(float(x), float(y), 31, float(angle)))
    if not points:
        return [], None
    # ORB can discard border points. Always retain its returned point order.
    return extractor.compute(gray, points)


def match_descriptors(previous, current, method, profile):
    if previous is None or current is None or len(previous) == 0 or len(current) == 0:
        return []
    norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
    if profile == "baseline":
        return sorted(cv2.BFMatcher(norm, crossCheck=True).match(previous, current),
                      key=lambda match: match.distance)
    if len(current) < 2:
        return []
    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(previous, current, k=2)
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(current, previous)}
    ratio = 0.75 if method == "SIFT" else 0.8
    return [first for pair in pairs if len(pair) == 2
            for first, second in [pair]
            if first.distance < ratio * second.distance
            and reverse.get(first.trainIdx) == first.queryIdx]


def geometric_inliers(previous_points, current_points, matches):
    if len(matches) < 8:
        return []
    source = np.float32([previous_points[m.queryIdx].pt for m in matches])
    target = np.float32([current_points[m.trainIdx].pt for m in matches])
    model, mask = cv2.findFundamentalMat(
        source, target, cv2.FM_RANSAC, 1.5, 0.995, 2000,
    )
    if model is None or mask is None or model.shape != (3, 3) or not np.isfinite(model).all():
        return []
    return [match for match, keep in zip(matches, mask.ravel()) if keep]


def propagate_tracks(previous_ids, previous_lengths, matches, count, next_id):
    ids = np.full(count, -1, dtype=np.int64)
    lengths = np.ones(count, dtype=np.int64)
    for match in matches:
        ids[match.trainIdx] = previous_ids[match.queryIdx]
        lengths[match.trainIdx] = previous_lengths[match.queryIdx] + 1
    new = np.flatnonzero(ids == -1)
    ids[new] = np.arange(next_id, next_id + len(new))
    return ids, lengths, next_id + len(new)


def benchmark(paths, method, profile, min_track_length):
    cv2.setRNGSeed(2026)
    extractor = detector(method, profile)
    previous_points, previous_descriptors = [], None
    previous_ids = previous_lengths = np.empty(0, dtype=np.int64)
    next_id = 0
    stable_ids = set()
    rows = []
    preview = None
    previous_image = None
    expected_shape = None
    for frame_index, path in enumerate(paths):
        started = perf_counter()
        image = read_gray(path)
        if expected_shape is None:
            expected_shape = image.shape
        if image.shape != expected_shape:
            raise ValueError(f"Frame dimensions differ at {path.name}")
        keypoints, descriptors = detect(image, method, profile, extractor)
        matches = match_descriptors(previous_descriptors, descriptors, method, profile)
        if profile == "improved":
            accepted = geometric_inliers(previous_points, keypoints, matches)
        else:
            accepted = matches
        ids, lengths, next_id = propagate_tracks(
            previous_ids, previous_lengths, accepted, len(keypoints), next_id,
        )
        stable_ids.update(int(i) for i in ids[lengths >= min_track_length])
        elapsed = perf_counter() - started
        # Diagnose baseline matches separately from the timed baseline algorithm.
        inliers = accepted if profile == "improved" else geometric_inliers(
            previous_points, keypoints, matches,
        )
        rows.append({
            "frame": path.name, "candidates": len(keypoints),
            "descriptor_matches": len(matches), "accepted_matches": len(accepted),
            "ransac_inliers": len(inliers),
            "active_stable_tracks": int(np.count_nonzero(lengths >= min_track_length)),
            "runtime_seconds": elapsed,
        })
        if frame_index == 1:
            preview = cv2.drawMatches(
                previous_image, previous_points, image, keypoints,
                sorted(accepted, key=lambda match: match.distance)[:60], None,
                matchColor=(60, 220, 60), singlePointColor=(80, 80, 80),
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
        previous_points, previous_descriptors = keypoints, descriptors
        previous_ids, previous_lengths = ids, lengths
        previous_image = image
    paired_rows = rows[1:]
    tested = sum(row["descriptor_matches"] for row in paired_rows)
    inlier_count = sum(row["ransac_inliers"] for row in paired_rows)
    summary = {
        "profile": profile, "method": method, "frames": len(paths),
        "mean_candidates": float(np.mean([row["candidates"] for row in rows])),
        "mean_accepted_matches": float(np.mean([row["accepted_matches"] for row in paired_rows]))
        if paired_rows else 0.0,
        "geometric_inlier_fraction": inlier_count / tested if tested else 0.0,
        "stable_tracks": len(stable_ids), "min_consecutive_frames": min_track_length,
        "mean_runtime_seconds": float(np.mean([row["runtime_seconds"] for row in rows])),
    }
    return summary, rows, preview


def save_preview(path, image, caption):
    width = min(1100, image.shape[1])
    height = round(image.shape[0] * width / image.shape[1])
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    panel = np.full((height + 45, width, 3), 245, dtype=np.uint8)
    panel[45:] = image
    cv2.putText(panel, caption, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 1,
                cv2.LINE_AA)
    encoded = cv2.imencode(".jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    encoded.tofile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/feature-tracking"))
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--min-track-length", type=int, default=5)
    parser.add_argument("--profile", choices=("baseline", "improved", "both"), default="both")
    args = parser.parse_args()
    if args.frames < 1 or args.min_track_length < 2:
        parser.error("--frames must be positive and --min-track-length must be at least two")
    if not args.input_dir.is_dir():
        parser.error(f"Input folder does not exist: {args.input_dir}")
    paths = sorted(path for path in args.input_dir.iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)[:args.frames]
    if not paths:
        parser.error("The input folder has no supported images")
    cv2.setNumThreads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries, per_frame = [], []
    profiles = ("baseline", "improved") if args.profile == "both" else (args.profile,)
    for profile in profiles:
        for method in METHODS:
            summary, rows, preview = benchmark(paths, method, profile, args.min_track_length)
            summaries.append(summary)
            per_frame.append({"method": method, "profile": profile, "frames": rows})
            print(json.dumps(summary))
            if preview is not None:
                save_preview(args.output_dir / f"{profile}-{method.lower()}-matches.jpg",
                             preview, f"{profile} {method} - first frame pair, best 60 accepted matches")
    output = {"opencv_version": cv2.__version__, "opencv_threads": 1,
              "sequence_order": [path.name for path in paths],
              "summary": summaries, "per_frame": per_frame}
    (args.output_dir / "metrics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
