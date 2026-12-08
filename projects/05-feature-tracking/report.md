# Stable Features Across a Driving Sequence

## Objective

Compare SIFT, ORB, and Harris corner features on the supplied KITTI image sequence. A stable landmark must survive at least five consecutive frames. The revised pipeline keeps the three methods comparable while rejecting descriptor matches that conflict with image geometry.

## Review of the submitted notebook

The notebook detects SIFT points with a contrast threshold of 0.18, ORB points with a FAST threshold of 25, and Harris points by thresholding a dilated response map. It then uses mutual nearest descriptor matches through a brute-force matcher with cross checking. Every resulting match propagates an identity into the next frame.

The Harris approach can choose many neighboring pixels from the same corner. Its three-pixel keypoint scale also poorly represents the patch used by the ORB descriptor. The SIFT threshold discards weak features that can still be useful in road imagery. Descriptor proximity alone does not establish a correspondence, especially around repeated windows, road markings, and vegetation. A mistaken match can persist as a long track and inflate the apparent landmark count.

The original program loads the sequence into memory and embeds plotting and tracking in one notebook cell. The revised command processes images one at a time, validates decoding and dimensions, supports Unicode paths, and exports reusable measurements.

## Revised methods

| Component | Original baseline | Revised setting |
| --- | --- | --- |
| SIFT detection | Contrast 0.18, edge threshold 10, unrestricted feature count | Contrast 0.04, edge threshold 10, target 2,000 features |
| ORB detection | 2,000 features, FAST 25 | 2,000 features, FAST 12 |
| Harris detection | Dilated response above 0.0005 of the maximum, strongest 3,000 pixels | Harris corner selection through `goodFeaturesToTrack`, at most 2,000 corners, quality 0.01, six-pixel spacing, block size 3, k 0.04 |
| Harris descriptors | ORB on keypoints with size 3 | ORB on keypoints with size 31, intensity-centroid patch orientation |
| Descriptor distance | L2 for SIFT, Hamming for ORB and Harris | Same distances |
| Descriptor acceptance | Mutual nearest neighbors | Mutual nearest neighbors plus nearest/second-nearest distance ratio below 0.75 for SIFT and 0.80 for ORB/Harris |
| Geometric filtering | None | Fundamental-matrix RANSAC, 1.5-pixel threshold, confidence 0.995, at most 2,000 iterations |

Geometric filtering requires at least eight descriptor matches. If it cannot estimate a finite 3-by-3 fundamental matrix, the pair starts new tracks. The current frame's ORB descriptor output determines the point order because descriptor computation may remove points near the border.

Each accepted one-to-one match inherits the previous point's identity and increments its consecutive length. An unmatched detection starts a new identity with length one. A feature that disappears cannot recover its old identity later. The recorded stable-track count is the number of unique identities that reached length five at any point in the measured sequence.

## Reproduce the experiment

Run the following from the repository root with the dependencies installed. Supply the original ordered KITTI images in `data/kitti`.

```sh
python projects/05-feature-tracking/track_features.py --input-dir data/kitti --output-dir outputs/feature-tracking --frames 20
python projects/05-feature-tracking/verify_tracking.py
```

The default run evaluates both profiles and writes `metrics.json`, `summary.csv`, and match previews. Use `--profile improved` for the revised pipeline alone. `--frames` sets the maximum number of lexically sorted input images. Zero-padded KITTI filenames preserve their temporal order. `--min-track-length` defaults to five.

## Measurements

The recorded run uses OpenCV 5.1.0 and the first 20 supplied images at their original resolution, a fixed OpenCV random seed of 2026, and one OpenCV thread. A frame's runtime includes decoding, extraction, descriptor matching, geometric filtering when enabled, and identity propagation. It excludes drawing, writing results, and the extra RANSAC diagnostic applied to baseline matches. A single timing run describes this machine and image subset.

The geometric inlier fraction is the number of matches accepted by the fitted fundamental matrix divided by the number proposed by the descriptor matcher across frame pairs. It is a consistency diagnostic. Ground-truth feature identities and camera poses were unavailable for this comparison.

| Method | Profile | Mean candidates | Accepted per pair | Geometric inlier fraction | Stable identities | Seconds per frame |
| --- | --- | --- | --- | --- | --- | --- |
| SIFT | baseline | 464.5 | 280.3 | 0.811 | 495 | 0.2642 |
| ORB | baseline | 2000.0 | 1200.4 | 0.757 | 1996 | 0.4256 |
| HARRIS | baseline | 2703.1 | 1243.2 | 0.952 | 1535 | 0.3039 |
| SIFT | improved | 2000.2 | 843.1 | 0.945 | 1288 | 0.6189 |
| ORB | improved | 2000.0 | 739.7 | 0.812 | 849 | 0.1041 |
| HARRIS | improved | 446.3 | 210.1 | 0.881 | 349 | 0.0416 |

The full per-frame measurements are in [metrics.json](results/metrics.json), with an exported [summary table](results/summary.csv).

The revised SIFT setting produces more features and more tracks that reach five frames. Its descriptor proposals have a larger geometric consensus, from 0.811 to 0.945, and the added feature density increases runtime. OpenCV may return tied SIFT responses at the requested feature limit, explaining the measured mean of 2,000.25.

ORB retains the same feature budget and lowers the number of accepted correspondences through ambiguity and geometry filtering. The measured runtime falls from 0.4256 to 0.1041 seconds per frame, while the geometric consensus of the descriptor proposals rises from 0.757 to 0.812. Its smaller stable-track count reflects the stricter acceptance criteria. These observations do not establish correspondence precision against ground truth.

Harris produces 446 spatially separated descriptor-bearing points on average, compared with 2,703 in the original implementation. Runtime falls from 0.3039 to 0.0416 seconds per frame. The baseline's unusually high geometric consensus can include adjacent pixels around the same corner. Spatial suppression changes the point distribution, so its lower revised consensus fraction cannot be interpreted as a drop in ground-truth accuracy. The smaller, separated point set reduces redundant work and makes the remaining tracks easier to inspect.

![Revised SIFT correspondences across the first frame pair](results/improved-sift-matches.jpg)

![Revised ORB correspondences across the first frame pair](results/improved-orb-matches.jpg)

![Revised Harris correspondences across the first frame pair](results/improved-harris-matches.jpg)

## Checks and limitations

The six regression checks exercise featureless images, absent and single descriptors, five consecutive observations, a missing frame that resets identity, a one-frame sequence, and synthetic stereo correspondences with ten injected errors. On the synthetic case, RANSAC retained all 40 valid correspondences and rejected all ten injected errors. The benchmark also exercises all three extractors on real frames.

Fundamental-matrix RANSAC assumes a predominantly rigid scene. Moving vehicles, near-planar views, weak texture, and an insufficient number of matches can reduce or mislead the estimated consensus. This pipeline does not perform bundle adjustment, loop closure, feature re-identification, or 3D reconstruction. The matching thresholds are documented defaults and have not been independently tuned on a labeled test set. Absolute feature correspondence accuracy requires labeled tracks or camera geometry.
