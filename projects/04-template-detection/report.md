# Rotation and Scale Aware Template Detection

The project locates copies of a small character template in a crowded scene. The supplied scene is 2560 by 1600 pixels and the template is 80 by 89 pixels. This implementation keeps the original eight-angle, two-scale search and adds correct geometry and a faster proposal-and-refinement search.

## Review of the original implementation

The first notebook rotated every template into the original 80 by 89 canvas, clipping rotated or enlarged content. It then drew boxes using the nominal scale even though the actual correlation template had the original dimensions. Its suppression selected the box with the greatest bottom coordinate, with no confidence ranking. Each correlation value above 0.4 became a candidate, creating many adjacent duplicates. The second notebook expanded the affine canvas but continued to compare the padded corners as image content.

## Changes

The new affine transform expands the canvas to contain the complete rotated template. It carries a validity mask, with support for RGBA input, so introduced corners contribute no evidence to the match. Premultiplied intensity and mask interpolation prevent dark borders from contaminating the rotated content. Exact right-angle dimensions avoid floating-point rounding that would add a spurious pixel.

Matching uses a weighted zero-mean normalized correlation. Local weighted sums and squared sums normalize each candidate region, while all padded pixels receive zero weight. Local maxima reduce duplicate proposals before confidence-ranked suppression with intersection-over-union 0.3. Boxes always use the dimensions actually correlated. Constant templates raise a clear error.

The faster method searches at half resolution, retains up to 20 local peaks per angle/scale above half the final threshold, and refines each proposal in a small full-resolution window. The final score threshold remains 0.55 for both corrected methods. Coarse filtering can miss difficult objects, so the complete full-resolution comparison remains available.

Image loading and saving use byte-based OpenCV decoding/encoding to support the original Persian directory name on Windows.

## Measured results on the supplied scene

| Search | Seconds | Detections |
| --- | ---: | ---: |
| Original clipped-template notebook baseline | 4.106 | 5 |
| Corrected full-resolution masked search | 8.687 | 5 |
| Half-resolution proposals with full-resolution refinement | 2.508 | 5 |

The fast method was 3.46 times faster than corrected exhaustive search and 1.64 times faster than the original first-cell search in this run. All 5 final boxes matched the corrected exhaustive search exactly, with 0 full-only and 0 fast-only boxes. The larger and rotated copies have boxes that cover their transformed canvas, correcting the baseline geometry.

These are single-run search timings under OpenCV 5.1.0, with one OpenCV thread. Image decoding and file writing are excluded from all three timings. Other workloads on the machine can affect the measurements. The original baseline uses its own 0.4 threshold and geometric clipping, so its detection count alone is insufficient to compare localization quality.

The output [metrics JSON](results/metrics.json) records every coordinate, scale, angle, score, and timing. The [full search preview](results/full_resolution.jpg) and [fast search preview](results/coarse_to_fine.jpg) show the five detections. No annotated ground-truth boxes were supplied. Exact agreement between the corrected searches measures consistency, and does not establish precision, recall, or coordinate MSE against ground truth.

![Fast detection preview](results/coarse_to_fine.jpg)

## Validation and use

Six focused regression tests cover expanded rotation geometry, exact right-angle dimensions, exclusion of padded pixels, known-location recovery by full and coarse searches, confidence-based suppression, and the constant-template error. Both search modes recovered the exact top-left coordinates of the synthetic rotated and enlarged insertion.

Run from the repository root after installing the core requirements.

```sh
python projects/04-template-detection/detect.py --scene data/waldo/waldo.png --template data/waldo/template.png --output-dir outputs/template-detection
python -m unittest discover -s projects/04-template-detection -p "test_*.py" -v
```

The default search covers angles 0 through 315 degrees in 45 degree steps and scales 1.0 and 1.5. Pass `--angles`, `--scales`, and `--threshold` to change this grid. The committed previews are reduced to 1,280 pixels wide and the original source images remain external.

## Learned detector extension

The provided notebooks contain template matching and no trained detector or annotated training set. A learned detector would require labeled or synthetic training instances, separate held-out scenes, and a comparison that includes model loading or amortizes it explicitly. Fine-tuning a small detector on varied backgrounds, scales, rotations, and occlusions is a plausible extension. No learned-model accuracy or speed claim is made from the supplied single-scene experiment.
