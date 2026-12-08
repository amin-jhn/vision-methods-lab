# Restoring the Da Vinci image pieces

The original notebook restores four damaged quadrants using impulse filtering, an ideal circular Fourier low-pass mask, Laplacian reconstruction, and a Lab color correction. The revised pipeline exposes the inputs and output directory through a command line and writes a direct comparison with the original operations.

## Review and implementation

The first quadrant contains dense black and white impulse corruption. A fixed 15-pixel median window removes that corruption but also smooths facial and background detail. The revised method grows the median window from 3 to 15 only while an extreme pixel has no plausible local replacement. A small final median and non-local means filter handle remaining isolated artifacts. The output uses grayscale consistently with the original assembled painting.

The second quadrant contains periodic interference. The original ideal frequency mask cuts the spectrum abruptly at radius 55 and takes the absolute inverse transform. The revised mask rolls off with a cosine from radius 44 to 55, uses the real inverse FFT, and applies 0.5th–99.5th percentile contrast scaling. Frequency cutoff remains configurable because the supplied image provides no clean target for parameter selection. An automatic notch experiment left visible interference and was discarded during visual review.

The pyramid reconstruction uses the original notebook's subtraction of 100 at every level, including the coarsest residual image. The encoding metadata is unavailable, so these defaults preserve the baseline reconstruction brightness. Detail and residual offsets are exposed independently through `--detail-offset` and `--residual-offset` for inputs with known metadata. Floating-point reconstruction preserves the signed coefficients until final output conversion.

The fourth quadrant retains the course Lab correction of +30 in the a channel. A small median filter, bilateral smoothing, and mild luminance CLAHE improve local visibility. The severe channel corruption makes the original colors uncertain, so the delivered result is grayscale.

All input reads support Unicode paths. Missing or undecodable files stop with an error. Images remain floating point throughout the inverse pyramid until the final clipping and conversion. Assembly uses the original tile geometry, with small dimension differences resized to the first tile.

## Measured results

A synthetic impulse test uses the existing course reconstruction `Project1/Q1/3.png` as an explicit reference image. It resizes that image to 384 × 384, injects salt-and-pepper noise at density 0.35 using NumPy seed 42, and compares the original and revised impulse filters. This target is an earlier derived image, and the test measures filtering under known synthetic corruption.

| Method | PSNR in dB |
| --- | ---: |
| Corrupted image | 9.8901 |
| Original 15-pixel median and bilateral | 24.2282 |
| Adaptive impulse filtering | 29.7707 |

The revised method gained 5.54 dB on this one controlled test. This result applies to the stated corruption and reference image. Accuracy for the entire damaged painting remains unmeasured.

![Original notebook operations and revised restoration](results/comparison.jpg)

The actual four-piece run has no pristine reference. The comparison shows sharper retained detail in the first quadrant and readable restoration of the periodic-noise quadrant. The default pyramid reconstruction matches the baseline brightness. Contrast enhancement in the fourth quadrant also makes some residual artifacts more visible. The stored [summary](results/summary.json) records the explicit encoding assumptions, clipping fractions, and mean intensities as descriptive diagnostics. Perceptual quality across the whole painting remains a visual assessment.

## Reproduce

From the repository root after installing the common dependencies, point the script at the course folder containing the damaged files or its immediate parent.

```sh
python projects/01-image-restoration/restore.py --input-dir "path/to/Project1/Q1" --output-dir outputs/restoration
python projects/01-image-restoration/check_restoration.py --reference "path/to/Project1/Q1/3.png" --output outputs/restoration/synthetic-check.json
```

The first command produces restored pieces, the full assembly, a comparison preview, and a JSON summary. The full assembly is generated locally. The repository retains the compact preview and metrics.

The reconstruction check verifies that explicit detail and residual encoding offsets decode a synthetic constant pyramid correctly, and that an odd-sized constant image survives Fourier filtering. The real input run and the synthetic benchmark were executed with OpenCV 5.1.0 and NumPy 2.5.5.
