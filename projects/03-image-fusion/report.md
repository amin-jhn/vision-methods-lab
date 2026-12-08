# Wavelet image fusion

This project combines eight aligned pairs of grayscale course images using a wavelet decomposition. The revised implementation preserves detail-coefficient polarity, compares the original rule directly with the revised rule, and records per-pair results.

## Review and implementation

The notebook averages the low-frequency coefficients, then combines each pair of detail coefficients with `maximum(a, b)`. A strong negative coefficient can therefore be discarded in favor of a weak coefficient near zero. The revised rule selects whichever coefficient has the larger absolute magnitude and retains that coefficient's sign. This addresses the polarity dependence of the original selection.

The default wavelet is db2 with one level of decomposition. The script also runs the original one-level Haar rule and the signed rule with the selected wavelet. This comparison helps distinguish the wavelet change from the coefficient-selection change. Low-frequency coefficients remain equally weighted. The wavelet and level are configurable, with validation against the image dimensions.

The script requires matching input shapes and crops inverse-transform boundary padding back to the original dimensions. It stops on missing partners or unreadable files. Source images receive neutral labels because the original notebook's MRI and CT labels appear reversed for the supplied first pair. The existing `c01.jpg` through `c08.jpg` are excluded from evaluation because their provenance as independent target images is unspecified.

## Results on the eight course pairs

All rows below are means over the same eight pairs. SSIM uses an explicit fixed intensity range of 255. Mutual information uses 64-bin joint histograms and reports the sum of the information shared with both inputs. Mean gradient describes output sharpness.

| Method | SSIM to source 1 | SSIM to source 2 | Summed MI in bits | Mean gradient |
| --- | ---: | ---: | ---: | ---: |
| Original Haar, signed maximum | 0.6353 | 0.7043 | 2.7821 | 7.1643 |
| db2, signed maximum | 0.6412 | 0.7125 | 2.8862 | 7.0516 |
| db2, signed magnitude selection | 0.6418 | 0.7223 | 2.8971 | 8.0782 |

With the same db2 wavelet, selecting coefficient magnitude raised both mean input similarities and summed mutual information. Against the original Haar baseline, the final method gained 0.0065 and 0.0181 in the two SSIM measures, and 0.1151 bits in summed mutual information.

![Source pair and fusion comparison](results/comparison.png)

The final defaults were selected after inspecting these eight supplied pairs and several wavelet/level combinations. They are descriptive development results on this dataset. Source similarity, information, and gradient values measure image properties. They cannot establish clinical utility or correctness of anatomical interpretation. Registration was assumed from the supplied data and was not independently verified. [Per-pair metrics](results/metrics.csv) and the [configuration summary](results/summary.json) preserve the measured results.

## Reproduce

From the repository root after installing the common dependencies, run the following command against the directory containing the paired TIFF files.

```sh
python projects/03-image-fusion/fusion.py --input-dir "path/to/Project3/medical_MRI_CT/medical" --output-dir outputs/fusion
```

Files named `*_1.tif` are paired with the corresponding `*_2.tif`. Each pair produces a lossless PNG. The run also saves a comparison preview, CSV metrics, and JSON means. The default configuration is `--wavelet db2 --level 1`.

Validation included the full eight-pair run, identical-input reconstruction at odd dimensions, and rejection of mismatched input shapes. Images and metrics were generated with OpenCV 5.1.0, PyWavelets, and scikit-image.
