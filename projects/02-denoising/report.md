# Denoising Plant and Aerial Images

This experiment compares the course filters, a configurable filter grid, and a small residual convolutional network on clean agricultural and remote-sensing images corrupted with reproducible synthetic noise.

## Problems found in the notebooks

The original learning notebooks enumerate clean and noisy folders independently. File enumeration has no guaranteed pairing order. They also report predictions over the same arrays used for model fitting, so those scores include training images. The revised pipeline creates corruption directly from each clean image and splits at the image level before extracting training patches.

The original Poisson helper casts samples to uint8 before clipping. Samples greater than 255 can wrap to dark values. The new function keeps Poisson, speckle, and Gaussian arithmetic in floating point until the final saturation. The former SSIM helper derives its range from each prediction, which changes the scale between methods and can become zero. All new measurements use the fixed 0–255 intensity range. Image counts are based on successfully decoded inputs, and unreadable files stop the experiment.

One agricultural image is a decoded duplicate of another file. Content hashing removes it before splitting. The resulting 15 distinct images in each domain are divided into ten training images, two validation images, and three held-out test images with seed 42. The filenames, duplicate mapping, individual test scores, and split membership are recorded in [metrics.json](results/metrics.json).

## Experiment protocol

All images are converted to grayscale and resized to 256 by 256 using area interpolation. Agricultural images receive multiplicative Gaussian speckle with standard deviation 0.2 and additive Gaussian noise with standard deviation 30 on the 0–255 scale. Aerial images receive Poisson intensity noise followed by the same additive Gaussian component. The generator is independently seeded by domain, filename, and experiment seed. Every method sees the same held-out corruptions.

The five baseline filters reproduce the notebook's mean, median, Gaussian, bilateral, and bilateral-plus-median settings. The added grid tests non-local means strengths 12, 18, 24, 30, and 36, bilateral color scales 30, 45, 60, and 90, and Gaussian windows 3, 5, and 7. Mean validation PSNR selects a classical method before test evaluation. All predefined candidates are subsequently reported on the test images for inspection. The validation-selected filter remains recorded even when another candidate scores better on the test subset. The non-local means implementation follows OpenCV's patch-averaging method. [OpenCV documentation](https://docs.opencv.org/4.x/d5/d69/tutorial_py_non_local_means.html)

The original duplicated U-Net implementations are replaced with a shared residual network. Three 16-channel 3-by-3 convolution layers estimate features, and a zero-initialized final convolution estimates the noise to subtract from the input. This starts the network at the identity mapping. Twenty 32-by-32 training patches per image receive deterministic rotations, flips, and synthetic corruption. Adam uses learning rate 0.001 and MSE loss. Validation is performed on full-sized images. Early stopping uses patience six and restores the best validation weights. [TensorFlow documentation](https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping)

The deep and classical runs share the same ten/two/three split. No held-out image contributes a training patch or selects a training epoch. Model files are written to the caller's output directory, with the default path excluded from version control.

## Recorded measurements

### Agricultural

| Method | Test PSNR (dB) | Test SSIM | Seconds per image |
| --- | ---: | ---: | ---: |
| noisy | 16.462 | 0.1896 | 0.000002 |
| original_mean | 24.097 | 0.3676 | 0.000141 |
| original_median | 24.996 | 0.3917 | 0.000306 |
| original_gaussian | 25.307 | 0.4460 | 0.000126 |
| original_bilateral | 25.389 | 0.4580 | 0.001683 |
| original_hybrid | 25.738 | 0.4482 | 0.002338 |
| nlm_h30 | 26.571 | 0.5158 | 0.127776 |
| Residual CNN | 26.167 | 0.5089 | 6.191 |

The validation-selected classical method was original_median. The best validation choice within the non-local means family was nlm_h30. The table reports mean scores over three held-out images.

### RS

| Method | Test PSNR (dB) | Test SSIM | Seconds per image |
| --- | ---: | ---: | ---: |
| noisy | 18.303 | 0.3691 | 0.000002 |
| original_mean | 24.352 | 0.5774 | 0.000198 |
| original_median | 24.010 | 0.5495 | 0.000334 |
| original_gaussian | 25.022 | 0.6359 | 0.000209 |
| original_bilateral | 25.221 | 0.6364 | 0.000983 |
| original_hybrid | 24.346 | 0.5725 | 0.001230 |
| nlm_h24 | 24.699 | 0.6117 | 0.126829 |
| gaussian_k5 | 25.444 | 0.6656 | 0.000156 |
| Residual CNN | 25.613 | 0.6713 | 5.211 |

The validation-selected classical method was original_gaussian. The best validation choice within the non-local means family was nlm_h24. The table reports mean scores over three held-out images.

### Learning run

| Domain | Parameters | Epochs run | Best validation epoch | Training seconds |
| --- | ---: | ---: | ---: | ---: |
| Agricultural | 4,945 | 30 | 30 | 360.9 |
| RS | 4,945 | 30 | 27 | 371.8 |

Both domain networks have 4,945 parameters. The recorded maximum was 30 epochs with 200 training patches per domain. Execution used TensorFlow 2.22.0, two intra-operation CPU threads, one inter-operation thread, and one private input-pipeline thread. CNN inference timings include a forward call, conversion, and clipping after one warm-up call. Classical timings cover the filter call. These are one-run timings from this workstation.

The agricultural CNN reached 26.17 dB and 0.5089 SSIM. The original hybrid filter reached 25.74 dB and 0.4482 SSIM on the same held-out corruptions. The validation-selected non-local means variant reached 26.57 dB and 0.5158 SSIM. The CNN improved on the original filters on this subset, while non-local means retained the strongest score among those three comparisons.

The aerial CNN reached 25.61 dB and 0.6713 SSIM. The original bilateral filter reached 25.22 dB and 0.6364 SSIM. The predefined five-pixel Gaussian candidate reached 25.44 dB and 0.6656 SSIM. The full candidate grid remains in the JSON file so the comparison includes methods that underperformed.

The two validation images favor different classical settings from the highest-scoring held-out candidates. This is a visible effect of the small split. The held-out ranking was not fed back into parameter selection. Increasing the number of independent validation images would provide a firmer basis for choosing a deployment filter.

The learning histories and image-level measurements are saved in [agricultural-learning.json](results/agricultural-learning.json) and [rs-learning.json](results/rs-learning.json). The comparison panels show the clean image, corrupted image, global validation choice, and validation choice within the non-local means family.


## Reproduce

Run these commands from the repository root with the original clean images in a folder containing `Agricultural/` and `RS/`.

```sh
python projects/02-denoising/benchmark.py --input-dir path/to/Project2/Q2 --output-dir outputs/denoising
python -m pip install -r requirements-learning.txt
python projects/02-denoising/train.py --input-dir path/to/Project2/Q2 --output-dir artifacts/denoising --epochs 30
```

The core benchmark produces a JSON comparison and one compact image panel per domain. The learning command saves the model, epoch history, split membership, and per-image held-out metrics separately for each domain.

![Agricultural held-out comparison](results/agricultural-comparison.jpg)

![Aerial held-out comparison](results/rs-comparison.jpg)

## Scope and limitations

Three test images per domain provide a small development comparison. The validation set has only two images, so its ranking can differ substantially from the test ranking. The reports preserve this uncertainty. These scores apply to resized images and the stated synthetic corruptions. The revised model has a different architecture and evaluation protocol from the original U-Net. Its scores cannot be directly compared with the notebook's training-inclusive scores. Unseen real sensor noise and larger datasets require further evaluation.

Regression checks cover split disjointness, duplicate removal, saturation of Poisson samples, and fixed-range SSIM for a constant prediction. Both classical and learned paths are executed on real course images.
