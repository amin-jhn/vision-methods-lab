# Vision Methods Lab

Five computer vision mini projects, revised from the original coursework notebooks into runnable Python programs. Each project includes an English report with implementation changes, measured comparisons, compact visual results, and the limits of the available evaluation data.

| Project | Entry point | English report |
| --- | --- | --- |
| Image restoration and reconstruction | [restore.py](projects/01-image-restoration/restore.py) | [Restoration report](projects/01-image-restoration/report.md) |
| Agricultural and aerial image denoising | [benchmark.py](projects/02-denoising/benchmark.py), [train.py](projects/02-denoising/train.py) | [Denoising report](projects/02-denoising/report.md) |
| Multimodal image fusion | [fusion.py](projects/03-image-fusion/fusion.py) | [Fusion report](projects/03-image-fusion/report.md) |
| Rotated and scaled template detection | [detect.py](projects/04-template-detection/detect.py) | [Detection report](projects/04-template-detection/report.md) |
| Feature extraction and landmark tracking | [track_features.py](projects/05-feature-tracking/track_features.py) | [Tracking report](projects/05-feature-tracking/report.md) |

## Setup

The recorded runs used Python 3.12 on Windows with CPU execution. Install the classical processing dependencies in a local environment.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install `requirements-learning.txt` to train the residual denoising CNN. Install `requirements-dev.txt` to run the regression checks.

## Run against the course files

Keep the original extracted images in an external directory containing `Project1` through `Project5`. The runner reads that directory and places new outputs in `outputs/`.

```powershell
python run_projects.py --source "E:\Computer Vision\Image_processing_homework\بینایی کامپیوتر"
```

The expected input layout is as follows.

```text
Project1/Q1/                         restoration inputs, including nested Q1/
Project2/Q2/Agricultural/            clean plant images
Project2/Q2/RS/                      clean aerial images
Project3/medical_MRI_CT/medical/     paired c01_1.tif, c01_2.tif, ...
Project4/waldo/waldo/                scene waldo.png and template.png
Project5/data/                      numbered sequence frames
```

Each project script accepts explicit input and output paths. Run a script with `--help` for the individual options. The tracking benchmark defaults to 20 frames. The optional learning run trains each domain using a fixed image-disjoint split and evaluates once on the held-out images.

```powershell
python run_projects.py --source "E:\Computer Vision\Image_processing_homework\بینایی کامپیوتر" --train --epochs 30
```

## Results and validation

Project `results/` folders contain the recorded measurements and small comparison images. Dataset images, archives, local environments, and trained weights are excluded from version control. The reports state when a metric is a quality proxy and when ground-truth labels are unavailable. Timings depend on hardware and concurrent workloads.

```powershell
python -m pytest projects -q
python projects/05-feature-tracking/verify_tracking.py
```

The original course tasks came from Amin Jahan's image processing coursework. The [course brief in Persian](docs/course-brief.fa.pdf) describes the assignments. The revised code, experiment protocol, and English reports were prepared during repository cleanup and optimization. Selected source-derived previews are retained with the projects for comparison.
