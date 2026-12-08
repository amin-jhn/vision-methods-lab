"""Run the five projects against the original extracted coursework folder."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Folder containing Project1 through Project5")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--train", action="store_true", help="Also train and evaluate the residual CNN")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = args.source.resolve()
    output = args.output_dir.resolve()
    if args.frames < 1 or args.epochs < 1:
        parser.error("--frames and --epochs must be positive")
    if not source.is_dir():
        parser.error("--source must be an extracted project folder")
    jobs = [
        ("01-image-restoration", "restore.py", ["--input-dir", source / "Project1/Q1", "--output-dir", output / "restoration"]),
        ("02-denoising", "benchmark.py", ["--input-dir", source / "Project2/Q2", "--output-dir", output / "denoising"]),
        ("03-image-fusion", "fusion.py", ["--input-dir", source / "Project3/medical_MRI_CT/medical", "--output-dir", output / "fusion"]),
        ("04-template-detection", "detect.py", ["--scene", source / "Project4/waldo/waldo/waldo.png", "--template", source / "Project4/waldo/waldo/template.png", "--output-dir", output / "detection"]),
        ("05-feature-tracking", "track_features.py", ["--input-dir", source / "Project5/data", "--frames", args.frames, "--output-dir", output / "tracking"]),
    ]
    if args.train:
        jobs.append(("02-denoising", "train.py", ["--input-dir", source / "Project2/Q2", "--output-dir", output / "denoising-learning", "--epochs", args.epochs]))
    for folder, script, options in jobs:
        command = [sys.executable, str(root / "projects" / folder / script), *map(str, options)]
        print(f"Running {folder}/{script}", flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
