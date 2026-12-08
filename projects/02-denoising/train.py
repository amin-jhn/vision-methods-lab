"""Train a compact residual denoiser using image-disjoint train/validation/test data."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf

from benchmark import corrupt, load_domain, scores, split_images, stable_noise, summarize


def build_model():
    inputs = tf.keras.Input(shape=(None, None, 1))
    features = inputs
    for _ in range(3):
        features = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(features)
    noise = tf.keras.layers.Conv2D(1, 3, padding="same", kernel_initializer="zeros")(features)
    prediction = tf.keras.layers.Subtract()([inputs, noise])
    model = tf.keras.Model(inputs, prediction, name="residual_denoiser")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model


def training_patches(images, domain, seed, patches_per_image=20, patch_size=32):
    rng = np.random.default_rng(seed)
    clean, noisy = [], []
    for _, image in images:
        for _ in range(patches_per_image):
            y, x = rng.integers(0, image.shape[0] - patch_size + 1, size=2)
            patch = image[y:y + patch_size, x:x + patch_size]
            patch = np.rot90(patch, int(rng.integers(0, 4)))
            if rng.random() < .5:
                patch = np.fliplr(patch)
            clean.append(patch)
            noisy.append(corrupt(patch, domain, rng))
    return np.asarray(noisy, np.float32)[..., None] / 255, np.asarray(clean, np.float32)[..., None] / 255


def dataset(inputs, targets, seed, batch_size=16, shuffle=False):
    data = tf.data.Dataset.from_tensor_slices((inputs, targets))
    if shuffle:
        data = data.shuffle(len(inputs), seed=seed)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return data.batch(batch_size).with_options(options)


def run(folder, domain, seed, epochs, output):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    images, duplicates = load_domain(folder)
    splits = split_images(images, seed)
    noisy_train, clean_train = training_patches(splits["train"], domain, seed)
    clean_validation = np.asarray([im for _, im in splits["validation"]], np.float32)[..., None] / 255
    noisy_validation = np.asarray([
        stable_noise(im, name, domain, seed) for name, im in splits["validation"]
    ], np.float32)[..., None] / 255
    model = build_model()
    start = time.perf_counter()
    history = model.fit(
        dataset(noisy_train, clean_train, seed, shuffle=True),
        validation_data=dataset(noisy_validation, clean_validation, seed, batch_size=1),
        epochs=epochs, verbose=2, shuffle=False,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
    )
    training_seconds = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / f"{domain.lower()}-denoiser.keras")
    # Warm the full-resolution inference path before collecting timings.
    model(np.zeros((1, 256, 256, 1), np.float32), training=False)
    rows = []
    for name, image in splits["test"]:
        noisy = stable_noise(image, name, domain, seed)
        start = time.perf_counter()
        prediction = model(noisy[None, ..., None].astype(np.float32) / 255, training=False).numpy()[0, ..., 0]
        prediction = np.rint(np.clip(prediction, 0, 1) * 255).astype(np.uint8)
        elapsed = time.perf_counter() - start
        rows.append({"file": name, "method": "residual_cnn", **scores(image, prediction), "seconds": elapsed})
    result = {
        "domain": domain, "seed": seed, "max_epochs": epochs, "epochs_run": len(history.history["loss"]),
        "selected_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "training_seconds": training_seconds, "trainable_parameters": model.count_params(),
        "patches_per_image": 20, "patch_size": 32, "tensorflow": tf.__version__,
        "duplicates_removed": duplicates,
        "splits": {key: [item[0] for item in value] for key, value in splits.items()},
        "history": {key: [float(v) for v in values] for key, values in history.history.items()},
        "test_summary": summarize(rows), "test_per_image": rows,
    }
    (output / f"{domain.lower()}-learning.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["test_summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/denoising-training"))
    parser.add_argument("--domain", choices=["Agricultural", "RS", "both"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    cv2.setNumThreads(1)
    domains = ["Agricultural", "RS"] if args.domain == "both" else [args.domain]
    for domain in domains:
        run(args.input_dir / domain, domain, args.seed, args.epochs, args.output_dir)


if __name__ == "__main__":
    main()
