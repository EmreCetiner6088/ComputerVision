"""Karşılaştırma için tekrar üretilebilir gri görüntüler."""

from pathlib import Path

import cv2
import numpy as np

HEIGHT = 360
WIDTH = 480


def make_shapes():
    image = np.full((HEIGHT, WIDTH), 226, np.uint8)
    cv2.rectangle(image, (24, 28), (170, 190), 36, -1)
    cv2.circle(image, (300, 110), 68, 170, -1)
    cv2.rectangle(image, (200, 180), (450, 320), 80, 3)
    cv2.line(image, (16, 300), (460, 250), 18, 2)
    cv2.putText(image, "KOU", (36, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 2, cv2.LINE_AA)
    return image


def make_gaussian_noise():
    ramp = np.linspace(28, 200, WIDTH, dtype=np.float32)
    tilt = np.linspace(0, 36, HEIGHT, dtype=np.float32)[:, None]
    image = np.clip(ramp[None, :] + tilt, 0, 255).astype(np.uint8)
    cv2.rectangle(image, (48, 70), (190, 250), 245, -1)
    cv2.circle(image, (340, 180), 78, 15, -1)
    noise = np.random.default_rng(7).normal(0, 22, (HEIGHT, WIDTH))
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def make_salt_pepper():
    image = make_shapes()
    count = int(0.05 * HEIGHT * WIDTH)
    rng = np.random.default_rng(11)
    rows = rng.integers(0, HEIGHT, count)
    cols = rng.integers(0, WIDTH, count)
    half = count // 2
    image[rows[:half], cols[:half]] = 0
    image[rows[half:], cols[half:]] = 255
    return image


def build_samples():
    return {
        "shapes": make_shapes(),
        "gauss": make_gaussian_noise(),
        "salt": make_salt_pepper(),
    }


def save_samples(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    samples = build_samples()
    for name, image in samples.items():
        cv2.imwrite(str(data_dir / f"{name}.png"), image)
    return samples
