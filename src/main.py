"""Üç filtreyi OpenCV ve elle yazar, fark görsellerini ve metrics.csv üretir."""

import csv
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import filters_manual
import images
from compare import run_pair

RESULTS = ROOT / "results"
DATA = ROOT / "data"
KERNELS = (3, 5, 7)
JOBS = (
    ("shapes", "box", 0),
    ("shapes", "gauss", 0),
    ("shapes", "median", 0),
    ("gauss", "box", 0),
    ("gauss", "gauss", 0),
    ("gauss", "gauss", 1.2),
    ("gauss", "median", 0),
    ("salt", "box", 0),
    ("salt", "gauss", 0),
    ("salt", "median", 0),
)
TITLES = {"box": "Box filtre", "gauss": "Gauss filtre", "median": "Median filtre"}


def save_figure(path, original, opencv_image, manual_image, diff, title):
    figure, axes = plt.subplots(1, 4, figsize=(12.2, 3.3))
    panels = (
        (original, "Orijinal"),
        (opencv_image, "OpenCV"),
        (manual_image, "Manuel"),
        (diff, "Mutlak fark"),
    )
    for axis, (image, label) in zip(axes, panels):
        if image.ndim == 2:
            axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(label, fontsize=11)
        axis.axis("off")
    figure.suptitle(title, color="#009C54", fontsize=13)
    figure.tight_layout()
    figure.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def psnr_text(value):
    if value == float("inf"):
        return "inf"
    return f"{value:.4f}"


def main():
    samples = images.save_samples(DATA)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []

    for ksize in (3, 5, 7):
        reference = cv2.getGaussianKernel(ksize, 0).ravel()
        ours = filters_manual.gaussian_kernel(ksize, 0)
        delta = float(abs(reference - ours).max())
        print(f"Gauss cekirdek k={ksize} sigma=0  max fark {delta:.3e}")

    for image_name, filter_name, sigma in JOBS:
        for ksize in KERNELS:
            opencv_image, manual_image, diff, score = run_pair(
                filter_name, samples[image_name], ksize, sigma
            )
            sigma_label = f"_s{sigma:g}" if filter_name == "gauss" and sigma else ""
            filename = f"{image_name}_{filter_name}_k{ksize}{sigma_label}.png"
            title = f"{TITLES[filter_name]}  {ksize}x{ksize}"
            if filter_name == "gauss":
                title += f"  sigma={sigma:g}"
            save_figure(
                RESULTS / filename,
                samples[image_name],
                opencv_image,
                manual_image,
                diff,
                title,
            )
            rows.append(
                {
                    "gorsel": image_name,
                    "filtre": filter_name,
                    "ksize": ksize,
                    "sigma": sigma if filter_name == "gauss" else "",
                    "mae": f"{score['mae']:.6f}",
                    "mse": f"{score['mse']:.6f}",
                    "psnr": psnr_text(score["psnr"]),
                    "max_abs": score["max_abs"],
                    "dosya": filename,
                }
            )
            print(
                f"{image_name:7} {filter_name:6} k={ksize} sigma={sigma:<4} "
                f"max={score['max_abs']} mae={score['mae']:.4f}"
            )

    with (RESULTS / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    worst = max(int(row["max_abs"]) for row in rows)
    if worst != 0:
        raise SystemExit(f"OpenCV ile elle yazilan sonuc uyusmadi. En buyuk fark {worst}.")
    print(f"Tamam. {len(rows)} karsilastirma, maksimum mutlak fark 0.")
    print(f"Sonuclar: {RESULTS}")


if __name__ == "__main__":
    main()
