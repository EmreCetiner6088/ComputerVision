"""OpenCV ve elle yazılan filtreyi aynı görüntüde ölçer."""

import numpy as np

import filters_manual
import filters_opencv


def difference(opencv_image, manual_image):
    return np.abs(opencv_image.astype(np.int16) - manual_image.astype(np.int16)).astype(np.uint8)


def metrics(opencv_image, manual_image):
    delta = opencv_image.astype(np.float64) - manual_image.astype(np.float64)
    mse = float(np.mean(delta * delta))
    if mse == 0:
        psnr = float("inf")
    else:
        psnr = float(10.0 * np.log10((255.0 * 255.0) / mse))
    return {
        "mae": float(np.mean(np.abs(delta))),
        "mse": mse,
        "psnr": psnr,
        "max_abs": int(np.max(np.abs(delta))),
    }


def run_pair(name, image, ksize, sigma=0):
    if name == "box":
        opencv_image = filters_opencv.box_filter(image, ksize)
        manual_image = filters_manual.box_filter(image, ksize)
    elif name == "gauss":
        opencv_image = filters_opencv.gaussian_filter(image, ksize, sigma)
        manual_image = filters_manual.gaussian_filter(image, ksize, sigma)
    elif name == "median":
        opencv_image = filters_opencv.median_filter(image, ksize)
        manual_image = filters_manual.median_filter(image, ksize)
    else:
        raise ValueError(name)
    return opencv_image, manual_image, difference(opencv_image, manual_image), metrics(opencv_image, manual_image)
