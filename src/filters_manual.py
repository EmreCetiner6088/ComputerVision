"""OpenCV'nin kullandığı kutu, Gauss ve median işlemlerinin NumPy karşılığı.

Bu dosya cv2.blur, cv2.GaussianBlur, cv2.medianBlur ve cv2.filter2D çağırmaz.
uint8 sonuç, OpenCV 4.12 ile aynı pikseli hedefler.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# sigma <= 0 iken OpenCV'nin getGaussianKernelBitExact tablosu.
_FIXED_GAUSSIAN = {
    1: np.array([1.0]),
    3: np.array([0.25, 0.5, 0.25]),
    5: np.array([0.0625, 0.25, 0.375, 0.25, 0.0625]),
    7: np.array([0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]),
    9: np.array([4, 13, 30, 51, 60, 51, 30, 13, 4], dtype=np.float64) / 256.0,
}


def _check_ksize(ksize):
    ksize = int(ksize)
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError("Çekirdek boyutu tek ve en az 1 olmalı.")
    return ksize


def _as_uint8(image):
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim not in (2, 3):
        raise ValueError("Görüntü uint8 ve 2 ya da 3 boyutlu olmalı.")
    return array


def _convolve_axis(image, kernel, axis, mode):
    radius = len(kernel) // 2
    if radius == 0:
        return image.copy()
    pad = [(0, 0)] * image.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(image, pad, mode=mode)
    moved = np.moveaxis(padded, axis, -1)
    windows = sliding_window_view(moved, len(kernel), axis=-1)
    summed = (windows * kernel).sum(axis=-1)
    return np.moveaxis(summed, -1, axis)


def box_filter(image, ksize):
    """Ayrılabilir normalize kutu filtresi.

    OpenCV cv2.blur: her iki eksende 1/k, sınır BORDER_REFLECT_101,
    sonuç cvRound ile uint8.
    """
    image = _as_uint8(image)
    ksize = _check_ksize(ksize)
    kernel = np.full(ksize, 1.0 / ksize, dtype=np.float64)
    blurred = image.astype(np.float64)
    for axis in (1, 0):
        blurred = _convolve_axis(blurred, kernel, axis, mode="reflect")
    return np.clip(np.rint(blurred), 0, 255).astype(np.uint8)


def gaussian_kernel(ksize, sigma=0):
    """OpenCV getGaussianKernel ile aynı 1B katsayılar, toplamı 1."""
    ksize = _check_ksize(ksize)
    sigma = float(sigma)
    if sigma <= 0 and ksize in _FIXED_GAUSSIAN:
        return _FIXED_GAUSSIAN[ksize].astype(np.float64).copy()
    if sigma <= 0:
        sigma = ksize * 0.15 + 0.35
    half = (ksize - 1) // 2
    scale = -0.125 / (sigma * sigma)
    wings = []
    position = 1 - ksize
    for _ in range(half):
        wings.append(float(np.exp(scale * position * position)))
        position += 2
    scale_sum = 1.0 / (2.0 * sum(wings) + 1.0)
    kernel = np.zeros(ksize, dtype=np.float64)
    for index, value in enumerate(wings):
        kernel[index] = kernel[ksize - 1 - index] = value * scale_sum
    kernel[half] = scale_sum
    return kernel


def fixed_gaussian_kernel(ksize, sigma=0, fraction_bits=8):
    """Katsayıları 2^fraction_bits toplamına hata yayarak yuvarlar.

    OpenCV uint8 Gauss bulanıklığında ufixedpoint16 (8 kesir biti) kullanır.
    Simetrik kanatlar birlikte yuvarlanır, merkez kalanı alır.
    """
    kernel = gaussian_kernel(ksize, sigma)
    multiplier = 1 << fraction_bits
    half = len(kernel) // 2
    fixed = np.zeros(len(kernel), dtype=np.int64)
    error = 0.0
    wing_sum = 0
    for index in range(half):
        adjusted = kernel[index] * multiplier + error
        rounded = int(np.rint(adjusted))
        error = adjusted - rounded
        fixed[index] = fixed[-1 - index] = rounded
        wing_sum += rounded
    fixed[half] = multiplier - 2 * wing_sum
    return fixed


def gaussian_filter(image, ksize, sigma=0):
    """Önce satır, sonra sütun. Ara sonuç 8 bit sabit nokta.

    Dikey turdan sonra OpenCV (toplam + 2^15) >> 16 uygular.
    """
    image = _as_uint8(image)
    ksize = _check_ksize(ksize)
    kernel = fixed_gaussian_kernel(ksize, sigma)
    horizontal = _convolve_axis(image.astype(np.int32), kernel, axis=1, mode="reflect")
    horizontal = np.clip(horizontal, 0, 65535).astype(np.int32)
    vertical = _convolve_axis(horizontal, kernel, axis=0, mode="reflect")
    rounded = (vertical + (1 << 15)) >> 16
    return np.clip(rounded, 0, 255).astype(np.uint8)


def _median_channel(channel, ksize):
    radius = ksize // 2
    padded = np.pad(channel, radius, mode="edge")
    windows = sliding_window_view(padded, (ksize, ksize))
    flat = windows.reshape(windows.shape[0], windows.shape[1], ksize * ksize)
    middle = (ksize * ksize) // 2
    return np.partition(flat, middle, axis=-1)[:, :, middle]


def median_filter(image, ksize):
    """Pencere ortancası. OpenCV medianBlur sınırı BORDER_REPLICATE kullanır."""
    image = _as_uint8(image)
    ksize = _check_ksize(ksize)
    if ksize == 1:
        return image.copy()
    if image.ndim == 2:
        return _median_channel(image, ksize)
    channels = [_median_channel(image[:, :, index], ksize) for index in range(image.shape[2])]
    return np.stack(channels, axis=-1)
