"""OpenCV filtreleri. Çıktı 1 bu fonksiyonlardan gelir."""

import cv2


def _check_ksize(ksize):
    ksize = int(ksize)
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError("Çekirdek boyutu tek ve en az 1 olmalı.")
    return ksize


def box_filter(image, ksize):
    ksize = _check_ksize(ksize)
    return cv2.blur(image, (ksize, ksize), borderType=cv2.BORDER_REFLECT_101)


def gaussian_filter(image, ksize, sigma=0):
    ksize = _check_ksize(ksize)
    return cv2.GaussianBlur(
        image,
        (ksize, ksize),
        float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )


def median_filter(image, ksize):
    ksize = _check_ksize(ksize)
    if ksize == 1:
        return image.copy()
    return cv2.medianBlur(image, ksize)
