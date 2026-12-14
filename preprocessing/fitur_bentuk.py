
import cv2
import numpy as np


def ekstraksi_fitur_bentuk(objek):
    """
    Menghitung lima fitur bentuk dari kontur objek.
    """

    area = cv2.contourArea(objek)
    perimeter = cv2.arcLength(objek, True)

    # Aspect Ratio menggunakan Minimum Area Rectangle
    kotak = cv2.minAreaRect(objek)
    sisi1, sisi2 = kotak[1]

    aspect_ratio = (
        max(sisi1, sisi2) / min(sisi1, sisi2)
        if min(sisi1, sisi2) > 0 else 0
    )

    circularity = (
        (4 * np.pi * area) / (perimeter ** 2)
        if perimeter > 0 else 0
    )

    hull = cv2.convexHull(objek)
    area_hull = cv2.contourArea(hull)

    solidity = (
        area / area_hull
        if area_hull > 0 else 0
    )

    # Normalisasi Area dan Perimeter
    area_normal = area / (1024 * 1024)
    perimeter_normal = perimeter / 1024

    return {
        "Area": area_normal,
        "Perimeter": perimeter_normal,
        "Aspect Ratio": aspect_ratio,
        "Circularity": circularity,
        "Solidity": solidity
    }
