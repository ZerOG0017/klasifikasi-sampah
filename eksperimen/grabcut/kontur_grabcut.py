
import cv2
import numpy as np


def deteksi_kontur_grabcut(mask, gambar_asli):
    # Hilangkan noise kecil
    kernel = np.ones((5, 5), np.uint8)

    mask_bersih = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    mask_bersih = cv2.morphologyEx(
        mask_bersih,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    kontur, _ = cv2.findContours(
        mask_bersih,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not kontur:
        raise ValueError("Kontur objek tidak ditemukan.")

    objek = max(kontur, key=cv2.contourArea)

    hasil_kontur = gambar_asli.copy()

    cv2.drawContours(
        hasil_kontur,
        [objek],
        -1,
        (0, 255, 0),
        3
    )

    return objek, mask_bersih, hasil_kontur
