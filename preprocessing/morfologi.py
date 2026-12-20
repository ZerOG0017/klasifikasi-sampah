import cv2
import numpy as np


def proses_morfologi(mask, ukuran_kernel=5):
    """
    Memperbaiki mask menggunakan Closing dan Opening.
    """

    kernel = np.ones(
        (ukuran_kernel, ukuran_kernel),
        np.uint8
    )

    # Menutup lubang kecil pada objek
    closing = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Menghilangkan noise atau bintik kecil
    opening = cv2.morphologyEx(
        closing,
        cv2.MORPH_OPEN,
        kernel
    )

    return closing, opening