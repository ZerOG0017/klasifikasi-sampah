import cv2
import numpy as np


def proses_morfologi(
    mask,
    ukuran_closing=5,
    ukuran_opening=3
):
    """
    Memperbaiki mask menggunakan Closing dan Opening.
    Kernel berbentuk ellipse.
    """

    kernel_closing = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (ukuran_closing, ukuran_closing)
    )

    kernel_opening = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (ukuran_opening, ukuran_opening)
    )

    # Closing
    closing = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel_closing
    )

    # Opening
    opening = cv2.morphologyEx(
        closing,
        cv2.MORPH_OPEN,
        kernel_opening
    )

    return closing, opening