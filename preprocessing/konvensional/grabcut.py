import cv2
import numpy as np


def segmentasi_grabcut(gambar):
    """
    Segmentasi objek menggunakan GrabCut.
    """

    tinggi, lebar = gambar.shape[:2]

    mask = np.zeros((tinggi, lebar), np.uint8)

    # Area tengah gambar dianggap sebagai area objek
    margin_x = int(lebar * 0.30)
    margin_y = int(tinggi * 0.10)

    rect = (
        margin_x,
        margin_y,
        lebar - 2 * margin_x,
        tinggi - 2 * margin_y
    )

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        gambar,
        mask,
        rect,
        bg_model,
        fg_model,
        5,
        cv2.GC_INIT_WITH_RECT
    )

    # Ambil foreground
    mask_objek = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    return mask_objek