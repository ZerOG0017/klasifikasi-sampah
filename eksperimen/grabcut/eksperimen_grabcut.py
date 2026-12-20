
import cv2
import numpy as np


def segmentasi_grabcut(gambar):
    tinggi, lebar = gambar.shape[:2]

    hsv = cv2.cvtColor(gambar, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    # Inisialisasi mask
    mask = np.full(
        (tinggi, lebar),
        cv2.GC_PR_BGD,
        dtype=np.uint8
    )

    # Area dengan warna kuat menjadi kandidat foreground
    mask[saturation > 75] = cv2.GC_PR_FGD

    # Area tepi dianggap background
    margin = 10
    mask[:margin, :] = cv2.GC_BGD
    mask[-margin:, :] = cv2.GC_BGD
    mask[:, :margin] = cv2.GC_BGD
    mask[:, -margin:] = cv2.GC_BGD

    # Model GrabCut
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        gambar,
        mask,
        None,
        background_model,
        foreground_model,
        5,
        cv2.GC_INIT_WITH_MASK
    )

    mask_final = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)

    hasil = cv2.bitwise_and(
        gambar,
        gambar,
        mask=mask_final
    )

    return mask_final, hasil
