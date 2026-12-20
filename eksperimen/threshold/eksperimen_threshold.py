
from pathlib import Path
import cv2

from .thresholding_konvensional import (
    threshold_global,
    threshold_otsu,
    threshold_adaptive
)


def eksperimen_threshold(gambar, folder_output):
    folder_output = Path(folder_output)
    folder_output.mkdir(parents=True, exist_ok=True)

    hasil = {
        "global": threshold_global(gambar),
        "otsu": threshold_otsu(gambar),
        "adaptive": threshold_adaptive(gambar)
    }

    for nama, mask in hasil.items():
        lokasi = folder_output / f"{nama}.png"
        cv2.imwrite(str(lokasi), mask)
        print(f"{nama}: {lokasi}")

    return hasil
