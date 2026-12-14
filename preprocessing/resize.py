
import cv2
import numpy as np


def resize_dan_kanvas(gambar, ukuran=1024):
    """
    Resize gambar agar sesuai ukuran maksimal,
    kemudian letakkan di tengah kanvas putih.

    Parameter:
        gambar: gambar input dari OpenCV
        ukuran: ukuran kanvas (default 1024)

    Return:
        kanvas: gambar hasil resize dengan background putih
    """

    tinggi, lebar = gambar.shape[:2]

    skala = min(ukuran / lebar, ukuran / tinggi)

    lebar_baru = int(lebar * skala)
    tinggi_baru = int(tinggi * skala)

    gambar_resize = cv2.resize(
        gambar,
        (lebar_baru, tinggi_baru),
        interpolation=cv2.INTER_AREA
    )

    kanvas = np.full(
        (ukuran, ukuran, 3),
        255,
        dtype=np.uint8
    )

    x = (ukuran - lebar_baru) // 2
    y = (ukuran - tinggi_baru) // 2

    kanvas[
        y:y + tinggi_baru,
        x:x + lebar_baru
    ] = gambar_resize

    return kanvas
