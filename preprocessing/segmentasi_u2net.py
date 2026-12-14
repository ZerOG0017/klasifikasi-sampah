
from PIL import Image
from rembg import remove, new_session
import cv2
import numpy as np


# Session U2Net dibuat sekali saat pertama digunakan
_session = None


def segmentasi_u2net(kanvas):
    """
    Segmentasi objek menggunakan model U2Net.

    Parameter:
        kanvas: gambar BGR dari OpenCV

    Return:
        hasil_segmentasi: gambar PIL RGBA
        gambar_segmentasi: gambar BGR dengan background putih
    """

    global _session

    if _session is None:
        _session = new_session("u2net")

    # 1. Konversi BGR ke RGB
    gambar_rgb = cv2.cvtColor(
        kanvas,
        cv2.COLOR_BGR2RGB
    )

    # 2. Konversi OpenCV ke PIL Image
    gambar_pil = Image.fromarray(gambar_rgb)

    # 3. Segmentasi menggunakan U2Net
    hasil_segmentasi = remove(
        gambar_pil,
        session=_session
    ).convert("RGBA")

    # 4. Buat background putih
    latar_putih = Image.new(
        "RGBA",
        hasil_segmentasi.size,
        (255, 255, 255, 255)
    )

    # 5. Gabungkan objek dengan background putih
    segmentasi_putih = Image.alpha_composite(
        latar_putih,
        hasil_segmentasi
    ).convert("RGB")

    # 6. Konversi kembali ke format OpenCV
    gambar_segmentasi = cv2.cvtColor(
        np.array(segmentasi_putih),
        cv2.COLOR_RGB2BGR
    )

    return hasil_segmentasi, gambar_segmentasi
