
import numpy as np


def ekstrak_alpha_mask(hasil_segmentasi):
    """
    Mengambil alpha channel dari hasil segmentasi U2Net.

    Parameter:
        hasil_segmentasi: gambar PIL RGBA dari U2Net

    Return:
        mask_alpha: array grayscale berisi nilai transparansi
    """

    # Pastikan gambar memiliki channel RGBA
    hasil_segmentasi = hasil_segmentasi.convert("RGBA")

    # Ambil channel Alpha
    mask_alpha = np.array(
        hasil_segmentasi.getchannel("A")
    )

    return mask_alpha
