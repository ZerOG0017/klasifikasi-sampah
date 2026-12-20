
import cv2
import numpy as np


def deteksi_kontur(binary_mask, gambar_asli):
    """
    Mendeteksi kontur objek dari Binary Mask.
    Otomatis menyesuaikan polaritas mask agar objek berwarna putih.
    """

    # Pastikan mask berupa grayscale
    if len(binary_mask.shape) == 3:
        mask = cv2.cvtColor(
            binary_mask,
            cv2.COLOR_BGR2GRAY
        )
    else:
        mask = binary_mask.copy()

    # Periksa warna area tepi gambar
    tinggi, lebar = mask.shape
    tepi = np.concatenate([
        mask[0, :],
        mask[-1, :],
        mask[:, 0],
        mask[:, -1]
    ])

    # Jika mayoritas tepi putih, balik mask
    # agar objek menjadi putih dan background hitam
    if np.mean(tepi) > 127:
        mask = cv2.bitwise_not(mask)

    # Cari kontur terluar
    kontur, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not kontur:
        raise ValueError("Objek tidak berhasil ditemukan.")

    # Ambil kontur terbesar
    objek = max(
        kontur,
        key=cv2.contourArea
    )

    # Gambar kontur pada gambar asli
    hasil_kontur = gambar_asli.copy()

    cv2.drawContours(
        hasil_kontur,
        [objek],
        -1,
        (0, 255, 0),
        3
    )

    return objek, hasil_kontur
