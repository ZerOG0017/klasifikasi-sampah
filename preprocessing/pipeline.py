
from pathlib import Path
import cv2

from .resize import resize_dan_kanvas
from .konvensional.grayscale import ubah_grayscale
from .konvensional.gaussian_blur import gaussian_blur
from .segmentasi_u2net import segmentasi_u2net
from .alpha_mask import ekstrak_alpha_mask
from .thresholding import binary_threshold
from .kontur import deteksi_kontur


def jalankan_preprocessing(gambar, folder_proses):
    """
    Menjalankan preprocessing dengan U2Net.

    Tahapan:
    1. Resize dan kanvas putih
    2. Grayscale
    3. Gaussian Blur
    4. Segmentasi U2Net
    5. Alpha Mask
    6. Binary Threshold
    7. Deteksi Kontur

    Seluruh hasil tahapan disimpan ke folder_proses.
    """

    folder_proses = Path(folder_proses)
    folder_proses.mkdir(parents=True, exist_ok=True)

    tahapan = {}

    # Fungsi penyimpanan hasil setiap tahap
    def simpan_tahap(nama, hasil):
        nama_file = f"{nama}.png"
        lokasi = folder_proses / nama_file

        berhasil = cv2.imwrite(str(lokasi), hasil)

        if not berhasil:
            raise IOError(f"Gagal menyimpan {nama_file}")

        tahapan[nama] = nama_file

    # =====================================
    # 1. RESIZE DAN KANVAS PUTIH
    # =====================================

    kanvas = resize_dan_kanvas(gambar)
    simpan_tahap("01_kanvas", kanvas)

    # =====================================
    # 2. GRAYSCALE
    # =====================================

    gray = ubah_grayscale(kanvas)
    simpan_tahap("02_grayscale", gray)

    # =====================================
    # 3. GAUSSIAN BLUR
    # =====================================

    blur = gaussian_blur(gray)
    simpan_tahap("03_gaussian_blur", blur)

    # =====================================
    # 4. SEGMENTASI U2NET
    # =====================================

    # U2Net tetap menggunakan kanvas berwarna
    hasil_segmentasi, gambar_segmentasi = (
        segmentasi_u2net(kanvas)
    )

    simpan_tahap(
        "04_segmentasi_u2net",
        gambar_segmentasi
    )

    # =====================================
    # 5. ALPHA MASK
    # =====================================

    mask_alpha = ekstrak_alpha_mask(hasil_segmentasi)

    simpan_tahap(
        "05_alpha_mask",
        mask_alpha
    )

    # =====================================
    # 6. BINARY THRESHOLD
    # =====================================

    mask = binary_threshold(mask_alpha)

    simpan_tahap(
        "06_binary_mask",
        mask
    )

    # =====================================
    # 7. DETEKSI KONTUR
    # =====================================

    objek, hasil_kontur = deteksi_kontur(
        mask,
        kanvas
    )

    simpan_tahap(
        "07_kontur",
        hasil_kontur
    )

    return {
        "kanvas": kanvas,
        "grayscale": gray,
        "gaussian_blur": blur,
        "hasil_segmentasi": hasil_segmentasi,
        "mask_alpha": mask_alpha,
        "mask": mask,
        "objek": objek,
        "hasil_kontur": hasil_kontur,
        "tahapan": tahapan
    }
