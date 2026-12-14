
from pathlib import Path
import cv2

from .resize import resize_dan_kanvas
from .segmentasi_u2net import segmentasi_u2net
from .alpha_mask import ekstrak_alpha_mask
from .thresholding import binary_threshold
from .kontur import deteksi_kontur


def jalankan_preprocessing(gambar, folder_proses):
    """
    Menjalankan seluruh tahapan preprocessing.

    Tahapan:
    1. Resize dan kanvas putih
    2. Segmentasi U2Net
    3. Alpha Mask
    4. Binary Threshold
    5. Deteksi Kontur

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
    # 2. SEGMENTASI U2NET
    # =====================================

    hasil_segmentasi, gambar_segmentasi = (
        segmentasi_u2net(kanvas)
    )

    simpan_tahap(
        "02_segmentasi_u2net",
        gambar_segmentasi
    )

    # =====================================
    # 3. ALPHA MASK
    # =====================================

    mask_alpha = ekstrak_alpha_mask(
        hasil_segmentasi
    )

    simpan_tahap(
        "03_alpha_mask",
        mask_alpha
    )

    # =====================================
    # 4. BINARY THRESHOLD
    # =====================================

    mask = binary_threshold(mask_alpha)

    simpan_tahap(
        "04_binary_mask",
        mask
    )

    # =====================================
    # 5. DETEKSI KONTUR
    # =====================================

    objek, hasil_kontur = deteksi_kontur(
        mask,
        kanvas
    )

    simpan_tahap(
        "05_kontur",
        hasil_kontur
    )

    return {
        "kanvas": kanvas,
        "hasil_segmentasi": hasil_segmentasi,
        "mask_alpha": mask_alpha,
        "mask": mask,
        "objek": objek,
        "hasil_kontur": hasil_kontur,
        "tahapan": tahapan
    }
