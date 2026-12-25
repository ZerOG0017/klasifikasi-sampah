from pathlib import Path
import cv2

from .resize import resize_dan_kanvas
from .konvensional.grabcut import segmentasi_grabcut
from .segmentasi_u2net import segmentasi_u2net
from .alpha_mask import ekstrak_alpha_mask
from .thresholding import binary_threshold
from .konvensional.morfologi import proses_morfologi
from .kontur import deteksi_kontur
from .konfigurasi import KONFIGURASI
from .konvensional.grayscale import ubah_grayscale
from .konvensional.gaussian_blur import gaussian_blur


def jalankan_preprocessing(gambar, folder_proses, konfigurasi="K2"):
    folder_proses = Path(folder_proses)
    folder_proses.mkdir(parents=True, exist_ok=True)

    if konfigurasi not in KONFIGURASI:
        raise ValueError(f"Konfigurasi {konfigurasi} tidak tersedia.")

    config = KONFIGURASI[konfigurasi]
    tahapan = {}

    def simpan_tahap(nama, hasil):
        nama_file = f"{nama}.png"
        lokasi = folder_proses / nama_file

        if not cv2.imwrite(str(lokasi), hasil):
            raise IOError(f"Gagal menyimpan {nama_file}")

        tahapan[nama] = nama_file

    # 1. Resize dan kanvas putih
    kanvas = resize_dan_kanvas(gambar)
    simpan_tahap("01_kanvas", kanvas)

    # 2. Segmentasi berdasarkan konfigurasi
    if konfigurasi == "K4":
        # Grayscale
        grayscale = ubah_grayscale(kanvas)
        simpan_tahap("02_grayscale", grayscale)

        # Gaussian Blur untuk tampilan tahap preprocessing
        blur = gaussian_blur(grayscale)
        simpan_tahap("03_gaussian_blur", blur)

        # GrabCut menggunakan gambar berwarna yang sudah di-blur
        blur_bgr = gaussian_blur(kanvas)
        mask = segmentasi_grabcut(blur_bgr)

        simpan_tahap("04_grabcut", mask)

    elif config["metode"] == "grabcut":
        mask = segmentasi_grabcut(kanvas)
        simpan_tahap("02_grabcut", mask)

    elif config["metode"] == "u2net":
        hasil_segmentasi, gambar_segmentasi = segmentasi_u2net(kanvas)
        simpan_tahap("02_segmentasi_u2net", gambar_segmentasi)

        mask_alpha = ekstrak_alpha_mask(hasil_segmentasi)
        simpan_tahap("03_alpha_mask", mask_alpha)

        mask = binary_threshold(mask_alpha, nilai_threshold=config["threshold"])
        simpan_tahap("04_binary_mask", mask)

    else:
        raise ValueError("Metode segmentasi tidak dikenal.")

    # 3. Morphological Processing
    if config["closing_kernel"]:
        ukuran_opening = config["opening_kernel"]

        if ukuran_opening:
            mask_closing, mask = proses_morfologi(
                mask,
                ukuran_closing=config["closing_kernel"],
                ukuran_opening=ukuran_opening,
            )
            simpan_tahap("05_closing", mask_closing)
            simpan_tahap("06_opening", mask)

        else:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (config["closing_kernel"], config["closing_kernel"])
            )

            mask_closing = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = mask_closing
            simpan_tahap("05_closing", mask)

    # 4. Deteksi kontur
    objek, hasil_kontur = deteksi_kontur(mask, kanvas)
    simpan_tahap("07_kontur", hasil_kontur)

    return {
        "kanvas": kanvas,
        "mask": mask,
        "objek": objek,
        "hasil_kontur": hasil_kontur,
        "tahapan": tahapan,
    }
