from pathlib import Path
import cv2

from .resize import resize_dan_kanvas
from .grayscale import ubah_grayscale
from .gaussian_blur import gaussian_blur
from .thresholding import binary_threshold
from .morfologi import proses_morfologi
from .kontur import deteksi_kontur


def jalankan_preprocessing_konvensional(
    gambar,
    folder_proses
):
    """
    Pipeline preprocessing konvensional:

    1. Resize dan kanvas putih
    2. Grayscale
    3. Gaussian Blur
    4. Thresholding
    5. Morfologi
    6. Deteksi kontur
    """

    folder_proses = Path(folder_proses)
    folder_proses.mkdir(
        parents=True,
        exist_ok=True
    )

    tahapan = {}

    def simpan_tahap(nama, hasil):
        nama_file = f"{nama}.png"
        lokasi = folder_proses / nama_file

        berhasil = cv2.imwrite(
            str(lokasi),
            hasil
        )

        if not berhasil:
            raise IOError(
                f"Gagal menyimpan {nama_file}"
            )

        tahapan[nama] = nama_file

    # 1. Resize dan kanvas putih
    kanvas = resize_dan_kanvas(gambar)
    simpan_tahap("01_kanvas", kanvas)

    # 2. Grayscale
    gray = ubah_grayscale(kanvas)
    simpan_tahap("02_grayscale", gray)

    # 3. Gaussian Blur
    blur = gaussian_blur(gray)
    simpan_tahap("03_gaussian_blur", blur)

    # 4. Thresholding
    mask_awal = binary_threshold(
        blur,
        nilai_threshold=200
    )
    simpan_tahap("04_thresholding", mask_awal)

    # 5. Morfologi
    mask_closing, mask_morfologi = proses_morfologi(
        mask_awal
    )

    simpan_tahap(
        "05_morfologi_closing",
        mask_closing
    )

    simpan_tahap(
        "06_morfologi_opening",
        mask_morfologi
    )

    # 6. Deteksi kontur
    objek, hasil_kontur = deteksi_kontur(
        mask_morfologi,
        kanvas
    )

    simpan_tahap("07_kontur", hasil_kontur)

    return {
        "kanvas": kanvas,
        "grayscale": gray,
        "gaussian_blur": blur,
        "mask_awal": mask_awal,
        "mask_closing": mask_closing,
        "mask_morfologi": mask_morfologi,
        "objek": objek,
        "hasil_kontur": hasil_kontur,
        "tahapan": tahapan
    }