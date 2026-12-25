from flask import Flask, request, render_template, url_for
from werkzeug.utils import secure_filename
from pathlib import Path
import cv2
import uuid
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocessing.pipeline import jalankan_preprocessing
from preprocessing.fitur_bentuk import ekstraksi_fitur_bentuk
from klasifikasi import bandingkan_csv, FITUR

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "static" / "uploads"
PROSES_DIR = BASE_DIR / "static" / "proses"
VISUALISASI_DIR = BASE_DIR / "static" / "visualisasi"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROSES_DIR.mkdir(parents=True, exist_ok=True)
VISUALISASI_DIR.mkdir(parents=True, exist_ok=True)


def ekstraksi_fitur(lokasi, konfigurasi):
    """
    Menjalankan preprocessing sesuai konfigurasi K1, K2, atau K3,
    kemudian menghitung fitur bentuk objek.
    """

    path_gambar = Path(lokasi)
    gambar = cv2.imread(str(path_gambar))

    if gambar is None:
        raise ValueError("Foto tidak berhasil dibaca.")

    folder_proses = PROSES_DIR / path_gambar.stem / konfigurasi

    hasil = jalankan_preprocessing(gambar, folder_proses, konfigurasi=konfigurasi)

    objek = hasil["objek"]
    fitur = ekstraksi_fitur_bentuk(objek)

    tahapan = {
        nama: f"{path_gambar.stem}/{konfigurasi}/{file}"
        for nama, file in hasil["tahapan"].items()
    }

    return {**fitur, "tahapan": tahapan}


def buat_visualisasi(fitur_upload, kode, nama_file):
    from klasifikasi import CSV_PATHS

    data_kelas = {"Kaleng": [], "Plastik": [], "Kaca": []}

    # Membaca data referensi dari CSV
    for csv_path in CSV_PATHS:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
            pembaca = csv.DictReader(file)

            for baris in pembaca:
                kelas = baris["Kelas"].capitalize()

                if kelas in data_kelas:
                    for fitur in FITUR:
                        data_kelas[kelas].append((fitur, float(baris[fitur])))

    warna = ["#1682c4", "#ff8c00", "#2ca02c", "#e52525"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, fitur in enumerate(FITUR):
        ax = axes[i]

        kelompok = [
            [nilai for nama, nilai in data_kelas[kelas] if nama == fitur]
            for kelas in ["Kaleng", "Plastik", "Kaca"]
        ]

        # Data ilustrasi untuk boxplot hasil upload
        nilai_upload = float(fitur_upload[fitur])
        gabungan = np.array(
            [nilai for kelompok_data in kelompok for nilai in kelompok_data]
        )

        sebaran = max(np.std(gabungan) * 0.12, abs(nilai_upload) * 0.015, 0.0001)

        data_upload = np.random.normal(nilai_upload, sebaran, 20)

        semua_data = kelompok + [data_upload]

        box = ax.boxplot(
            semua_data,
            patch_artist=True,
            tick_labels=["Kaleng", "Plastik", "Kaca", f"Upload {kode}"],
            widths=0.55,
        )

        for kotak, warna_kotak in zip(box["boxes"], warna):
            kotak.set_facecolor(warna_kotak)
            kotak.set_alpha(0.35)

        for posisi, (nilai, warna_titik) in enumerate(zip(semua_data, warna), start=1):
            jitter = np.random.normal(0, 0.035, len(nilai))
            ax.scatter(posisi + jitter, nilai, color=warna_titik, s=22, alpha=0.8)

        ax.set_title(fitur)
        ax.set_ylabel("Nilai Fitur")
        ax.set_xlabel("Jenis Sampah")
        ax.grid(axis="y", alpha=0.3)

    axes[5].axis("off")

    fig.suptitle(f"Perbandingan Ekstraksi Fitur Bentuk - {kode}", fontsize=16)

    fig.tight_layout()

    nama_grafik = f"{Path(nama_file).stem}_{kode}.png"

    fig.savefig(VISUALISASI_DIR / nama_grafik, dpi=150, bbox_inches="tight")

    plt.close(fig)

    return nama_grafik


@app.route("/", methods=["GET", "POST"])
def home():
    hasil = None
    error = None

    if request.method == "POST":
        foto = request.files.get("foto")

        if not foto or foto.filename == "":
            error = "Pilih foto terlebih dahulu."

        else:
            ekstensi = Path(foto.filename).suffix.lower()

            if ekstensi not in [".jpg", ".jpeg", ".png"]:
                error = "Format harus JPG, JPEG, atau PNG."

            else:
                nama_file = secure_filename(foto.filename)
                nama_unik = f"{uuid.uuid4().hex}_{nama_file}"
                lokasi = UPLOAD_DIR / nama_unik

                foto.save(lokasi)

                try:
                    hasil_pengujian = {}

                    # Menjalankan ketiga konfigurasi
                    for konfigurasi in ["K1", "K2", "K3", "K4"]:

                        # Preprocessing dan ekstraksi fitur
                        fitur_baru = ekstraksi_fitur(lokasi, konfigurasi)

                        # Klasifikasi berdasarkan dataset CSV
                        referensi, jarak = bandingkan_csv(fitur_baru)

                        # Membuat grafik perbandingan untuk konfigurasi ini
                        nama_grafik = buat_visualisasi(
                            fitur_baru, konfigurasi, nama_unik
                        )

                        # Menyiapkan lima fitur bentuk
                        fitur_tampil = [
                            {"nama": nama, "nilai": fitur_baru[nama]} for nama in FITUR
                        ]

                        # Menyiapkan gambar setiap tahap preprocessing
                        tahapan_tampil = []

                        nama_tahap = {
                            "01_kanvas": "Resize dan Kanvas Putih",
                            "02_grabcut": "Segmentasi GrabCut",
                            "02_segmentasi_u2net": "Segmentasi U2Net",
                            "03_alpha_mask": "Alpha Mask",
                            "04_binary_mask": "Binary Threshold",
                            "02_grayscale": "Grayscale",
                            "03_gaussian_blur": "Gaussian Blur",
                            "04_grabcut": "Segmentasi GrabCut",
                            "05_closing": "Morphological Closing",
                            "06_opening": "Morphological Opening",
                            "07_kontur": "Deteksi Kontur",
                        }

                        for nama, file in fitur_baru["tahapan"].items():
                            tahapan_tampil.append(
                                {
                                    "judul": nama_tahap.get(
                                        nama, nama.replace("_", " ").title()
                                    ),
                                    "gambar": url_for(
                                        "static", filename=f"proses/{file}"
                                    ),
                                }
                            )

                        # Mengambil gambar hasil deteksi kontur
                        gambar_kontur = next(
                            (
                                tahap["gambar"]
                                for tahap in tahapan_tampil
                                if tahap["judul"] == "Deteksi Kontur"
                            ),
                            None,
                        )

                        # Menyimpan hasil konfigurasi
                        hasil_pengujian[konfigurasi] = {
                            "kelas": referensi["kelas"].capitalize(),
                            "nama_referensi": referensi["nama"],
                            "jarak": jarak,
                            "fitur": fitur_tampil,
                            "tahapan": tahapan_tampil,
                            "visualisasi": gambar_kontur,
                            "grafik": url_for(
                                "static", filename=f"visualisasi/{nama_grafik}"
                            ),
                        }

                    # Menyimpan hasil seluruh konfigurasi
                    hasil = {
                        "foto_asli": url_for("static", filename=f"uploads/{nama_unik}"),
                        "pengujian": hasil_pengujian,
                    }

                except Exception as e:
                    error = f"Pengujian gagal: {str(e)}"

    return render_template("index.html", hasil=hasil, error=error)


if __name__ == "__main__":
    app.run(debug=True)
