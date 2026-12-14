
from flask import Flask, request, render_template, url_for
from preprocessing.pipeline import jalankan_preprocessing
from werkzeug.utils import secure_filename
from pathlib import Path
import cv2
import uuid

from preprocessing.fitur_bentuk import ekstraksi_fitur_bentuk
from klasifikasi import bandingkan_csv, FITUR

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "static" / "uploads"
PROSES_DIR = BASE_DIR / "static" / "proses"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROSES_DIR.mkdir(parents=True, exist_ok=True)


def ekstraksi_fitur(lokasi):
    """
    Menjalankan preprocessing melalui pipeline.py,
    kemudian menghitung lima fitur bentuk objek.
    """

    path_gambar = Path(lokasi)
    gambar = cv2.imread(str(path_gambar))

    if gambar is None:
        raise ValueError("Foto tidak berhasil dibaca.")

    folder_proses = PROSES_DIR / path_gambar.stem

    hasil = jalankan_preprocessing(gambar, folder_proses)

    objek = hasil["objek"]
    fitur = ekstraksi_fitur_bentuk(objek)

    tahapan = {
        nama: f"{path_gambar.stem}/{file}"
        for nama, file in hasil["tahapan"].items()
    }

    return {
        **fitur,
        "tahapan": tahapan
    }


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
                    fitur_baru = ekstraksi_fitur(lokasi)
                    referensi, jarak = bandingkan_csv(fitur_baru)

                    daftar_tahapan = [
                        ("01_kanvas", "Resize dan Kanvas Putih"),
                        ("02_segmentasi_u2net", "Segmentasi U2Net"),
                        ("03_alpha_mask", "Alpha Mask"),
                        ("04_binary_mask", "Binary Mask / Thresholding"),
                        ("05_kontur", "Deteksi Kontur")
                    ]

                    tahapan_tampil = []

                    for nama, judul in daftar_tahapan:
                        lokasi_gambar = fitur_baru["tahapan"][nama]

                        tahapan_tampil.append({
                            "judul": judul,
                            "gambar": url_for(
                                "static",
                                filename=f"proses/{lokasi_gambar}"
                            )
                        })

                    fitur_tampil = [
                        {
                            "nama": nama,
                            "nilai": fitur_baru[nama]
                        }
                        for nama in FITUR
                    ]

                    hasil = {
                        "foto_asli": url_for(
                            "static",
                            filename=f"uploads/{nama_unik}"
                        ),
                        "tahapan": tahapan_tampil,
                        "fitur": fitur_tampil,
                        "kelas": referensi["kelas"].capitalize(),
                        "nama_referensi": referensi["nama"],
                        "jarak": jarak
                    }

                except Exception as e:
                    error = f"Pengujian gagal: {str(e)}"

    return render_template(
        "index.html",
        hasil=hasil,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
