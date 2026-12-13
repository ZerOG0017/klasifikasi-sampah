
from flask import Flask, request
from werkzeug.utils import secure_filename
from pathlib import Path
from PIL import Image, ImageOps
from rembg import remove, new_session
import numpy as np
import cv2
import csv
import uuid
import os

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATHS = [
    BASE_DIR / "hasil_ekstraksi" / "fitur_kaleng.csv",
    BASE_DIR / "hasil_ekstraksi" / "fitur_plastik.csv"
]
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
KONTUR_DIR = BASE_DIR / "static" / "kontur"
KONTUR_DIR.mkdir(parents=True, exist_ok=True)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

session = new_session("u2net")

FITUR = [
    "Area",
    "Perimeter",
    "Aspect Ratio",
    "Circularity",
    "Solidity"
]



def ekstraksi_fitur(path):
    gambar = cv2.imread(str(path))

    if gambar is None:
        raise ValueError("Foto tidak berhasil dibaca.")

    tinggi, lebar = gambar.shape[:2]
    skala = min(1024 / lebar, 1024 / tinggi)

    lebar_baru = int(lebar * skala)
    tinggi_baru = int(tinggi * skala)

    gambar = cv2.resize(
        gambar,
        (lebar_baru, tinggi_baru),
        interpolation=cv2.INTER_AREA
    )

    kanvas = np.full((1024, 1024, 3), 255, dtype=np.uint8)

    x = (1024 - lebar_baru) // 2
    y = (1024 - tinggi_baru) // 2

    kanvas[y:y + tinggi_baru, x:x + lebar_baru] = gambar

    gambar_rgb = cv2.cvtColor(kanvas, cv2.COLOR_BGR2RGB)
    gambar_pil = Image.fromarray(gambar_rgb)

    hasil_segmentasi = remove(gambar_pil, session=session)
    mask = np.array(hasil_segmentasi.getchannel("A"))

    _, mask = cv2.threshold(
        mask, 128, 255, cv2.THRESH_BINARY
    )

    kontur, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not kontur:
        raise ValueError("Objek tidak berhasil ditemukan.")

    objek = max(kontur, key=cv2.contourArea)

    area = cv2.contourArea(objek)
    perimeter = cv2.arcLength(objek, True)

    kotak = cv2.minAreaRect(objek)
    sisi1, sisi2 = kotak[1]

    aspect_ratio = (
        max(sisi1, sisi2) / min(sisi1, sisi2)
        if min(sisi1, sisi2) > 0 else 0
    )

    circularity = (
        (4 * np.pi * area) / (perimeter ** 2)
        if perimeter > 0 else 0
    )

    hull = cv2.convexHull(objek)
    area_hull = cv2.contourArea(hull)

    solidity = (
        area / area_hull
        if area_hull > 0 else 0
    )

    area_normal = area / (1024 * 1024)
    perimeter_normal = perimeter / 1024

    hasil_kontur = kanvas.copy()
    cv2.drawContours(
        hasil_kontur,
        [objek],
        -1,
        (0, 255, 0),
        3
    )

    nama_kontur = f"{uuid.uuid4().hex}_kontur.jpg"
    nama_mask = f"{uuid.uuid4().hex}_mask.png"

    path_kontur = KONTUR_DIR / nama_kontur
    path_mask = KONTUR_DIR / nama_mask

    cv2.imwrite(str(path_kontur), hasil_kontur)
    cv2.imwrite(str(path_mask), mask)

    return {
        "Area": area_normal,
        "Perimeter": perimeter_normal,
        "Aspect Ratio": aspect_ratio,
        "Circularity": circularity,
        "Solidity": solidity,
        "nama_kontur": nama_kontur,
        "nama_mask": nama_mask
    }




def bandingkan_csv(fitur_baru):
    data = []

    for csv_path in CSV_PATHS:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"File {csv_path.name} tidak ditemukan."
            )

        with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:
            pembaca = csv.DictReader(file)

            for baris in pembaca:
                try:
                    nilai = [float(baris[nama]) for nama in FITUR]

                    data.append({
                        "nama": baris["Nama Foto"],
                        "kelas": baris["Kelas"],
                        "nilai": nilai
                    })
                except (ValueError, KeyError):
                    continue

    if not data:
        raise ValueError("Data fitur tidak tersedia.")

    referensi = np.array([item["nilai"] for item in data])

    standar = np.std(referensi, axis=0)
    standar[standar < 1e-8] = 1

    nilai_baru = np.array([
        fitur_baru[nama] for nama in FITUR
    ])

    jarak = np.sqrt(
        np.sum(((referensi - nilai_baru) / standar) ** 2, axis=1)
    )

    indeks = np.argmin(jarak)

    return data[indeks], float(jarak[indeks])


@app.route("/", methods=["GET", "POST"])
def home():
    hasil_html = ""

    if request.method == "POST":
        foto = request.files.get("foto")

        if not foto or foto.filename == "":
            hasil_html = "<p class='error'>Pilih foto terlebih dahulu.</p>"
        else:
            ekstensi = Path(foto.filename).suffix.lower()

            if ekstensi not in [".jpg", ".jpeg", ".png"]:
                hasil_html = "<p class='error'>Format harus JPG, JPEG, atau PNG.</p>"
            else:
                nama_file = secure_filename(foto.filename)
                nama_unik = f"{uuid.uuid4().hex}_{nama_file}"
                lokasi = UPLOAD_DIR / nama_unik

                foto.save(lokasi)

                try:
                    fitur_baru = ekstraksi_fitur(lokasi)
                    referensi, jarak = bandingkan_csv(fitur_baru)

                    tabel = ""

                    for nama in FITUR:
                        tabel += f"""
                        <tr>
                            <td>{nama}</td>
                            <td>{fitur_baru[nama]:.6f}</td>
                        </tr>
                        """

                  
                    hasil_html = f"""
                    <div class="hasil">
                        <h2>Hasil Pengujian</h2>

                        <h3>Foto Asli</h3>
                        <img src="/static/uploads/{nama_unik}" width="250">

                        <h3>Hasil Deteksi Kontur</h3>

                        <div style="display:flex; flex-wrap:wrap; gap:20px;">
                            <div>
                                <p>Mask Segmentasi</p>
                                <img src="/static/kontur/{fitur_baru['nama_mask']}" width="250">
                            </div>

                            <div>
                                <p>Garis Kontur</p>
                                <img src="/static/kontur/{fitur_baru['nama_kontur']}" width="250">
                            </div>
                        </div>

                        <h3>Fitur Foto</h3>
                        <table>
                            <tr><th>Fitur</th><th>Nilai</th></tr>
                            {tabel}
                        </table>

                        <h3>Hasil Klasifikasi</h3>
                        <p>Jenis sampah terdeteksi:
                        <b>{referensi['kelas'].capitalize()}</b></p>
                        <p>Foto referensi terdekat: <b>{referensi['nama']}</b></p>
                        <p>Jarak fitur: <b>{jarak:.4f}</b></p>
                        <p>Semakin kecil jarak, semakin mirip nilai fiturnya.</p>

                        <p class="peringatan">
                            Hasil klasifikasi berdasarkan kemiripan lima fitur bentuk
                            dengan dataset kaleng dan plastik.
                        </p>
                      </div>
                            """


                except Exception as error:
                    hasil_html = f"""
                    <p class="error">Pengujian gagal: {str(error)}</p>
                    """

    return f"""
    <!DOCTYPE html>
    <html lang="id">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Klasifikasi Sampah</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                background: #f2f4f8;
                margin: 0;
                padding: 30px;
            }}
            .container {{
                max-width: 700px;
                margin: auto;
                background: white;
                padding: 25px;
                border-radius: 12px;
            }}
            h1, h2 {{
                color: #173b68;
            }}
            input, button {{
                margin-top: 15px;
                padding: 12px;
            }}
            button {{
                background: #1769aa;
                color: white;
                border: 0;
                border-radius: 6px;
                cursor: pointer;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 15px;
            }}
            th, td {{
                padding: 10px;
                border: 1px solid #ddd;
                text-align: left;
            }}
            th {{
                background: #eaf1f8;
            }}
            .hasil {{
                margin-top: 30px;
                border-top: 1px solid #ddd;
                padding-top: 20px;
            }}
            .peringatan {{
                background: #fff4d6;
                padding: 12px;
                border-radius: 6px;
            }}
            .error {{
                color: #c62828;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Klasifikasi Jenis Sampah</h1>
            <p>Pengujian foto menggunakan ekstraksi fitur bentuk.</p>

            <form method="POST" enctype="multipart/form-data">
                <label>Pilih foto sampah:</label><br>
                <input type="file" name="foto" accept="image/jpeg,image/png" required>
                <br>
                <button type="submit">Uji Foto</button>
            </form>

            {hasil_html}
        </div>
    </body>
    </html>
    """


if __name__ == "__main__":
    app.run(debug=True)
