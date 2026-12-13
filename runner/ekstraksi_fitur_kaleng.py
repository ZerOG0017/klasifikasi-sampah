
import cv2
import numpy as np
import os
import glob
import csv
from rembg import remove, new_session
from PIL import Image

folder_dataset = {
    "background_alami": "dataset/kaleng/background_alami_1024",
    "background_putih": "dataset/kaleng/background_putih_1024"
}

hasil_fitur = []

session = new_session("u2net")

for sumber, folder in folder_dataset.items():

    daftar_foto = []

    for ekstensi in ["*.jpg", "*.jpeg", "*.png"]:
        daftar_foto.extend(
            glob.glob(os.path.join(folder, ekstensi))
        )

    daftar_foto = sorted(daftar_foto)

    print(f"\nBACKGROUND: {sumber.upper()}")
    print("Jumlah foto:", len(daftar_foto))

    for path in daftar_foto:

        nama_file = os.path.basename(path)

        print("Memproses:", nama_file)

        gambar = cv2.imread(path)

        if gambar is None:
            print("Gagal membaca foto.")
            continue

        try:
            gambar_pil = Image.open(path).convert("RGB")
            hasil_segmentasi = remove(
                gambar_pil,
                session=session
            )

            mask = np.array(
                hasil_segmentasi.getchannel("A")
            )

        except Exception as error:
            print("Segmentasi gagal:", error)
            continue

        tinggi, lebar = mask.shape

        _, mask = cv2.threshold(
            mask,
            128,
            255,
            cv2.THRESH_BINARY
        )

        kontur, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not kontur:
            print("Objek tidak ditemukan.")
            continue

        objek = max(
            kontur,
            key=cv2.contourArea
        )

        area = cv2.contourArea(objek)
        perimeter = cv2.arcLength(objek, True)

        kotak = cv2.minAreaRect(objek)
        sisi1, sisi2 = kotak[1]

        if min(sisi1, sisi2) > 0:
            aspect_ratio = max(sisi1, sisi2) / min(sisi1, sisi2)
        else:
            aspect_ratio = 0

        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
        else:
            circularity = 0

        hull = cv2.convexHull(objek)
        area_hull = cv2.contourArea(hull)

        if area_hull > 0:
            solidity = area / area_hull
        else:
            solidity = 0

        area_normal = area / (lebar * tinggi)
        perimeter_normal = perimeter / np.sqrt(lebar * tinggi)

        hasil_fitur.append([
            nama_file,
            "kaleng",
            sumber,
            round(area_normal, 6),
            round(perimeter_normal, 6),
            round(aspect_ratio, 4),
            round(circularity, 4),
            round(solidity, 4)
        ])

        print(
            f"Area: {area_normal:.4f} | "
            f"Perimeter: {perimeter_normal:.4f} | "
            f"Aspect Ratio: {aspect_ratio:.4f} | "
            f"Circularity: {circularity:.4f} | "
            f"Solidity: {solidity:.4f}"
        )

folder_output = "hasil_ekstraksi"
os.makedirs(folder_output, exist_ok=True)

path_csv = os.path.join(
    folder_output,
    "fitur_kaleng.csv"
)

with open(
    path_csv,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Nama Foto",
        "Kelas",
        "Background",
        "Area",
        "Perimeter",
        "Aspect Ratio",
        "Circularity",
        "Solidity"
    ])

    writer.writerows(hasil_fitur)

print("\n==============================")
print("JUMLAH DATA:", len(hasil_fitur))
print("HASIL:", path_csv)
print("==============================")
 