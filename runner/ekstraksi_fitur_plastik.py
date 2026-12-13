
import cv2
import numpy as np
import csv
from pathlib import Path
from PIL import Image
from rembg import remove, new_session

BASE_DIR = Path(__file__).resolve().parent.parent

session = new_session("u2net")

daftar_folder = [
    (
        BASE_DIR / "dataset/plastik/background_alami_1024",
        "background_alami"
    ),
    (
        BASE_DIR / "dataset/plastik/background_putih_1024",
        "background_putih"
    )
]

folder_output = BASE_DIR / "hasil_ekstraksi"
folder_output.mkdir(parents=True, exist_ok=True)

CSV_PATH = folder_output / "fitur_plastik.csv"

data_hasil = []

for folder_input, background in daftar_folder:
    daftar_foto = sorted(
        list(folder_input.glob("*.jpg")) +
        list(folder_input.glob("*.jpeg")) +
        list(folder_input.glob("*.png"))
    )

    print("\nBACKGROUND:", background.upper())
    print("Jumlah foto:", len(daftar_foto))

    for path in daftar_foto:
        gambar = cv2.imread(str(path))

        if gambar is None:
            print("Gagal membaca:", path.name)
            continue

        gambar_rgb = cv2.cvtColor(
            gambar,
            cv2.COLOR_BGR2RGB
        )

        gambar_pil = Image.fromarray(gambar_rgb)

        hasil = remove(gambar_pil, session=session)
        mask = np.array(hasil.getchannel("A"))

        _, mask = cv2.threshold(
            mask, 128, 255, cv2.THRESH_BINARY
        )

        kontur, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not kontur:
            print("Objek tidak ditemukan:", path.name)
            continue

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

        data_hasil.append([
            path.name,
            "plastik",
            background,
            area_normal,
            perimeter_normal,
            aspect_ratio,
            circularity,
            solidity
        ])

        print(
            f"{path.name} | "
            f"Area: {area_normal:.4f} | "
            f"Perimeter: {perimeter_normal:.4f} | "
            f"Aspect Ratio: {aspect_ratio:.4f} | "
            f"Circularity: {circularity:.4f} | "
            f"Solidity: {solidity:.4f}"
        )

with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as file:
    penulis = csv.writer(file)

    penulis.writerow([
        "Nama Foto",
        "Kelas",
        "Background",
        "Area",
        "Perimeter",
        "Aspect Ratio",
        "Circularity",
        "Solidity"
    ])

    penulis.writerows(data_hasil)

print("\n==============================")
print("JUMLAH DATA:", len(data_hasil))
print("HASIL:", CSV_PATH)
print("==============================")
