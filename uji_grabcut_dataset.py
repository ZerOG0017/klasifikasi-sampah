from pathlib import Path
import cv2
import csv

from preprocessing.resize import resize_dan_kanvas
from preprocessing.eksperimen_grabcut import segmentasi_grabcut
from preprocessing.kontur_grabcut import deteksi_kontur_grabcut
from preprocessing.fitur_bentuk import ekstraksi_fitur_bentuk

FOLDER_DATASET = Path("dataset/kaleng")
FOLDER_OUTPUT = Path("hasil_eksperimen/grabcut_dataset")

FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)

daftar_foto = []

for folder in FOLDER_DATASET.iterdir():
    if not folder.is_dir():
        continue

    # Lewati folder hasil resize
    if folder.name.endswith("_1024"):
        continue

    for ekstensi in ["*.jpg", "*.jpeg", "*.png"]:
        daftar_foto.extend(folder.glob(ekstensi))

daftar_foto.sort()
if not daftar_foto:
    raise ValueError("Dataset kaleng tidak ditemukan.")

hasil_data = []
berhasil = 0
gagal = 0

for path in daftar_foto:
    try:
        gambar = cv2.imread(str(path))

        if gambar is None:
            raise ValueError("Gambar gagal dibaca")

        kanvas = resize_dan_kanvas(gambar)

        mask, hasil = segmentasi_grabcut(kanvas)

        objek, mask_bersih, kontur = deteksi_kontur_grabcut(mask, kanvas)

        fitur = ekstraksi_fitur_bentuk(objek)

        hasil_data.append({"Nama Foto": path.name, **fitur})

        berhasil += 1
        print(f"[BERHASIL] {path.name}")

    except Exception as e:
        gagal += 1
        print(f"[GAGAL] {path.name}: {e}")


if hasil_data:
    kolom = list(hasil_data[0].keys())

    with open(
        FOLDER_OUTPUT / "hasil_fitur_grabcut.csv", "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=kolom)
        writer.writeheader()
        writer.writerows(hasil_data)


print("\n=== RINGKASAN PENGUJIAN ===")
print(f"Total foto : {len(daftar_foto)}")
print(f"Berhasil   : {berhasil}")
print(f"Gagal      : {gagal}")
print(f"CSV        : {FOLDER_OUTPUT / 'hasil_fitur_grabcut.csv'}")
