
import cv2
from pathlib import Path

FOLDER_DATASET = Path("dataset/kaleng")

jumlah = 0

for folder in sorted(FOLDER_DATASET.iterdir()):
    if not folder.is_dir():
        continue

    # Lewati folder duplikat versi 1024
    if folder.name.endswith("_1024"):
        continue

    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        citra = cv2.imread(str(path))

        if citra is None:
            print("Gagal membaca:", path)
            continue

        citra_gray = cv2.cvtColor(
            citra,
            cv2.COLOR_BGR2GRAY
        )

        jumlah += 1

        print("Nama file:", path.name)
        print("Folder:", folder.name)
        print("Ukuran gambar:", citra.shape)
        print("Berhasil dibaca:", citra_gray.shape)
        print("------------------------")

print("Total gambar berhasil dibaca:", jumlah)
