import cv2
import os

folder = "dataset/kaleng"

jumlah = 0

for nama_file in os.listdir(folder):
    path = os.path.join(folder, nama_file)

    citra = cv2.imread(path)

    if citra is not None:
        citra_gray = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY)

        jumlah += 1

        print("Nama file:", nama_file)
        print("Ukuran gambar:", citra.shape)
        print("Berhasil dibaca:", citra_gray.shape)
        print("------------------------")

print("Total gambar berhasil dibaca:", jumlah)
