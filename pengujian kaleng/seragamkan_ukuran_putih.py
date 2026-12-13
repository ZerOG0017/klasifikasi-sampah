
import cv2
import numpy as np
import os
import glob

folder_input = "dataset/kaleng/background_putih"
folder_output = "dataset/kaleng/background_putih_1024"

ukuran_target = 1024

os.makedirs(folder_output, exist_ok=True)

daftar_foto = []

for ekstensi in ["*.jpg", "*.jpeg", "*.png"]:
    daftar_foto.extend(glob.glob(os.path.join(folder_input, ekstensi)))

jumlah_berhasil = 0

for path in daftar_foto:
    gambar = cv2.imread(path)

    if gambar is None:
        print(f"Gagal membaca: {path}")
        continue

    tinggi, lebar = gambar.shape[:2]

    skala = min(ukuran_target / lebar, ukuran_target / tinggi)

    lebar_baru = int(lebar * skala)
    tinggi_baru = int(tinggi * skala)

    gambar_ubah = cv2.resize(
        gambar,
        (lebar_baru, tinggi_baru),
        interpolation=cv2.INTER_AREA
    )

    kanvas = np.full(
        (ukuran_target, ukuran_target, 3),
        255,
        dtype=np.uint8
    )

    x = (ukuran_target - lebar_baru) // 2
    y = (ukuran_target - tinggi_baru) // 2

    kanvas[y:y + tinggi_baru, x:x + lebar_baru] = gambar_ubah

    nama_file = os.path.basename(path)
    path_simpan = os.path.join(folder_output, nama_file)

    cv2.imwrite(path_simpan, kanvas)

    print(f"{nama_file}: {lebar}x{tinggi} -> 1024x1024")
    jumlah_berhasil += 1

print(f"\nJumlah foto berhasil: {jumlah_berhasil}")
print(f"Hasil disimpan di: {folder_output}")
