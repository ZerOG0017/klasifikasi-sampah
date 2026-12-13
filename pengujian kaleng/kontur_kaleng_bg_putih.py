
import cv2
import numpy as np
import os
import glob

folder_input = "dataset/kaleng/background_putih_1024"
folder_output = "hasil_kontur_kaleng/background_putih"

os.makedirs(folder_output, exist_ok=True)

daftar_foto = sorted(
    glob.glob(os.path.join(folder_input, "*.jpg")) +
    glob.glob(os.path.join(folder_input, "*.jpeg")) +
    glob.glob(os.path.join(folder_input, "*.png"))
)

hasil_kontur = []
hasil_mask = []

for path in daftar_foto:
    nama_file = os.path.basename(path)
    gambar = cv2.imread(path)

    if gambar is None:
        print("Gagal membaca:", nama_file)
        continue

    tinggi, lebar = gambar.shape[:2]

    print("Memproses:", nama_file)

    abu = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(abu, (5, 5), 0)

    _, mask = cv2.threshold(
        blur,
        200,
        255,
        cv2.THRESH_BINARY_INV
    )

    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    kernel_erosi = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.erode(
        mask,
        kernel_erosi,
        iterations=1
    )

    kontur, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not kontur:
        print("Kontur tidak ditemukan.")
        continue

    kontur_terbesar = max(
        kontur,
        key=cv2.contourArea
    )

    luas = cv2.contourArea(kontur_terbesar)

    if luas < lebar * tinggi * 0.005:
        print("Objek terlalu kecil.")
        continue

    mask_final = np.zeros(
        (tinggi, lebar),
        dtype=np.uint8
    )

    cv2.drawContours(
        mask_final,
        [kontur_terbesar],
        -1,
        255,
        cv2.FILLED
    )

    hasil = gambar.copy()

    cv2.drawContours(
        hasil,
        [kontur_terbesar],
        -1,
        (0, 255, 0),
        3
    )

    ukuran = 300

    hasil_kecil = cv2.resize(
        hasil,
        (ukuran, ukuran)
    )

    mask_kecil = cv2.resize(
        mask_final,
        (ukuran, ukuran),
        interpolation=cv2.INTER_NEAREST
    )

    kotak_kontur = np.zeros(
        (350, 330, 3),
        dtype=np.uint8
    )

    kotak_mask = np.zeros(
        (350, 330),
        dtype=np.uint8
    )

    kotak_kontur[40:340, 15:315] = hasil_kecil
    kotak_mask[40:340, 15:315] = mask_kecil

    cv2.putText(
        kotak_kontur,
        nama_file,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    cv2.putText(
        kotak_mask,
        nama_file,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        255,
        1
    )

    hasil_kontur.append(kotak_kontur)
    hasil_mask.append(kotak_mask)

    print("Berhasil.")

if hasil_kontur:
    kolom = 3
    baris = (len(hasil_kontur) + kolom - 1) // kolom

    gabungan_kontur = np.zeros(
        (baris * 350, kolom * 330, 3),
        dtype=np.uint8
    )

    gabungan_mask = np.zeros(
        (baris * 350, kolom * 330),
        dtype=np.uint8
    )

    for i in range(len(hasil_kontur)):
        y = (i // kolom) * 350
        x = (i % kolom) * 330

        gabungan_kontur[y:y+350, x:x+330] = hasil_kontur[i]
        gabungan_mask[y:y+350, x:x+330] = hasil_mask[i]

    cv2.imwrite(
        os.path.join(folder_output, "gabungan_kontur.jpg"),
        gabungan_kontur
    )

    cv2.imwrite(
        os.path.join(folder_output, "gabungan_mask.jpg"),
        gabungan_mask
    )

    print("\n==============================")
    print("JUMLAH FOTO:", len(daftar_foto))
    print("BERHASIL:", len(hasil_kontur))
    print("GAGAL:", len(daftar_foto) - len(hasil_kontur))
    print("HASIL:", folder_output)
    print("==============================")

    cv2.imshow("Gabungan Kontur Background Putih", gabungan_kontur)
    cv2.imshow("Gabungan Mask Background Putih", gabungan_mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

else:
    print("Tidak ada foto yang berhasil diproses.")
