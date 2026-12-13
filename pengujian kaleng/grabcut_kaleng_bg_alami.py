
import cv2
import numpy as np
import os
import glob
from rembg import remove, new_session
from PIL import Image

folder_input = "dataset/kaleng/background_alami_1024"
folder_output = "hasil_kontur_kaleng/background_alami"

os.makedirs(folder_output, exist_ok=True)

daftar_foto = sorted(
    glob.glob(os.path.join(folder_input, "*.jpg")) +
    glob.glob(os.path.join(folder_input, "*.jpeg")) +
    glob.glob(os.path.join(folder_input, "*.png"))
)

session = new_session("u2net")

hasil_kontur = []
hasil_mask = []

for path in daftar_foto:
    nama_file = os.path.basename(path)

    print("\nMemproses:", nama_file)

    try:
        gambar_pil = Image.open(path).convert("RGB")
        hasil_pil = remove(gambar_pil, session=session)

        mask = np.array(hasil_pil.getchannel("A"))

    except Exception as error:
        print("Gagal memisahkan objek:", error)
        continue

    gambar = cv2.imread(path)

    if gambar is None:
        print("Gagal membaca:", nama_file)
        continue

    tinggi, lebar = gambar.shape[:2]

    mask = cv2.resize(
        mask,
        (lebar, tinggi)
    )

    _, mask_objek = cv2.threshold(
        mask,
        128,
        255,
        cv2.THRESH_BINARY
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    mask_objek = cv2.morphologyEx(
        mask_objek,
        cv2.MORPH_CLOSE,
        kernel
    )

    kontur, _ = cv2.findContours(
        mask_objek,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not kontur:
        print("Objek tidak ditemukan.")
        continue

    kontur_terbesar = max(
        kontur,
        key=cv2.contourArea
    )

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

    cv2.imshow("Gabungan Kontur", gabungan_kontur)
    cv2.imshow("Gabungan Mask", gabungan_mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

else:
    print("Tidak ada foto yang berhasil diproses.")
