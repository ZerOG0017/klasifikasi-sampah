import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from rembg import remove, new_session

BASE_DIR = Path(__file__).resolve().parent.parent
session = new_session("u2net")

daftar_folder = [
    (
        BASE_DIR / "dataset/plastik/background_alami_1024",
        BASE_DIR / "hasil_kontur_plastik/background_alami"
    ),
    (
        BASE_DIR / "dataset/plastik/background_putih_1024",
        BASE_DIR / "hasil_kontur_plastik/background_putih"
    )
]

for folder_input, folder_output in daftar_folder:
    folder_output.mkdir(parents=True, exist_ok=True)

    daftar_foto = sorted(
        list(folder_input.glob("*.jpg")) +
        list(folder_input.glob("*.jpeg")) +
        list(folder_input.glob("*.png"))
    )

    daftar_mask = []
    daftar_kontur = []

    print("\nBACKGROUND:", folder_input.name)
    print("Jumlah foto:", len(daftar_foto))

    for path in daftar_foto:
        gambar = cv2.imread(str(path))

        if gambar is None:
            print("Gagal membaca:", path.name)
            continue

        gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)
        hasil = remove(Image.fromarray(gambar_rgb), session=session)

        mask = np.array(hasil.getchannel("A"))
        _, mask = cv2.threshold(mask, 128, 255, cv2.THRESH_BINARY)

        kontur, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not kontur:
            print("Objek tidak ditemukan:", path.name)
            continue

        objek = max(kontur, key=cv2.contourArea)

        hasil_kontur = gambar.copy()
        cv2.drawContours(hasil_kontur, [objek], -1, (0, 255, 0), 3)

        daftar_mask.append((path.name, mask))
        daftar_kontur.append((path.name, hasil_kontur))

        print("Berhasil:", path.name)

    def gabungkan(daftar, nama, mode):
        kolom = 3
        lebar = 300
        tinggi = 300
        label = 35
        baris = int(np.ceil(len(daftar) / kolom))

        if mode == "mask":
            canvas = np.zeros(
                (baris * (tinggi + label), kolom * lebar),
                dtype=np.uint8
            )
            warna = 255
        else:
            canvas = np.full(
                (baris * (tinggi + label), kolom * lebar, 3),
                255,
                dtype=np.uint8
            )
            warna = (0, 0, 0)

        for i, (nama_foto, gambar) in enumerate(daftar):
            x = (i % kolom) * lebar
            y = (i // kolom) * (tinggi + label)

            h, w = gambar.shape[:2]
            skala = min(lebar / w, tinggi / h)

            nw = int(w * skala)
            nh = int(h * skala)

            gambar = cv2.resize(gambar, (nw, nh))

            px = x + (lebar - nw) // 2
            py = y + label + (tinggi - nh) // 2

            canvas[py:py + nh, px:px + nw] = gambar

            cv2.putText(
                canvas, nama_foto, (x + 5, y + 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, warna, 1
            )

        cv2.imwrite(str(folder_output / nama), canvas)

    if daftar_mask:
        gabungkan(daftar_mask, "gabungan_mask.jpg", "mask")
        gabungkan(daftar_kontur, "gabungan_kontur.jpg", "kontur")

    print("Berhasil diproses:", len(daftar_mask))
    print("Hasil:", folder_output)

print("\nSEGMENTASI SELESAI")