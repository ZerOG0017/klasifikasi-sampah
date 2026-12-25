
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

daftar_folder = [
    (
        BASE_DIR / "dataset/kaca/background_alami",
        BASE_DIR / "dataset/kaca/background_alami_1024"
    ),
    (
        BASE_DIR / "dataset/kaca/background_putih",
        BASE_DIR / "dataset/kaca/background_putih_1024"
    )
]

UKURAN = 1024

for folder_input, folder_output in daftar_folder:
    folder_output.mkdir(parents=True, exist_ok=True)

    daftar_foto = sorted(
        list(folder_input.glob("*.jpg")) +
        list(folder_input.glob("*.jpeg")) +
        list(folder_input.glob("*.png"))
    )

    print("\nBACKGROUND:", folder_input.name)
    print("Jumlah foto:", len(daftar_foto))

    for path in daftar_foto:
        gambar = cv2.imread(str(path))

        if gambar is None:
            print("Gagal membaca:", path.name)
            continue

        tinggi, lebar = gambar.shape[:2]
        skala = min(UKURAN / lebar, UKURAN / tinggi)

        lebar_baru = int(lebar * skala)
        tinggi_baru = int(tinggi * skala)

        gambar_resize = cv2.resize(
            gambar,
            (lebar_baru, tinggi_baru),
            interpolation=cv2.INTER_AREA
        )

        kanvas = np.ones(
            (UKURAN, UKURAN, 3), dtype=np.uint8
        ) * 255

        x = (UKURAN - lebar_baru) // 2
        y = (UKURAN - tinggi_baru) // 2

        kanvas[y:y + tinggi_baru, x:x + lebar_baru] = gambar_resize

        cv2.imwrite(str(folder_output / path.name), kanvas)
        print("Berhasil:", path.name)

    print("Hasil:", folder_output)

print("\nRESIZE SELESAI")
