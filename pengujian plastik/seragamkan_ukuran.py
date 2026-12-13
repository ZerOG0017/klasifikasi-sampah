
import cv2
import os
import glob

ukuran_target = 1024

daftar_folder = [
    (
        "dataset/plastik/background_alami",
        "dataset/plastik/background_alami_1024"
    ),
    (
        "dataset/plastik/background_putih",
        "dataset/plastik/background_putih_1024"
    )
]

for folder_input, folder_output in daftar_folder:
    os.makedirs(folder_output, exist_ok=True)

    daftar_foto = []

    for ekstensi in ["*.jpg", "*.jpeg", "*.png"]:
        daftar_foto.extend(
            glob.glob(os.path.join(folder_input, ekstensi))
        )

    berhasil = 0

    print("\nBACKGROUND:", folder_input)
    print("Jumlah foto:", len(daftar_foto))

    for path in daftar_foto:
        gambar = cv2.imread(path)

        if gambar is None:
            print("Gagal membaca:", path)
            continue

        tinggi, lebar = gambar.shape[:2]

        skala = min(
            ukuran_target / lebar,
            ukuran_target / tinggi
        )

        lebar_baru = int(lebar * skala)
        tinggi_baru = int(tinggi * skala)

        gambar_resize = cv2.resize(
            gambar,
            (lebar_baru, tinggi_baru),
            interpolation=cv2.INTER_AREA
        )

        kanvas = cv2.UMat(
            1024, 1024, cv2.CV_8UC3
        ).get()

        kanvas[:] = 255

        x = (ukuran_target - lebar_baru) // 2
        y = (ukuran_target - tinggi_baru) // 2

        kanvas[
            y:y + tinggi_baru,
            x:x + lebar_baru
        ] = gambar_resize

        nama = os.path.basename(path)

        cv2.imwrite(
            os.path.join(folder_output, nama),
            kanvas
        )

        print(
            f"{nama}: {lebar}x{tinggi} -> 1024x1024"
        )

        berhasil += 1

    print("Jumlah foto berhasil:", berhasil)
    print("Hasil disimpan di:", folder_output)

print("\nSTANDARDISASI SELESAI")
