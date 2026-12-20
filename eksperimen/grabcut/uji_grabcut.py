import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))
from pathlib import Path
import cv2

from preprocessing.resize import resize_dan_kanvas
from preprocessing.eksperimen_grabcut import segmentasi_grabcut
from preprocessing.kontur_grabcut import deteksi_kontur_grabcut
from preprocessing.fitur_bentuk import ekstraksi_fitur_bentuk


# Cari foto kaleng
folder_dataset = Path("dataset/kaleng")
daftar_foto = []

for ekstensi in ["*.jpg", "*.jpeg", "*.png"]:
    daftar_foto.extend(folder_dataset.rglob(ekstensi))

if not daftar_foto:
    raise ValueError("Dataset kaleng tidak ditemukan.")

path_gambar = daftar_foto[0]
print(f"Menguji: {path_gambar}")

gambar = cv2.imread(str(path_gambar))

if gambar is None:
    raise ValueError("Gambar gagal dibaca.")

# 1. Resize
kanvas = resize_dan_kanvas(gambar)

# 2. GrabCut
mask, hasil = segmentasi_grabcut(kanvas)

# 3. Deteksi kontur
objek, mask_bersih, hasil_kontur = deteksi_kontur_grabcut(
    mask,
    kanvas
)

# 4. Ekstraksi fitur
fitur = ekstraksi_fitur_bentuk(objek)

# 5. Simpan hasil
folder_output = Path("hasil_eksperimen/grabcut")
folder_output.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(folder_output / "mask_grabcut.png"), mask)
cv2.imwrite(str(folder_output / "hasil_grabcut.png"), hasil)
cv2.imwrite(str(folder_output / "mask_bersih.png"), mask_bersih)
cv2.imwrite(str(folder_output / "kontur_grabcut.png"), hasil_kontur)

# 6. Tampilkan fitur
print("\n=== HASIL EKSTRAKSI FITUR ===")

for nama, nilai in fitur.items():
    print(f"{nama}: {nilai}")

print("\nEksperimen selesai.")
print(f"Hasil tersimpan di: {folder_output}")
