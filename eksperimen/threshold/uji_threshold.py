import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))
from pathlib import Path
import cv2

from preprocessing.resize import resize_dan_kanvas
from preprocessing.grayscale import ubah_grayscale
from preprocessing.gaussian_blur import gaussian_blur
from preprocessing.eksperimen_threshold import eksperimen_threshold


# Folder dataset Kaleng
BASE_DATASET = Path("dataset/kaleng")

DAFTAR_FOLDER = [
    BASE_DATASET / "background_alami",
    BASE_DATASET / "background_alami_1024",
    BASE_DATASET / "background_putih",
    BASE_DATASET / "background_putih_1024"
]

# Cari seluruh foto
daftar_foto = []

for folder in DAFTAR_FOLDER:
    if folder.exists():
        for ekstensi in ["*.jpg", "*.jpeg", "*.png"]:
            daftar_foto.extend(folder.glob(ekstensi))

if not daftar_foto:
    raise ValueError("Tidak ada foto Kaleng yang ditemukan.")

# Gunakan foto pertama
path_gambar = daftar_foto[0]

print(f"Menguji gambar: {path_gambar}")

gambar = cv2.imread(str(path_gambar))

if gambar is None:
    raise ValueError("Gambar gagal dibaca.")

kanvas = resize_dan_kanvas(gambar)
gray = ubah_grayscale(kanvas)
blur = gaussian_blur(gray)

eksperimen_threshold(
    blur,
    "hasil_eksperimen/threshold"
)

print("Eksperimen selesai.")
