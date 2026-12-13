
import csv
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE_KALENG = BASE_DIR / "hasil_ekstraksi" / "fitur_kaleng.csv"
FILE_PLASTIK = BASE_DIR / "hasil_ekstraksi" / "fitur_plastik.csv"

OUTPUT_CSV = BASE_DIR / "hasil_ekstraksi" / "fitur_kaleng_plastik.csv"
OUTPUT_GRAFIK = BASE_DIR / "hasil_ekstraksi" / "perbandingan_kaleng_plastik.png"

FITUR = [
    "Area",
    "Perimeter",
    "Aspect Ratio",
    "Circularity",
    "Solidity"
]

KOLOM = [
    "Nama Foto",
    "Kelas",
    "Background",
    "Area",
    "Perimeter",
    "Aspect Ratio",
    "Circularity",
    "Solidity"
]

data = {
    "kaleng": {fitur: [] for fitur in FITUR},
    "plastik": {fitur: [] for fitur in FITUR}
}

semua_data = []

for file_csv in [FILE_KALENG, FILE_PLASTIK]:
    with open(file_csv, "r", newline="", encoding="utf-8-sig") as file:
        pembaca = csv.DictReader(file)

        for baris in pembaca:
            kelas = baris["Kelas"].lower()

            if kelas not in data:
                continue

            semua_data.append(baris)

            for fitur in FITUR:
                data[kelas][fitur].append(float(baris[fitur]))

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as file:
    penulis = csv.DictWriter(file, fieldnames=KOLOM)
    penulis.writeheader()
    penulis.writerows(semua_data)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for i, fitur in enumerate(FITUR):
    ax = axes[i]

    nilai_kaleng = data["kaleng"][fitur]
    nilai_plastik = data["plastik"][fitur]

    ax.boxplot(
        [nilai_kaleng, nilai_plastik],
        tick_labels=["Kaleng", "Plastik"],
        widths=0.5
    )

    ax.scatter(
        [1] * len(nilai_kaleng),
        nilai_kaleng
    )

    ax.scatter(
        [2] * len(nilai_plastik),
        nilai_plastik
    )

    ax.set_title(fitur)
    ax.set_xlabel("Jenis Sampah")
    ax.set_ylabel("Nilai Fitur")
    ax.grid(axis="y", alpha=0.5)

axes[5].axis("off")

fig.suptitle(
    "Perbandingan Ekstraksi Fitur Bentuk Kaleng dan Plastik",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_GRAFIK,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n==============================")
print("PERBANDINGAN SELESAI")
print("Jumlah data kaleng:", len(data["kaleng"]["Area"]))
print("Jumlah data plastik:", len(data["plastik"]["Area"]))
print("Total data:", len(semua_data))
print("CSV:", OUTPUT_CSV)
print("Grafik:", OUTPUT_GRAFIK)
print("==============================")
