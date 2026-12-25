
import csv
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE_KALENG = BASE_DIR / "hasil_ekstraksi" / "fitur_kaleng.csv"
FILE_PLASTIK = BASE_DIR / "hasil_ekstraksi" / "fitur_plastik.csv"
FILE_KACA = BASE_DIR / "hasil_ekstraksi" / "fitur_kaca.csv"

OUTPUT_CSV = BASE_DIR / "hasil_ekstraksi" / "fitur_semua_kelas.csv"
OUTPUT_GRAFIK = BASE_DIR / "hasil_ekstraksi" / "perbandingan_semua_kelas.png"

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

KELAS = ["kaleng", "plastik", "kaca"]

data = {
    kelas: {fitur: [] for fitur in FITUR}
    for kelas in KELAS
}

semua_data = []

daftar_file = [
    FILE_KALENG,
    FILE_PLASTIK,
    FILE_KACA
]

for file_csv in daftar_file:
    if not file_csv.exists():
        print("File tidak ditemukan:", file_csv)
        continue

    with open(file_csv, "r", newline="", encoding="utf-8-sig") as file:
        pembaca = csv.DictReader(file)

        for baris in pembaca:
            kelas = baris["Kelas"].lower()

            if kelas not in data:
                continue

            semua_data.append({
                kolom: baris[kolom]
                for kolom in KOLOM
            })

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
    nilai_kaca = data["kaca"][fitur]

    daftar_nilai = [
        nilai_kaleng,
        nilai_plastik,
        nilai_kaca
    ]

    ax.boxplot(
        daftar_nilai,
        tick_labels=["Kaleng", "Plastik", "Kaca"],
        widths=0.5
    )

    for posisi, nilai in enumerate(daftar_nilai, start=1):
        ax.scatter(
            [posisi] * len(nilai),
            nilai
        )

    ax.set_title(fitur)
    ax.set_xlabel("Jenis Sampah")
    ax.set_ylabel("Nilai Fitur")
    ax.grid(axis="y", alpha=0.5)

axes[5].axis("off")

fig.suptitle(
    "Perbandingan Ekstraksi Fitur Bentuk Kaleng, Plastik, dan Kaca",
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
print("Jumlah data kaca:", len(data["kaca"]["Area"]))
print("Total data:", len(semua_data))
print("CSV:", OUTPUT_CSV)
print("Grafik:", OUTPUT_GRAFIK)
print("==============================")
