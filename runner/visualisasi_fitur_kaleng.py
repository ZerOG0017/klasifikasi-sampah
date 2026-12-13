
import csv
import matplotlib.pyplot as plt
from pathlib import Path

folder_project = Path(__file__).resolve().parent.parent
file_csv = folder_project / "hasil_ekstraksi" / "fitur_kaleng.csv"
file_output = folder_project / "hasil_ekstraksi" / "visualisasi_fitur_kaleng.png"

fitur = [
    "Area",
    "Perimeter",
    "Aspect Ratio",
    "Circularity",
    "Solidity"
]

background = [
    "background_alami",
    "background_putih"
]

data = []

with open(file_csv, "r", newline="", encoding="utf-8") as file:
    pembaca = csv.DictReader(file)
    data = list(pembaca)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for i, nama_fitur in enumerate(fitur):
    for jenis_background in background:
        nilai = [
            float(baris[nama_fitur])
            for baris in data
            if baris["Background"] == jenis_background
        ]

        axes[i].scatter(
            [jenis_background] * len(nilai),
            nilai,
            label=jenis_background.replace("_", " "),
            s=60
        )

    axes[i].set_title(nama_fitur)
    axes[i].set_xlabel("Jenis Background")
    axes[i].set_ylabel("Nilai Fitur")
    axes[i].grid(True)
    axes[i].legend()

axes[5].axis("off")

plt.suptitle(
    "Visualisasi Ekstraksi Fitur Bentuk Kaleng",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    file_output,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Grafik berhasil disimpan:", file_output)
