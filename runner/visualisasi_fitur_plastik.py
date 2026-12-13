
import csv
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "hasil_ekstraksi" / "fitur_plastik.csv"
OUTPUT_PATH = BASE_DIR / "hasil_ekstraksi" / "visualisasi_fitur_plastik.png"

FITUR = [
    "Area",
    "Perimeter",
    "Aspect Ratio",
    "Circularity",
    "Solidity"
]

data = {
    "background_alami": {fitur: [] for fitur in FITUR},
    "background_putih": {fitur: [] for fitur in FITUR}
}

with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    pembaca = csv.DictReader(file)

    for baris in pembaca:
        background = baris["Background"]

        if background not in data:
            continue

        for fitur in FITUR:
            data[background][fitur].append(float(baris[fitur]))

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

for i, fitur in enumerate(FITUR):
    ax = axes[i]

    alami = data["background_alami"][fitur]
    putih = data["background_putih"][fitur]

    ax.scatter(
        [0] * len(alami),
        alami,
        label="background alami"
    )

    ax.scatter(
        [1] * len(putih),
        putih,
        label="background putih"
    )

    ax.set_title(fitur)
    ax.set_xlabel("Jenis Background")
    ax.set_ylabel("Nilai Fitur")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([
        "background_alami",
        "background_putih"
    ])
    ax.grid(True, alpha=0.5)
    ax.legend()

axes[5].axis("off")

fig.suptitle(
    "Visualisasi Ekstraksi Fitur Bentuk Botol Plastik",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Visualisasi berhasil disimpan:")
print(OUTPUT_PATH)
