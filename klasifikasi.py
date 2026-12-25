
from pathlib import Path
import csv
import numpy as np


BASE_DIR = Path(__file__).resolve().parent

CSV_PATHS = [
    BASE_DIR / "hasil_ekstraksi" / "fitur_kaleng.csv",
    BASE_DIR / "hasil_ekstraksi" / "fitur_plastik.csv",
    BASE_DIR / "hasil_ekstraksi" / "fitur_kaca.csv"
]

FITUR = [
    "Area",
    "Perimeter",
    "Aspect Ratio",
    "Circularity",
    "Solidity"
]


def bandingkan_csv(fitur_baru):
    data = []

    for csv_path in CSV_PATHS:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"File {csv_path.name} tidak ditemukan."
            )

        with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:
            pembaca = csv.DictReader(file)

            for baris in pembaca:
                try:
                    nilai = [
                        float(baris[nama])
                        for nama in FITUR
                    ]

                    data.append({
                        "nama": baris["Nama Foto"],
                        "kelas": baris["Kelas"],
                        "nilai": nilai
                    })

                except (ValueError, KeyError):
                    continue

    if not data:
        raise ValueError("Data fitur tidak tersedia.")

    referensi = np.array([
        item["nilai"] for item in data
    ])

    standar = np.std(referensi, axis=0)
    standar[standar < 1e-8] = 1

    nilai_baru = np.array([
        fitur_baru[nama] for nama in FITUR
    ])

    jarak = np.sqrt(
        np.sum(
            ((referensi - nilai_baru) / standar) ** 2,
            axis=1
        )
    )

    indeks = np.argmin(jarak)

    return data[indeks], float(jarak[indeks])
