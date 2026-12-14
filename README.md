# Klasifikasi Sampah Berbasis Pengolahan Citra Digital

Project ini merupakan aplikasi pengolahan citra digital untuk membantu identifikasi dan klasifikasi objek sampah berdasarkan karakteristik bentuk citra.

Aplikasi dikembangkan menggunakan Python, OpenCV, dan Flask. Proses pengolahan citra mencakup preprocessing, segmentasi objek menggunakan U2Net, ekstraksi alpha mask, thresholding, deteksi kontur, dan ekstraksi fitur bentuk.

Klasifikasi dilakukan dengan membandingkan lima fitur bentuk menggunakan metode Euclidean Distance terhadap data fitur referensi.

## Tujuan Project

- Menerapkan konsep Pengolahan Citra Digital dalam identifikasi objek sampah.
- Memisahkan objek dari latar belakang melalui proses segmentasi.
- Mendeteksi kontur objek menggunakan OpenCV.
- Mengekstraksi karakteristik geometris objek.
- Mengimplementasikan klasifikasi berdasarkan kemiripan fitur bentuk.
- Menyediakan aplikasi berbasis web menggunakan Flask.
- Menampilkan setiap tahapan preprocessing untuk membantu analisis hasil pengolahan citra.

## Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| OpenCV | Pemrosesan citra dan deteksi kontur |
| NumPy | Operasi array dan perhitungan fitur |
| Matplotlib | Visualisasi hasil pengolahan dan fitur |
| Flask | Framework aplikasi web |
| rembg | Segmentasi objek menggunakan U2Net |
| Pillow | Pemrosesan gambar |
| CSV | Penyimpanan data hasil ekstraksi fitur |

## Kategori Dataset

Dataset disusun berdasarkan kategori objek sampah dan kondisi latar belakang.

- **Kaleng** — citra objek kaleng dengan latar belakang alami dan putih.
- **Plastik** — citra objek plastik dengan latar belakang alami dan putih.
- **Kaca** — folder kategori telah disiapkan, tetapi dataset belum tersedia.

Beberapa dataset memiliki versi gambar berukuran 1024 piksel untuk kebutuhan pengujian dan pemrosesan.

## Tahapan Pengolahan Citra

Pipeline preprocessing utama dalam aplikasi terdiri dari beberapa tahapan:

1. **Input Citra**

   Pengguna memasukkan foto objek sampah melalui aplikasi web.

2. **Resize dan Kanvas Putih**

   Ukuran gambar disesuaikan agar objek berada dalam kanvas berukuran 1024 × 1024 piksel dengan mempertahankan proporsi gambar.

3. **Segmentasi U2Net**

   Menggunakan model U2Net melalui library rembg untuk memisahkan objek dari latar belakang.

4. **Ekstraksi Alpha Mask**

   Mengambil channel alpha dari hasil segmentasi sebagai informasi mask objek.

5. **Binary Threshold**

   Mengubah alpha mask menjadi citra biner menggunakan nilai threshold 128.

6. **Deteksi Kontur**

   Mendeteksi kontur eksternal dan memilih kontur dengan area terbesar sebagai objek utama.

7. **Ekstraksi Fitur Bentuk**

   Menghitung lima karakteristik geometris objek:
   - Area
   - Perimeter
   - Aspect Ratio
   - Circularity
   - Solidity

8. **Klasifikasi**

   Membandingkan fitur citra baru dengan data fitur referensi kaleng dan plastik menggunakan Euclidean Distance dengan normalisasi berdasarkan standar deviasi fitur.

9. **Visualisasi Hasil**

   Menampilkan foto asli, tahapan preprocessing, nilai fitur, dan hasil klasifikasi melalui aplikasi web.

## Metode Ekstraksi Fitur

| Fitur | Keterangan |
|---|---|
| Area | Luas area kontur objek |
| Perimeter | Panjang keliling kontur objek |
| Aspect Ratio | Perbandingan sisi panjang dan pendek bounding rectangle |
| Circularity | Tingkat kemiripan bentuk terhadap lingkaran |
| Solidity | Perbandingan luas kontur dengan luas convex hull |

Area dan Perimeter dinormalisasi berdasarkan ukuran kanvas 1024 × 1024 piksel.

## Metode Klasifikasi

Klasifikasi menggunakan lima fitur bentuk yang dibandingkan dengan data referensi pada folder `hasil_ekstraksi/`.

Metode yang digunakan adalah Euclidean Distance dengan normalisasi standar deviasi setiap fitur.

Data referensi yang digunakan:
- `fitur_kaleng.csv`
- `fitur_plastik.csv`

Data referensi dengan jarak fitur paling kecil dipilih sebagai hasil klasifikasi.

**Catatan:** Metode ini merupakan pendekatan klasifikasi berbasis kemiripan fitur, bukan model machine learning yang dilatih menggunakan proses training konvensional.

## Struktur Folder Project

```text
klasifikasi-sampah/
│
├── app.py
├── klasifikasi.py
├── uji_dataset.py
├── README.md
├── .gitignore
│
├── dataset/
│   ├── kaca/
│   ├── kaleng/
│   └── plastik/
│
├── hasil_ekstraksi/
│   ├── fitur_kaleng_plastik.csv
│   ├── fitur_klasifikasi.csv
│   ├── fitur_plastik.csv
│   ├── perbandingan_kaleng_plastik.csv
│   ├── visualisasi_fitur_kaleng.png
│   └── visualisasi_fitur_plastik.png
│
├── hasil_kontur_kaleng/
│   ├── background_alami/
│   └── background_putih/
│
├── hasil_kontur_plastik/
│   ├── background_alami/
│   └── background_putih/
│
├── pengujian kaleng/
│   ├── grabcut_kaleng_bg_alami.py
│   ├── kontur_kaleng_bg_putih.py
│   ├── seragamkan_ukuran_alami.py
│   └── seragamkan_ukuran_putih.py
│
├── pengujian plastik/
│   ├── segmentasi_plastik.py
│   └── seragamkan_ukuran.py
│
├── preprocessing/
│   ├── __init__.py
│   ├── alpha_mask.py
│   ├── fitur_bentuk.py
│   ├── kontur.py
│   ├── pipeline.py
│   ├── resize.py
│   ├── segmentasi_u2net.py
│   └── thresholding.py
│
├── runner/
│   ├── ekstraksi_fitur_kaleng.py
│   ├── ekstraksi_fitur_plastik.py
│   ├── visualisasi_fitur_kaleng.py
│   ├── visualisasi_fitur_plastik.py
│   └── visualisasi_perbandingan.py
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── kontur/
│   ├── proses/
│   └── uploads/
│
└── templates/
    └── index.html
```

## Instalasi dan Menjalankan Project

### 1. Clone Repository

```bash
git clone https://github.com/ZerOG0017/klasifikasi-sampah.git
```

### 2. Masuk ke Folder Project

```bash
cd klasifikasi-sampah
```

### 3. Buat Virtual Environment

```bash
python -m venv venv
```

### 4. Aktifkan Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Library

```bash
pip install opencv-python numpy matplotlib flask rembg pillow
```

### 6. Jalankan Aplikasi

```bash
python app.py
```

Jika aplikasi berhasil dijalankan, buka alamat lokal yang ditampilkan pada terminal, biasanya:

```text
http://127.0.0.1:5000/
```

Model U2Net dapat diunduh otomatis oleh rembg saat pertama kali digunakan.

## Hasil Pengolahan

Beberapa folder digunakan untuk menyimpan hasil proses pengolahan citra:

- `hasil_ekstraksi/` — menyimpan data fitur referensi, CSV, dan visualisasi.
- `hasil_kontur_kaleng/` — menyimpan hasil pengujian kontur kaleng berdasarkan latar belakang.
- `hasil_kontur_plastik/` — menyimpan hasil pengujian kontur plastik berdasarkan latar belakang.
- `static/uploads/` — menyimpan foto yang diunggah melalui aplikasi.
- `static/proses/` — menyimpan hasil setiap tahapan preprocessing aplikasi.
- `static/kontur/` — direktori hasil kontur dari proses atau pengujian sebelumnya.

## Pengembangan Selanjutnya

Project masih dalam tahap pengembangan. Beberapa pengembangan yang direncanakan meliputi:

- Eksperimen dan perbandingan beberapa metode segmentasi.
- Evaluasi kualitas hasil preprocessing dan deteksi kontur.
- Pengujian kombinasi metode pengolahan citra.
- Penambahan dataset kategori botol kaca.
- Evaluasi hasil klasifikasi berdasarkan data pengujian.

## Repository

GitHub: https://github.com/ZerOG0017/klasifikasi-sampah

---

**Catatan:** Project ini dikembangkan sebagai implementasi dan eksperimen metode Pengolahan Citra Digital. Metode, dataset, dan fitur aplikasi dapat diperbarui sesuai hasil pengujian dan perkembangan project.