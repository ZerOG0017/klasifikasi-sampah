# Klasifikasi Sampah Berbasis Pengolahan Citra Digital

Project ini merupakan aplikasi pengolahan citra digital untuk membantu proses identifikasi dan klasifikasi objek sampah berdasarkan karakteristik visualnya.

Aplikasi dikembangkan menggunakan Python dan OpenCV dengan tahapan pemrosesan citra seperti preprocessing, segmentasi, deteksi kontur, dan ekstraksi fitur bentuk.

## Tujuan Project

- Menerapkan konsep Pengolahan Citra Digital dalam proses identifikasi objek sampah.
- Melakukan preprocessing dan segmentasi citra untuk memisahkan objek dari latar belakang.
- Mendeteksi kontur objek menggunakan OpenCV.
- Mengekstraksi karakteristik bentuk objek sebagai informasi pendukung klasifikasi.
- Menyediakan aplikasi berbasis web menggunakan Flask untuk menjalankan proses pengolahan citra.

## Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| OpenCV | Pemrosesan dan segmentasi citra |
| NumPy | Operasi dan pengolahan array citra |
| Matplotlib | Visualisasi hasil dan fitur |
| Flask | Framework aplikasi web |
| CSV | Penyimpanan hasil ekstraksi fitur |

## Kategori Dataset

Dataset disusun berdasarkan kategori objek sampah dan kondisi latar belakang.

- **Kaleng** — citra objek kaleng dengan latar belakang alami dan putih.
- **Plastik** — citra objek plastik dengan latar belakang alami dan putih.
- **Kaca** — folder kategori telah disiapkan, tetapi dataset belum tersedia.

Beberapa dataset juga memiliki versi gambar berukuran 1024 piksel untuk kebutuhan pengujian dan pemrosesan.

## Tahapan Pengolahan Citra

Secara umum, proses pengolahan citra dalam project ini meliputi:

1. **Input Citra**  
   Memasukkan gambar objek sampah ke dalam aplikasi atau proses pengujian.

2. **Preprocessing**  
   Melakukan persiapan citra, seperti konversi grayscale dan Gaussian Blur untuk mengurangi noise.

3. **Segmentasi**  
   Memisahkan objek dari latar belakang menggunakan teknik pengolahan citra.

4. **Deteksi Kontur**  
   Mengidentifikasi batas atau bentuk luar objek menggunakan OpenCV.

5. **Ekstraksi Fitur**  
   Mengambil karakteristik geometris objek, antara lain:
   - Area
   - Perimeter
   - Aspect Ratio
   - Circularity
   - Solidity

6. **Visualisasi dan Penyimpanan**  
   Menampilkan hasil pengolahan serta menyimpan hasil ekstraksi fitur dalam format CSV dan visualisasi gambar.

## Struktur Folder

```text
klasifikasi-sampah/
│
├── app.py
├── uji_dataset.py
├── .gitignore
│
├── dataset/
│   ├── kaleng/
│   │   ├── background_alami/
│   │   ├── background_alami_1024/
│   │   ├── background_putih/
│   │   └── background_putih_1024/
│   │
│   ├── plastik/
│   │   ├── background_alami/
│   │   ├── background_alami_1024/
│   │   ├── background_putih/
│   │   └── background_putih_1024/
│   │
│   └── kaca/
│
├── pengujian kaleng/
├── pengujian plastik/
│
├── runner/
│   ├── ekstraksi_fitur_kaleng.py
│   ├── ekstraksi_fitur_plastik.py
│   ├── visualisasi_fitur_kaleng.py
│   ├── visualisasi_fitur_plastik.py
│   └── visualisasi_perbandingan.py
│
├── hasil_ekstraksi/
├── hasil_kontur_kaleng/
├── hasil_kontur_plastik/
│
└── static/
    ├── kontur/
    └── uploads/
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
pip install opencv-python numpy matplotlib flask
```

### 6. Jalankan Aplikasi

```bash
python app.py
```

Jika aplikasi berhasil dijalankan, buka alamat lokal yang ditampilkan pada terminal.

## Hasil Pengolahan

Hasil pengolahan citra dan ekstraksi fitur disimpan pada beberapa folder:

- `hasil_ekstraksi/` — menyimpan data fitur dalam CSV dan visualisasi.
- `hasil_kontur_kaleng/` — menyimpan hasil deteksi kontur dan mask kaleng.
- `hasil_kontur_plastik/` — menyimpan hasil deteksi kontur dan mask plastik.
- `static/kontur/` — menyimpan gambar hasil pemrosesan untuk aplikasi.

## Repository

GitHub: https://github.com/ZerOG0017/klasifikasi-sampah

---

**Catatan:** Project ini masih dalam tahap pengembangan. Dataset, metode segmentasi, ekstraksi fitur, dan pengujian dapat diperbarui sesuai perkembangan penelitian.