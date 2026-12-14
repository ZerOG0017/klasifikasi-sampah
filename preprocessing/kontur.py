
import cv2


def deteksi_kontur(binary_mask, gambar_asli):
    """
    Mendeteksi kontur objek dari Binary Mask.

    Parameter:
        binary_mask: gambar hitam putih hasil thresholding
        gambar_asli: gambar BGR untuk visualisasi kontur

    Return:
        objek: kontur terbesar
        hasil_kontur: gambar dengan garis kontur
    """

    # 1. Mencari seluruh kontur terluar
    kontur, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # 2. Memastikan objek ditemukan
    if not kontur:
        raise ValueError("Objek tidak berhasil ditemukan.")

    # 3. Memilih kontur dengan area terbesar
    objek = max(
        kontur,
        key=cv2.contourArea
    )

    # 4. Membuat salinan gambar asli
    hasil_kontur = gambar_asli.copy()

    # 5. Menggambar garis kontur berwarna hijau
    cv2.drawContours(
        hasil_kontur,
        [objek],
        -1,
        (0, 255, 0),
        3
    )

    return objek, hasil_kontur
