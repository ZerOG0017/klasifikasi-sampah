import cv2


def ubah_grayscale(gambar):
    """
    Mengubah gambar BGR menjadi grayscale.
    """
    grayscale = cv2.cvtColor(
        gambar,
        cv2.COLOR_BGR2GRAY
    )

    return grayscale