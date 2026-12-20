import cv2


def gaussian_blur(gambar, ukuran_kernel=(5, 5)):
    """
    Mengurangi noise menggunakan Gaussian Blur.
    Input berupa hasil grayscale.
    """
    hasil_blur = cv2.GaussianBlur(
        gambar,
        ukuran_kernel,
        0
    )

    return hasil_blur