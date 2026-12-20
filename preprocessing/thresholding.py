import cv2


def binary_threshold(
    gambar,
    nilai_threshold=200,
    metode=cv2.THRESH_BINARY_INV
):
    """
    Mengubah gambar grayscale menjadi binary mask.
    """

    _, binary_mask = cv2.threshold(
        gambar,
        nilai_threshold,
        255,
        metode
    )

    return binary_mask