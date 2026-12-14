
import cv2


def binary_threshold(mask_alpha, nilai_threshold=128):
    """
    Mengubah Alpha Mask menjadi Binary Mask.

    Parameter:
        mask_alpha: gambar grayscale hasil Alpha Mask
        nilai_threshold: nilai ambang (default 128)

    Return:
        binary_mask: gambar hitam putih hasil thresholding
    """

    _, binary_mask = cv2.threshold(
        mask_alpha,
        nilai_threshold,
        255,
        cv2.THRESH_BINARY
    )

    return binary_mask
