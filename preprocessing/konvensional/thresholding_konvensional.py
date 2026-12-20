import cv2


def threshold_global(gambar, nilai=200):
    _, hasil = cv2.threshold(gambar, nilai, 255, cv2.THRESH_BINARY_INV)
    return hasil


def threshold_otsu(gambar):
    _, hasil = cv2.threshold(gambar, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return hasil


def threshold_adaptive(gambar):
    return cv2.adaptiveThreshold(
        gambar, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5
    )


def binary_threshold(gambar, nilai_threshold=200):
    _, hasil = cv2.threshold(gambar, nilai_threshold, 255, cv2.THRESH_BINARY_INV)
    return hasil
