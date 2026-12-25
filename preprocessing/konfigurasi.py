KONFIGURASI = {
    "K1": {
        "nama": "GrabCut + Closing + Opening",
        "metode": "grabcut",
        "threshold": None,
        "closing_kernel": 5,
        "opening_kernel": 3,
    },
    "K2": {
        "nama": "U2Net + Threshold 128",
        "metode": "u2net",
        "threshold": 128,
        "closing_kernel": None,
        "opening_kernel": None,
    },
    "K3": {
        "nama": "U2Net + Threshold 128 + Closing 7x7",
        "metode": "u2net",
        "threshold": 128,
        "closing_kernel": 7,
        "opening_kernel": None,
    },
    "K4": {
        "nama": "Grayscale + Gaussian Blur + GrabCut + Closing + Opening",
        "metode": "grabcut",
        "threshold": None,
        "closing_kernel": 5,
        "opening_kernel": 3,
        "grayscale": True,
        "gaussian_blur": True,
    },
}
