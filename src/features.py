import cv2
import numpy as np

SIZE = 256
HUE_BINS = 12
GRAY_BINS = 8
SCALAR_KEYS = ["brightness", "contrast", "saturation", "colorfulness",
               "edge_density", "bw_ratio"]


def image_features(rgb):
    rgb = cv2.resize(rgb, (SIZE, SIZE))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    saturation = float(np.mean(hsv[:, :, 1]))

    r = rgb[:, :, 0].astype(float)
    g = rgb[:, :, 1].astype(float)
    b = rgb[:, :, 2].astype(float)
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(
        np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
        + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    )

    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.mean(edges > 0))

    low_saturation = hsv[:, :, 1] < 25
    bw_ratio = float(np.mean(low_saturation))

    colored = ~low_saturation
    if colored.any():
        hue_hist = np.histogram(hsv[:, :, 0][colored], bins=HUE_BINS, range=(0, 180))[0]
        hue_hist = hue_hist / hue_hist.sum()
    else:
        hue_hist = np.zeros(HUE_BINS)

    gray_hist = np.histogram(gray, bins=GRAY_BINS, range=(0, 256))[0]
    gray_hist = gray_hist / gray_hist.sum()

    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "colorfulness": colorfulness,
        "edge_density": edge_density,
        "bw_ratio": bw_ratio,
        "hue_hist": [float(x) for x in hue_hist],
        "gray_hist": [float(x) for x in gray_hist],
    }


def to_vector(features):
    values = [features[key] for key in SCALAR_KEYS]
    values += features["hue_hist"] + features["gray_hist"]
    return np.array(values, dtype=float)