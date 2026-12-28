import cv2, numpy as np
def mask(im):
    """Máscara del fruto: distancia CIELab al color del borde (fondo uniforme) + Otsu + mayor componente."""
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32); z = 12
    b = np.concatenate([lab[:z].reshape(-1, 3), lab[-z:].reshape(-1, 3), lab[:, :z].reshape(-1, 3), lab[:, -z:].reshape(-1, 3)]); bg = np.median(b, 0)
    d = np.clip(np.linalg.norm(lab - bg, axis=2), 0, 255).astype(np.uint8); _, m = cv2.threshold(cv2.GaussianBlur(d, (5, 5), 0), 0, 1, cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, l, s, _ = cv2.connectedComponentsWithStats(m)
    if n > 1: m = (l == 1 + s[1:, 4].argmax()).astype(np.uint8)
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); return cv2.drawContours(np.zeros_like(m), c, -1, 1, -1)
