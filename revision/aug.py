"""Transformaciones en procesos ligeros (solo numpy + PIL). Mismas operaciones y parámetros que torchvision en palta_hass.ipynb."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import io, math, numpy as np
from PIL import Image
B = O = None
def iniciar(d):
    global B, O; B = np.memmap(d + '/jpg.bin', np.uint8, 'r'); O = np.load(d + '/jpg_off.npy')
def img(i): return Image.open(io.BytesIO(B[O[i]:O[i + 1]].tobytes())).convert('RGB')
def _rrc(w, h, r):
    for _ in range(10):
        a = w * h * r.uniform(.7, 1); q = math.exp(r.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw, ch = round(math.sqrt(a * q)), round(math.sqrt(a / q))
        if 0 < cw <= w and 0 < ch <= h: return r.integers(0, w - cw + 1), r.integers(0, h - ch + 1), cw, ch
    return 0, 0, w, h
def lote(idx, semilla, train):
    r = np.random.default_rng(semilla); X = np.empty((len(idx), 224, 224, 3), np.uint8)
    for n, i in enumerate(idx):
        im = img(i)
        if train:
            x, y, w, h = _rrc(256, 256, r); im = im.crop((x, y, x + w, y + h)).resize((224, 224), Image.BILINEAR)
            if r.random() < .5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
            if r.random() < .5: im = im.transpose(Image.FLIP_TOP_BOTTOM)
            im = im.rotate(r.uniform(-20, 20), Image.NEAREST)
        else: im = im.resize((224, 224), Image.BILINEAR)
        X[n] = im
    return X
