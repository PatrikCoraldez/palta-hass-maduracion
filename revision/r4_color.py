"""Sensibilidad de los descriptores de color al recorte, al encuadre y a la segmentación (XGBoost, 5 particiones)."""
import sys, time, cv2, aug; from datos import *; from seg import mask
from concurrent.futures import ThreadPoolExecutor; from xgboost import XGBClassifier; from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
sys.stdout.reconfigure(encoding='utf-8'); cv2.setNumThreads(1); df = cargar(); aug.iniciar(str(OUT)); y = df.y.values; t0 = time.time()
def feat(px):                        # px: (n,1,3) uint8
    f = []
    for c in (cv2.COLOR_RGB2HSV, cv2.COLOR_RGB2LAB):
        x = cv2.cvtColor(px, c)
        for k in range(3): h = np.bincount(x[..., k].ravel() >> 4, minlength=16); f += list(h / h.sum()) + [x[..., k].mean(), x[..., k].std()]
    return np.array(f, np.float32)
def uno(i):
    im = np.asarray(aug.img(i)); C = lambda s, dx=0, dy=0: feat(im[128 - s // 2 + dy:128 + s // 2 + dy, 128 - s // 2 + dx:128 + s // 2 + dx]); m = mask(im)
    yy, xx = np.nonzero(m); ok = len(yy) > 200
    return [C(96), C(160), C(256), feat(im[m == 1][:, None]) if ok else C(160), C(160, 24, 24), np.array([m.mean(), xx.min(), 255 - xx.max(), yy.min(), 255 - yy.max(), xx.mean() - 128, yy.mean() - 128] if ok else [np.nan] * 7, np.float32)]
with ThreadPoolExecutor(3) as ex: R = list(ex.map(uno, range(len(df)), chunksize=64))
N = ['c96', 'c160', 'full', 'seg', 'desp', 'geo']; X = {n: np.stack([r[j] for r in R]) for j, n in enumerate(N)}; np.savez_compressed(OUT / 'r4_color_feat.npz', **X); print('features', time.time() - t0, flush=True)
g = pd.DataFrame(X['geo'], columns=['area', 'izq', 'der', 'arr', 'aba', 'dx', 'dy']); print(g.describe().round(3)); print('fruto dentro del recorte 160:', ((g.izq >= 48) & (g.der >= 48) & (g.arr >= 48) & (g.aba >= 48)).mean())
F = []
for n in ['c96', 'c160', 'full', 'seg']:
    for k in range(5):
        tr, te = (df.fold != k).values, (df.fold == k).values; m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=.05, tree_method='hist', device='cpu', n_jobs=8, random_state=SEED).fit(X[n][tr], y[tr])
        for v in [n] + (['desp'] if n == 'c160' else []): p = m.predict(X[v][te]); F.append(dict(v=v, k=k, acc=accuracy_score(y[te], p), f1=f1_score(y[te], p, average='macro'), qwk=cohen_kappa_score(y[te], p, weights='quadratic')))
    print(n, f'{time.time() - t0:.0f}s', flush=True)
F = pd.DataFrame(F); F.to_csv(OUT / 'r4_color.csv', index=False); print(F.groupby('v')[['acc', 'f1', 'qwk']].agg(['mean', 'std']).round(3))
