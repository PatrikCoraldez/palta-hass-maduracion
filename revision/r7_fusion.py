"""Estadio por fruta-día con DINOv2: 1 vista vs 2 vistas, con y sin condición. IC95 % y permutación por fruta."""
from datos import *; import sys; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from joblib import Parallel, delayed
sys.stdout.reconfigure(encoding='utf-8'); df = cargar(); Z = np.load(RES / 'emb_dinov2.npy'); df['i'] = np.arange(len(df)); pv = df.pivot_table(index=['fruit', 'day'], columns='side', values='i').astype(int); a, b = pv.a.values, pv.b.values
y = df.y.values[a]; fr = df.fruit.values[a]; g = df.group.values[a]; G = np.stack([g == c for c in GROUPS], 1).astype(np.float32); X = {'1v': Z[a], '1v+T': np.hstack([Z[a], G]), 'mv': np.hstack([Z[a], Z[b]]), 'mv+T': np.hstack([Z[a], Z[b], G])}
S = [(n, tr[a], te[a]) for n, tr, te in splits(df)]
from lrgpu import lr_pred
def f(m, n, tr, te): return m, n, te, lr_pred(X[m][tr], y[tr], X[m][te])
OK = {}
for m, n, te, p in (f(m, *s) for m in X for s in S):
    k = (m, 'CV' if n[:4] == 'fold' else n); v = OK.setdefault(k, np.full(len(y), np.nan)); v[te] = p == y[te]
rng = np.random.default_rng(1); L = []
for e in ('CV', 'LOCO-T10', 'LOCO-T20', 'LOCO-Tam'):
    T = pd.DataFrame({m: OK[m, e] for m in X}).assign(f=fr).dropna(); s = T.groupby('f').sum(); n = T.groupby('f').size().values; W = rng.multinomial(len(n), np.ones(len(n)) / len(n), 5000); sg = rng.choice([-1, 1], (10000, len(n)))
    print(e, {m: (round(T[m].mean(), 3), np.percentile(W @ s[m].values / (W @ n), [2.5, 97.5]).round(3).tolist()) for m in X})
    for u, v in (('1v', 'mv'), ('1v', '1v+T'), ('mv', 'mv+T'), ('1v+T', 'mv+T')):
        d = (s[v] - s[u]).values; ic = np.percentile(W @ d / (W @ n), [2.5, 97.5]); L.append(dict(esc=e, de=u, a=v, d=d.sum() / n.sum(), lo=ic[0], hi=ic[1], p=(1 + (abs(sg @ d) >= abs(d.sum())).sum()) / 10001))
L = pd.DataFrame(L); L['holm'] = 1.
for e, q in L.groupby('esc'): o = q.p.sort_values(); L.loc[o.index, 'holm'] = np.minimum(1, np.maximum.accumulate(o.values * np.arange(len(o), 0, -1)))
L.to_csv(OUT / 'r7_fusion.csv', index=False); print(L.round(4).to_string())
