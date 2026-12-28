"""CNN congelada vs ajustada (estadio) y sensibilidad de la RSL (E4) a los descriptores."""
import sys, time, torch, timm, aug; from datos import *; from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score; from xgboost import XGBRegressor
from lrgpu import lr_pred; sys.stdout.reconfigure(encoding='utf-8'); df = cargar(); aug.iniciar(str(OUT)); y = df.y.values; t0 = time.time(); mean, std = [torch.tensor(v, device='cuda').view(1, 3, 1, 1) for v in (MEAN, STD)]
def rasgos(arch, pt, nc):
    m = timm.create_model(ARCHS[arch][0], pretrained=pt is None, num_classes=nc)
    if pt is not None: m.load_state_dict(torch.load(pt, map_location='cpu'))
    m.reset_classifier(0); m.cuda().eval(); Z = []
    with ThreadPoolExecutor(3) as ex, torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for x in ex.map(lambda b: aug.lote(b, 0, False), [range(i, min(i + 128, len(df))) for i in range(0, len(df), 128)]): Z.append(m((torch.from_numpy(x).cuda().permute(0, 3, 1, 2).contiguous().float() / 255 - mean) / std).float().cpu().numpy())
    del m; torch.cuda.empty_cache(); return np.concatenate(Z)
end = df[df.stage >= 4].groupby('fruit').day.min(); rsl = (df.fruit.map(end) - df.day).values; df['i'] = np.arange(len(df)); pv = df.pivot_table(index=['fruit', 'day'], columns='side', values='i').astype(int); a, b = pv.a.values, pv.b.values
u = rsl[a] >= 0; a, b = a[u], b[u]; G = np.stack([df.group.values[a] == g for g in GROUPS], 1).astype(np.float32); yr = rsl[a]; P, E = [], []
def xgb(): return XGBRegressor(n_estimators=600, max_depth=5, learning_rate=.03, subsample=.8, colsample_bytree=.5, tree_method='hist', device='cpu', n_jobs=8, random_state=SEED, objective='reg:absoluteerror')
def rsl_fit(n, s, tr, te, Z): X = np.hstack([Z[a], Z[b], G]); r, e = tr[a], te[a]; P.append(pd.DataFrame(dict(rasgos=n, split=s, fruit=df.fruit.values[a][e], day=df.day.values[a][e], y=yr[e], p=xgb().fit(X[r], yr[r]).predict(X[e])))); print(n, s, round(float(np.sqrt(((P[-1].y - P[-1].p) ** 2).mean())), 2), f'{time.time() - t0:.0f}s', flush=True)
S = list(splits(df)); FZ = {n: rasgos(n, None, 0) for n in ('resnet18', 'convnext_tiny')}; print('congeladas', time.time() - t0, flush=True)
for n, Z in FZ.items():
    for s, tr, te in S: rsl_fit(n + '_cong', s, tr, te, Z)
for s, tr, te in S:
    f = RES / f'resnet18_ce_{s}.pt' if s[:4] == 'fold' else OUT / f'cnn_resnet18_{s}.pt'; rsl_fit('resnet18_ajus', s, tr, te, rasgos('resnet18', f, 5))
pd.concat(P).to_pickle(OUT / 'r5_rsl.pkl')
for n, Z in FZ.items():
    for s, tr, te in S:
        p = lr_pred(Z[tr], y[tr], Z[te]); E.append(dict(m=n, s=s, acc=accuracy_score(y[te], p), f1=f1_score(y[te], p, average='macro'), qwk=cohen_kappa_score(y[te], p, weights='quadratic'))); print(E[-1], f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(E).to_csv(OUT / 'r5_estadio.csv', index=False)
