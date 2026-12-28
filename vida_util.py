r"""Vida útil remanente (RSL) con dos definiciones de fin de vida:
  END=4: primer día en estadio 4 (como Mudau et al., arXiv:2610.09726) -> comparación directa
  END=5: primer día en estadio 5 (cercano a Xavier et al., 2024)
Reconstruye las mismas particiones por fruta del notebook y usa los embeddings DINOv2 guardados.
Uso: .venv\Scripts\python.exe vida_util.py [carpeta_resultados]
"""
import sys, glob, random
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lifelines.utils import concordance_index

ROOT = Path(__file__).parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'resultados'
SEED = 42; DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ---------- mismo df que el notebook ----------
meta = pd.read_excel(glob.glob(str(ROOT / 'data/**/*.xls*'), recursive=True)[0])
by_stem = {Path(p).stem.lower(): p for p in glob.glob(str(ROOT / 'data/**/*.jpg'), recursive=True)}
df = pd.DataFrame({'group': meta['Storage Group'].astype(str).str.strip(), 'sample': meta['Sample'].astype(str).str.strip(),
                   'stage': meta['Ripening Index Classification'].astype(int), 'day': meta['Day of Experiment'].astype(float),
                   'side': meta['File Name'].astype(str).str.split('_').str[3].str.lower()})
df['fruit'] = df.group + '_' + df['sample']
df['path'] = meta['File Name'].map(lambda s: by_stem.get(Path(str(s)).stem.lower()))
df = df.dropna(subset=['path']).reset_index(drop=True)
GROUPS = sorted(df.group.unique())
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
df['fold'] = -1
for k, (_, te) in enumerate(sgkf.split(df, y=df.group, groups=df.fruit)): df.loc[te, 'fold'] = k
EMB = np.load(RES / 'emb_dinov2.npy'); assert len(EMB) == len(df), (len(EMB), len(df))
FOLDS = sorted(df.fold.unique()) if (RES / 'effnetv2_s_ce_fold4.pt').exists() or len(sys.argv) < 2 else [0]
if len(sys.argv) > 2: FOLDS = [int(f) for f in sys.argv[2].split(',')]

def build(END):
    d = df.copy()
    end = d[d.stage >= END].groupby('fruit').day.min(); last = d.groupby('fruit').day.max()
    d['event'] = d.fruit.map(end).notna().astype(int)
    d['T'] = d.fruit.map(end).fillna(d.fruit.map(last))
    d['rsl'] = d['T'] - d.day
    d['emb_i'] = np.arange(len(d))
    pv = d.pivot_table(index=['fruit', 'day'], columns='side', values='emb_i', aggfunc='first').dropna().astype(int)
    fd = d.groupby(['fruit', 'day']).agg(rsl=('rsl', 'first'), T=('T', 'first'), event=('event', 'first'),
                                          group=('group', 'first'), fold=('fold', 'first')).loc[pv.index].reset_index()
    G1 = pd.get_dummies(fd.group).reindex(columns=GROUPS, fill_value=0).values.astype(np.float32)
    Ea, Eb = EMB[pv['a'].values], EMB[pv['b'].values]
    # nivel imagen (1 vista) para comparar con Mudau et al. (que trabajan por imagen)
    img = d[(d.rsl >= 0)].copy()
    return d, img, fd, Ea, Eb, G1

def reg_metrics(y, p, fruit):
    e = pd.DataFrame({'f': fruit, 'ae': np.abs(y - p), 'se': (y - p) ** 2})
    fb = e.groupby('f').agg(ae=('ae', 'mean'), se=('se', 'mean'))
    return dict(mae=mean_absolute_error(y, p), rmse=np.sqrt(mean_squared_error(y, p)), r2=r2_score(y, p),
                mae_fruta=fb.ae.mean(), rmse_fruta=np.sqrt(fb.se).mean())

def xgb(): return XGBRegressor(n_estimators=600, max_depth=5, learning_rate=.03, subsample=.8, colsample_bytree=.5,
                               tree_method='hist', device=DEVICE, objective='reg:absoluteerror')

# ---------- GRU ----------
class SeqGRU(nn.Module):
    def __init__(s, d_in, h=128):
        super().__init__()
        s.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, h), nn.GELU(), nn.Dropout(0.2))
        s.gru = nn.GRU(h, h, num_layers=2, batch_first=True, dropout=0.2); s.out = nn.Linear(h, 1)
    def forward(s, x): return F.softplus(s.out(s.gru(s.inp(x))[0])).squeeze(-1)

def pad(batch):
    xs, ys, fs = zip(*batch); L = [len(x) for x in xs]
    X = nn.utils.rnn.pad_sequence(xs, batch_first=True); Y = nn.utils.rnn.pad_sequence(ys, batch_first=True)
    return X, Y, torch.arange(X.shape[1])[None] < torch.tensor(L)[:, None], fs

def run_gru(fd, Xday, tr, te, epochs=150):
    seed_all()
    def seqs(mask):
        S = []
        for f, g in fd[mask].sort_values('day').groupby('fruit'):
            x = np.hstack([Xday[g.index.values], (g.day.values[:, None] / 30.).astype(np.float32)])
            S.append((torch.tensor(x), torch.tensor(g.rsl.values, dtype=torch.float32), [f] * len(g)))
        return S
    Str, Ste = seqs(tr), seqs(te)
    net = SeqGRU(Str[0][0].shape[1]).to(DEVICE); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for ep in range(epochs):
        net.train()
        for X, Y, M, _ in DataLoader(Str, 32, shuffle=True, collate_fn=pad):
            X, Y, M = X.to(DEVICE), Y.to(DEVICE), M.to(DEVICE)
            loss = F.l1_loss(net(X)[M], Y[M]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); X, Y, M, fs = pad(Ste)
    with torch.no_grad(): P = net(X.to(DEVICE)).cpu()
    fruit = np.concatenate([np.array(f) for f in fs])
    # fruit en el mismo orden que Y[M] (fila a fila)
    fruit_rows = np.concatenate([np.array(fs[i])[:int(M[i].sum())] for i in range(len(fs))])
    return Y[M].numpy(), P[M].numpy(), fruit_rows

# ---------- Supervivencia discreta ----------
def run_surv(fd, X, tr, te, DMAX, epochs=200):
    seed_all()
    sc = StandardScaler().fit(X[tr])
    Xt = torch.tensor(sc.transform(X[tr]), dtype=torch.float32)
    t = torch.tensor(np.clip(np.round(fd.rsl.values[tr]), 0, DMAX - 1), dtype=torch.long)
    e = torch.tensor(fd.event.values[tr], dtype=torch.long)
    net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, DMAX)).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    for ep in range(epochs):
        net.train()
        for xb, tb, eb in DataLoader(list(zip(Xt, t, e)), 256, shuffle=True, drop_last=True):
            xb, tb, eb = xb.to(DEVICE), tb.to(DEVICE), eb.to(DEVICE); lg = net(xb)
            idx = torch.arange(DMAX, device=DEVICE)[None]
            target = ((idx == tb[:, None]) & (eb[:, None] == 1)).float(); mask = (idx <= tb[:, None]).float()
            loss = (F.binary_cross_entropy_with_logits(lg, target, reduction='none') * mask).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        S = torch.cumprod(1 - torch.sigmoid(net(torch.tensor(sc.transform(X[te]), dtype=torch.float32).to(DEVICE))), 1).cpu().numpy()
    return S.sum(1), (S > 0.5).sum(1)   # tiempo esperado, mediana

ROWS = []
def log(END, model, split, **m):
    ROWS.append(dict(fin_vida=f'estadio {END}', model=model, split=split, **m))
    print(END, model, split, {k: round(float(v), 3) for k, v in m.items()})

for END in [4, 5]:
    d, img, fd, Ea, Eb, G1 = build(END)
    print(f'\n=== Fin de vida = estadio {END}: {int(d.groupby("fruit").event.first().sum())} frutas no censuradas, '
          f'{int(((img.event == 1)).sum())} imágenes con RSL exacta ===')
    X1 = EMB; X_mv = np.hstack([Ea, Eb]); X_mvT = np.hstack([Ea, Eb, G1]); X_day = np.hstack([(Ea + Eb) / 2, G1]).astype(np.float32)
    Gimg = pd.get_dummies(df.group).reindex(columns=GROUPS, fill_value=0).values.astype(np.float32)
    unc_img = ((d.event == 1) & (d.rsl >= 0)).values
    unc = ((fd.event == 1) & (fd.rsl >= 0)).values; valid = (fd.rsl >= 0).values
    DMAX = int(np.ceil(fd.rsl.max())) + 2
    splits = [(f'fold{k}', (fd.fold != k).values, (fd.fold == k).values, (d.fold != k).values, (d.fold == k).values) for k in FOLDS] + \
             [(f'LOCO-{g}', (fd.group != g).values, (fd.group == g).values, (d.group != g).values, (d.group == g).values) for g in GROUPS]
    for split, tr, te, tri, tei in splits:
        # referencia: media constante
        y = fd.rsl.values
        log(END, 'Media constante', split, **reg_metrics(y[te & unc], np.full((te & unc).sum(), y[tr & unc].mean()), fd.fruit.values[te & unc]))
        # por imagen (1 vista), como Mudau et al.
        a, b = tri & unc_img, tei & unc_img
        r = xgb().fit(X1[a], d.rsl.values[a]); log(END, 'XGB 1 vista (imagen)', split, **reg_metrics(d.rsl.values[b], r.predict(X1[b]), d.fruit.values[b]))
        XT = np.hstack([X1, Gimg]); r = xgb().fit(XT[a], d.rsl.values[a]); log(END, 'XGB 1 vista + T (imagen)', split, **reg_metrics(d.rsl.values[b], r.predict(XT[b]), d.fruit.values[b]))
        # por fruta-día
        a, b = tr & unc, te & unc
        for name, X in [('XGB multivista', X_mv), ('XGB multivista + T', X_mvT)]:
            r = xgb().fit(X[a], y[a]); log(END, name, split, **reg_metrics(y[b], r.predict(X[b]), fd.fruit.values[b]))
        yy, pp, ff = run_gru(fd, X_day, a, b); log(END, 'GRU secuencial (multivista + T)', split, **reg_metrics(yy, pp, ff))
        for name, X in [('Supervivencia multivista', X_mv), ('Supervivencia multivista + T', X_mvT)]:
            exp_t, med_t = run_surv(fd, X, tr & valid, te & valid, DMAX)
            dur, ev = y[te & valid], fd.event.values[te & valid]
            m = reg_metrics(dur[ev == 1], med_t[ev == 1], fd.fruit.values[te & valid][ev == 1])
            log(END, name, split, c_index=concordance_index(dur, exp_t, ev), **m)
        # conformal 90 %
        ti, si = np.where(a)[0], np.where(b)[0]
        ia, ib = next(GroupShuffleSplit(1, test_size=0.25, random_state=SEED).split(ti, groups=fd.fruit.values[ti]))
        r = xgb().fit(X_mvT[ti[ia]], y[ti[ia]]); res = np.abs(y[ti[ib]] - r.predict(X_mvT[ti[ib]]))
        n = len(res); q = np.quantile(res, min(1, np.ceil((n + 1) * 0.9) / n)); p = r.predict(X_mvT[si])
        lo, hi = np.maximum(p - q, 0), p + q
        log(END, 'Conformal multivista + T', split, cobertura=np.mean((y[si] >= lo) & (y[si] <= hi)), ancho=np.mean(hi - lo))
    pd.DataFrame(ROWS).to_csv(RES / 'vida_util.csv', index=False)

R = pd.DataFrame(ROWS); R['eval'] = np.where(R.split.str.startswith('LOCO'), 'LOCO', 'fold')
print(R[R['eval'] == 'fold'].groupby(['fin_vida', 'model']).mean(numeric_only=True).round(3).to_string())
