"""RSL con predicciones guardadas por fruta-día (E4 y E5). Reutiliza las funciones de vida_util.py. Uso: r2_rsl.py 4|5"""
import sys; END = int(sys.argv[1]); from pathlib import Path
A = Path(__file__).resolve().parent; sys.argv = ['x']; sys.stdout.reconfigure(encoding='utf-8')
src = (A.parent / 'vida_util.py').read_text(encoding='utf-8').split('ROWS = []')[0]
__file__ = str(A.parent / 'vida_util.py'); exec(src)
def xgb(): return XGBRegressor(n_estimators=600, max_depth=5, learning_rate=.03, subsample=.8, colsample_bytree=.5, tree_method='hist', device='cpu', n_jobs=8, random_state=SEED, objective='reg:absoluteerror')
import time; t0 = time.time(); OUT = A / 'salidas'; torch.set_num_threads(2)
def surv(fd, X, tr, te, DMAX, epochs=200):    # = run_surv, con lotes por índice (mismo modelo, pérdida e hiperparámetros)
    seed_all(); sc = StandardScaler().fit(X[tr]); Z = lambda m: torch.tensor(sc.transform(X[m]), dtype=torch.float32, device=DEVICE)
    Xt = Z(tr); t = torch.tensor(np.clip(np.round(fd.rsl.values[tr]), 0, DMAX - 1), device=DEVICE).long(); e = torch.tensor(fd.event.values[tr], device=DEVICE)
    net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256, DMAX)).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); ix = torch.arange(DMAX, device=DEVICE)[None]
    TG = ((ix == t[:, None]) & (e[:, None] == 1)).float(); MK = (ix <= t[:, None]).float()
    for ep in range(epochs):
        net.train(); pm = torch.randperm(len(Xt), device=DEVICE)
        for i in range(0, len(Xt) - 255, 256):
            b = pm[i:i + 256]; loss = (F.binary_cross_entropy_with_logits(net(Xt[b]), TG[b], reduction='none') * MK[b]).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return torch.cumprod(1 - torch.sigmoid(net(Z(te))), 1).cpu().numpy()
d, img, fd, Ea, Eb, G1 = build(END); y = fd.rsl.values; R, SS = [], {}
X_mv = np.hstack([Ea, Eb]); X_mvT = np.hstack([Ea, Eb, G1]); X_day = np.hstack([(Ea + Eb) / 2, G1]).astype(np.float32)
Gi = pd.get_dummies(df.group).reindex(columns=GROUPS, fill_value=0).values.astype(np.float32); X1T = np.hstack([EMB, Gi])
ui = ((d.event == 1) & (d.rsl >= 0)).values; unc = ((fd.event == 1) & (fd.rsl >= 0)).values; val = (fd.rsl >= 0).values; DMAX = int(np.ceil(fd.rsl.max())) + 2
print('END', END, 'imágenes', ui.sum(), 'fruta-día', unc.sum(), 'pares', len(fd), 'DMAX', DMAX)
def add(m, s, f, dy, yy, p, ev=1, side='', **k): R.append(pd.DataFrame(dict(model=m, split=s, fruit=f, day=dy, side=side, y=yy, p=p, event=ev, **k)))
for s, tr, te, ti, si in [(f'fold{k}', fd.fold != k, fd.fold == k, d.fold != k, d.fold == k) for k in FOLDS] + [(f'LOCO-{g}', fd.group != g, fd.group == g, d.group != g, d.group == g) for g in GROUPS]:
    pt = OUT / f'r2_parte_E{END}_{s}.pkl'
    if pt.exists(): r_, s_ = pd.read_pickle(pt); R += r_; SS.update(s_); print(s, 'ya hecho'); continue
    nR = len(R)
    tr, te, ti, si = [np.asarray(v) for v in (tr, te, ti, si)]; a, b = ti & ui, si & ui; ff = fd.fruit.values; dd = fd.day.values
    for n, X in (('1v', EMB), ('1v+T', X1T)): add(n, s, d.fruit.values[b], d.day.values[b], d.rsl.values[b], xgb().fit(X[a], d.rsl.values[a]).predict(X[b]), side=d.side.values[b])
    a, b = tr & unc, te & unc; add('media', s, ff[b], dd[b], y[b], np.full(b.sum(), y[a].mean()))
    for n, X in (('T', G1), ('mv', X_mv), ('mv+T', X_mvT)): add(n, s, ff[b], dd[b], y[b], xgb().fit(X[a], y[a]).predict(X[b]))
    yy, pp, fr = run_gru(fd, X_day, a, b); o = fd[b].sort_values('day').groupby('fruit').day.apply(list); add('gru', s, fr, np.concatenate([o[f] for f in pd.unique(fr)]), yy, pp)
    for n, X in (('surv', X_mv), ('surv+T', X_mvT)):
        v = te & val; S = surv(fd, X, tr & val, v, DMAX); add(n, s, ff[v], dd[v], y[v], (S > .5).sum(1).astype(float), fd.event.values[v], esperado=S.sum(1)); SS[f'{n}|{s}'] = S.astype(np.float32)
    ta = np.where(a)[0]; ia, ib = next(GroupShuffleSplit(1, test_size=.25, random_state=SEED).split(ta, groups=ff[ta])); r = xgb().fit(X_mvT[ta[ia]], y[ta[ia]]); c = ta[ib]
    add('conf_cal', s, ff[c], dd[c], y[c], r.predict(X_mvT[c])); add('conf_test', s, ff[b], dd[b], y[b], r.predict(X_mvT[b])); print(s, f'{time.time() - t0:.0f}s', flush=True)
    pd.to_pickle((R[nR:], {q: v_ for q, v_ in SS.items() if q.endswith('|' + s)}), pt)
pd.concat(R).to_pickle(OUT / f'r2_E{END}.pkl'); np.savez_compressed(OUT / f'r2_S_E{END}.npz', **SS)
D = pd.concat(R); D = D[(D.event == 1)]; D['cv'] = D.split.str[:4]; D['se'] = (D.y - D.p) ** 2; print(np.sqrt(D.groupby(['model', 'split']).se.mean()).unstack().round(2).to_string())
