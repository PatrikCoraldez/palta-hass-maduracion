"""Inferencia por fruta para la RSL. Uso: r2b_analisis.py 4|5"""
import sys; from datos import *
sys.stdout.reconfigure(encoding='utf-8'); E = sys.argv[1]; END = int(E); df = cargar(); D = pd.read_pickle(OUT / f'r2_E{E}.pkl').reset_index(drop=True); B = 2000; rng = np.random.default_rng(SEED)
if END == 4 and (OUT / 'r5_rsl.pkl').exists(): x = pd.read_pickle(OUT / 'r5_rsl.pkl').rename(columns={'rasgos': 'model'}); x['event'] = 1; D = pd.concat([D, x], ignore_index=True)
D['esc'] = np.where(D.split.str.startswith('fold'), 'CV', D.split); gr = df.groupby('fruit').group.first(); ci = lambda x: np.nanpercentile(x, [2.5, 97.5]); pd.set_option('display.width', 250, 'display.max_columns', 60)
# recuentos
end = df[df.stage >= END].groupby('fruit').day.min(); f = df.groupby('fruit').agg(g=('group', 'first'), d0=('day', 'min'), last=('day', 'max')); f['end'] = end; f['ev'] = f.end.notna(); f['T'] = f.end.fillna(f['last']); df['T'] = df.fruit.map(f['T']); df['ev'] = df.fruit.map(f.ev)
c = f.groupby('g').agg(frutas=('ev', 'size'), eventos=('ev', 'sum'), mediana_seg=('T', 'median'), ev_dia0=('T', lambda t: (t == f.d0[t.index]).sum())); df['pre'] = df.day <= df['T']; c['img_ev'] = df[df.pre & df.ev].groupby('group').size(); c['img_cens'] = df[df.pre & ~df.ev].groupby('group').size(); c['img_post'] = df[~df.pre].groupby('group').size(); print(c); print(c.sum()); print('día inicial', f.d0.unique(), 'censuras por último día', f[~f.ev].groupby('g')['last'].describe()[['min', '50%', 'max']])
F, BT, PF = [], {}, {}
for (e, m), q in D[(D.event == 1) & ~D.model.str.startswith('conf')].groupby(['esc', 'model']):
    q = q.assign(ae=(q.y - q.p).abs(), se=(q.y - q.p) ** 2); w = .5 if m[:2] == '1v' else 1; h = q.groupby('fruit').agg(n=('ae', 'size'), ae=('ae', 'sum'), se=('se', 'sum'), y=('y', 'sum'), y2=('y', lambda v: (v ** 2).sum())) * w; PF[e, m] = h
    frs = h.index; W = np.random.default_rng(1).multinomial(len(h), np.ones(len(h)) / len(h), B).astype(float); s = lambda k: W @ h[k].values; n = s('n'); b = dict(mae=s('ae') / n, rmse=np.sqrt(s('se') / n), r2=1 - s('se') / (s('y2') - s('y') ** 2 / n), mae_f=W @ (h.ae / h.n).values / len(h), rmse_f=W @ np.sqrt(h.se / h.n).values / len(h)); BT[e, m] = b
    t = h.sum(); o = dict(mae=t.ae / t.n, rmse=np.sqrt(t.se / t.n), r2=1 - t.se / (t.y2 - t.y ** 2 / t.n), mae_f=(h.ae / h.n).mean(), rmse_f=np.sqrt(h.se / h.n).mean()); fo = np.sqrt(q.groupby('split').se.mean())
    F.append(dict(esc=e, model=m, frutas=len(h), fd=int(t.n), **o, **{f'{k}_{z}': ci(b[k])[i] for k in o for i, z in enumerate(['lo', 'hi'])}, sd_folds=fo.std(), p95=q.ae.quantile(.95), may3=(q.ae > 3).mean(), may5=(q.ae > 5).mean(), sesgo=(q.p - q.y).mean()))
F = pd.DataFrame(F); F.to_csv(OUT / f'r2b_E{E}_metricas.csv', index=False); print(F.round(3)[['esc', 'model', 'frutas', 'fd', 'mae', 'mae_lo', 'mae_hi', 'rmse', 'rmse_lo', 'rmse_hi', 'sd_folds', 'r2', 'r2_lo', 'r2_hi', 'mae_f', 'mae_f_lo', 'mae_f_hi', 'rmse_f', 'p95', 'may3', 'may5', 'sesgo']].to_string())
S = rng.choice([-1, 1], (10000, 478)).astype(np.int8); L = []
for e in F.esc.unique():
    for a, b in [('1v', '1v+T'), ('1v', 'mv'), ('1v+T', 'mv+T'), ('mv', 'mv+T'), ('T', 'mv+T'), ('gru', 'mv+T'), ('surv+T', 'mv+T'), ('surv', 'surv+T'), ('media', 'mv+T'), ('resnet18_ajus', 'mv+T'), ('resnet18_cong', 'mv+T'), ('convnext_tiny_cong', 'mv+T')]:
        if (e, a) not in PF: continue
        x, y = PF[e, a], PF[e, b]; assert (x.index == y.index).all() and np.allclose(x.n, y.n); d = (y.se - x.se).values; p = (1 + (np.abs(S[:, :len(d)] @ d) >= abs(d.sum()) - 1e-9).sum()) / 10001; z = BT[e, b]['rmse'] - BT[e, a]['rmse']; u = BT[e, b]['mae'] - BT[e, a]['mae']
        L.append(dict(esc=e, de=a, a=b, d_rmse=np.sqrt(y.se.sum() / y.n.sum()) - np.sqrt(x.se.sum() / x.n.sum()), lo=ci(z)[0], hi=ci(z)[1], d_mae=y.ae.sum() / y.n.sum() - x.ae.sum() / x.n.sum(), mlo=ci(u)[0], mhi=ci(u)[1], p=p))
L = pd.DataFrame(L); L['holm'] = 1.
for e, g in L.groupby('esc'): o = g.p.sort_values(); L.loc[o.index, 'holm'] = np.minimum(1, np.maximum.accumulate(o.values * np.arange(len(o), 0, -1)))
L.to_csv(OUT / f'r2b_E{E}_dif.csv', index=False); print(L.round(4).to_string())
q = D[(D.event == 1) & (D.esc == 'CV') & D.model.isin(['1v', 'mv+T', 'gru', 'surv+T'])]; q = q.assign(g=q.fruit.map(gr), se=(q.y - q.p) ** 2, s=q.p - q.y); print(np.sqrt(q.groupby(['model', 'g']).se.mean()).unstack().round(2)); print(q[q.model == 'mv+T'].assign(b=pd.cut(q.y, [-1, 2, 5, 10, 30])).groupby(['g', 'b'], observed=True).agg(n=('se', 'size'), rmse=('se', lambda v: np.sqrt(v.mean())), sesgo=('s', 'mean')).round(2))
# índice C: pares dentro de cada modelo entrenado (misma partición)
for m in ('surv', 'surv+T'):
    for e in ('CV', 'LOCO-T10', 'LOCO-T20', 'LOCO-Tam'):
        q = D[(D.model == m) & (D.esc == e)]; frs = np.sort(q.fruit.unique()); n = len(frs); acc = {k: [np.zeros((n, n)), np.zeros((n, n))] for k in ('todos', 'dia')}
        for _, h in q.groupby('split'):
            t, ev, r, fi, dy = h.y.values, h.event.values.astype(bool), h.esperado.values, np.searchsorted(frs, h.fruit.values), h.day.values
            cmp_ = ((t[:, None] < t) | ((t[:, None] == t) & ~ev[None])) & ev[:, None]; con = (r[:, None] < r) + .5 * (r[:, None] == r)
            for k, mk in (('todos', cmp_), ('dia', cmp_ & (dy[:, None] == dy))): i, j = np.nonzero(mk); np.add.at(acc[k][0], (fi[i], fi[j]), con[i, j]); np.add.at(acc[k][1], (fi[i], fi[j]), 1)
        W = np.random.default_rng(1).multinomial(n, np.ones(n) / n, B).astype(float); off = 1 - np.eye(n); res = {}
        for k, A in (('todos', acc['todos']), ('entre frutas', [a * off for a in acc['todos']]), ('mismo día', [a * off for a in acc['dia']])): b = ((W @ A[0]) * W).sum(1) / ((W @ A[1]) * W).sum(1); res[k] = [round(A[0].sum() / A[1].sum(), 3), *ci(b).round(3)]
        print('C', m, e, res)
# calibración de la supervivencia
from lifelines import KaplanMeierFitter; Z = np.load(OUT / f'r2_S_E{E}.npz'); cal = []
for m in ('surv', 'surv+T'):
    q = D[(D.model == m) & (D.esc == 'CV')]; S_ = np.concatenate([Z[f'{m}|fold{k}'] for k in range(5)]); assert len(S_) == len(q); 
    for h in (3, 5):
        p = 1 - S_[:, h]; bi = pd.qcut(p, 10, labels=False, duplicates='drop')
        for b in np.unique(bi): x = q[bi == b]; km = KaplanMeierFitter().fit(x.y, x.event); cal.append(dict(model=m, h=h, bin=b, pred=p[bi == b].mean(), obs=1 - km.predict(h), n=len(x)))
cal = pd.DataFrame(cal); cal.to_csv(OUT / f'r2b_E{E}_calib.csv', index=False); print(cal.assign(e=(cal.pred - cal.obs).abs() * cal.n).groupby(['model', 'h']).apply(lambda g: g.e.sum() / g.n.sum(), include_groups=False).round(3)); print(cal[cal.model == 'surv+T'].pivot(index='bin', columns='h', values=['pred', 'obs']).round(2))
# conformal
K_ = []
for tipo in ('observación', 'máximo por fruta'):
    T = []
    for s, h in D[D.model == 'conf_test'].groupby('split'):
        ca = D[(D.model == 'conf_cal') & (D.split == s)]; r = (ca.y - ca.p).abs(); r = r.values if tipo == 'observación' else r.groupby(ca.fruit).max().values; n = len(r); qh = np.sort(r)[min(n, int(np.ceil((n + 1) * .9))) - 1]; lo = np.maximum(h.p - qh, 0); T.append(h.assign(ok=(h.y >= lo) & (h.y <= h.p + qh), w=h.p + qh - lo, q=qh, ncal=ca.fruit.nunique()))
    T = pd.concat(T); T['esc'] = np.where(T.split.str.startswith('fold'), 'CV', T.split)
    for e, h in T.groupby('esc'):
        a = h.groupby('fruit').agg(n=('ok', 'size'), ok=('ok', 'sum'), todo=('ok', 'all')); W = np.random.default_rng(1).multinomial(len(a), np.ones(len(a)) / len(a), B).astype(float)
        c1 = (W @ a.ok.values) / (W @ a.n.values); c2 = W @ (a.ok / a.n).values / len(a); c3 = W @ a.todo.values.astype(float) / len(a)
        K_.append(dict(score=tipo, esc=e, q=h.groupby('split').q.first().mean(), fr_cal=h.groupby('split').ncal.first().mean(), cob_fd=h.ok.mean(), lo=ci(c1)[0], hi=ci(c1)[1], cob_fruta=(a.ok / a.n).mean(), flo=ci(c2)[0], fhi=ci(c2)[1], simult=a.todo.mean(), slo=ci(c3)[0], shi=ci(c3)[1], ancho=h.w.mean(), ancho_med=h.w.median()))
K_ = pd.DataFrame(K_); K_.to_csv(OUT / f'r2b_E{E}_conformal.csv', index=False); print(K_.round(3).to_string())
