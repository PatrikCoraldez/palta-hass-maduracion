"""Inferencia por fruta para la clasificación: bootstrap agrupado, permutación por fruta, métricas por clase, balance por fruta."""
import sys, json; from datos import *
sys.stdout.reconfigure(encoding='utf-8'); df = cargar(); B = 5000; rng = np.random.default_rng(SEED)
P = pd.read_csv(RES / 'predicciones.csv'); P['fruit'] = df.fruit.values[P.idx]
def conf(p, frs):
    C = np.zeros((len(frs), 5, 5)); np.add.at(C, (pd.Index(frs).get_indexer(p.fruit), p.y.values, p.pred.values), 1); return C
W2 = np.subtract.outer(np.arange(5), np.arange(5)) ** 2 / 16
def mets(C):                       # C (...,5,5) -> dict
    n = C.sum((-1, -2)); tp = np.diagonal(C, axis1=-2, axis2=-1); r, c = C.sum(-1), C.sum(-2)
    with np.errstate(all='ignore'):
        f = 2 * tp / (r + c); rec = tp / r
        E = r[..., :, None] * c[..., None, :] / n[..., None, None]
        return dict(acc=tp.sum(-1) / n, f1=np.nanmean(f, -1), bacc=np.nanmean(rec, -1), qwk=1 - (C * W2).sum((-1, -2)) / (E * W2).sum((-1, -2)),
                    w1=(C * (W2 <= 1 / 16)).sum((-1, -2)) / n, mae=(C * np.sqrt(W2) * 4).sum((-1, -2)) / n)
def ci(x): return np.nanpercentile(x, [2.5, 97.5])
F = {}; filas = []; boot = {}
for esc in ['CV', 'LOCO-T10', 'LOCO-T20', 'LOCO-Tam']:
    q = P[P.split.str.startswith('fold')] if esc == 'CV' else P[P.split == esc]; frs = np.sort(q.fruit.unique())
    W = rng.multinomial(len(frs), np.ones(len(frs)) / len(frs), B).astype(float)
    for m, g in q.groupby('model'):
        C = conf(g, frs); F[esc, m] = C; a = np.trace(C, axis1=1, axis2=2) / C.sum((1, 2))
        b = mets(np.einsum('bf,fij->bij', W, C)); b['acc_fruta'] = W @ a / len(frs); o = mets(C.sum(0)); o['acc_fruta'] = a.mean(); boot[esc, m] = b
        filas.append(dict(esc=esc, model=m, n_img=len(g), n_fr=len(frs), **{k: v for k, v in o.items()}, **{f'{k}_{s}': ci(b[k])[i] for k in o for i, s in enumerate(['lo', 'hi'])}))
T = pd.DataFrame(filas); T.to_csv(OUT / 'r1_metricas.csv', index=False)
pd.set_option('display.width', 250, 'display.max_columns', 60); print(T[['esc','model','n_img','n_fr','acc','acc_lo','acc_hi','acc_fruta','acc_fruta_lo','acc_fruta_hi','f1','f1_lo','f1_hi','bacc','qwk','qwk_lo','qwk_hi','w1','mae']].round(3).to_string())
# diferencias pareadas contra ResNet-18 CE
ref = 'resnet18-ce'; D = []; c = lambda m: np.trace(F['CV', m], axis1=1, axis2=2); N = F['CV', ref].sum()
S = rng.choice([-1, 1], (20000, 478)).astype(np.int8)
for m in P.model.unique():
    if m == ref: continue
    d = c(m) - c(ref); obs = d.sum(); p = (1 + (np.abs(S @ d) >= abs(obs)).sum()) / 20001
    D.append(dict(model=m, d_acc=obs / N, **{f'd_{k}_{s}': ci(boot['CV', m][k] - boot['CV', ref][k])[i] for k in ('acc', 'f1', 'qwk') for i, s in enumerate(['lo', 'hi'])},
                  d_f1=T[(T.esc == 'CV') & (T.model == m)].f1.item() - T[(T.esc == 'CV') & (T.model == ref)].f1.item(), d_qwk=T[(T.esc == 'CV') & (T.model == m)].qwk.item() - T[(T.esc == 'CV') & (T.model == ref)].qwk.item(), p=p))
D = pd.DataFrame(D).sort_values('p'); k = len(D); D['p_holm'] = np.minimum(1, np.maximum.accumulate(D.p.values * np.arange(k, 0, -1))); D.to_csv(OUT / 'r1_dif.csv', index=False); print(D.round(4).to_string())
# por clase
for m in ('resnet18-corn', 'resnet18-ce'):
    C = F['CV', m].sum(0); tp = np.diag(C); Wc = rng.multinomial(478, np.ones(478) / 478, B).astype(float); Cb = np.einsum('bf,fij->bij', Wc, F['CV', m]); t = np.diagonal(Cb, axis1=1, axis2=2)
    rec = t / Cb.sum(2); print(m, 'P', (tp / C.sum(0)).round(3), 'R', (tp / C.sum(1)).round(3), 'F1', (2 * tp / (C.sum(0) + C.sum(1))).round(3), 'R ic', np.percentile(rec, [2.5, 97.5], 0).round(3).tolist())
for m in ('resnet18-corn', 'convnext_tiny-corn'):
    if ('LOCO-T10', m) in F:
        for g in GROUPS: C = F[f'LOCO-{g}', m].sum(0); print(g, m, 'R', (np.diag(C) / C.sum(1)).round(3), 'sesgo', round((C.sum(0) @ np.arange(5) - C.sum(1) @ np.arange(5)) / C.sum(), 3))
print(pd.crosstab(df.group, df.stage, margins=True)); print(df.groupby(['group', 'stage']).fruit.nunique().unstack())
print(df.groupby('fold').agg(img=('y', 'size'), fr=('fruit', 'nunique')), df.groupby(['fold', 'group']).fruit.nunique().unstack(), pd.crosstab(df.fold, df.stage))
nd = df.groupby('fruit').day.nunique(); print('días por fruta', nd.groupby(nd.index.str[:3]).describe().round(1))
# etiquetas ambiguas: a <=1 día de un cambio de estadio; acuerdo de etiqueta entre lados
fd = df.groupby(['fruit', 'day']).stage.agg(['min', 'max']); print('fruta-día con lados en distinto estadio', (fd['min'] != fd['max']).mean())
def dist(g):
    d = g.day.values; s = g.stage.values; o = np.argsort(d, kind='stable'); d, s = d[o], s[o]; ch = np.where(s[1:] != s[:-1])[0]
    r = np.full(len(d), 99.)
    if len(ch): r = np.minimum(np.abs(d[:, None] - d[ch]).min(1), np.abs(d[:, None] - d[ch + 1]).min(1))
    return pd.Series(r, index=g.index[o])
dc = pd.concat([dist(g) for _, g in df.groupby(['fruit', 'side'])]).sort_index().values
for m in ('resnet18-ce', 'resnet18-corn'):
    q = P[P.split.str.startswith('fold') & (P.model == m)]; ok = (q.y == q.pred).values; z = dc[q.idx]; print(m, 'borde (foto contigua a cambio)', (z == 0).mean().round(3), 'acc borde', ok[z == 0].mean().round(3), 'acc interior', ok[z > 0].mean().round(3), 'acc >=2 días', ok[z >= 2].mean().round(3))
df[['archivo', 'fruit', 'group', 'side', 'day', 'stage', 'fold']].to_csv(OUT / 'manifiesto_imagenes.csv', index=False); df.groupby('fruit').agg(condicion=('group', 'first'), fold=('fold', 'first'), imagenes=('y', 'size')).to_csv(OUT / 'manifiesto_frutas.csv')
