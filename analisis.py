r"""Análisis de resultados para el artículo.
Uso:  .venv\Scripts\python.exe analisis.py [carpeta_resultados]
Genera tablas (CSV y Markdown), pruebas McNemar y figuras en <carpeta>/articulo/.
"""
import sys, os, glob, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix
from lifelines import KaplanMeierFitter
from PIL import Image

ROOT = Path(__file__).parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'resultados'
OUT = RES / 'articulo'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 7.5, 'figure.dpi': 300, 'axes.spines.top': False, 'axes.spines.right': False})

R = pd.read_csv(RES / 'resultados.csv')
R['eval'] = np.where(R.split.str.startswith('LOCO'), 'LOCO', 'fold')
P = pd.read_csv(RES / 'predicciones.csv') if (RES / 'predicciones.csv').exists() else None

def mean_sd(s):
    s = s.dropna()
    if len(s) == 0: return ''
    return f'{s.mean():.3f}' if len(s) == 1 else f'{s.mean():.3f} ± {s.std(ddof=1):.3f}'

NAMES = {
    'RF-color': 'Color HSV/Lab + RF', 'XGB-color': 'Color HSV/Lab + XGBoost',
    'resnet18-ce': 'ResNet-18 (CE)', 'resnet18-corn': 'ResNet-18 (CORN)',
    'effnetv2_s-ce': 'EfficientNetV2-S (CE)', 'effnetv2_s-corn': 'EfficientNetV2-S (CORN)',
    'convnext_tiny-ce': 'ConvNeXt-Tiny (CE)', 'convnext_tiny-corn': 'ConvNeXt-Tiny (CORN)',
    'DINOv2-frozen+LR': 'DINOv2 congelado + LR',
}

# ---------------- Tabla 1: clasificación por imagen ----------------
cls_models = [m for m in NAMES if m in set(R.model)]
rows = []
for m in cls_models:
    d = R[(R.model == m) & (R['eval'] == 'fold')]
    l = R[(R.model == m) & (R['eval'] == 'LOCO')]
    rows.append({'Modelo': NAMES[m], 'Accuracy': mean_sd(d.acc), 'F1 macro': mean_sd(d.f1_macro), 'QWK': mean_sd(d.qwk),
                 '±1 estadio': mean_sd(d.within1), 'n_folds': len(d),
                 'Acc LOCO-T10': mean_sd(l[l.split == 'LOCO-T10'].acc), 'Acc LOCO-T20': mean_sd(l[l.split == 'LOCO-T20'].acc),
                 'Acc LOCO-Tam': mean_sd(l[l.split == 'LOCO-Tam'].acc)})
T1 = pd.DataFrame(rows)

# ---------------- Tabla 2: multivista + temperatura (estadio por fruta-día) ----------------
rows = []
for v in ['1vista', '1vista+T', 'multivista', 'multivista+T']:
    d = R[(R.model == f'estadio-{v}') & (R['eval'] == 'fold')]; l = R[(R.model == f'estadio-{v}') & (R['eval'] == 'LOCO')]
    if len(d): rows.append({'Entrada (DINOv2)': v, 'Accuracy': mean_sd(d.acc), 'F1 macro': mean_sd(d.f1_macro), 'QWK': mean_sd(d.qwk),
                            'Accuracy LOCO (media 3 condiciones)': f'{l.acc.mean():.3f}'})
T2 = pd.DataFrame(rows)

# ---------------- Tablas 3-4: vida útil remanente (vida_util.csv de vida_util.py) ----------------
VPATH = Path(os.environ.get('VIDA', RES / 'vida_util.csv'))
V = pd.read_csv(VPATH) if VPATH.exists() else pd.DataFrame()
RSL_ORDER = ['Media constante', 'XGB 1 vista (imagen)', 'XGB 1 vista + T (imagen)', 'XGB multivista', 'XGB multivista + T',
             'GRU secuencial (multivista + T)', 'Supervivencia multivista', 'Supervivencia multivista + T']
T3, T3b, T4 = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
if len(V):
    V['eval'] = np.where(V.split.str.startswith('LOCO'), 'LOCO', 'fold')
    rows, rows_l = [], []
    for fin in ['estadio 4', 'estadio 5']:
        for m in RSL_ORDER:
            d = V[(V.fin_vida == fin) & (V.model == m) & (V['eval'] == 'fold')]
            if not len(d): continue
            rows.append({'Fin de vida': 'E4' if fin.endswith('4') else 'E5', 'Modelo': m, 'MAE': mean_sd(d.mae), 'RMSE': mean_sd(d.rmse),
                         'R²': mean_sd(d.r2), 'Índice C': mean_sd(d.c_index) if d.c_index.notna().any() else '—', 'n_folds': len(d)})
            l = V[(V.fin_vida == fin) & (V.model == m) & (V['eval'] == 'LOCO')]
            if len(l): rows_l.append({'Fin de vida': 'E4' if fin.endswith('4') else 'E5', 'Modelo': m,
                                      **{f'RMSE {g}': mean_sd(l[l.split == f'LOCO-{g}'].rmse) for g in ['T10', 'T20', 'Tam']},
                                      **{f'MAE {g}': mean_sd(l[l.split == f'LOCO-{g}'].mae) for g in ['T10', 'T20', 'Tam']}})
    T3, T3b = pd.DataFrame(rows), pd.DataFrame(rows_l)
    c = V[V.model.str.startswith('Conformal')]
    if len(c):
        rows = []
        for fin in ['estadio 4', 'estadio 5']:
            cf = c[c.fin_vida == fin]
            if not len(cf): continue
            f = cf[cf['eval'] == 'fold']
            rows.append({'Fin de vida': 'E4' if fin.endswith('4') else 'E5', 'Evaluación': 'Por fruta', 'Cobertura': mean_sd(f.cobertura), 'Ancho (días)': mean_sd(f.ancho)})
            for g in ['T10', 'T20', 'Tam']:
                l = cf[cf.split == f'LOCO-{g}']
                if len(l): rows.append({'Fin de vida': 'E4' if fin.endswith('4') else 'E5', 'Evaluación': f'LOCO-{g}', 'Cobertura': mean_sd(l.cobertura), 'Ancho (días)': mean_sd(l.ancho)})
        T4 = pd.DataFrame(rows)

# ---------------- McNemar exacto vs. ResNet-18 (CE), predicciones fuera de fold ----------------
T5 = pd.DataFrame()
if P is not None:
    Pf = P[P.split.str.startswith('fold')]
    base = 'resnet18-ce'
    b = Pf[Pf.model == base].set_index('idx')
    rows = []
    for m in cls_models:
        if m == base: continue
        o = Pf[Pf.model == m].set_index('idx')
        j = b.join(o, lsuffix='_b', rsuffix='_m', how='inner')
        if not len(j): continue
        cb, cm = j.pred_b == j.y_b, j.pred_m == j.y_m
        n01, n10 = int((cb & ~cm).sum()), int((~cb & cm).sum())
        p = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        rows.append({'Modelo': NAMES[m], 'n imágenes': len(j), 'Acc base': cb.mean(), 'Acc modelo': cm.mean(),
                     'solo base acierta': n01, 'solo modelo acierta': n10, 'p': p})
    T5 = pd.DataFrame(rows)
    if len(T5):   # corrección de Holm
        o = np.argsort(T5.p.values); k = len(o); adj = np.empty(k); run = 0
        for r, i in enumerate(o):
            run = max(run, min(1, (k - r) * T5.p.values[i])); adj[i] = run
        T5['p Holm'] = adj
        T5 = T5.round({'Acc base': 3, 'Acc modelo': 3}); T5['p'] = T5.p.map('{:.2e}'.format); T5['p Holm'] = T5['p Holm'].map('{:.2e}'.format)

with open(OUT / 'tablas.md', 'w', encoding='utf-8') as fh:
    for name, t in [('Tabla 1. Clasificación del estadio (por imagen)', T1), ('Tabla 2. Multivista y temperatura', T2),
                    ('Tabla 3. Vida útil remanente (por fruta)', T3), ('Tabla 3b. Vida útil remanente (LOCO)', T3b), ('Tabla 4. Predicción conformal (90%)', T4),
                    ('Tabla 5. McNemar vs. ResNet-18 (CE)', T5)]:
        fh.write(f'## {name}\n\n{t.to_markdown(index=False) if len(t) else "(sin datos)"}\n\n')
        if len(t): t.to_csv(OUT / f'{name.split(".")[0].replace(" ", "_").lower()}.csv', index=False)
print(open(OUT / 'tablas.md', encoding='utf-8').read())

# ---------------- Figuras ----------------
# Fig 1: ejemplos por estadio y condición
xls = glob.glob(str(ROOT / 'data/**/*.xlsx'), recursive=True)[0]
meta = pd.read_excel(xls)
imgs = {Path(p).stem: p for p in glob.glob(str(ROOT / 'data/**/*.jpg'), recursive=True)}
meta = meta[meta['File Name'].isin(imgs)]
fig, axs = plt.subplots(3, 5, figsize=(5.2, 3.3))
for i, g in enumerate(['T10', 'T20', 'Tam']):
    for s in range(1, 6):
        sub = meta[(meta['Storage Group'] == g) & (meta['Ripening Index Classification'] == s)]
        ax = axs[i, s - 1]; ax.axis('off')
        if len(sub):
            ax.imshow(Image.open(imgs[sub.sample(1, random_state=3)['File Name'].iloc[0]]).resize((300, 300)))
        if i == 0: ax.set_title(f'Estadio {s}')
        if s == 1: ax.text(-40, 150, g, rotation=90, va='center', fontsize=8)
plt.tight_layout(); plt.savefig(OUT / 'fig1_ejemplos.png'); plt.close()

# Fig 2: Kaplan-Meier por condición (fin de vida = primer día en estadio 5)
meta['fruit'] = meta['Storage Group'] + '_' + meta.Sample.astype(str)
g = meta.groupby('fruit')
fr = pd.DataFrame({'grp': g['Storage Group'].first(), 'last': g['Day of Experiment'].max(),
                   'end': g[['Ripening Index Classification', 'Day of Experiment']].apply(
                       lambda x: x.loc[x['Ripening Index Classification'] == 5, 'Day of Experiment'].min())})
fr['event'] = fr.end.notna().astype(int); fr['T'] = fr.end.fillna(fr['last'])
fig, ax = plt.subplots(figsize=(3.6, 2.7))
km_rows = []
for grp, lab in [('T10', 'T10 (10 °C, 85% HR)'), ('T20', 'T20 (20 °C, 85% HR)'), ('Tam', 'Tam (ambiente)')]:
    d = fr[fr.grp == grp]; km = KaplanMeierFitter().fit(d['T'], d.event, label=lab); km.plot_survival_function(ax=ax, ci_show=True)
    km_rows.append({'Condición': grp, 'Frutas': len(d), 'Llegan a estadio 5': int(d.event.sum()), 'Censuradas': int((1 - d.event).sum()),
                    'Mediana vida útil (días)': km.median_survival_time_})
ax.set_xlabel('Día del experimento'); ax.set_ylabel('Proporción sin llegar al estadio 5'); plt.tight_layout()
plt.savefig(OUT / 'fig2_kaplan_meier.png'); plt.close()
TKM = pd.DataFrame(km_rows); TKM.to_csv(OUT / 'tabla0_dataset.csv', index=False)
with open(OUT / 'tablas.md', 'a', encoding='utf-8') as fh: fh.write('## Tabla 0. Dataset\n\n' + TKM.to_markdown(index=False) + '\n\n')
print(TKM)

# Fig 3: F1 macro y QWK por modelo (folds) + accuracy LOCO
agg = R[R.model.isin(cls_models)].groupby(['model', 'eval']).agg(f1=('f1_macro', 'mean'), f1s=('f1_macro', 'std'), acc=('acc', 'mean'), accs=('acc', 'std'), qwk=('qwk', 'mean')).reset_index()
fd_ = agg[agg['eval'] == 'fold'].set_index('model').reindex(cls_models)
lo_ = agg[agg['eval'] == 'LOCO'].set_index('model').reindex(cls_models)
fig, ax = plt.subplots(figsize=(4.0, 3.0)); x = np.arange(len(cls_models)); w = 0.38
ax.bar(x - w / 2, fd_.acc, w, yerr=fd_.accs.fillna(0), label='Por fruta (5 particiones)', color='#4C72B0', capsize=3)
ax.bar(x + w / 2, lo_.acc, w, yerr=lo_.accs.fillna(0), label='Condición no vista (LOCO)', color='#DD8452', capsize=3)
ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in cls_models], rotation=35, ha='right'); ax.set_ylabel('Exactitud'); ax.set_ylim(0, 1); ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
plt.tight_layout(); plt.savefig(OUT / 'fig3_clasificacion.png'); plt.close()

# Fig 4: matriz de confusión del mejor modelo (F1 macro medio)
if P is not None:
    best = fd_.f1.idxmax()
    d = P[(P.model == best) & P.split.str.startswith('fold')]
    cm = confusion_matrix(d.y, d.pred, normalize='true')
    fig, ax = plt.subplots(figsize=(2.9, 2.6)); im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]): ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='white' if cm[i, j] > .5 else 'black', fontsize=6.5)
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(range(1, 6)); ax.set_yticklabels(range(1, 6))
    ax.set_xlabel('Estadio predicho'); ax.set_ylabel('Estadio real'); ax.set_title(NAMES[best], fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / 'fig4_confusion.png'); plt.close()
    with open(OUT / 'mejor_modelo.txt', 'w') as fh: fh.write(best)

# Fig 5: RMSE de vida útil remanente (E4, comparable con Mudau et al.)
if len(V):
    order = [m for m in RSL_ORDER if m in set(V.model)]
    fig, ax = plt.subplots(figsize=(4.2, 3.2)); x = np.arange(len(order)); w = 0.2
    for i, (sp, c, lab_) in enumerate([('fold', '#4C72B0', 'Por fruta'), ('LOCO-T10', '#DD8452', 'LOCO-T10'),
                                       ('LOCO-T20', '#55A868', 'LOCO-T20'), ('LOCO-Tam', '#C44E52', 'LOCO-Tam')]):
        sel = (V['eval'] == 'fold') if sp == 'fold' else (V.split == sp)
        vals = [V[(V.fin_vida == 'estadio 4') & (V.model == m) & sel].rmse.mean() for m in order]
        ax.bar(x + (i - 1.5) * w, vals, w, label=lab_, color=c)
    short = [m.replace(' (imagen)', '').replace('Supervivencia', 'Superv.').replace('GRU secuencial (multivista + T)', 'GRU secuencial') for m in order]
    ax.set_xticks(x); ax.set_xticklabels(short, rotation=30, ha='right'); ax.set_ylabel('RMSE (días), fin = E4')
    ax.legend(frameon=False, ncol=2, fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(); plt.savefig(OUT / 'fig5_vida_util.png'); plt.close()

if (RES / 'gradcam.png').exists(): shutil.copy(RES / 'gradcam.png', OUT / 'fig6_gradcam.png')
print('Listo:', OUT)
