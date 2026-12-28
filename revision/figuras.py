"""Figuras de la versión revisada (colores fijos por condición; texto >= 7 pt al ancho de columna de 8.6 cm)."""
import json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from datos import *; from lifelines import KaplanMeierFitter
F = Path(__file__).parent / 'figuras'; CO = {'T10': '#2a78d6', 'T20': '#d9782d', 'Tam': '#1a8f5a', 'CV': '#333333'}; NG = {'T10': 'T10 (10 °C)', 'T20': 'T20 (20 °C)', 'Tam': 'Tam (ambiente)', 'CV': 'Validación por fruta'}; MK = {'CV': 'o', 'T10': 's', 'T20': '^', 'Tam': 'D'}
plt.rcParams.update({'font.size': 7.5, 'savefig.dpi': 300, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .5, 'axes.axisbelow': True, 'lines.linewidth': 1.4})
df = cargar(); W = 3.4
def km():
    f, ax = plt.subplots(1, 2, figsize=(W, 2.1), sharey=True); g = df.groupby('fruit'); last = g.day.max(); gr = g.group.first()
    for a, E in zip(ax, (4, 5)):
        end = df[df.stage >= E].groupby('fruit').day.min().reindex(last.index)
        for c in GROUPS: m = gr == c; KaplanMeierFitter().fit(end.fillna(last)[m], end.notna()[m], label=NG[c]).plot_survival_function(ax=a, color=CO[c], ci_alpha=.15, legend=False)
        a.set_title(f'E{E} (llega al estadio {E})', fontsize=7.5); a.set_xlabel('Día del experimento'); a.set_ylim(0, 1.02)
    ax[0].set_ylabel('Proporción sin evento'); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc='lower center', fontsize=7, bbox_to_anchor=(.5, .94), columnspacing=1, handlelength=1.3); plt.tight_layout(); plt.savefig(F / 'km.png', bbox_inches='tight'); plt.close()
def esquema():
    f, ax = plt.subplots(figsize=(W, 1.95)); ax.axis('off'); ax.set_xlim(-3.6, 12.6); ax.set_ylim(-1.35, 3.0)
    for y, ev, end, lab in ((2, 6, 10, 'Fruta con\nevento'), (0.45, None, 10, 'Fruta\ncensurada')):
        ax.plot([0, end], [y, y], color='#999', lw=1, zorder=1); ax.text(-3.5, y, lab, va='center', fontsize=7)
        for d in range(end + 1):
            post = ev is not None and d > ev; ax.scatter(d, y, s=26, zorder=2, facecolor='white' if post else CO['T10'], edgecolor='#aaa' if post else CO['T10'], lw=.9)
        if ev: ax.scatter(ev, y, s=70, marker='X', color='#b3261e', zorder=3); ax.text(ev, y + .38, r'evento: $T_i$', ha='center', fontsize=7, color='#b3261e'); ax.annotate('', (6, y - .42), (3, y - .42), arrowprops=dict(arrowstyle='<->', lw=.8)); ax.text(4.6, y - .8, r'RSL $=T_i-t$ (exacta)', ha='center', fontsize=7, bbox=dict(fc='white', ec='none', pad=1)); ax.text(9, y + .38, 'excluidas', ha='center', fontsize=7, color='#777')
        else: ax.scatter(end, y, s=60, marker='|', color='k', zorder=3, lw=1.6); ax.text(end, y + .33, r'último día: $C_i$', ha='center', fontsize=7); ax.annotate('', (10, y - .42), (3, y - .42), arrowprops=dict(arrowstyle='<->', lw=.8)); ax.text(6, y - .8, r'RSL $> C_i-t$ (cota inferior)', ha='center', fontsize=7, bbox=dict(fc='white', ec='none', pad=1))
    ax.annotate('', (12.2, -.85), (0, -.85), arrowprops=dict(arrowstyle='->', lw=.8)); ax.text(0, -1.28, 'día 1', ha='center', fontsize=7); ax.text(3, -1.28, 'landmark t', ha='center', fontsize=7); ax.text(12.3, -1.28, 'días', ha='right', fontsize=7); ax.plot([3, 3], [-.85, 2.25], ls=':', color='#555', lw=.8, zorder=0)
    plt.tight_layout(pad=.2); plt.savefig(F / 'esquema.png'); plt.close()
def confusion():
    P = pd.read_csv(RES / 'predicciones.csv'); d = P[(P.model == 'resnet18-corn') & P.split.str.startswith('fold')]; c = np.zeros((5, 5)); np.add.at(c, (d.y, d.pred), 1); q = c / c.sum(1, keepdims=True)
    f, ax = plt.subplots(figsize=(3.0, 2.6)); ax.grid(False); ax.imshow(q, cmap='Blues', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5): ax.text(j, i, f'{q[i, j]:.2f}\n({int(c[i, j])})', ha='center', va='center', fontsize=7, color='white' if q[i, j] > .5 else 'black')
    ax.set(xticks=range(5), yticks=range(5), xticklabels=range(1, 6), yticklabels=range(1, 6), xlabel='Estadio predicho', ylabel='Estadio real'); plt.tight_layout(); plt.savefig(F / 'confusion.png'); plt.close()
def curvas():
    J = lambda n: pd.DataFrame(json.load(open(OUT / f'cnn_{n}.json'))['hist']); f, ax = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
    for a, L, t in ((ax[0], [f'resnet18_fold{k}_e8_s42' for k in range(5)], '8 épocas (5 particiones)'), (ax[1], [f'resnet18_fold0_e24_s{s}' for s in (42, 1, 2)], '24 épocas (3 semillas)')):
        for c, k, l in (('#2a78d6', 'tr_loss', 'Entrenamiento'), ('#b3261e', 'va_loss', 'Validación')):
            H = np.stack([J(n)[k].values for n in L]); x = np.arange(1, H.shape[1] + 1); [a.plot(x, h, color=c, lw=.6, alpha=.4) for h in H]; a.plot(x, H.mean(0), color=c, label=l)
        a.set_title(t, fontsize=7.5); a.set_xlabel('Época')
    ax[0].set_ylabel('Pérdida (CE)'); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=2, loc='lower center', fontsize=7, bbox_to_anchor=(.5, .94)); plt.tight_layout(); plt.savefig(F / 'curvas.png', bbox_inches='tight'); plt.close()
def rsl():
    M = pd.read_csv(OUT / 'r2b_E4_metricas.csv'); O = [('media', 'Media constante'), ('T', 'Solo condición'), ('1v', 'XGB 1 vista'), ('mv', 'XGB 2 vistas'), ('1v+T', 'XGB 1 vista + T'), ('mv+T', 'XGB 2 vistas + T'), ('gru', 'GRU'), ('surv', 'Superv. 2 vistas'), ('surv+T', 'Superv. 2 vistas + T')]
    f, ax = plt.subplots(figsize=(W, 3.0))
    for j, e in enumerate(['CV', 'LOCO-T10', 'LOCO-T20', 'LOCO-Tam']):
        q = M[M.esc == e].set_index('model').loc[[o[0] for o in O]]; k = e[-3:] if j else 'CV'; y = np.arange(len(O)) + (j - 1.5) * .19; ax.errorbar(q.rmse, y, xerr=[q.rmse - q.rmse_lo, q.rmse_hi - q.rmse], fmt=MK[k], ms=3.2, lw=.9, color=CO[k], label=NG['CV'] if not j else e)
    ax.set_yticks(range(len(O)), [o[1] for o in O]); ax.invert_yaxis(); ax.set_xlabel('RMSE (días), fin de vida E4'); ax.set_xlim(0); f.legend(*ax.get_legend_handles_labels(), ncol=2, fontsize=7, loc='lower center', bbox_to_anchor=(.55, .97)); plt.tight_layout(); plt.savefig(F / 'rsl.png', bbox_inches='tight'); plt.close()
def calib():
    C = pd.read_csv(OUT / 'r2b_E4_calib.csv'); C = C[C.model == 'surv+T']; f, ax = plt.subplots(1, 2, figsize=(W, 2.0)); ax[0].plot([0, 1], [0, 1], color='#999', lw=.8, ls='--')
    for h, c, m in ((3, '#2a78d6', 'o'), (5, '#b3261e', 's')): q = C[C.h == h]; ax[0].plot(q.pred, q.obs, marker=m, ms=3, color=c, label=f'{h} días')
    ax[0].set(xlabel='Probabilidad predicha', ylabel='Frecuencia observada', xlim=(-.03, 1.03), ylim=(-.03, 1.03)); ax[0].legend(fontsize=7, title='Horizonte', title_fontsize=7, loc='upper left', handlelength=1.2); ax[0].set_title('Calibración', fontsize=7.5)
    D = pd.read_pickle(OUT / 'r2_E4.pkl'); D = D[(D.model == 'surv+T') & D.split.str.startswith('fold')]; Z = np.load(OUT / 'r2_S_E4.npz'); S = np.concatenate([Z[f'surv+T|fold{k}'] for k in range(5)]); g = D.fruit.str[:3].values; d0 = D.day.values == df.day.min()
    for c in GROUPS: s = S[(g == c) & d0].mean(0); ax[1].step(np.arange(len(s) + 1), np.r_[1, s], where='post', color=CO[c], label=c)
    ax[1].set(xlabel='Días desde la foto', ylabel='S(u) media', ylim=(0, 1.03), xlim=(0, 34)); ax[1].legend(fontsize=7, handlelength=1, loc='upper right', borderaxespad=0); ax[1].set_title('Curvas predichas, día 1', fontsize=7.5); plt.tight_layout(); plt.savefig(F / 'calib.png'); plt.close()
for n in sys.argv[1:] or ['km', 'esquema', 'confusion', 'curvas', 'rsl', 'calib']: globals()[n](); print(n)
