"""Figura Grad-CAM: imagen, evidencia a favor y en contra de mayor madurez, dos frutas de prueba por estadio (elegidas al azar con semilla fija)."""
import torch, timm, aug, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from datos import *; from pytorch_grad_cam import GradCAM; from pytorch_grad_cam.utils.image import show_cam_on_image
df = cargar(); aug.iniciar(str(OUT)); mean, std = [torch.tensor(v, device='cuda').view(1, 3, 1, 1) for v in (MEAN, STD)]
m = timm.create_model(ARCHS['convnext_tiny'][0], num_classes=4); m.load_state_dict(torch.load(RES / 'convnext_tiny_corn_fold0.pt', map_location='cpu')); m.cuda().eval(); cam = GradCAM(model=m, target_layers=[m.stages[-1]])
q = pd.concat([g.drop_duplicates('fruit').sample(2, random_state=7) for _, g in df[df.fold == 0].groupby('stage')]); X = aug.lote(q.index.values, 0, False); T = (torch.from_numpy(X.copy()).cuda().permute(0, 3, 1, 2).contiguous().float() / 255 - mean) / std
with torch.no_grad(): p = (torch.sigmoid(m(T)).cumprod(1) > .5).sum(1).cpu().numpy() + 1
G = [cam(input_tensor=T, targets=[(lambda o, s=s: s * o.sum())] * len(X)) for s in (1, -1)]
f, ax = plt.subplots(7, 5, figsize=(3.4, 4.5), gridspec_kw=dict(height_ratios=[1, 1, 1, .42, 1, 1, 1], hspace=.05, wspace=.05, left=.07, right=.995, top=.925, bottom=.005)); [a.axis('off') for a in ax[3]]; N = ['Imagen', 'A favor', 'En contra']
for j in range(10):
    c, r = j // 2, 4 * (j % 2)
    for i, im in enumerate([X[j]] + [show_cam_on_image(X[j].astype(np.float32) / 255, g[j], use_rgb=True) for g in G]):
        a = ax[r + i, c]; a.imshow(im); a.set(xticks=[], yticks=[]); [s.set_visible(False) for s in a.spines.values()]
        if c == 0: a.set_ylabel(N[i], fontsize=7)
    ax[r, c].set_title(f'{q.group.values[j]}: real {q.stage.values[j]}\npredicho {p[j]}', fontsize=7, pad=2)
plt.savefig(Path(__file__).parent / 'figuras/cam.png', dpi=300); print('cam ok')
