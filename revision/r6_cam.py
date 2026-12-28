"""Grad-CAM cuantificado con la máscara del fruto y prueba de oclusión (modelos CORN)."""
import sys, time, torch, timm, aug, cv2; from datos import *; from seg import mask; from pytorch_grad_cam import GradCAM
sys.stdout.reconfigure(encoding='utf-8'); df = cargar(); aug.iniciar(str(OUT)); t0 = time.time(); mean, std = [torch.tensor(v, device='cuda').view(1, 3, 1, 1) for v in (MEAN, STD)]
T = lambda X: (torch.from_numpy(X.copy()).cuda().permute(0, 3, 1, 2).contiguous().float() / 255 - mean) / std
class Suma:
    def __init__(s, sg): s.g = sg
    def __call__(s, o): return s.g * o.sum()
def imgs(ix): return aug.lote(ix, 0, False)
C, O = [], []
for arch, lay in (('resnet18', lambda m: m.layer4[-1]), ('convnext_tiny', lambda m: m.stages[-1])):
    for k in range(5):
        m = timm.create_model(ARCHS[arch][0], num_classes=4); m.load_state_dict(torch.load(RES / f'{arch}_corn_fold{k}.pt', map_location='cpu')); m.cuda().eval(); d = df[df.fold == k]
        cam = GradCAM(model=m, target_layers=[lay(m)]); q = d.groupby('stage', group_keys=False).sample(40, random_state=SEED)
        for i in range(0, len(q), 20):
            r = q.iloc[i:i + 20]; X = imgs(r.index.values); K_ = np.stack([mask(x) for x in X])
            for sg in (1, -1):
                g = cam(input_tensor=T(X), targets=[Suma(sg)] * len(X)); e = (g * K_).sum((1, 2)) / (g.sum((1, 2)) + 1e-9); pk = [K_[j].ravel()[g[j].argmax()] for j in range(len(g))]
                C += [dict(arch=arch, stage=s, signo=sg, energia=a, area=b, pico=c, vacio=v) for s, a, b, c, v in zip(r.stage, e, K_.mean((1, 2)), pk, g.sum((1, 2)) == 0)]
        q = d.sample(1000, random_state=SEED)
        with torch.no_grad():
            for i in range(0, len(q), 100):
                r = q.iloc[i:i + 100]; X = imgs(r.index.values); K_ = np.stack([cv2.dilate(mask(x), np.ones((5, 5), np.uint8)) for x in X])[..., None]; bg = np.median(X[:, :12].reshape(len(X), -1, 3), 1).astype(np.uint8)[:, None, None]
                for v, Z in (('original', X), ('sin_fondo', np.where(K_, X, np.full_like(X, 128))), ('sin_fruto', np.where(K_, bg, X))):
                    p = (torch.sigmoid(m(T(Z))).cumprod(1) > .5).sum(1).cpu().numpy(); O += [dict(arch=arch, var=v, stage=s, ok=s - 1 == a, pred=a + 1, fruit=f) for s, a, f in zip(r.stage, p, r.fruit)]
        print(arch, k, f'{time.time() - t0:.0f}s', flush=True)
C, O = pd.DataFrame(C), pd.DataFrame(O); C.to_csv(OUT / 'r6_cam.csv', index=False); O.to_csv(OUT / 'r6_ocl.csv', index=False)
print(C.groupby(['arch', 'signo', 'stage'])[['energia', 'area', 'pico', 'vacio']].mean().round(3)); print(O.groupby(['arch', 'var']).ok.mean().round(3)); print(O.groupby(['arch', 'var', 'stage']).ok.mean().unstack().round(3)); print(O[O['var'] == 'sin_fruto'].groupby('arch').pred.value_counts(normalize=True).round(2))
