"""Curvas por época, sensibilidad a épocas y semillas, y ResNet-18 en LOCO. Reanudable. Uso: r3_entrenar.py [--tiempo]"""
import sys, json, time
from concurrent.futures import ProcessPoolExecutor
import torch, torch.nn.functional as F, timm
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
import aug
from datos import *
sys.stdout.reconfigure(encoding='utf-8')
df = cargar(); Y = df.y.values; D = 'cuda'
mean, std = torch.tensor(MEAN, device=D).view(1, 3, 1, 1), torch.tensor(STD, device=D).view(1, 3, 1, 1)
EX = None
def lotes(idx, bs, tf, mezclar, soltar):
    idx = np.random.permutation(idx) if mezclar else idx
    B = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if soltar and len(B[-1]) < bs: B = B[:-1]
    sem = np.random.randint(0, 2**31, len(B)); fut = lambda n: EX.submit(aug.lote, B[n], int(sem[n]), tf)
    cola = [fut(n) for n in range(min(8, len(B)))]
    for n, b in enumerate(B):
        x = torch.from_numpy(cola.pop(0).result())
        if n + 8 < len(B): cola.append(fut(n + 8))
        yield (x.to(D).permute(0, 3, 1, 2).contiguous().float() / 255 - mean) / std, torch.tensor(Y[b], device=D).long()
def evaluar(m, idx):
    m.eval(); P, L = [], 0.
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for x, y in lotes(idx, 128, False, False, False):
            o = m(x).float(); L += F.cross_entropy(o, y, label_smoothing=.05, reduction='sum').item(); P.append(o.argmax(1).cpu())
    return L / len(idx), torch.cat(P).numpy()
def met(y, p): return dict(acc=accuracy_score(y, p), f1=f1_score(y, p, average='macro'), qwk=cohen_kappa_score(y, p, weights='quadratic'))
def correr(nombre, arch, tr, te, ep, seed, val, pesos=False):
    fj = OUT / f'cnn_{nombre}.json'
    if fj.exists(): return
    t0 = time.time(); a, lr, bs = ARCHS[arch]; seed_all(seed); va = None
    if val:
        i, j = next(GroupShuffleSplit(1, test_size=.15, random_state=SEED).split(tr, groups=df.fruit.values[tr])); tr, va = tr[i], tr[j]
    m = timm.create_model(a, pretrained=True, num_classes=K).to(D); n = len(tr) // bs
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=ep * n, pct_start=.15); sc = torch.amp.GradScaler('cuda'); H = []
    for e in range(ep):
        m.train(); s = ac = c = 0
        for x, y in lotes(tr, bs, True, True, True):
            with torch.autocast('cuda', dtype=torch.float16): o = m(x); l = F.cross_entropy(o.float(), y, label_smoothing=.05)
            opt.zero_grad(); sc.scale(l).backward(); sc.step(opt); sc.update(); sch.step()
            s += l.item() * len(y); ac += (o.argmax(1) == y).sum().item(); c += len(y)
        h = dict(epoca=e + 1, tr_loss=s / c, tr_acc=ac / c)
        if val: vl, p = evaluar(m, va); h.update(va_loss=vl, **{f'va_{k}': v for k, v in met(Y[va], p).items()})
        H.append(h); print(nombre, {k: round(v, 3) for k, v in h.items()}, f'{time.time() - t0:.0f}s', flush=True)
        if '--tiempo' in sys.argv: return
    _, p = evaluar(m, te); r = met(Y[te], p); print('  TEST', nombre, r, flush=True)
    pd.DataFrame(dict(idx=te, y=Y[te], pred=p)).to_csv(OUT / f'cnn_{nombre}_pred.csv', index=False)
    if pesos: torch.save(m.state_dict(), OUT / f'cnn_{nombre}.pt')
    json.dump(dict(nombre=nombre, arch=arch, epocas=ep, seed=seed, n_tr=len(tr), n_va=0 if va is None else len(va), test=r, hist=H, seg=time.time() - t0), open(fj, 'w'))
    del m; torch.cuda.empty_cache()
def main():
    global EX
    EX = ProcessPoolExecutor(4, initializer=aug.iniciar, initargs=(str(OUT),))
    S = {n: (np.where(a)[0], np.where(b)[0]) for n, a, b in splits(df)}
    for g in GROUPS: correr(f'resnet18_LOCO-{g}', 'resnet18', *S[f'LOCO-{g}'], 8, 42, False, True)
    for s in (42, 1, 2): correr(f'resnet18_fold0_e8_s{s}', 'resnet18', *S['fold0'], 8, s, True)
    for k in range(1, 5): correr(f'resnet18_fold{k}_e8_s42', 'resnet18', *S[f'fold{k}'], 8, 42, True)
    for a in ('convnext_tiny', 'effnetv2_s'): correr(f'{a}_fold0_e8_s42', a, *S['fold0'], 8, 42, True)
    for s in (42, 1, 2): correr(f'resnet18_fold0_e24_s{s}', 'resnet18', *S['fold0'], 24, s, True)
    EX.shutdown(); print('FIN', flush=True)
