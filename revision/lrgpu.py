"""Regresión logística multinomial L2 (misma función objetivo que scikit-learn con C) resuelta con L-BFGS en GPU."""
import torch, numpy as np
def lr_pred(Xa, ya, Xb, C=.5, K=5):
    mu, sd = Xa.mean(0), Xa.std(0); sd[sd == 0] = 1; t = lambda v: torch.tensor((v - mu) / sd, dtype=torch.float64, device='cuda'); A, B = t(Xa), t(Xb); y = torch.tensor(ya, device='cuda').long()
    W = torch.zeros(A.shape[1], K, dtype=torch.float64, device='cuda', requires_grad=True); b = torch.zeros(K, dtype=torch.float64, device='cuda', requires_grad=True)
    o = torch.optim.LBFGS([W, b], max_iter=600, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-6, tolerance_change=1e-10)
    def f(): o.zero_grad(); l = torch.nn.functional.cross_entropy(A @ W + b, y) + .5 * (W ** 2).sum() / (C * len(y)); l.backward(); return l
    o.step(f)
    with torch.no_grad(): return (B @ W + b).argmax(1).cpu().numpy()
