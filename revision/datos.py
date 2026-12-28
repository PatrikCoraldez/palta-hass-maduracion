"""Datos y utilidades comunes de los análisis de la revisión. Mismo df y mismas particiones que palta_hass.ipynb."""
import glob, random
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / 'resultados', ROOT / 'revision' / 'salidas'
OUT.mkdir(exist_ok=True); SEED = 42; GROUPS = ['T10', 'T20', 'Tam']; K = 5
ARCHS = {'resnet18': ('resnet18.tv_in1k', 3e-4, 64), 'effnetv2_s': ('tf_efficientnetv2_s.in21k_ft_in1k', 2e-4, 24),
         'convnext_tiny': ('convnext_tiny.fb_in22k_ft_in1k', 1e-4, 32)}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def seed_all(s=SEED):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def cargar():
    f = OUT / 'df.pkl'
    if f.exists(): return pd.read_pickle(f)
    meta = pd.read_excel(glob.glob(str(ROOT / 'data/**/*.xls*'), recursive=True)[0])
    by = {Path(p).stem.lower(): p for p in glob.glob(str(ROOT / 'data/**/*.jpg'), recursive=True)}
    df = pd.DataFrame({'archivo': meta['File Name'].astype(str), 'group': meta['Storage Group'].astype(str).str.strip(),
                       'sample': meta['Sample'].astype(str).str.strip(), 'stage': meta['Ripening Index Classification'].astype(int),
                       'day': meta['Day of Experiment'].astype(float), 'side': meta['File Name'].astype(str).str.split('_').str[3].str.lower()})
    df['fruit'] = df.group + '_' + df['sample']; df['y'] = df.stage - 1
    df['path'] = meta['File Name'].map(lambda s: by.get(Path(str(s)).stem.lower()))
    df = df.dropna(subset=['path']).reset_index(drop=True); df['fold'] = -1
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(df, y=df.group, groups=df.fruit)):
        df.loc[te, 'fold'] = k
    df.to_pickle(f); return df

def imagenes(df):
    """uint8 (N,256,256,3) en disco (mapeado en memoria, no ocupa RAM)."""
    f = OUT / 'img256.npy'
    if not f.exists():
        from concurrent.futures import ThreadPoolExecutor
        import io
        M = np.lib.format.open_memmap(f, 'w+', np.uint8, (len(df), 256, 256, 3))
        def uno(i):
            b = io.BytesIO(); Image.open(df.path[i]).convert('RGB').resize((256, 256), Image.BICUBIC).save(b, 'JPEG', quality=95)
            M[i] = np.asarray(Image.open(b).convert('RGB'))
        with ThreadPoolExecutor(8) as ex: list(ex.map(uno, range(len(df))))
        M.flush()
    return np.load(f, mmap_mode='r')

def splits(df):
    for k in range(5): yield f'fold{k}', (df.fold != k).values, (df.fold == k).values
    for g in GROUPS: yield f'LOCO-{g}', (df.group != g).values, (df.group == g).values
