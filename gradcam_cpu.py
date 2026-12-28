r"""Grad-CAM en CPU de un modelo ya entrenado (sin interferir con la GPU).
Uso: .venv\Scripts\python.exe gradcam_cpu.py <arch> <modo> <fold> <salida.png>
     ej.: resnet18 corn 0 resultados\articulo\fig6_gradcam.png
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd, torch, timm, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

ROOT = Path(__file__).parent
arch, mode, k, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ARCH = {'resnet18': 'resnet18.tv_in1k', 'effnetv2_s': 'tf_efficientnetv2_s.in21k_ft_in1k', 'convnext_tiny': 'convnext_tiny.fb_in22k_ft_in1k'}
K = 5; torch.set_num_threads(2)

meta = pd.read_excel(glob.glob(str(ROOT / 'data/**/*.xls*'), recursive=True)[0])
by_stem = {Path(p).stem.lower(): p for p in glob.glob(str(ROOT / 'data/**/*.jpg'), recursive=True)}
df = pd.DataFrame({'group': meta['Storage Group'].astype(str).str.strip(), 'sample': meta['Sample'].astype(str).str.strip(),
                   'y': meta['Ripening Index Classification'].astype(int) - 1})
df['fruit'] = df.group + '_' + df['sample']
df['path'] = meta['File Name'].map(lambda s: by_stem.get(Path(str(s)).stem.lower()))
df = df.dropna(subset=['path']).reset_index(drop=True)
df['fold'] = -1
for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y=df.group, groups=df.fruit)): df.loc[te, 'fold'] = f

m = timm.create_model(ARCH[arch], pretrained=False, num_classes=K if mode == 'ce' else K - 1)
m.load_state_dict(torch.load(ROOT / 'resultados' / f'{arch}_{mode}_fold{k}.pt', map_location='cpu')); m.eval()
layer = {'resnet18': lambda m: m.layer4[-1], 'effnetv2_s': lambda m: m.conv_head, 'convnext_tiny': lambda m: m.stages[-1]}[arch](m)
class SumOut:
    def __call__(self, o): return o.sum() if o.ndim == 1 else o.sum(-1)
cam = GradCAM(model=m, target_layers=[layer])
tf = T.Compose([T.Resize(224), T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

te = df[df.fold == k]
plt.rcParams.update({'font.size': 7})
fig, axs = plt.subplots(2, K, figsize=(5.2, 2.4))
for c in range(K):
    r = te[te.y == c].sample(1, random_state=1).iloc[0]
    img = Image.open(r.path).convert('RGB').resize((256, 256)).resize((224, 224))
    x = tf(img)[None]
    g = cam(input_tensor=x, targets=[SumOut()] if mode == 'corn' else None)[0]
    rgb = np.asarray(img, dtype=np.float32) / 255
    axs[0, c].imshow(rgb); axs[0, c].set_title(f'Estadio {c + 1}')
    axs[1, c].imshow(show_cam_on_image(rgb, g, use_rgb=True))
    for a in axs[:, c]: a.axis('off')
plt.tight_layout(); plt.savefig(out, dpi=300); print('Guardado', out)
