"""Une los JPEG de cache256 (los mismos del cuaderno) en un solo archivo de 173 MB."""
import hashlib; from datos import *
def main():
    df = cargar(); off = [0]; C = ROOT / 'cache256'; prueba = df.path[0]; base = Path(prueba)
    rel = lambda p: [p, str(Path(p).relative_to(ROOT)), 'data' + p.split('data', 1)[1], './' + str(Path(p).relative_to(ROOT)), Path(p).as_posix(), Path(p).relative_to(ROOT).as_posix()]
    v = [j for j, q in enumerate(rel(prueba)) if (C / (hashlib.md5(q.encode()).hexdigest() + '.jpg')).exists()]; print('variante', v)
    with open(OUT / 'jpg.bin', 'wb') as f:
        for p in df.path: off.append(off[-1] + f.write((C / (hashlib.md5(rel(p)[v[0]].encode()).hexdigest() + '.jpg')).read_bytes()))
    np.save(OUT / 'jpg_off.npy', np.array(off)); print(len(off) - 1, off[-1] / 1e6, 'MB')
main()
