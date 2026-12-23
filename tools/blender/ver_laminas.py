"""Vista previa de los dibujos de un conjunto. Uso: python ver_laminas.py <módulo sin laminas_> pieza1,pieza2|todas carpeta"""
import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from dibujo import ver


def una(q):
    tema, p, sal = q; L = importlib.import_module('laminas_' + tema); D, M = L.TODAS[p](); im = []
    for k, d in D.items():
        a = f'{sal}/{p}_{k}.png'; al = d.al; d.al = al & np.asarray(M.get(k, al), bool)[:d.AL, :d.AN]; ver(d, a); im.append(Image.open(a).convert('RGB')); os.remove(a)
    h = max(i.height for i in im); R = Image.new('RGB', (sum(i.width + 10 for i in im), h), (77, 82, 107)); x = 0
    for i in im: R.paste(i, (x, 0)); x += i.width + 10
    R.save(f'{sal}/{p}.png')


if __name__ == '__main__':
    tema, ps, sal = sys.argv[1:4]; os.makedirs(sal, exist_ok=True); L = importlib.import_module('laminas_' + tema); ps = list(L.TODAS) if ps == 'todas' else ps.split(',')
    with ProcessPoolExecutor(4) as e: list(e.map(una, [(tema, p, sal) for p in ps]))
    T = []
    for p in ps: i = Image.open(f'{sal}/{p}.png'); i.thumbnail((900, 480)); T.append(i)
    R = Image.new('RGB', (1840, 0 + 490 * ((len(T) + 1) // 2)), (77, 82, 107))
    for j, i in enumerate(T): R.paste(i, (920 * (j % 2), 490 * (j // 2)))
    R.save(f'{sal}/_todas.png')
