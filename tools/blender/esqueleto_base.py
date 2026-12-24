"""Lo que comparten los equipos de los esqueletos: huesos de apoyo, cadera, telas a jirones.

Quien lo importa se ejecuta como: script.py pieza esqueleto.glb salida.glb [rapido] [mira]
"""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prendas_parches import *

CUAL, ESQ, SAL = sys.argv[1:4]; RAPIDO = 'rapido' in sys.argv[4:]; AQUI = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True); M = {k: np.array(v).reshape(4, 4).T for k, v in json.load(open(os.path.join(AQUI, 'referencias', 'huesos_reposo.json'))).items()}
E = {h: m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0) for h, m in M.items()}
def sitio(h): return M[h][:3, 3]
def aqui(h): return lambda P: A(P, float) @ E[h].T + sitio(h)
HU = {}
if CUAL not in ('arco', 'espada', 'escudo'):                                 # los huesos, en su sitio, para apoyar las piezas y hacer sombra
    bpy.ops.import_scene.gltf(filepath=ESQ)
    for o in list(bpy.data.objects):
        if o.type == 'MESH' and o.parent and o.parent.name in M:
            me = o.data; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); me.calc_loop_triangles(); t = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', t); v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1); m = M[o.parent.name]; HU.setdefault(o.parent.name, []).append((v @ m[:3, :3].T + m[:3, 3], t.reshape(-1, 3)))
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
pts = lambda *h: np.concatenate([v for k in h for v, _ in HU[k]]); vec = lambda *h: [q for k in h for q in HU[k]]
K = Prenda(); TAM = 512 if RAPIDO else 1024; MU = 8 if RAPIDO else 48; az = np.random.default_rng(3)
def fin(nombre, vecinos=(), tam=TAM, **k): return exporta(SAL, K.monta(nombre, tam, vec(*vecinos), M, muestras=MU, **k), 90)
def rasgado(n, Lu, base, puntas, sem, cierra=True):
    """Bajo hecho jirones: n picos a lo largo de Lu; base: altura media; puntas: cuánto cuelgan."""
    r = np.random.default_rng(sem); x = np.linspace(0, Lu, n * 2 + 1); x[1:-1] += r.uniform(-.28, .28, n * 2 - 1) * Lu / n / 2; y = [base(a / Lu) + (puntas * r.uniform(.25, 1) if i % 2 else -puntas * r.uniform(.1, .7)) for i, a in enumerate(x)]; y[-1] = y[0]
    P = [];
    for i in range(len(x) - 1): d = np.array([x[i + 1] - x[i], y[i + 1] - y[i]]); P += [(x[i], y[i]), (x[i] + d[0] * .5 + r.normal() * .10 * abs(d[0]), y[i] + d[1] * r.uniform(.35, .65))]
    return P + [(x[-1], y[-1])]

# cadera del cuerpo de referencia y vuelo de la falda
Bm = json.load(open(os.path.join(AQUI, 'referencias', 'cuerpo_nuevo.json')))['tronco']; Yb, Rb, Cb = A(Bm['y']), A(Bm['r'])[:, :-1], Bm['centro']
def cadera(a, y): t = (np.degrees(a) + 180) % 360 / (360 / Rb.shape[1]); return ndi.map_coordinates(ndi.gaussian_filter(Rb, (1.2, 1.2), mode=('nearest', 'wrap')), [np.clip((y - Yb[0]) / (Yb[1] - Yb[0]), 0, len(Yb) - 1), t], order=1, mode='grid-wrap')
ALTO = 1.222
def tela(a, d, capa):
    """a: vuelta (0, delante); d: metros que cuelga."""
    y = ALTO + .006 * np.sin(3 * a + 1) - d; t = np.clip(d / .42, 0, 1.4); r = cadera(a, np.maximum(y, 1.10)) + .008 * (1 - capa) + .003; pl = np.sin(11 * a + 1.3 * np.sin(2 * a) + capa * 1.7) * .6 + np.sin(17 * a + 2 + capa) * .4
    r = r + .050 * t**.9 * (1 + .25 * np.cos(2 * a)) + (.0025 + .017 * t**.8) * pl - .010 * capa * t; return np.stack([Cb[0] + r * np.sin(a), y, Cb[1] + r * np.cos(a)], -1)

# contorno del pie: ancho y alto a lo largo de z
zs = np.array([-.1005, -.092, -.075, -.045, -.010, .030, .070, .105, .135, .158, .170]); an = np.array([.002, .030, .0405, .0425, .0405, .0420, .0480, .0500, .0455, .0330, .0015]); al = np.array([.030, .090, .112, .122, .118, .098, .078, .066, .057, .046, .014]); cx = np.array([0, 0, 0, 0, 0, .001, .003, .005, .006, .005, .004]); I = lambda a: Pch(zs, a)
