"""Lo que comparten los equipos de los enemigos: cuerpo de apoyo, cadera, telas a jirones, hierro viejo.

Quien lo importa se ejecuta como: script.py pieza cuerpo(.glb de huesos o .npz) salida.glb [rapido] [mira]
"""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prendas_parches import *

CUAL, ESQ, SAL = sys.argv[1:4]; RAPIDO = 'rapido' in sys.argv[4:]; AQUI = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True); CUERPO = np.load(ESQ) if ESQ.endswith('.npz') else None
M = {k: np.array(v).reshape(4, 4).T for k, v in json.load(open(os.path.join(AQUI, 'referencias', 'huesos_reposo.json'))).items()}
if CUERPO is not None: M = {k[2:]: CUERPO[k] for k in CUERPO.files if k[:2] == 'M_'}
E = {h: m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0) for h, m in M.items()}
def sitio(h): return M[h][:3, 3]
def aqui(h): return lambda P: A(P, float) @ E[h].T + sitio(h)
HU = {}
if CUERPO is not None: HU = {h: [(CUERPO['V_' + h].astype(float), CUERPO['T_' + h].astype(int))] for h in M}
elif CUAL not in ('arco', 'espada', 'escudo'):                                 # los huesos, en su sitio, para apoyar las piezas y hacer sombra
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

# hierro viejo, roturas y hebillas
ACERO, OXIDO, OXIDO_OSC, PARDO = A([.66, .645, .62]), A([.31, .175, .095]), A([.20, .115, .075]), A([.335, .270, .195])


def chapa(remaches=(), tajos=(), roturas=(), borde=.0, sem=0, oxido=1.0, tono=ACERO, canto=True):
    """Hierro viejo. remaches [(s, t, r)]; tajos [(s0, t0, s1, t1)], golpes de filo; roturas [(s, t, r)], agujeros con el óxido alrededor. En metros."""
    def f(S, T, Lu, Lv):
        a, b, c, e = r2(S, T, 26, sem), r2(S, T, 95, sem + 3), r2(S, T, 420, sem + 5), r2(S * .25 + T, T * .25 - S, 260, sem + 8, 3); d = np.minimum(np.minimum(T, Lv - T), np.minimum(S, Lu - S)) if canto else 9 + 0 * S
        col = np.ones(S.shape + (1,)) * tono * (.80 + .30 * a + .22 * (c - .5))[..., None]; col = mez(col, tono * .60, .5 * suave(.50, .28, b)); H = .0022 * (a - .5) + .0006 * (b - .5) + .00025 * (c - .5)
        ray = suave(.012, .0, np.abs(e - .5)) * suave(.44, .60, r2(S, T, 18, sem + 11)); col = mez(col, tono * 1.55, .55 * ray); H -= .0003 * ray
        q = a * .68 + b * .32 + .10 * suave(.03, .0, d)
        for x, y, r in roturas: q = q + .30 * suave(r * 2.3, r * .7, np.hypot(S - x, T - y))
        for x, y, r in remaches: q = q + .10 * suave(r * 3.5, r, np.hypot(S - x, (T - y) * .6 - .3 * np.abs(T - y)))
        ox = suave(.545, .66, q) * oxido; pic = suave(.50, .62, c) * ox; col = mez(col, OXIDO_OSC * (1 + .5 * c[..., None]), .85 * suave(0, .45, ox)); col = mez(col, OXIDO * (.65 + .75 * c[..., None]), suave(.35, 1, ox) * .9); H += .0007 * pic - .0005 * ox
        me, ru = .86 - .75 * ox, .47 + .20 * (b - .5) + .42 * ox
        for x0, y0, x1, y1 in tajos:
            v = A([x1 - x0, y1 - y0]); L = np.linalg.norm(v); v /= L; u = (S - x0) * v[0] + (T - y0) * v[1]; w = np.abs((T - y0) * v[0] - (S - x0) * v[1]); g = .0042 * np.sin(np.pi * np.clip(u / L, 0, 1)); k = suave(g, g * .3, w) * (g > 1e-5); lab = suave(g + .0035, g, w) * (1 - k) * (g > 1e-5); H = H - .0030 * k + .0012 * lab; col = mez(col, OXIDO_OSC * .5, .9 * k); col = mez(col, tono * 1.30, .6 * lab)
        if borde: g = suave(borde * 1.15, borde * .7, d); H += .0018 * g; col = mez(col, tono * 1.35, .35 * g * (1 - ox)); s = suave(borde * .35, 0, np.abs(d - borde * 1.4)); H -= .0010 * s; col = mez(col, OXIDO_OSC, .75 * s)
        for x, y, r in remaches:
            z = np.hypot(S - x, T - y); k = suave(r, r * .85, z); col = mez(col, OXIDO_OSC * .7, .8 * suave(r * 1.7, r, z)); col = mez(col, tono * (.75 + .55 * c[..., None]), k); H = H * (1 - k) + k * .0032 * np.sqrt(np.clip(1 - (z / r)**2, 0, 1)); me = me * (1 - k) + .8 * k; ru = ru * (1 - k) + .42 * k
        return col, H, np.clip(me, 0, 1), np.clip(ru, .25, 1)
    return f


def fuera(c, i=-1):
    """Pone la cara buena del último parche (o del i) mirando hacia fuera del punto c."""
    p = K.P[i]; V, T = p['V'], p['T']; n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    if (n * (V[T].mean(1) - A(c))).sum() < 0: p['T'] = T[:, ::-1]


def mella(P, amp, sem, paso=.012):
    """Canto comido: mete puntos entre los de P y los mueve."""
    r = np.random.default_rng(sem); P = A(P, float); S = []
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.linalg.norm(b - a) / paso)); S += [a + (b - a) * k / n + (r.normal(size=2) * amp * (1 + 2.2 * (r.random() < .10)) if k else 0) for k in range(n)]
    return [tuple(p) for p in S] + [tuple(P[-1])]


def rotura(x, y, r, sem, alarga=1.0):
    g = np.random.default_rng(sem); n = 9; q = np.arange(n) * 2 * np.pi / n + g.uniform(-.2, .2, n); k = r * g.uniform(.45, 1.15, n); return [(x + alarga * a * np.cos(b), y + a * np.sin(b)) for a, b in zip(k, q)]


def hebilla(h, c, f, t, k, clave, ancho):
    """Hebilla de hierro en c, sobre una correa que va en la dirección t y mira hacia f."""
    f, t = f / np.linalg.norm(f), t / np.linalg.norm(t); W = np.cross(f, t); R = [c + t * x * k + W * z * k + f * .003 for x, z in ((-.017, -.020), (-.011, -.0285), (.014, -.0285), (.020, -.020), (.020, .020), (.014, .0285), (-.011, .0285), (-.017, .020), (-.017, -.020))]
    for p, q in zip(R[:-1], R[1:]): K.tubo(h, metal(A([.50, .47, .43])), [p, q], .0040 * k, 6, 1, clave=clave)
    K.tubo(h, metal(), [c - t * .016 * k + f * .004, c + t * .023 * k + f * .006], [.0030 * k, .0020 * k], 6, 1, clave=clave + '2'); K.banda(h, cuero(CUERO_OSC, .003), [c - t * .040 * k + W * x + f * .0015 for x in (-ancho * 1.12, 0, ancho * 1.12)], [f] * 3, .0075 * k, .0045, 2)


class Polar:
    """Radio exterior de una nube de triángulos alrededor de un eje vertical: f(a, y); a = 0 delante, 90° hacia +x."""
    def __init__(s, mallas, centro, y0, y1, ejes=None, suav=1.0, n=72, dy=.01):
        s.c, s.y0, s.dy, s.n = centro, y0, dy, n; ny = int(round((y1 - y0) / dy)) + 1; R = np.zeros((ny, n))
        for v, t in mallas:
            v = v if ejes is None else (v - ejes[1]) @ ejes[0]; a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
            for i in range(7):
                for j in range(7 - i): p = a + (b - a) * i / 6 + (c - a) * j / 6; k = np.rint((p[:, 1] - y0) / dy).astype(int); q = np.rint(np.arctan2(p[:, 0] - centro[0], p[:, 2] - centro[1]) / 2 / np.pi * n).astype(int) % n; ok = (k >= 0) & (k < ny); np.maximum.at(R, (k[ok], q[ok]), np.hypot(p[:, 0] - centro[0], p[:, 2] - centro[1])[ok])
        for i in range(ny):
            z = R[i] > 0
            if z.any() and not z.all(): R[i] = np.interp(np.arange(n), np.arange(-n, 2 * n)[np.tile(z, 3)], np.tile(R[i], 3)[np.tile(z, 3)])
        lleno = [i for i in range(ny) if R[i].any()]
        for i in range(ny):
            if not R[i].any(): R[i] = R[min(lleno, key=lambda q: abs(q - i))]
        s.R = ndi.gaussian_filter(R, (suav, suav), mode=('nearest', 'wrap'))

    def __call__(s, a, y): a, y = np.broadcast_arrays(A(a, float), A(y, float)); return ndi.map_coordinates(s.R, [np.clip((y - s.y0) / s.dy, 0, len(s.R) - 1).ravel(), (a / 2 / np.pi * s.n).ravel() % s.n], order=1, mode='grid-wrap').reshape(a.shape)

    def en(s, a, y, h=0.0): r = s(a, y) + h; return np.stack([s.c[0] + r * np.sin(a), A(y) + 0 * r, s.c[1] + r * np.cos(a)], -1)


def piel(*h):
    """Devuelve saca(P, d): aparta los puntos hasta que quedan a d metros por fuera de la piel."""
    from mathutils.bvhtree import BVHTree
    V, T, n = [], [], 0
    for v, t in vec(*h): V.append(v); T.append(t + n); n += len(v)
    V, T = np.concatenate(V), np.concatenate(T); arbol = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(map(int, t)) for t in T])
    def saca(P, d):
        P = A(P, float); q = P.reshape(-1, 3).copy(); D = np.broadcast_to(A(d, float), P.shape[:-1]).ravel()
        for i, (p, d) in enumerate(zip(q, D)):
            l, n_, _, _ = arbol.find_nearest(Vec(p)); l, n_ = A(tuple(l)), A(tuple(n_)); e = (p - l) @ n_
            if e < d: q[i] = p + n_ * (d - e)
        return q.reshape(P.shape)
    return saca


def pincho(h, c, n, r, l, clave='pincho', **k): n = A(n, float) / np.linalg.norm(n); K.tubo(h, chapa(sem=77, canto=False), [A(c) - n * .003, A(c) + n * l * .45, A(c) + n * l], [r, r * .62, r * .05], 8, 5, clave=clave, **k)


def malla(sem=0, p=.0085, tono=A([.40, .39, .375])):
    """Cota de malla: aros en filas alternas."""
    def f(S, T, Lu, Lv):
        q = T / (p * .62); i = np.floor(q); k = 0 * S
        for di in (0, 1): j = i + di; x = (S / p + .5 * (j % 2)) % 1 - .5; y = (q - j) * .62; k = np.maximum(k, suave(.13, .04, np.abs(np.hypot(x, y) - .40)))
        a, b = r2(S, T, 30, sem), r2(S, T, 300, sem + 2); c = mez(np.ones(S.shape + (1,)) * A([.045, .042, .040]), tono * (.65 + .7 * b[..., None]), k); c = mez(c, OXIDO, .45 * k * suave(.56, .70, a)); return c, .0016 * k, .75 * k, .85 - .42 * k
    return f


# piel tupida y hierro negro de los orcos
NEGRO, PELAJE, FALDON = A([.345, .335, .330]), A([.50, .405, .290]), A([.255, .185, .135])
def hierro(rem=(), tajos=(), rot=(), borde=.0, sem=0, canto=True, oxido=.55, tono=NEGRO): return chapa(rem, tajos, rot, borde, sem, oxido, tono, canto)
grados = lambda a: np.degrees(np.angle(np.exp(1j * A(a))))


def mechon(h, f, Lu, l, sem, tono=PELAJE, ancho=.0085, capas=((1.0, 0.0, .80), (.80, .007, .97), (.56, .013, 1.14))):
    """Piel tupida: capas de mechones, cada una más corta y más clara. f(u, t, e): u de 0 a 1 a lo largo; t, metros hacia la punta; e, metros por encima."""
    r = np.random.default_rng(sem)
    for q, (k, e, luz) in enumerate(capas):
        n = max(6, int(Lu / ancho / (1 + .25 * (q == 0)))); L = l * k; c = [(0, 0)]; x = 0.0
        for i in range(n): w = Lu / n; m = L * (.70 + .36 * r.random() + .10 * np.sin(i * .9 + q * 2)); c += [(x, L * r.uniform(.42, .60)), (x + w * r.uniform(.25, .85), m)]; x += w
        c += [(Lu, L * .5), (Lu, 0)]; c = [c[0]] + [p for p in c[1:] if p[1] > 0 or p[0] > Lu * .5]
        def pinta(S, T, a, b, L=L, luz=luz): col, H, me, ru = pelo(tono * luz, sem + q)(S, T, a, b); return col * (.52 + .66 * np.clip(T / L, 0, 1)**.8)[..., None], H, me, ru
        K.recorte(h, pinta, lambda S, T, e=e, L=L: f(S / Lu, T, e + .10 * T * (e > 0)), c, Lu, L * 1.25, .013, detalle=.9)


def fuera_piel(c): [fuera(c, -k) for k in (1, 2, 3)]


# pintura, colmillos y zurrones de la horda
PARDO, CLARO, FALDON2 = A([.40, .315, .225]), A([.56, .465, .345]), A([.275, .195, .140])


def pintura(sem=0):
    """Pintura de guerra: blanco de arcilla gastado, deja ver la piel."""
    def f(S, T, Lu, Lv): a, b = r2(S, T * .25, 260, sem), r2(S, T, 60, sem + 3); c = mez(np.ones(S.shape + (1,)) * A([.80, .79, .72]), A([.42, .47, .32]), .65 * suave(.56, .72, a * .6 + b * .4)); return c, 0 * S, 0 * S, .85 + 0 * S
    return f


def brocha(h, f, L, w, sem):
    """Trazo de brocha con los cabos deshilachados. f(s, t) → puntos sobre la piel, con s a lo largo."""
    r = np.random.default_rng(sem); n = 5; t = np.linspace(0, w, n)
    c = [(L * r.uniform(0, .06) if i % 2 else L * r.uniform(.10, .22), y) for i, y in enumerate(t[::-1])] + [(L * .5, w * r.uniform(-.06, .08))] + [(L * (1 - r.uniform(0, .06)) if i % 2 else L * (1 - r.uniform(.10, .25)), y) for i, y in enumerate(t)] + [(L * .5, w * r.uniform(.92, 1.06))]
    K.recorte(h, pintura(sem), f, c, L, w, .012)


def colmillo(h, P, r, sem=0, **k):
    """Diente curvo con casquillo de cuero en la raíz."""
    P = A(P); K.tubo(h, hueso(sem), P, [r * .85, r, r * .72, r * .06], 8, 9, **k); d = P[1] - P[0]; K.tubo(h, vendaje(CUERO * .9, .005), [P[0] - d * .10, P[0] + d * .12, P[0] + d * .42], [r * .75, r * 1.18, r * 1.12], 8, 4, detalle=.7)


def zurron(h, c, x, n, k, sem=0):
    """Bolsa de cuero con solapa. c: centro; x: a lo ancho; n: hacia fuera; k: tamaño."""
    sp_ = lambda v, e: np.sign(v) * np.abs(v)**e
    def bolsa(U, V, g=0.0): b, t = -2 * np.pi * U, np.pi * (V - .5); w = np.cos(t)**.45; ar = .0025 * np.sin(b * 6 + 3 * V) * np.cos(t); return c + x * (sp_(np.cos(b), .62) * (.050 * k + g + ar) * w * (1 + .10 * np.sin(t)))[..., None] + n * (sp_(np.sin(b), .7) * (.027 * k + g + ar) * w * (1 + .22 * np.sin(t)))[..., None] + A([0, 1., 0]) * (-np.sin(t) * (.055 * k + g))[..., None]
    K.tira(h, cuero(CUERO * .92, 0, sem=130 + sem), bolsa, 22, 11); fuera(c); K.recorte(h, cuero(CUERO * 1.08, .005, .0085, [(.055 * k, .072 * k, .0055)], sem=140 + sem), lambda S, T: c + x * ((S - .055 * k) * .98)[..., None] + n * (np.interp(T, [0, .02 * k, .04 * k, .10 * k], A([-.012, .024, .034, .038]) * k) + .004)[..., None] + A([0, 1., 0]) * (np.interp(T, [0, .02 * k, .04 * k, .10 * k], A([.060, .062, .052, -.010]) * k))[..., None], [(0, 0), (0, .060 * k), (.020 * k, .078 * k), (.055 * k, .088 * k), (.090 * k, .078 * k), (.110 * k, .060 * k), (.110 * k, 0)], .11 * k, .09 * k, .012); fuera(c)
