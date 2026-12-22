#!/usr/bin/env python3
"""★ Archimago del Eclipse: túnica, hombreras, mangas, faja, falda, botas, tiara, báculo y grimorio.

Los dibujos están en laminas_mago.py; aquí se enrollan sobre el cuerpo (referencias/cuerpo_nuevo.json), se hornean y se
cuelgan de los huesos. Se trabaja en metros y en ejes de Blender (x a la izquierda del personaje, -y delante, z arriba).

Uso: python tools/blender/crear_conjunto_mago.py tunica|hombrera|manga|faja|falda|bota|tiara|baculo|grimorio salida.glb [--rapido]
"""
import json
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator as Pch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dibujo import CUERO, ORO
from hoja_placas import TINTA, Taller, suave
from laminas_mago import MARFIL, NOCHE, TODAS, VIOLETA, Lienzo

AQUI = os.path.dirname(os.path.abspath(__file__))
CUAL = [a for a in sys.argv[1:] if a in TODAS][0]
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
D, M = TODAS[CUAL]()
if CUAL == 'tunica':                               # la túnica lleva cosidos la esclavina y el cuello
    d2, m2 = TODAS['esclavina'](); AL, AN = 1010, 1100
    crece = lambda A: np.pad(A, [(0, AL - A.shape[0]), (0, AN - A.shape[1])] + [(0, 0)] * (A.ndim - 2), mode='edge' if A.dtype != bool else 'constant')
    VISTAS = {k: {c: (crece(v) if isinstance(v, np.ndarray) and v.ndim >= 2 else v) for c, v in d.V().items()} for k, d in {**D, **d2}.items()}
    for k, d in {**D, **d2}.items(): VISTAS[k]['al'] = crece(d.V()['al'].astype(bool))
    H = {k: crece(d.h) for k, d in {**D, **d2}.items()}; M = {k: crece(np.asarray(m, bool)) for k, m in {**M, **m2}.items()}
else: VISTAS = {k: d.V() for k, d in D.items()}; H = {k: d.h for k, d in D.items()}
T = Taller('', {k: (v, 0) for k, v in VISTAS.items()}, 0, SALIDA, '--rapido' in sys.argv)
T.puentes = True
T.GEMA_R = [(0, '#12022a'), (.5, '#2d0766'), (.85, '#5a18b8'), (1, '#9a5cf0')]
N = json.load(open(os.path.join(AQUI, 'referencias', 'cuerpo_nuevo.json')))
VIEJO = json.load(open(os.path.join(AQUI, 'referencias', 'cuerpo_base.json')))
REF = {'caja_torso': N['caja_torso']}; REFV = {'caja_torso': json.load(open(os.path.join(AQUI, 'referencias', 'torso_base.json')))['caja_torso']}
C4 = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])
rad = np.radians
r4 = lambda *q: tuple(int(v * T.ESC) for v in q)


def cuerpo(B, colgar=False, liso_=0.0):
    """Radio del cuerpo alrededor de su eje: f(grados, 0 = delante; altura). colgar: nunca se mete hacia dentro al bajar."""
    Y, R = np.array(B['y']), np.array(B['r'])[:, :-1]
    if liso_: R = np.maximum(R, ndi.gaussian_filter(R, (liso_, liso_), mode=('nearest', 'wrap')))
    if colgar: R = np.maximum.accumulate(R[::-1], 0)[::-1]
    def f(th, y):
        th, y = np.broadcast_arrays(np.atleast_1d(np.asarray(th, float)), np.asarray(y, float)); t = (th + 180) % 360 / 7.5
        return ndi.map_coordinates(R, [np.clip((y - Y[0]) / (Y[1] - Y[0]), 0, len(Y) - 1), t], order=1, mode='grid-wrap')
    return f


def polar(th, r, y, centro=(0, 0)):
    q = rad(th); return np.stack(np.broadcast_arrays(centro[0] + r * np.sin(q), -(centro[1] + r * np.cos(q)), y), -1)


def malla_cuerpo(f, y0, y1, centro=(0, 0), n=24):
    th, y = np.meshgrid(np.linspace(-180, 180, 49), np.linspace(y0, y1, n)); P = polar(th, f(th, y), y, centro).reshape(-1, 3); i = np.arange(len(P)).reshape(th.shape)
    return P, np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


def liso(R, col, **capas):
    x, y, w, h = R; g = T.acero(w, h, np.ones(3)); T.pegar(x, y, np.asarray(col) * g, **{k: np.ones((h, w)) * v for k, v in capas.items()})


def damasco(R, col, paso=70, contra=1.5):
    """Rectángulo del atlas con la misma tela de los dibujos."""
    x, y, w, h = R; d = Lienzo(w, h, 90); d.pano(np.ones((h, w)), col, damasco=paso * T.ESC, contra=contra, bisel=1, caida=0); T.pegar(x, y, d.col, tela=np.ones((h, w))); T.ALTURA[y:y + h, x:x + w] = d.h * .8


def cordon(P, a):
    """Tubo de radio a (número o uno por punto) que sigue los puntos P."""
    P = np.asarray(P, float); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); ref = np.array([0, 0, 1.0]) if abs(t[:, 2]).mean() < .8 else np.array([0, 1.0, 0])
    n = np.cross(t, ref); n /= np.linalg.norm(n, axis=1, keepdims=True); b = np.cross(t, n); s = np.linspace(0, 1, len(P))
    def f(U, V):
        g = lambda A: np.stack([np.interp(U, s, A[:, i]) for i in range(3)], -1); q = 2 * np.pi * V; return g(P) + (np.interp(U, s, a)[..., None] if np.ndim(a) else a) * (g(n) * np.cos(q)[..., None] + g(b) * np.sin(q)[..., None])
    return f


def hueso(n): return C4 @ np.array(N['huesos'][n]) @ C4.T


def reposo(X, Y, Z, t):
    A = np.eye(4); A[:3, 0], A[:3, 1], A[:3, 2], A[:3, 3] = X, Y, Z, t; return C4 @ A @ C4.T


def en_mano(cual, nombre):
    A = N['agarre'][cual]; T.padres[nombre] = (A['hueso'], C4 @ np.array(A['mano']) @ C4.T); return {nombre: (C4 @ np.array(A['local']) @ C4.T, False)}


def espejo(A):
    S = np.diag([-1., 1, 1, 1]); return S @ A @ S


def par(h, A, grupo='', L=None):
    return {h + '_L': (A, False, grupo, L), h + '_R': (espejo(A), True, grupo, None)}


def al_torso(): A = hueso('Torso'); T.exportar({'Torso': (A, False, '', np.linalg.inv(A))}, REF)


def cara(v, vista, m, tris, paso_uv=None, **k):
    T.anadir(vista + v, lambda p: T.lamina(vista, m, H[v], T.uv(vista), p, **k), tris)


igual = lambda q: q
TINTAS = (.02, .22)

if CUAL == 'tunica':                               # ------------------------------ cuerpo ceñido, esclavina en dos capas y cuello alto
    T.unidad = u = .0005; tr, C0 = cuerpo(N['tronco'], liso_=1.6), N['tronco']['centro']; Y0 = 1.712
    def r(th, y):
        q = np.asarray(tr(th, np.minimum(y, 1.70))); return np.minimum(q, .186) + .010 + .006 * suave(1.30, 1.22, y)
    ang = lambda c: (c - 480) / 4.9
    T.colocar('f', 8, 8, .98, (6, 0, 954, 1004)); T.colocar('b', 960, 8, .98, (6, 0, 954, 1004)); T.colocar('m', 8, 1010, 1.45, (80, 0, 1090, 560)); T.colocar('c', 8, 1830, 1.12, (110, 0, 1090, 194)); TEL = r4(1500, 1010, 500, 700); damasco(TEL, VIOLETA)
    T.mapas['f'] = lambda c, f, h: polar(ang(c), r(ang(c), Y0 - f * u) + h * u, Y0 - f * u, C0); T.mapas['b'] = lambda c, f, h: polar(180 + ang(c), r(180 + ang(c), Y0 - f * u) + h * u, Y0 - f * u, C0)
    cara('f', 'f', M['f'], 3400, canto=6); cara('b', 'b', M['b'], 2600, canto=6)
    # esclavina: por cada ángulo, la línea que baja del cuello, pasa por el hombro (con el brazo) y cae
    al = np.array(hueso('UpperArm_L')); ab = N['brazo']; th_, yy = np.meshgrid(np.array(N['theta']), np.array(ab['y'])); P = polar(th_, np.array(ab['r']), yy).reshape(-1, 3) @ al[:3, :3].T + al[:3, 3]; P = P[(P[:, 0] < .262) & (P[:, 2] > 1.52)]
    tg, yg = np.arange(0, 181, 5.0), np.arange(1.752, 1.18, -.004); R = np.stack([tr(np.full_like(yg, t), np.minimum(yg, 1.735)) for t in tg]); pt = np.degrees(np.arctan2(P[:, 0], -P[:, 1] - C0[1])); pr = np.hypot(P[:, 0], -P[:, 1] - C0[1])
    for i, t in enumerate(tg):
        for j, y in enumerate(yg):
            q = (np.abs(pt - t) < 7) & (np.abs(P[:, 2] - y) < .012)
            if q.any(): R[i, j] = max(R[i, j], pr[q].max())
    R = np.maximum.accumulate(np.minimum(R, .30), 1); R = np.maximum(R, .074); R = ndi.gaussian_filter(R, (1.6, 1.5), mode='nearest'); R = np.maximum.accumulate(R, 1) + .013 + .10 * np.clip(1.66 - yg, 0, .5)[None]
    R, yg = np.concatenate([np.full((len(tg), 1), .080), R], 1), np.concatenate([[1.757], yg])      # nace pegada al cuello
    S = np.concatenate([np.zeros((len(tg), 1)), np.cumsum(np.hypot(np.diff(R, axis=1), np.diff(yg)[None]), 1)], 1); ss = np.linspace(0, .56, 281); RS = np.stack([np.interp(ss, a, b) for a, b in zip(S, R)]); YS = np.stack([np.interp(ss, a, yg) for a in S]); RS, YS = (ndi.gaussian_filter1d(q, 6, axis=1, mode='nearest') for q in (RS, YS))
    e = .00083; mc = lambda A, c, f: ndi.map_coordinates(A, [np.clip(c / 6 / 5, 0, 36), np.clip(f * e / .002, 0, 280)], order=1)
    def caida(c, f, h):
        th = c / 6; k = 1 - suave(0, 30, th) * suave(180, 172, th); onda = .006 * np.sin(rad(th * 10)) * suave(120, 420, f); a = rad(th)
        r_, y_ = mc(RS, c, f), mc(YS, c, f); dr = mc(RS, c, f + 12) - mc(RS, c, f - 12); dy = mc(YS, c, f + 12) - mc(YS, c, f - 12); q = np.maximum(np.hypot(dr, dy), 1e-6); n = h * u * 1.0 + onda * (1 - k) + .001
        return polar(th, r_ - dy / q * n, y_ + dr / q * n, C0)
    T.mapas['m'] = caida
    for s in (False, True): T.anadir(f'esclavina{s}', lambda p, s=s: T.lamina('m', M['m'], H['m'], T.uv('m'), p, canto=5, espejo=s), 2700)
    def cuello(c, f, h):
        th = c / 6; y = 1.708 + .016 * suave(60, 150, th) + (190 - f) * .00050; t = (190 - f) / 190; return polar(th, .078 + .008 * np.cos(rad(th))**2 + .040 * t**1.5 + h * u * .8, y, (0, .012))
    T.mapas['c'] = cuello
    for s in (False, True):
        T.anadir(f'cuello{s}', lambda p, s=s: T.lamina('c', M['c'], H['c'], T.uv('c'), p, canto=5, espejo=s), 900)
    T.anadir_tira('forro', lambda U, V: polar(360 * U, r(360 * U, 1.70 - .20 * V) - .007, 1.70 - .20 * V, C0), (41, 6), (161, 31), TEL)
    T.montar('Tunica_Mago', igual, distancia_ao=.06, cuerpo=malla_cuerpo(tr, 1.08, 1.74, C0), px=u); T.pintar(tinta=TINTAS); al_torso()

elif CUAL == 'hombrera':                           # ------------------------------ tres pétalos y la manga del brazo
    T.unidad = u = .0004; br = cuerpo(N['brazo'], liso_=1.2)
    perf = lambda s0, s: (Pch([0, .05, .10, .16, .22, .30], [.030, .066, .082, .092, .104, .124])(s) + s0, Pch([0, .05, .10, .16, .22, .30], [.108, .086, .044, -.014, -.072, -.150])(s))
    def petalo(s0):
        def f(c, q, h):
            th = 90 + (c - 480) / 4.4; s = q * u; a, y = perf(s0, s); d = 6; a2, y2 = perf(s0, np.minimum(s + .003, .3)); dr, dy = a2 - a, y2 - y; k = np.maximum(np.hypot(dr, dy), 1e-6); n = h * u
            return polar(th, a - dy / k * n, y + dr / k * n + .004 * np.cos(rad(2 * (th - 90))) - .004)
        return f
    for v, x, y, e, s0 in (('a', 8, 8, 1.22, .010), ('q', 8, 420, 1.16, .001), ('c', 8, 1000, 1.12, -.008)):
        T.colocar(v, x, y, e, (20, 0, 940, {'a': 320, 'q': 480, 'c': 620}[v])); T.mapas[v] = petalo(s0); cara(v, v, M[v], {'a': 2600, 'q': 1500, 'c': 2000}[v], canto=8)
    TEL = r4(1200, 8, 800, 1100); damasco(TEL, VIOLETA, 64)
    def manga(U, V):
        # arriba se cierra en bola alrededor de la articulación: al levantar el brazo no atraviesa la esclavina
        th, y = 360 * U, .040 - .350 * V; k = suave(-.030, -.105, y); base = np.maximum(br(th, y), .040) * k + (np.sqrt(np.clip(.050**2 - np.maximum(y, 0)**2, 1e-6, 1)) - .011) * (1 - k); return polar(th, base + .011 + .0025 * np.sin(V * 34 + 2 * np.sin(rad(th))) * np.sin(np.pi * np.clip(V * 1.1, 0, 1)) - .012 * suave(.93, 1, V), y)
    T.anadir_tira('manga', manga, (25, 19), (161, 161), TEL)
    T.montar('Hombrera_Mago', igual, distancia_ao=.05, cuerpo=malla_cuerpo(br, -.29, .08), px=u); T.pintar(tinta=TINTAS); T.exportar(par('UpperArm', hueso('UpperArm_L')), REF)

elif CUAL == 'manga':                              # ------------------------------ manga ancha con pico hacia atrás y brazal
    T.unidad = u = .0005; an = cuerpo(N['antebrazo'], liso_=1.2); E_ = .00062
    def r(th, y):
        k = np.clip((.02 - y) / .22, 0, 2.2); return np.maximum(an(th, np.maximum(y, -.27)), .036) * (1 - suave(.2, .9, k)) + .050 * suave(.2, .9, k) + .016 + .046 * k**1.7 * (1 - .22 * np.clip(k - 1, 0, 1.2)) + .007 * np.sin(rad(th * 7)) * suave(.3, 1.2, k)
    T.colocar('m', 8, 8, 1.78, (0, 0, 1100, 730)); T.colocar('z', 8, 1340, 1.6, (14, 0, 646, 410)); SIS = r4(1100, 1340, 900, 600); damasco(SIS, NOCHE * 1.4, 60)
    T.mapas['m'] = lambda c, f, h: polar(c / 1100 * 360, r(c / 1100 * 360, .022 - f * E_) + h * u, .022 - f * E_ - .02 * suave(300, 720, f) * 0); cara('m', 'm', M['m'], 4200)
    T.anadir('forro', lambda p: T.lamina('m', ndi.binary_erosion(M['m'], iterations=3), H['m'] * 0 - 5, lambda c, f: ((SIS[0] + 4 + c / 1100 * (SIS[2] - 8)) / T.TAM, 1 - (SIS[1] + 4 + f / 760 * (SIS[3] - 8)) / T.TAM), p, True), 1300)
    T.mapas['z'] = lambda c, f, h: polar(90 + (c - 330) / 306 * 172, np.maximum(an(90 + (c - 330) / 306 * 172, np.maximum(-.150 - f * .00036, -.28)), .024) + .008 + .008 * suave(-.19, -.15, -.150 - f * .00036) + h * .0004, -.150 - f * .00036); cara('z', 'z', M['z'], 2200, canto=6)
    T.montar('Manga_Mago', igual, distancia_ao=.05, cuerpo=malla_cuerpo(an, -.28, .04), px=u); T.pintar(tinta=TINTAS); T.exportar(par('Forearm', hueso('Forearm_L')), REF)

elif CUAL == 'faja':
    T.unidad = u = .0005; cad, C0 = cuerpo(N['tronco'], liso_=1.5), N['tronco']['centro']; Y0 = 1.306; r = lambda th, y, s: cad(th, np.clip(y, 1.19, 1.30)) + s + .05 * np.maximum(1.215 - y, 0)
    for i, v in enumerate('fb'): T.colocar(v, 8, 8 + 470 * i, 1.58, (0, 20, 1280, 310))
    T.colocar('m', 8, 960, 2.5, (0, 0, 420, 420)); LIS = r4(1100, 960, 700, 200); liso(LIS, ORO, oro=1); TEL = r4(1100, 1180, 700, 700); damasco(TEL, MARFIL, 60, .74)
    T.mapas['f'] = lambda c, f, h: polar((c - 640) / 640 * 90.4, r((c - 640) / 640 * 90.4, Y0 - f * u, .024) + h * u, Y0 - f * u, C0); T.mapas['b'] = lambda c, f, h: polar(180 + (c - 640) / 640 * 90.4, r(180 + (c - 640) / 640 * 90.4, Y0 - f * u, .024) + h * u, Y0 - f * u, C0)
    for v in 'fb': cara(v, v, M[v], 2500, canto=8)
    e = .00034; frente = C0[1] + float(r(0, 1.232, .024)[0]); T.mapas['m'] = lambda c, f, h: np.stack([(c - 210) * e, -(frente + .010 + h * e * 1.1 - 2.2 * ((c - 210) * e)**2), 1.226 - (f - 210) * e], -1); cara('m', 'm', M['m'], 3200, canto=24)
    T.montar('Faja_Mago', igual, distancia_ao=.03, cuerpo=malla_cuerpo(cad, 1.08, 1.35, C0), px=u); T.pintar(tinta=TINTAS); al_torso()

elif CUAL == 'falda':                              # ------------------------------ sobrefalda abierta, delantal y picos de cadera (tela que se mueve en el estudio)
    T.unidad = u = .0006; B = dict(N['falda']); cad, C0 = cuerpo(B, True, 1.2), B['centro']; Y0 = 1.240
    def r(th, y, s):
        b = Y0 - y; q = np.maximum(cad(th, np.maximum(y, .82)), .10); return q + s * (.45 + .55 * suave(.05, .12, b)) + .160 * np.clip(b - .055, 0, 2)**1.12 + .024 * suave(.06, .9, b) * np.sin(rad(th * 11 + 40)) + .045 * suave(120, 180, np.abs((np.asarray(th) + 180) % 360 - 180)) * b
    T.colocar('s', 8, 8, 1.04, (90, 0, 1156, 1236)); T.colocar('d', 1140, 8, 1.74, (30, 0, 490, 1140)); T.V['p'] = T.V['d']; T.EJE['p'] = 0; T.colocar('p', 8, 1330, 1.22, (590, 0, 930, 566)); H['p'] = H['d']
    es, ed, ep = .00088, .00088, .00066; g = 1150 / 180
    T.mapas['s'] = lambda c, f, h: polar(c / g, r(c / g, Y0 - f * es, .017) + h * u, Y0 - f * es, C0)
    for s in (False, True): T.anadir(f'falda{s}', lambda p, s=s: T.lamina('s', M['s'], H['s'], T.uv('s'), p, canto=4, espejo=s), 3600)
    def delantal(c, f, h): y = Y0 - f * ed; th = np.degrees((c - 260) * ed / (np.maximum(cad(0, np.maximum(y, .82)), .1) + .02 + .160 * np.clip(Y0 - y - .055, 0, 2)**1.12)); return polar(th, r(th, y, .006) - .010 * suave(.2, .7, Y0 - y) + h * u, y, C0)
    T.mapas['d'] = delantal; cara('d', 'd', M['d'], 3000, canto=4)
    def pico(c, f, h): y = Y0 - f * ep; th = 84 + np.degrees((c - 760) * ep / .185); return polar(th, r(th, y, .018 + .011 * suave(.05, .12, Y0 - y)) + h * u, y, C0)
    T.mapas['p'] = pico
    for s in (False, True): T.anadir(f'pico{s}', lambda p, s=s: T.lamina('p', M['p'], H['p'], T.uv('p'), p, canto=5, espejo=s), 900)
    T.montar('Falda_Mago', igual, distancia_ao=.06, cuerpo=malla_cuerpo(cuerpo(B), .10, 1.3, C0, 40), px=u); T.pintar(tinta=TINTAS); al_torso()

elif CUAL == 'bota':                               # ------------------------------ caña de terciopelo con remate de oro, y pie
    T.unidad = u = .0005; pi = cuerpo(VIEJO['pierna']); E_ = .00047; Y0 = -.094; TOP = 94.0
    r = lambda th, y: np.maximum(pi(th, y), .043) + .0095 + .010 * suave(-.44, -.52, y) + .007 * suave(-.15, -.10, y); gir = lambda c, W: (c - 230) / W * TOP
    T.colocar('f', 8, 8, 1.45, (24, 0, 436, 886)); T.colocar('b', 620, 8, 1.45, (14, 50, 446, 890)); T.colocar('e', 1260, 8, 1.66, (428, 14, 892, 648)); T.colocar('t', 1260, 1080, 1.6, (418, 34, 900, 304))
    TEL, SUE, RIB = r4(1260, 1530, 760, 240), r4(1260, 1790, 760, 150), r4(1260, 1950, 760, 80); damasco(TEL, NOCHE * 1.3, 50); liso(SUE, CUERO * .5, cuero=1); liso(RIB, ORO, oro=1)
    T.mapas['f'] = lambda c, f, h: polar(gir(c, 198), r(gir(c, 198), Y0 - f * E_) + h * u, Y0 - f * E_); T.mapas['b'] = lambda c, f, h: polar(180 - gir(c, 202), r(180 - gir(c, 202), Y0 - f * E_) - .0015 + h * u, Y0 - f * E_)
    cara('f', 'f', M['f'], 3800, canto=8); cara('b', 'b', M['b'], 2200, canto=8)
    for s in (1, -1): T.anadir_tira(f'ribete{s}', lambda U, V, s=s: polar(s * (TOP - 3 + 5 * np.sin(np.pi * (V - .5))), r(s * TOP, Y0 - .040 - .347 * U) + .0050 * np.cos(np.pi * (V - .5)) + .001, Y0 - .040 - .347 * U), (24, 5), (201, 25), RIB)
    X0 = .1392; zz = np.array([-.10, -.06, 0, .04, .08, .12, .15, .175, .200]); an = np.array([.046, .048, .048, .050, .056, .060, .054, .036, .002]); al = np.array([.118, .128, .134, .106, .079, .066, .054, .036, .003]); S0 = -.004; fan, fal = Pch(zz, an), Pch(zz, al)
    def pie(c, f, h):
        t = np.clip((c - 660) / 226., -1.02, 1.02) * np.pi / 2; z = .012 + (f - 20) * (.186 / 620); w, a = fan(z), fal(z); k = .66; sx, cx_ = np.sign(np.sin(t)) * np.abs(np.sin(t))**k, np.abs(np.cos(t))**k
        n = h * .00042 * suave(.198, .183, z); return np.stack([X0 + (w + n) * sx - .004 * suave(.05, .20, z), -(z + n * .25), S0 + (a - S0 + n) * cx_], -1)
    T.mapas['e'] = pie; cara('e', 'e', M['e'], 3400, canto=8); T.piezas[-1]['grupo'] = '_pie'
    def talon(c, f, h):
        t = np.pi + (c - 660) / 236 * 2.35; y = S0 + (300 - f) * .00047; rr = .050 + .010 * suave(.05, 0, y) + h * .00042; return np.stack([X0 + rr * np.sin(t) * 1.02, -(-.022 + rr * 1.22 * np.cos(t)), y], -1)
    T.mapas['t'] = talon; cara('t', 't', M['t'], 1500, canto=7); T.piezas[-1]['grupo'] = '_pie'
    def suela(U, V):
        z = -.082 + .281 * U; w = np.where(z < 0, .055 * np.sqrt(np.clip(1 - (np.minimum(z, 0) / -.084)**2, 0, 1)), fan(np.maximum(z, 0)) + .005); return np.stack([X0 + (2 * V - 1) * w - .004 * suave(.05, .20, z), -z, S0 - .004 * np.sin(np.pi * V)**.3], -1)
    T.anadir_tira('suela', suela, (25, 5), (101, 21), SUE); T.piezas[-1]['grupo'] = '_pie'
    T.anadir_tira('tobillo', lambda U, V: polar(360 * U, .043 + .015 * V, .150 - .072 * V, (X0, -.016)), (29, 4), (161, 41), TEL); T.piezas[-1]['grupo'] = '_pie'
    A = reposo([.9992, .04, 0], [-.04, .9984, .04], [.0016, -.04, .9992], [.117, .6031, 0]); K = reposo([.9992, .04, 0], [-.04, .9992, 0], [0, 0, 1], [.1378, .0817, -.0209])
    for p in T.piezas:
        if p.get('grupo') != '_pie':
            for k in ('lo', 'hi'): q = p[k]; p[k] = (q[0] @ A[:3, :3].T + A[:3, 3], q[1], q[2])
    a, b = malla_cuerpo(pi, -.52, .1); T.montar('Bota_Mago', igual, distancia_ao=.04, cuerpo=(a @ A[:3, :3].T + A[:3, 3], b), px=u); T.pintar(tinta=TINTAS)
    T.exportar({**par('Shin', A, '', np.linalg.inv(A)), **par('Ankle', K, '_pie', np.linalg.inv(K))}, REFV)

elif CUAL == 'tiara':
    T.unidad = u = .000295; cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']; Y0 = 1.936 + 386 * u; W = 545.0
    T.colocar('f', 8, 8, 1.84, (0, 0, 1100, 420)); T.colocar('b', 8, 790, 1.84, (0, 320, 1100, 386)); T.colocar('w', 8, 920, 2.3, (14, 0, 480, 390)); INT = r4(1100, 920, 900, 900); liso(INT, ORO * .8, oro=1)
    def r(th, y): return cab(th, 1.935) + .0090 + .10 * np.clip(y - 1.962, 0, 1)
    baja = lambda th: -.012 * (1 - np.cos(rad(th))) / 2
    for v, g0 in (('f', 0), ('b', 180)): T.mapas[v] = lambda c, f, h, g0=g0: polar(g0 + (c - 550) / W * 90, r(g0 + (c - 550) / W * 90, Y0 - f * u) + h * u, Y0 - f * u + baja(g0 + (c - 550) / W * 90), C0)
    dentro_uv = lambda c, f: ((INT[0] + 4 + c / 1100 * (INT[2] - 8)) / T.TAM, 1 - (INT[1] + 4 + f / 420 * (INT[3] - 8)) / T.TAM)
    for v in 'fb': cara(v, v, M[v], 3000 if v == 'f' else 1000, canto=8); T.anadir('dentro_' + v, lambda p, v=v: T.lamina(v, M[v], H[v] * 0 - 7, dentro_uv, p, True), 500)
    e = .00036; x0 = float(cab(90, 1.94)[0]) + .012
    def ala(c, f, h): s, w = (c - 70) * e, (326 - f) * e; a = rad(20) + 2.0 * s; return np.stack([x0 + .30 * s + .9 * s**2 + h * e * np.cos(a), -C0[1] - .004 + s * .94 - h * e * np.sin(a), 1.940 + w * .95], -1)
    T.mapas['w'] = ala; T.V['x'] = T.V['w']; T.EJE['x'] = 0; T.colocar('x', 8, 1840, .5, (14, 0, 480, 390)); T.mapas['x'] = ala
    for s in (False, True):
        T.anadir(f'ala{s}', lambda p, s=s: T.lamina('w', M['w'], H['w'], T.uv('w'), p, canto=7, espejo=s), 1500); T.anadir(f'ala_detras{s}', lambda p, s=s: T.lamina('x', M['w'], H['w'] * 0 - 7, T.uv('x'), p, True, espejo=s), 300)
    T.montar('Tiara_Mago', igual, distancia_ao=.025, cuerpo=malla_cuerpo(cab, 1.89, 2.02, C0), px=u); T.pintar(tinta=TINTAS); A = hueso('Head'); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})

elif CUAL == 'baculo':                             # ------------------------------ ejes del mango: y hacia la cabeza
    T.unidad = u = e = .00037; ZC = .455; T.colocar('c', 8, 8, 1.62, (120, 170, 980, 1070)); T.mapas['c'] = lambda c, f, h: np.stack([(c - 550) * e, -(.0045 + h * e * .9), ZC - (f - 520) * e], -1); cara('c', 'c', M['c'], 6000, canto=22); T.piezas[-1]['doble'] = 1
    FUS, EMP, OR_, GEM = r4(1420, 8, 600, 900), r4(1420, 930, 600, 400), r4(1420, 1350, 600, 300), r4(1420, 1670, 600, 360); damasco(FUS, NOCHE * 1.5, 80, 1.5); liso(OR_, ORO, oro=1); liso(GEM, np.array([.6, .3, .9]), gema=1)
    liso(EMP, VIOLETA, tela=1); x, y, w, hh = EMP; F, C = np.mgrid[0:hh, 0:w]; b = np.maximum(np.abs(((C / w * 10 + F / hh * 2) % 1) - .5), np.abs(((C / w * 10 - F / hh * 2) % 1) - .5)) * 2; T.ALTURA[y:y + hh, x:x + w] = 3 * (1 - b**3); T.COLOR[y:y + hh, x:x + w] *= (.45 + .7 * (1 - b**4))[..., None]
    zs = np.linspace(-1.10, .28, 30); T.anadir_tira('fuste', cordon([(0, 0, z) for z in zs], .0125 + .0015 * np.sin(zs * 9)), (30, 13), (241, 49), FUS); T.anadir_tira('empunadura', cordon([(0, 0, z) for z in np.linspace(-.13, .13, 11)], .0165), (11, 15), (161, 65), EMP)
    for i, (z0, z1, vu) in enumerate(((.145, .275, 1.6), (-.62, -.15, 3.2), (-1.06, -.64, 2.6))):   # enredaderas de oro
        for k in (0, np.pi): t = np.linspace(0, 1, 60); T.anadir_tira(f'vid{i}{k:.0f}', cordon(np.stack([.0165 * np.cos(vu * 2 * np.pi * t + k), .0165 * np.sin(vu * 2 * np.pi * t + k), z0 + (z1 - z0) * t], 1), .0030 + .0008 * np.sin(np.pi * t)), (46, 6), (181, 17), OR_)
    for i, (z, a) in enumerate(((.140, .024), (-.138, .024), (-.63, .022), (.282, .026), (-1.07, .021))): T.anadir_tira(f'anilla{i}', cordon([(0, 0, z + d) for d in np.linspace(-.012, .012, 9)], [.013, .72 * a, .9 * a, .8 * a, a, .8 * a, .9 * a, .72 * a, .013]), (9, 17), (61, 65), OR_)
    T.anadir_tira('contera', cordon([(0, 0, z) for z in (-1.075, -1.10, -1.14, -1.20)], [.019, .016, .010, .0005]), (4, 13), (41, 49), OR_)
    def cristal(rm, z0, z1, zc, x=0.0):            # prisma de seis caras acabado en punta
        def f(U, V): a = 2 * np.pi * V; q = np.cos(np.pi / 6) / np.cos((a + 1e-6) % (np.pi / 3) - np.pi / 6); z = z0 + (z1 - z0) * U; w = rm * np.interp(z, [z0, zc - .012, zc + .018, z1], [.02, 1, .92, .02]); return np.stack([x + w * q * np.cos(a), w * q * np.sin(a), z], -1)
        return f
    T.anadir_tira('cristal', cristal(.034, ZC - .085, ZC + .105, ZC - .01), (12, 13), (121, 181), GEM)
    for s in (1, -1): T.anadir_tira(f'cristalito{s}', cristal(.011, ZC - .055, ZC + .025, ZC - .02, s * .062), (8, 7), (61, 91), GEM)
    T.montar('Baculo_Mago', igual, distancia_ao=.04, px=u); T.pintar(tinta=TINTAS); T.exportar(en_mano('espada', 'Mano_Espada'))

elif CUAL == 'grimorio':                           # ------------------------------ ejes del asa: y arriba, z hacia fuera
    T.unidad = u = .00035; Z0, G = .046, .042; T.colocar('f', 8, 8, 1.75, (10, 10, 610, 810)); T.V['z'] = T.V['f']; T.EJE['z'] = 0; T.colocar('z', 1080, 8, 1.2, (10, 10, 610, 810)); LOM, PAG, OR_ = r4(1080, 990, 300, 960), r4(1420, 990, 580, 700), r4(1420, 1710, 580, 200); damasco(LOM, VIOLETA * .85, 60); liso(OR_, ORO, oro=1)
    x, y, w, hh = PAG; g = np.random.default_rng(4).random((hh, 1)); g = .72 + .28 * ndi.gaussian_filter(g, (1.2, 0)) / .6; T.pegar(x, y, np.array([.86, .77, .58]) * g[..., None] * np.ones((1, w, 1)), tela=np.ones((hh, w))); T.ALTURA[y:y + hh, x:x + w] = (g - .8) * 6
    cu = lambda z, s: lambda c, f, h: np.stack([(c - 310) * u * s, -(z + s * h * u * .7), (410 - f) * u], -1)
    T.mapas['f'] = cu(Z0 + G, 1); T.mapas['z'] = cu(Z0, -1); cara('f', 'f', M['f'], 4200, canto=12); T.anadir('contra', lambda p: T.lamina('z', M['f'], H['f'], T.uv('z'), p, canto=12), 1800)
    W, A_ = 290 * u, 390 * u
    def hojas(U, V):                               # canto de las páginas: delante, arriba y abajo
        s = U * 3; xx = np.interp(s, [0, 1, 2, 3], [-W * .95, W * .93, W * .93, -W * .95]); zz_ = np.interp(s, [0, 1, 2, 3], [A_ * .95, A_ * .95, -A_ * .95, -A_ * .95]); return np.stack([xx, -(Z0 + G * (V * 1.0) - .000), zz_], -1)
    T.anadir_tira('paginas', hojas, (4, 2), (301, 61), PAG)
    T.anadir_tira('lomo', lambda U, V: np.stack([-W - .013 * np.cos(np.pi * (V - .5)) + .002, -(Z0 - .003 + (G + .006) * V), A_ * (1 - 2 * U)], -1), (2, 9), (161, 61), LOM)
    for i, z in enumerate((-.10, -.035, .035, .10)): T.anadir_tira(f'nervio{i}', cordon([(-W - .0145 * np.cos(q) + .001, -(Z0 + G / 2 + (G / 2 + .004) * np.sin(q)), z) for q in np.linspace(-np.pi / 2, np.pi / 2, 13)], .0035), (13, 7), (61, 17), OR_)
    for i, z in enumerate((-.07, .07)): T.anadir_tira(f'broche{i}', lambda U, V, z=z: np.stack([W - .020 + .026 * np.sin(np.pi * U), -(Z0 - .006 + (G + .012) * U), z + .011 * (2 * V - 1)], -1), (9, 2), (61, 21), OR_)
    T.montar('Grimorio_Mago', igual, distancia_ao=.04, px=u); T.pintar(tinta=TINTAS); T.exportar(en_mano('escudo', 'Mano_Escudo'))
