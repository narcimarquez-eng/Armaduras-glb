#!/usr/bin/env python3
"""★ Sombra Carmesí (asesino): jubón con bufanda, hombreras desiguales, brazales, cinturón, faldón, musleras, botas, capucha con máscara y dos dagas.

Los dibujos están en laminas_asesino.py; aquí se enrollan sobre el cuerpo (referencias/cuerpo_nuevo.json), se hornean y se
cuelgan de los huesos. Se trabaja en metros y en ejes de Blender (x a la izquierda del personaje, -y delante, z arriba).

Uso: python tools/blender/crear_conjunto_asesino.py jubon|hombrera|brazal|cinturon|faldon|muslera|bota|capucha|daga salida.glb [--rapido] [--izquierda]
"""
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator as Pch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enrollar import C4, N, REF, REFV, VIEJO, cordon, cuerpo, espejo, hueso, malla_cuerpo, par, polar, rad, reposo
from hoja_placas import Taller, suave
from laminas_asesino import GRANATE, SOMBRA, TODAS, Sombra

CUAL = [a for a in sys.argv[1:] if a in TODAS][0]
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
D, M = TODAS[CUAL]()
if CUAL == 'jubon': d_, m_ = TODAS['bufanda'](); D.update(d_); M.update(m_)
AL, AN = max(d.AL for d in D.values()), max(d.AN for d in D.values())
crece = lambda A: np.pad(A, [(0, AL - A.shape[0]), (0, AN - A.shape[1])] + [(0, 0)] * (A.ndim - 2), mode='edge' if A.dtype != bool else 'constant')
VISTAS, H = {}, {}
for k, d in D.items():
    v = d.V(); v['al'] = v['al'].astype(bool) & M[k]; VISTAS[k] = {c: (crece(q) if isinstance(q, np.ndarray) and q.ndim >= 2 else q) for c, q in v.items()}; H[k] = crece(d.h); M[k] = crece(np.asarray(M[k], bool))
T = Taller('', {k: (v, 0) for k, v in VISTAS.items()}, 0, SALIDA, '--rapido' in sys.argv)
T.puentes = True
T.ORO_R = [(0, '#0b0c10'), (.3, '#24262d'), (.58, '#555962'), (.8, '#8b9099'), (.94, '#c9ced5'), (1, '#f4f6f8')]      # el metal del conjunto: acero viejo
T.ACERO_R = [(0, '#050609'), (.35, '#0f1116'), (.62, '#1e2128'), (.84, '#3a3f49'), (1, '#6f7580')]
T.CUERO_R = [(0, '#040406'), (.35, '#0c0b0f'), (.65, '#1b191f'), (.88, '#343139'), (1, '#625d67')]
T.GEMA_R = [(0, '#1e0104'), (.5, '#6a0610'), (.85, '#b8101f'), (1, '#f04a42')]
r4 = lambda *q: tuple(int(v * T.ESC) for v in q)
igual = lambda q: q
TINTAS = (.02, .30)


def rect_de(R, dibujar):
    """Rectángulo del atlas pintado con las mismas herramientas de las láminas."""
    x, y, w, h = R; d = Sombra(w, h, 90); dibujar(d, np.ones((h, w))); c = {k: d.V()[k] * 1.0 for k in ('oro', 'cuero', 'tela')}; T.pegar(x, y, d.col, **c); T.ALTURA[y:y + h, x:x + w] = d.h * .8


def cuero(R, tono=.8): rect_de(R, lambda d, m: d.cuero_(m, 0, 1, 0, tono, 0))
def acolchado(R, nx, ny, tono=.9):
    def f(d, m): b = np.maximum(np.abs(((d.C / d.AN * nx + d.F / d.AL * ny) % 1) - .5), np.abs(((d.C / d.AN * nx - d.F / d.AL * ny) % 1) - .5)) * 2; d.cuero_(m, 0, 1, 0, tono, 0); d.h = 4.5 * (1 - b**2.6); d.col *= (.42 + .75 * (1 - b**5))[..., None]
    rect_de(R, f)


def tela(R, col): rect_de(R, lambda d, m: d.pano(m, col, 0, 1, 0))
def metal(R): rect_de(R, lambda d, m: d.placa(m, 0, 1, 0, 'oro', np.array([.62, .62, .62])))


def cara(nombre, v, m, tris, h=None, uv=None, grupo='', **k):
    T.anadir(nombre, lambda p: T.lamina(v, m, H[v] if h is None else h, uv or T.uv(v), p, **k), tris); T.piezas[-1]['grupo'] = grupo


def aleta(nombre, v, m, c0, f0, p, A, B, e, tris, grupo='', canto=7):
    """Dibujo suelto (cuchilla) clavado en el punto p: las columnas siguen A, las filas -B; se ve igual por los dos lados."""
    p, A, B = (np.asarray(q, float) for q in (p, A, B)); A = A / np.linalg.norm(A); B = B - A * (A @ B); B /= np.linalg.norm(B); n = np.cross(A, B)
    for s in (1, -1):
        T.mapas[v] = lambda c, f, h, s=s: p + A * ((c - c0) * e)[..., None] + B * ((f0 - f) * e)[..., None] + n * (s * np.asarray(h) * e)[..., None]
        T.anadir(f'{nombre}{s}', lambda q: T.lamina(v, m, H[v], T.uv(v), q, canto=canto), tris); T.piezas[-1]['grupo'] = grupo


def trozos(m, n):
    """Los n trozos más grandes de la máscara, de arriba abajo."""
    lab, k = ndi.label(m); t = ndi.sum(m, lab, range(1, k + 1)); return sorted([lab == 1 + i for i in np.argsort(-t)[:n]], key=lambda q: np.nonzero(q.any(1))[0][0])


def al_hueso(n): A = hueso(n); T.exportar({n: (A, False, '', np.linalg.inv(A))}, REF if n == 'Torso' else None)


if CUAL == 'jubon':                                # ------------------------------ jubón ceñido y bufanda enrollada
    T.unidad = u = .0005; tr, C0 = cuerpo(N['tronco'], liso_=1.4), N['tronco']['centro']; Y0 = 1.712
    r = lambda th, y: np.minimum(tr(th, np.minimum(y, 1.70)), .186) + .007 + .004 * suave(1.30, 1.22, y); ang = lambda c: (c - 480) / 4.9
    T.colocar('f', 8, 8, 1.03, (6, 0, 954, 1010)); T.colocar('b', 1010, 8, 1.03, (6, 0, 954, 1010)); T.colocar('m', 8, 1100, 1.80, (0, 0, 1100, 420)); TEL = r4(8, 1880, 900, 150); cuero(TEL, .6)
    T.mapas['f'] = lambda c, f, h: polar(ang(c), r(ang(c), Y0 - f * u) + h * u, Y0 - f * u, C0); T.mapas['b'] = lambda c, f, h: polar(180 + ang(c), r(180 + ang(c), Y0 - f * u) + h * u, Y0 - f * u, C0)
    cara('f', 'f', M['f'], 4200, canto=6); cara('b', 'b', M['b'], 3200, canto=6)
    # bufanda: (radio, altura) a lo largo de la tela, por delante, al lado y por detrás; el resto se interpola
    s_ = np.array([0, .12, .24, .42, .62, .82, 1]); PF = np.array([[.088, 1.725], [.108, 1.760], [.128, 1.770], [.152, 1.748], [.158, 1.706], [.146, 1.662], [.112, 1.640]]); PL = np.array([[.088, 1.735], [.108, 1.776], [.124, 1.787], [.144, 1.768], [.152, 1.738], [.156, 1.716], [.140, 1.700]]); PB = np.array([[.080, 1.740], [.098, 1.784], [.116, 1.795], [.138, 1.775], [.146, 1.738], [.140, 1.698], [.112, 1.672]])
    F_, L_, B_ = (Pch(s_, q) for q in (PF, PL, PB)); fx, fy = 1100, 400.
    def bufanda(c, f, h):
        th = c / fx * 362 + 179; w = np.cos(rad(th)); a, b, l = np.clip(w, 0, 1)**1.5, np.clip(-w, 0, 1)**1.5, 0; l = 1 - a - b; s = np.clip(f / fy, 0, 1); q = lambda s: F_(s) * a[..., None] + B_(s) * b[..., None] + L_(s) * l[..., None]
        P, d = q(s), q(np.clip(s + .01, 0, 1)) - q(np.clip(s - .01, 0, 1)); d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9); n = np.stack([-d[..., 1], d[..., 0]], -1); k = (h * .00062 + .004 * np.sin(rad(th * 3 + 60)) * np.sin(np.pi * s)) * suave(1.0, .93, s)[...]
        return polar(th, P[..., 0] + n[..., 0] * k, P[..., 1] + n[..., 1] * k + .006 * np.sin(rad(th * 2 + 40)), (0, .004))
    T.mapas['m'] = bufanda; cara('m', 'm', M['m'], 5200, canto=4)
    T.anadir_tira('forro', lambda U, V: polar(360 * U, r(360 * U, 1.70 - .20 * V) - .008, 1.70 - .20 * V, C0), (41, 6), (161, 31), TEL)
    T.montar('Jubon_Asesino', igual, distancia_ao=.05, cuerpo=malla_cuerpo(tr, 1.08, 1.74, C0), px=u); T.pintar(tinta=TINTAS); al_hueso('Torso')

elif CUAL == 'hombrera':                           # ------------------------------ izquierda: tres láminas de acero con cuchillas; derecha («_d»): tres solapas de cuero
    T.unidad = u = .0004; br = cuerpo(N['brazo'], liso_=1.2)
    def perf(s0, s, g): return Pch([0, .05, .10, .16, .22, .30], [.030, .066, .082, .092 - .010 * g, .104 - .024 * g, .124 - .042 * g])(s) + s0, Pch([0, .05, .10, .16, .22, .30], [.108, .086, .044, -.014, -.072, -.150])(s) - .012 * g
    def solapa(s0, g=0.0, esc=1.0, gx=4.4):
        def f(c, q, h):
            th = 90 + (c - 480) / gx; s = q * u * esc; a, y = perf(s0, s, g); a2, y2 = perf(s0, np.minimum(s + .003, .3), g); dr, dy = a2 - a, y2 - y; k = np.maximum(np.hypot(dr, dy), 1e-6); n = h * u + .012 * np.exp(-((th - 90) / 13)**2) * (1 - g) * suave(0, .05, s)      # quilla en el centro
            return polar(th, a - dy / k * n, y + dr / k * n + .004 * np.cos(rad(2 * (th - 90))) - .004)
        return f
    for v, y, s0, t in (('a', 8, .012, 2600), ('q', 366, .002, 1500), ('c', 870, -.007, 1900)):
        T.colocar(v, 8, y, 1.06, (24, 0, 936, {'a': 332, 'q': 472, 'c': 612}[v])); T.mapas[v] = solapa(s0); cara(v, v, M[v], t, canto=9)
        w = v + '2'; T.colocar(w, 1030, y, 1.06, (24, 0, 936, {'a': 332, 'q': 472, 'c': 612}[v])); T.mapas[w] = solapa(s0 * .7 - .006, 1.0, .86); cara(w, w, M[w], int(t * .7), canto=7, grupo='_d')
    T.colocar('k', 8, 1536, .86, (36, 0, 600, 580)); k3, k2, k1 = trozos(M['k'], 3)
    for i, (m, s, d, inc) in enumerate(((k1, .180, -.004, 4), (k2, .118, .006, 20), (k3, .070, .014, 38))):      # una cuchilla en el lomo de cada lámina, cada vez más de pie
        a, y = perf(d, s, 0.0); f0 = np.nonzero(m[:, 60:90].any(1))[0].mean(); i_ = rad(inc); aleta(f'k{i}', 'k', m, 62, f0, (a + .006, 0, y), (np.cos(i_), .16, np.sin(i_)), (-np.sin(i_), 0, np.cos(i_)), .00036, 620)
    TEL = r4(1030, 1536, 980, 480); acolchado(TEL, 8, 6)
    def manga(U, V): th, y = 360 * U, .040 - .330 * V; k = suave(-.030, -.105, y); base = np.maximum(br(th, y), .040) * k + (np.sqrt(np.clip(.050**2 - np.maximum(y, 0)**2, 1e-6, 1)) - .011) * (1 - k); return polar(th, base + .009 + .0016 * np.sin(V * 46 + 2.4 * np.sin(rad(th))) * np.sin(np.pi * np.clip(V * 1.1, 0, 1)) - .010 * suave(.95, 1, V), y)
    for g in ('', '_d'): T.anadir_tira('manga' + g, manga, (25, 17), (161, 141), TEL); T.piezas[-1]['grupo'] = g
    T.montar('Hombrera_Asesino', igual, distancia_ao=.045, cuerpo=malla_cuerpo(br, -.29, .08), px=u); T.pintar(tinta=TINTAS); A = hueso('UpperArm_L'); T.exportar({'UpperArm_L': (A, False, '', None), 'UpperArm_R': (espejo(A), True, '_d', None)}, REF)

elif CUAL == 'brazal':                             # ------------------------------ brazal de tres correas, cuchillas y placa de la mano
    T.unidad = u = .0004; an = cuerpo(N['antebrazo'], liso_=1.2); E_ = .00037; Y0 = -.004
    r = lambda th, y: np.maximum(an(th, np.maximum(y, -.275)), .026) + .008 + .012 * suave(-.045, -.004, y) + .004 * suave(-.24, -.27, y)
    T.colocar('g', 8, 8, 1.84, (0, 0, 1100, 720)); T.colocar('k', 8, 1350, 1.05, (30, 40, 480, 700)); T.colocar('n', 560, 1350, 2.0, (120, 0, 540, 280)); TEL = r4(560, 1930, 900, 100); cuero(TEL, .7)
    T.mapas['g'] = lambda c, f, h: polar(90 + (c - 550) / 550 * 180.5, r(90 + (c - 550) / 550 * 180.5, Y0 - f * E_) + h * u, Y0 - f * E_); cara('g', 'g', M['g'], 4600, canto=8)
    k3, k2, k1 = trozos(M['k'], 3)
    for i, (m, y) in enumerate(((k1, -.205), (k2, -.140), (k3, -.080))): f0 = np.nonzero(m[:, 40:70].any(1))[0].mean(); aleta(f'k{i}', 'k', m, 44, f0, (float(r(90, y)[0]) + .001, .0, y), (.95, .10, .34), (-.34, 0, .95), .00027, 560)
    def mano(c, f, h): x = (c - 330) * .00030; y = -.281 - f * .00036; return np.stack([.030 + .006 * suave(-.30, -.345, y) + h * u - 9.0 * x * x, x + .004, y], -1)
    T.mapas['n'] = mano; cara('n', 'n', M['n'], 1100, canto=8, grupo='_mano')
    T.montar('Guantelete_Asesino', igual, distancia_ao=.04, cuerpo=malla_cuerpo(an, -.28, .04), px=u); T.pintar(tinta=TINTAS); A, B = hueso('Forearm_L'), hueso('hand_L'); T.exportar({**par('Forearm', A), **par('hand', B, '_mano', np.linalg.inv(B) @ A)}, REF)

elif CUAL == 'cinturon':
    T.unidad = u = .0005; cad, C0 = cuerpo(N['tronco'], liso_=1.5), N['tronco']['centro']; Y0 = 1.300; r = lambda th, y: np.maximum(cad(th, np.clip(y, 1.19, 1.30)), cad(th, np.clip(y, 1.13, 1.30))) + .024 + .10 * np.maximum(1.215 - y, 0)
    for i, v in enumerate('fb'): T.colocar(v, 8, 8 + 560 * i, 1.58, (0, 50, 1280, 396)); T.mapas[v] = lambda c, f, h, g=180 * i: polar(g + (c - 640) / 640 * 90.4, r(g + (c - 640) / 640 * 90.4, Y0 - f * u) + h * u, Y0 - f * u, C0); cara(v, v, M[v], 3600, canto=8)
    T.colocar('m', 8, 1140, 2.1, (10, 10, 410, 410)); e = .00032; frente = C0[1] + float(r(0, 1.238)[0]); T.mapas['m'] = lambda c, f, h: np.stack([(c - 210) * e, -(frente + .012 + h * e * 1.1 - 2.2 * ((c - 210) * e)**2), 1.236 - (f - 190) * e], -1); cara('m', 'm', M['m'], 3000, canto=26)
    T.montar('Cinturon_Asesino', igual, distancia_ao=.03, cuerpo=malla_cuerpo(cad, 1.08, 1.35, C0), px=u); T.pintar(tinta=TINTAS); al_hueso('Torso')

elif CUAL == 'faldon':                             # ------------------------------ solapas en la cadera, cola partida y paño delantero (tela en el estudio)
    T.unidad = u = .0006; B = dict(N['falda']); cad, C0 = cuerpo(B, True, 1.2), B['centro']; Y0 = 1.236; es, ed = .00086, .00084; g = 1150 / 180
    def r(th, y, s): b = Y0 - y; q = np.maximum(cad(th, np.maximum(y, .82)), .10); return q + s * (.45 + .55 * suave(.05, .12, b)) + .115 * np.clip(b - .055, 0, 2)**1.12 + .014 * suave(.10, .9, b) * np.sin(rad(th * 13 + 40)) + .030 * suave(120, 180, np.abs((np.asarray(th) + 180) % 360 - 180)) * b
    T.colocar('s', 8, 8, 1.20, (250, 0, 1160, 1200)); T.colocar('d', 1120, 8, 1.80, (100, 0, 420, 890))
    T.mapas['s'] = lambda c, f, h: polar(c / g, r(c / g, Y0 - f * es, .015) + h * u, Y0 - f * es, C0)
    for s in (False, True): cara(f'faldon{s}', 's', M['s'], 3400, canto=4, espejo=s)
    def pano(c, f, h): y = Y0 - f * ed; th = np.degrees((c - 260) * ed / (np.maximum(cad(0, np.maximum(y, .82)), .1) + .02 + .115 * np.clip(Y0 - y - .055, 0, 2)**1.12)); return polar(th, r(th, y, .006) - .006 * suave(.2, .7, Y0 - y) + h * u, y, C0)
    T.mapas['d'] = pano; cara('d', 'd', M['d'], 2200, canto=4)
    T.montar('Falda_Asesino', igual, distancia_ao=.06, cuerpo=malla_cuerpo(cuerpo(B), .10, 1.3, C0, 40), px=u); T.pintar(tinta=TINTAS); al_hueso('Torso')

elif CUAL == 'muslera':
    T.unidad = u = .0005; mu = cuerpo(N['muslo'], liso_=1.2); E_ = .00056; Y0 = .020; r = lambda th, y: mu(th, np.clip(y, -.54, .02)) + .0065 + .004 * suave(-.40, -.44, y)
    T.colocar('m', 8, 8, 1.84, (0, 0, 1100, 850)); an_ = lambda c: 90 + (c - 550) / 550 * 180.5; T.mapas['m'] = lambda c, f, h: polar(an_(c), r(an_(c), Y0 - f * E_) + h * u, Y0 - f * E_); cara('m', 'm', M['m'], 6500, canto=6)
    T.montar('Muslera_Asesino', igual, distancia_ao=.04, cuerpo=malla_cuerpo(mu, -.54, .05), px=u); T.pintar(tinta=TINTAS); T.exportar(par('Thigh', hueso('Thigh_L')), REF)

elif CUAL == 'bota':                               # ------------------------------ caña con espinillera de escamas, rodillera y pie
    T.unidad = u = .0005; pi = cuerpo(VIEJO['pierna']); E_ = .00049; Y0 = -.076; TOP = 94.0
    r = lambda th, y: np.maximum(pi(th, y), .043) + .008 + .008 * suave(-.44, -.52, y) + .006 * suave(-.13, -.08, y); gir = lambda c, W: (c - 230) / W * TOP
    T.colocar('f', 8, 8, 1.45, (24, 0, 436, 886)); T.colocar('b', 620, 8, 1.45, (14, 50, 446, 890)); T.colocar('e', 1260, 8, 1.66, (428, 14, 892, 648)); T.colocar('t', 1260, 1080, 1.6, (418, 34, 900, 304)); T.colocar('r', 8, 1310, 1.30, (90, 0, 570, 540))
    TEL, SUE, RIB = r4(1260, 1530, 760, 240), r4(1260, 1790, 760, 150), r4(1260, 1950, 760, 80); cuero(TEL, .8); cuero(SUE, .45); metal(RIB)
    T.mapas['f'] = lambda c, f, h: polar(gir(c, 198), r(gir(c, 198), Y0 - f * E_) + h * u, Y0 - f * E_); T.mapas['b'] = lambda c, f, h: polar(180 - gir(c, 202), r(180 - gir(c, 202), Y0 - f * E_) - .0015 + h * u, Y0 - f * E_)
    cara('f', 'f', M['f'], 4200, canto=8); cara('b', 'b', M['b'], 2600, canto=8)
    for s in (1, -1): T.anadir_tira(f'ribete{s}', lambda U, V, s=s: polar(s * (TOP - 3 + 4 * np.sin(np.pi * (V - .5))), r(s * TOP, Y0 - .040 - .357 * U) + .0042 * np.cos(np.pi * (V - .5)) + .001, Y0 - .040 - .357 * U), (24, 5), (201, 25), RIB)
    def rodilla(c, f, h):                          # concha delante de la rodilla, separada para que la pierna doble
        x, y = (c - 330) * .00036, -.018 - (f - 230) * .00040; th = np.degrees(np.arctan2(x, .062)); return polar(th * 1.05, np.maximum(pi(th, np.clip(y, -.5, .02)), .050) + .016 + .010 * np.cos(rad(np.clip(th * 1.6, -90, 90))) - 1.2 * np.maximum(y - .005, 0)**1.5 + h * u, y)
    T.mapas['r'] = rodilla; cara('r', 'r', M['r'], 2400, canto=16)
    X0 = .1392; zz = np.array([-.10, -.06, 0, .04, .08, .12, .15, .175, .200]); an = np.array([.046, .048, .048, .050, .056, .060, .054, .036, .002]); al = np.array([.118, .128, .134, .106, .079, .066, .054, .036, .003]); S0 = -.004; fan, fal = Pch(zz, an), Pch(zz, al)
    def pie(c, f, h):
        t = np.clip((c - 660) / 226., -1.02, 1.02) * np.pi / 2; z = .012 + (f - 20) * (.186 / 620); w, a = fan(z), fal(z); k = .66; sx, cx_ = np.sign(np.sin(t)) * np.abs(np.sin(t))**k, np.abs(np.cos(t))**k
        n = h * .00042 * suave(.198, .183, z); return np.stack([X0 + (w + n) * sx - .004 * suave(.05, .20, z), -(z + n * .25), S0 + (a - S0 + n) * cx_], -1)
    T.mapas['e'] = pie; cara('e', 'e', M['e'], 3400, canto=8, grupo='_pie')
    def talon(c, f, h):
        t = np.pi + (c - 660) / 236 * 2.35; y = S0 + (300 - f) * .00047; rr = .050 + .010 * suave(.05, 0, y) + h * .00042; return np.stack([X0 + rr * np.sin(t) * 1.02, -(-.022 + rr * 1.22 * np.cos(t)), y], -1)
    T.mapas['t'] = talon; cara('t', 't', M['t'], 1500, canto=7, grupo='_pie')
    def suela(U, V):
        z = -.082 + .281 * U; w = np.where(z < 0, .055 * np.sqrt(np.clip(1 - (np.minimum(z, 0) / -.084)**2, 0, 1)), fan(np.maximum(z, 0)) + .005); return np.stack([X0 + (2 * V - 1) * w - .004 * suave(.05, .20, z), -z, S0 - .004 * np.sin(np.pi * V)**.3], -1)
    T.anadir_tira('suela', suela, (25, 5), (101, 21), SUE); T.piezas[-1]['grupo'] = '_pie'
    T.anadir_tira('tobillo', lambda U, V: polar(360 * U, .043 + .015 * V, .150 - .072 * V, (X0, -.016)), (29, 4), (161, 41), TEL); T.piezas[-1]['grupo'] = '_pie'
    A = reposo([.9992, .04, 0], [-.04, .9984, .04], [.0016, -.04, .9992], [.117, .6031, 0]); K = reposo([.9992, .04, 0], [-.04, .9992, 0], [0, 0, 1], [.1378, .0817, -.0209])
    for p in T.piezas:
        if p.get('grupo') != '_pie':
            for k in ('lo', 'hi'): q = p[k]; p[k] = (q[0] @ A[:3, :3].T + A[:3, 3], q[1], q[2])
    a, b = malla_cuerpo(pi, -.52, .1); T.montar('Bota_Asesino', igual, distancia_ao=.04, cuerpo=(a @ A[:3, :3].T + A[:3, 3], b), px=u); T.pintar(tinta=TINTAS)
    T.exportar({**par('Shin', A, '', np.linalg.inv(A)), **par('Ankle', K, '_pie', np.linalg.inv(K))}, REFV)

elif CUAL == 'capucha':                            # ------------------------------ arco sobre la cabeza que se cierra por la nuca, y máscara
    T.unidad = u = .0005; T.colocar('k', 8, 8, 1.84, (0, 0, 1100, 510)); T.colocar('m', 8, 980, 2.05, (60, 40, 1040, 480)); TEL = r4(8, 1900, 900, 130); tela(TEL, SOMBRA * .7)
    YC = 1.895; tt = np.linspace(-.6, 1, 600)                                 # recorrido de la tela: recto sobre la cara y un cuarto de óvalo hasta la nuca
    def punto(a, f):
        a, f = np.broadcast_arrays(np.clip(a, -1.02, 1.02), f); s = np.sign(a); q = np.abs(a); arco = .56; ph = np.clip(q / arco, 0, 1) * np.pi / 2; baja = np.clip((q - arco) / (1 - arco), 0, 1.05); t = np.clip(f / 500., 0, 1); ti = .30      # hasta ti, recto
        de = np.clip(1 - t / ti, 0, 1); R = .119 - .026 * suave(.35, 1, baja) - .034 * de**1.3 * (1 - .4 * baja); alto = .130 + .010 * np.cos(ph)**6 - .044 * de**1.4; ps = np.clip((t - ti) / (1 - ti), 0, 1) * np.pi / 2
        k = np.cos(ps)**.80; x = s * R * np.sin(ph) * k ; y = YC + alto * np.cos(ph) * k - .160 * baja; vue = np.cos(ph)
        z = .058 + de * (.086 * vue**.8 + .050 - .066 * baja) - (.158 - .030 * baja) * np.sin(ps) - .030 * vue**3 * np.sin(2 * ps)**2; y = y + .022 * vue**3 * np.sin(2 * ps)**2 + .010 * de * vue**8; return x, -z, y
    def capucha(c, f, h):
        a = (c - 550) / 526; P = np.stack(punto(a, f), -1); da = np.stack(punto(a + .01, f), -1) - np.stack(punto(a - .01, f), -1); df = np.stack(punto(a, np.minimum(f + 4, 494)), -1) - np.stack(punto(a, np.clip(f - 4, 0, 486)), -1); n = np.cross(da, df); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); w = np.where((n * (P - [0, .02, YC - .03])).sum(-1, keepdims=True) < 0, -1, 1); return P + n * w * (h * u * suave(500, 455, f))[..., None]
    T.mapas['k'] = capucha; cara('k', 'k', M['k'], 5200, canto=6)
    dentro_uv = lambda c, f: ((TEL[0] + 4 + c / 1100 * (TEL[2] - 8)) / T.TAM, 1 - (TEL[1] + 4 + f / 520 * (TEL[3] - 8)) / T.TAM); cara('dentro', 'k', ndi.binary_erosion(M['k'], iterations=3), 1500, h=H['k'] * 0 - 20, uv=dentro_uv, voltear=True)
    B = N['craneo']; cr = cuerpo(dict(y=B['y'], r=np.maximum(np.array(B['r']), 0).tolist()), True, 1.4); e = .00027
    def mascara(c, f, h): th = (c - 550) / 470 * 102; y = 1.880 - f * e - .004 * (1 - np.cos(rad(th))); return polar(th, np.maximum(cr(th, y), .066) + .006 - .034 * suave(1.800, 1.752, y) + h * .00042, y)
    T.mapas['m'] = mascara; cara('m', 'm', M['m'], 3000, canto=7)
    T.montar('Capucha_Asesino', igual, distancia_ao=.07, cuerpo=malla_cuerpo(cuerpo(B), 1.69, 1.99), px=u * 2.2); T.pintar(tinta=TINTAS); al_hueso('Head')      # px: los pliegues son más hondos que el margen normal del horneado

elif CUAL == 'daga':                               # ------------------------------ ejes del mango: y hacia la punta. --izquierda: la gemela de la otra mano
    T.unidad = u = e = .00050; T.colocar('c', 8, 8, 1.84, (60, 50, 540, 1080)); T.mapas['c'] = lambda c, f, h: np.stack([(c - 300) * e, -(.0008 + h * e * .55), .072 + (906 - f) * e], -1); cara('c', 'c', M['c'], 5200, canto=12); T.piezas[-1]['doble'] = 1
    EMP, MET, GEM = r4(1000, 8, 700, 500), r4(1000, 540, 700, 300), r4(1000, 860, 300, 300); metal(MET); x, y, w, hh = GEM; T.pegar(x, y, np.ones((hh, w, 3)) * [.7, .1, .1], gema=np.ones((hh, w)))
    def trenza(d, m):
        d.pano(m, GRANATE, 0, 1, 0); b = np.maximum(np.abs(((d.C / d.AN * 5 + d.F / d.AL * 1.5) % 1) - .5), np.abs(((d.C / d.AN * 5 - d.F / d.AL * 1.5) % 1) - .5)) * 2; d.h += 5 * (1 - b**3); d.col *= (.35 + .85 * (1 - b**4))[..., None]
    rect_de(EMP, trenza); T.anadir_tira('empunadura', cordon([(0, 0, z) for z in np.linspace(-.075, .058, 11)], [.0125, .0135, .0145, .0150, .0148, .0142, .0142, .0146, .0142, .0130, .0125]), (11, 15), (161, 65), EMP)
    for i, z in enumerate((.052, -.070)): T.anadir_tira(f'anilla{i}', cordon([(0, 0, z + d) for d in np.linspace(-.007, .007, 7)], [.012, .0165, .018, .0165, .018, .0165, .012]), (7, 17), (41, 65), MET)
    T.anadir_tira('pomo', cordon([(0, 0, z) for z in (-.074, -.080, -.090, -.100, -.110, -.122, -.140)], [.010, .017, .021, .021, .016, .007, .0004]), (7, 13), (61, 49), MET)
    for s in (1, -1): T.anadir_tira(f'ojo{s}', lambda U, V, s=s: np.stack([.009 * np.sin(np.pi * U) * np.cos(2 * np.pi * V), -s * (.016 + .009 * np.cos(np.pi * U / 2)), -.093 + .013 * np.sin(np.pi * U / 2) * np.sin(2 * np.pi * V)], -1), (5, 9), (21, 33), GEM)
    IZQ = '--izquierda' in sys.argv; A = N['agarre']['espada']; mano, loc = C4 @ np.array(A['mano']) @ C4.T, C4 @ np.array(A['local']) @ C4.T; n = 'Mano_Escudo' if IZQ else 'Mano_Espada'; T.padres[n] = ('hand_L', espejo(mano)) if IZQ else ('hand_R', mano)
    T.montar('Daga_Asesino' + ('_I' if IZQ else ''), igual, distancia_ao=.03, px=u); T.pintar(tinta=TINTAS); T.exportar({n: (espejo(loc), True) if IZQ else (loc, False)})
