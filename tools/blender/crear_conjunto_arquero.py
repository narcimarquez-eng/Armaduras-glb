#!/usr/bin/env python3
"""★ Guardián del Alba (arquero élfico): peto con gola, hombreras (la izquierda con ala), brazales, cinturón, falda con escarcelas, quijotes, grebas, diadema, arco y carcaj.

Los dibujos están en laminas_arquero.py (calcados de referencias/arquero); aquí se enrollan sobre el cuerpo, se hornean y se cuelgan
de los huesos. Se trabaja en metros y en ejes de Blender (x a la izquierda del personaje, -y delante, z arriba).

Uso: python tools/blender/crear_conjunto_arquero.py peto|hombrera|brazal|cinturon|falda|muslera|bota|tiara|arco|carcaj salida.glb [--rapido]
"""
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calco import AZUL, NEGRO, Calco
from dibujo import ORO
from enrollar import C4, N, REF, REFV, VIEJO, cordon, cuerpo, espejo, hueso, malla_cuerpo, par, polar, rad, reposo
from hoja_placas import Taller, suave
from laminas_arquero import TODAS, acolchado

CUAL = [a for a in sys.argv[1:] if a in TODAS][0]
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
D, M = TODAS[CUAL]()
if CUAL == 'peto': d_, m_ = TODAS['gola'](); D.update(d_); M.update(m_)
if CUAL == 'cinturon': d_, m_ = TODAS['falda'](); D.update({k: d_[k] for k in 'jz'}); M.update({k: m_[k] for k in 'jz'})
if CUAL == 'falda': [(D.pop(k), M.pop(k)) for k in 'jz']
AL, AN = max(d.AL for d in D.values()), max(d.AN for d in D.values())
crece = lambda A: np.pad(A, [(0, AL - A.shape[0]), (0, AN - A.shape[1])] + [(0, 0)] * (A.ndim - 2), mode='edge' if A.dtype != bool else 'constant')
VISTAS, H = {}, {}
for k, d in D.items():
    v = d.V(); v['al'] = v['al'].astype(bool) & M[k]; VISTAS[k] = {c: (crece(q) if isinstance(q, np.ndarray) and q.ndim >= 2 else q) for c, q in v.items()}; H[k] = crece(d.h); M[k] = crece(np.asarray(M[k], bool))
T = Taller('', {k: (v, 0) for k, v in VISTAS.items()}, 0, SALIDA, '--rapido' in sys.argv)
T.puentes = True; T.METAL = .10
T.ACERO_R = [(0, '#2b241b'), (.35, '#655b4b'), (.62, '#93886f'), (.84, '#b6ab93'), (1, '#ddd4bf')]                      # esmalte marfil
T.ORO_R = [(0, '#2c1a09'), (.3, '#6a4a1c'), (.58, '#a98039'), (.8, '#d8b262'), (.94, '#f8dd9c'), (1, '#fff6db')]
T.GEMA_R = [(0, '#020a26'), (.5, '#06308c'), (.85, '#1560cc'), (1, '#6fb4f5')]
T.CUERO_R = [(0, '#0c0604'), (.35, '#22120b'), (.65, '#432517'), (.88, '#6a3f28'), (1, '#9a6b4c')]
r4 = lambda *q: tuple(int(v * T.ESC) for v in q)
igual = lambda q: q
TINTAS = (.12, .46)


def rect_de(R, dibujar):
    """Rectángulo del atlas pintado con las mismas herramientas de las láminas."""
    x, y, w, h = R; d = Calco(w, h, 90); dibujar(d, np.ones((h, w))); c = {k: d.V()[k] * 1.0 for k in ('oro', 'cuero', 'tela')}; T.pegar(x, y, d.col, **c); T.ALTURA[y:y + h, x:x + w] = d.h * .8


def cuero(R, tono=1.0): rect_de(R, lambda d, m: d.cuero_(m, 0, 1, 0, tono, 0))
def colcha(R, paso=62): rect_de(R, lambda d, m: acolchado(d, m, max(paso * T.ESC, 8)))
def tela(R, col): rect_de(R, lambda d, m: d.pano(m, col, 0, 1, 0))
def metal(R): rect_de(R, lambda d, m: d.placa(m, 0, 1, 0, 'oro', ORO * .92))
def esmalte(R): rect_de(R, lambda d, m: d.placa(m, 0, 1, 0))


def cara(nombre, v, m, tris, h=None, uv=None, grupo='', **k):
    T.anadir(nombre, lambda p: T.lamina(v, m, H[v] if h is None else h, uv or T.uv(v), p, **k), tris); T.piezas[-1]['grupo'] = grupo


def tira(nombre, f, lo, hi, R, grupo=''): T.anadir_tira(nombre, f, lo, hi, R); T.piezas[-1]['grupo'] = grupo


def aleta(nombre, v, c0, f0, p, A, B, e, tris, grupo='', grueso=1.0, comba=0.0):
    """Dibujo suelto (ala, pluma) clavado en el punto p: las columnas siguen A, las filas -B; se ve igual por los dos lados. comba: cuánto se curva hacia fuera."""
    p, A, B = (np.asarray(q, float) for q in (p, A, B)); A = A / np.linalg.norm(A); B = B - A * (A @ B); B /= np.linalg.norm(B); n = np.cross(A, B)
    for s in (1, -1):
        def f(c, q, h, s=s): a, b = (c - c0) * e, (f0 - q) * e; return p + A * a[..., None] + B * b[..., None] + n * (s * np.asarray(h) * e * grueso + comba * (a * a + b * b))[..., None]
        T.mapas[v] = f; T.anadir(f'{nombre}{s}', lambda q: T.lamina(v, M[v], H[v], T.uv(v), q, canto=-.1), tris); T.piezas[-1]['grupo'] = grupo


def al_hueso(n): A = hueso(n); T.exportar({n: (A, False, '', np.linalg.inv(A))}, REF if n == 'Torso' else None)


if CUAL == 'peto':
    T.unidad = u = .0005; tr, C0 = cuerpo(N['tronco'], liso_=1.4), N['tronco']['centro']; Y0 = 1.712
    r = lambda th, y: np.minimum(tr(th, np.minimum(y, 1.70)), .186) + .008 + .004 * suave(1.30, 1.22, y) + .007 * suave(1.55, 1.64, y); ang = lambda c: (c - 480) / 4.9
    T.colocar('f', 8, 8, 1.03, (6, 0, 954, 1010)); T.colocar('b', 1010, 8, 1.03, (6, 0, 954, 1010)); T.colocar('g', 8, 1100, 1.80, (0, 0, 1100, 460)); TEL = r4(8, 1950, 900, 90); tela(TEL, NEGRO)
    T.mapas['f'] = lambda c, f, h: polar(ang(c), r(ang(c), Y0 - f * u) + h * u, Y0 - f * u, C0); T.mapas['b'] = lambda c, f, h: polar(180 + ang(c), r(180 + ang(c), Y0 - f * u) - .0025 * suave(82, 90, np.abs(ang(c))) + h * u, Y0 - f * u, C0)
    cara('f', 'f', M['f'], 5200, canto=6); cara('b', 'b', M['b'], 4400, canto=6)
    s_ = np.array([0, .34, .52, .76, 1]); PF = np.array([[.083, 1.762], [.089, 1.736], [.114, 1.724], [.150, 1.696], [.176, 1.655]]); PL = np.array([[.080, 1.774], [.088, 1.750], [.114, 1.744], [.146, 1.730], [.184, 1.700]]); PB = np.array([[.080, 1.774], [.086, 1.750], [.112, 1.740], [.148, 1.718], [.178, 1.674]])      # (radio, altura) de arriba abajo: delante, al lado y detrás
    F_, L_, B_ = (Pch(s_, q) for q in (PF, PL, PB))
    def gola(c, f, h):
        th = (c - 550) / 550 * 180.8; w = np.cos(rad(th)); a, b = np.clip(w, 0, 1)**1.6, np.clip(-w, 0, 1)**1.6; l = 1 - a - b; s = np.clip(f / 460., 0, 1); q = lambda s: F_(s) * a[..., None] + B_(s) * b[..., None] + L_(s) * l[..., None]
        P, d = q(s), q(np.clip(s + .02, 0, 1)) - q(np.clip(s - .02, 0, 1)); d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9); k = h * u; return polar(th, P[..., 0] - d[..., 1] * k, P[..., 1] + d[..., 0] * k, (0, .004))
    T.mapas['g'] = gola; cara('g', 'g', M['g'], 4600, canto=6)
    tira('forro', lambda U, V: polar(360 * U, r(360 * U, 1.70 - .20 * V) - .008, 1.70 - .20 * V, C0), (41, 6), (161, 31), TEL)
    T.montar('Peto_Arquero', igual, distancia_ao=.05, cuerpo=malla_cuerpo(tr, 1.08, 1.74, C0), px=u * 1.7); T.pintar(tinta=TINTAS); al_hueso('Torso')

elif CUAL == 'hombrera':                           # ------------------------------ izquierda («_i») con ala; derecha («_d») sin ella; lo demás, igual
    T.unidad = u = .00045; br = cuerpo(N['brazo'], liso_=1.2)
    perf = lambda s: (Pch([0, .05, .10, .16, .22, .30, .36], [.034, .070, .088, .100, .110, .114, .114])(s), Pch([0, .05, .10, .16, .22, .30, .36], [.112, .092, .050, -.006, -.062, -.140, -.200])(s))
    def chapa(s0, vuelo, cx, gx, e):
        def f(c, q, h):
            th = 90 + (c - cx) / gx; s = np.clip(s0 + q * e, 0, .36); a, y = perf(s); a2, y2 = perf(np.minimum(s + .003, .362)); dr, dy = a2 - a, y2 - y; k = np.maximum(np.hypot(dr, dy), 1e-6); n = h * u + vuelo(s, th) + .010 * np.exp(-((th - 90) / 14)**2) * suave(.02, .08, s)
            return polar(th, a - dy / k * n, y + dr / k * n - .004)
        return f
    T.colocar('a', 8, 8, 1.7, (14, 0, 586, 460)); T.colocar('l', 1000, 8, 1.7, (30, 0, 390, 300)); T.colocar('c', 1000, 540, 1.5, (10, 0, 550, 170)); T.colocar('w', 8, 820, 1.45, (0, 0, 610, 740)); TEL, BOR = r4(1000, 820, 1000, 560), r4(1000, 1400, 700, 60); colcha(TEL); metal(BOR)
    T.mapas['a'] = chapa(.020, lambda s, th: .006 + .022 * suave(.10, .23, s) + .012 * suave(40, 80, np.abs(th - 90)) * suave(.14, .20, s), 300, 3.15, .00046); cara('a', 'a', M['a'], 4200, canto=10)
    T.mapas['l'] = chapa(.176, lambda s, th: .004 + .010 * suave(.22, .33, s), 210, 2.9, .00050); cara('l', 'l', M['l'], 1900, canto=9)
    def cresta(c, q, h): th = 90 + (c - 280) / 3.0; b = (160 - q) * .00042; a, y = perf(.030); return polar(th, a - .004 + .30 * b + h * u, y + .010 + b - .010 * (1 - np.cos(rad(th - 90))))
    T.mapas['c'] = cresta; cara('c', 'c', M['c'], 1100, canto=9)
    aleta('ala', 'w', 120, 545, (.100, -.088, .030), (.80, .46, .10), (-.10, .10, 1), .00036, 2600, '_i', 1.0, -.7)
    def manga(U, V): th, y = 360 * U, .040 - .330 * V; k = suave(-.030, -.105, y); base = np.maximum(br(th, y), .040) * k + (np.sqrt(np.clip(.050**2 - np.maximum(y, 0)**2, 1e-6, 1)) - .011) * (1 - k); return polar(th, base + .009 + .0010 * np.sin(V * 40 + 2 * np.sin(rad(th))) * np.sin(np.pi * np.clip(V * 1.1, 0, 1)) - .008 * suave(.95, 1, V), y)
    tira('manga', manga, (25, 17), (161, 141), TEL)
    for i, y in enumerate((-.215,)): tira(f'correa{i}', lambda U, V, y=y: polar(360 * U, np.maximum(br(360 * U, y), .040) + .012 + .003 * np.sin(np.pi * V), y - .026 * V), (25, 4), (121, 13), BOR)
    import copy
    base = [p for p in T.piezas if p['grupo'] == '']                                          # cada hombro lleva su copia entera
    for p in base: q = copy.copy(p); q['nombre'] += '_i'; q['grupo'] = '_i'; T.piezas.append(q)
    for p in base: p['grupo'] = '_d'
    T.montar('Hombrera_Arquero', igual, distancia_ao=.045, cuerpo=malla_cuerpo(br, -.29, .08), px=u * 1.6); T.pintar(tinta=TINTAS); A = hueso('UpperArm_L'); T.exportar({'UpperArm_L': (A, False, '_i', None), 'UpperArm_R': (espejo(A), True, '_d', None)}, REF)

elif CUAL == 'brazal':
    T.unidad = u = .0004; an = cuerpo(N['antebrazo'], liso_=1.2); E_ = .00047; Y0 = -.006; r = lambda th, y: np.maximum(an(th, np.maximum(y, -.275)), .026) + .007 + .008 * suave(-.045, -.004, y) + .003 * suave(-.24, -.27, y)
    T.colocar('g', 8, 8, 1.84, (0, 0, 1100, 560)); T.colocar('p', 8, 1060, 1.33, (30, 0, 350, 730)); T.colocar('n', 460, 1060, 1.9, (70, 0, 490, 300))
    T.mapas['g'] = lambda c, f, h: polar(90 + (c - 550) / 550 * 180.5, r(90 + (c - 550) / 550 * 180.5, Y0 - f * E_) + h * u * .8, Y0 - f * E_); cara('g', 'g', M['g'], 3400, canto=8)
    def placa(c, f, h): y = .040 - f * .000425; x = (c - 190) * .00044; th = 90 + np.degrees(x / .066); return polar(th, r(90 + (th - 90) * .8, np.minimum(y, -.004)) + .010 + .030 * suave(-.03, .05, y) + .010 * suave(-.20, -.27, y) + .007 * np.cos(rad(np.clip((th - 90) * 1.5, -90, 90))) + h * u, y)
    T.mapas['p'] = placa; cara('p', 'p', M['p'], 3400, canto=14)
    def mano(c, f, h): x = (c - 280) * .00025; y = -.281 - f * .00034; return np.stack([.030 + .006 * suave(-.30, -.345, y) + h * u - 9.0 * x * x, x + .004, y], -1)
    T.mapas['n'] = mano; cara('n', 'n', M['n'], 1000, canto=8, grupo='_mano')
    T.montar('Guantelete_Arquero', igual, distancia_ao=.04, cuerpo=malla_cuerpo(an, -.28, .04), px=u * 1.6); T.pintar(tinta=TINTAS); A, B = hueso('Forearm_L'), hueso('hand_L'); T.exportar({**par('Forearm', A), **par('hand', B, '_mano', np.linalg.inv(B) @ A)}, REF)

elif CUAL == 'cinturon':
    T.unidad = u = .0005; cad, C0 = cuerpo(N['tronco'], liso_=1.5), N['tronco']['centro']; Y0 = 1.300; r = lambda th, y: np.maximum(cad(th, np.clip(y, 1.19, 1.30)), cad(th, np.clip(y, 1.13, 1.30))) + .022 + .10 * np.maximum(1.215 - y, 0)
    for i, v in enumerate('fb'): T.colocar(v, 8, 8 + 380 * i, 1.58, (0, 60, 1280, 296)); T.mapas[v] = lambda c, f, h, g=180 * i: polar(g + (c - 640) / 640 * 90.4, r(g + (c - 640) / 640 * 90.4, Y0 - f * u) - .003 * (g > 0) + h * u, Y0 - f * u, C0); cara(v, v, M[v], 2600, canto=8)
    T.colocar('m', 8, 770, 1.9, (0, 0, 400, 420)); T.colocar('r', 780, 770, 1.6, (10, 0, 390, 240)); T.colocar('s', 1430, 770, 1.15, (4, 0, 516, 236)); T.colocar('z', 780, 1170, 1.7, (10, 0, 490, 400)); T.colocar('j', 1640, 1170, 1.9, (4, 0, 196, 230))
    def chapa(g, x0, y0, ex, ey, sep, vuelo=0.0, plano=0.0):
        def f(c, q, h): x = (c - x0) * ex; y = y0 - q * ey; R = r(g, 1.23); th = g + np.degrees(x / (R + sep)); return polar(th, r(g + (th - g) * (1 - plano), np.clip(y, 1.17, 1.29)) + sep + vuelo * np.maximum(1.20 - y, 0) + h * u, y, C0)
        return f
    T.mapas['s'] = chapa(90, 260, 1.297, .00052, .00036, .017); T.mapas['z'] = chapa(180, 250, 1.222, .00048, .00046, .006, .34)
    for s in (False, True): cara(f's{s}', 's', M['s'], 900, canto=9, espejo=s)
    cara('z', 'z', M['z'], 1500, canto=9); T.mapas['j'] = lambda c, q, h: chapa(0, 0, 1.190, .00046, .00050, .006, .42)(200 - c + 40, q, h)
    for s in (False, True): cara(f'j{s}', 'j', M['j'], 700, canto=8, espejo=s)
    e = .00038; frente = C0[1] + float(r(0, 1.238)[0]); T.mapas['m'] = lambda c, f, h: np.stack([(c - 200) * e, -(frente + .014 + h * e * 1.1 - 2.2 * ((c - 200) * e)**2), 1.236 - (f - 172) * e], -1); cara('m', 'm', M['m'], 3000, canto=30)
    T.mapas['r'] = chapa(180, 200, 1.268, .00042, .00042, .010); cara('r', 'r', M['r'], 900, canto=14)
    T.montar('Cinturon_Arquero', igual, distancia_ao=.03, cuerpo=malla_cuerpo(cad, 1.08, 1.35, C0), px=u * 1.8); T.pintar(tinta=TINTAS); al_hueso('Torso')

elif CUAL == 'falda':                              # ------------------------------ tela (la mueve el estudio) y, en cada muslo, las escarcelas de esmalte
    T.unidad = u = .0005; B = dict(N['falda']); cad, C0 = cuerpo(B, True, 1.2), B['centro']; v2 = lambda v: 1.236 - (v - 441) * .0022
    def r(th, y, s, k=.115): b = np.maximum(1.205 - y, 0); return np.maximum(cad(th, np.maximum(y, .82)), .10) + s + k * b**1.12
    T.colocar('d', 8, 8, 1.35, (8, 0, 392, 860)); T.colocar('b', 540, 8, 1.35, (4, 0, 326, 860)); T.colocar('q', 8, 1190, .84, (0, 0, 1180, 420)); T.colocar('p', 1000, 8, 1.75, (4, 0, 556, 470)); T.colocar('t', 1000, 850, 1.75, (4, 0, 556, 480))
    T.mapas['q'] = lambda c, f, h: polar((c - 590) / 590 * 180.5, r((c - 590) / 590 * 180.5, 1.222 - f * .00072, .005, .115) + .006 * suave(.05, .25, f * .00072) * np.sin(rad((c - 590) / 590 * 180 * 9)) + h * u, 1.222 - f * .00072, C0); cara('q', 'q', M['q'] & (np.abs(np.arange(AN)[None] - 879) < 227), 1500, canto=4, grupo='_esc')      # media faldilla en cada muslo, abierta donde caen los paños
    def pano(g, cx, v0, ex, ey, sep, k):
        def f(c, q, h): y = v2(v0) + .03 - q * ey; x = (c - cx) * ex; R = r(g, y, sep, k); return polar(g + np.degrees(x / R), R + .004 * np.sin(x * 60) * suave(1.1, .7, y) + h * u, y, C0)
        return f
    T.mapas['d'] = pano(0, 200, 476, .000441, .00077, .020, .20); cara('d', 'd', M['d'], 2000, canto=4)
    T.mapas['b'] = pano(180, 8, 486, .000414, .00072, .020, .24)
    for s in (False, True): cara(f'b{s}', 'b', M['b'], 1500, canto=4, espejo=s)
    yp = lambda f, v0: 1.262 - (v0 - 412 + (f - 6) / 4.2) * .00212
    def placa(v0, sep):
        def f(c, q, h): y = yp(q, v0); x = (c - 280) / 4.2 * .00212; th = 90 - np.degrees(x / .165); return polar(th, r(90 + (th - 90) * .9, np.minimum(y, 1.21), sep, .27) + .010 * np.cos(rad(np.clip((th - 90) * 1.6, -90, 90))) + h * u, y, C0)
        return f
    T.mapas['t'] = placa(476, .026); cara('t', 't', M['t'], 2200, canto=9, grupo='_esc'); T.mapas['p'] = placa(412, .040); cara('p', 'p', M['p'], 3000, canto=11, grupo='_esc')
    T.nombres['_esc'] = 'Escarcela_Arquero'; T.montar('Falda_Arquero', igual, distancia_ao=.05, cuerpo=malla_cuerpo(cuerpo(B), .10, 1.3, C0, 40), px=u * 1.7); T.pintar(tinta=TINTAS); A, Q = hueso('Torso'), hueso('Thigh_L')
    T.exportar({'Torso': (A, False, '', np.linalg.inv(A)), **par('Thigh', Q, '_esc', np.linalg.inv(Q))}, REF)

elif CUAL == 'muslera':
    T.unidad = u = .0005; mu = cuerpo(N['muslo'], liso_=1.2); E_ = .00074; Y0 = .010; r = lambda th, y: mu(th, np.clip(y, -.54, .02)) + .0070 + .004 * suave(-.40, -.44, y)
    T.colocar('m', 8, 8, 1.84, (0, 0, 1100, 660)); an_ = lambda c: 90 - (c - 550) / 550 * 180.5; T.mapas['m'] = lambda c, f, h: polar(an_(c), r(an_(c), Y0 - f * E_) + h * u, Y0 - f * E_); cara('m', 'm', M['m'], 4200, canto=7)
    T.montar('Muslera_Arquero', igual, distancia_ao=.04, cuerpo=malla_cuerpo(mu, -.54, .05), px=u * 1.4); T.pintar(tinta=TINTAS); T.exportar(par('Thigh', hueso('Thigh_L')), REF)

elif CUAL == 'bota':
    T.unidad = u = .0005; pi = cuerpo(VIEJO['pierna']); E_ = .00053; Y0 = -.070; TOP = 94.0
    r = lambda th, y: np.maximum(pi(th, y), .043) + .008 + .014 * suave(-.42, -.52, y) + .006 * suave(-.13, -.08, y); gir = lambda c, W: (c - 230) / W * TOP
    T.colocar('f', 8, 8, 1.45, (14, 0, 446, 860)); T.colocar('b', 650, 8, 1.45, (0, 30, 460, 850)); T.colocar('e', 1330, 8, 1.50, (424, 10, 896, 652)); T.colocar('t', 1330, 990, 1.45, (414, 30, 906, 308)); T.colocar('r', 8, 1270, 1.12, (0, 0, 330, 670)); T.colocar('w', 390, 1270, 1.4, (0, 0, 330, 520))
    TEL, SUE, RIB = r4(1330, 1410, 700, 220), r4(1330, 1650, 700, 140), r4(1330, 1810, 700, 70); tela(TEL, AZUL); cuero(SUE, .6); metal(RIB)
    T.mapas['f'] = lambda c, f, h: polar(gir(c, 206), r(gir(c, 206), Y0 - f * E_) + .004 + h * u, Y0 - f * E_); T.mapas['b'] = lambda c, f, h: polar(180 - gir(c, 206), r(180 - gir(c, 206), Y0 - f * E_) - .0015 + h * u, Y0 - f * E_)
    cara('f', 'f', M['f'], 3800, canto=9); cara('b', 'b', M['b'], 2600, canto=8)
    def rodilla(c, f, h):
        x, y = (c - 165) * .00043, .074 - (f - 6) * .00034; th = np.degrees(np.arctan2(x, .062)); return polar(th * 1.05, np.maximum(pi(th, np.clip(y, -.5, .02)), .050) + .018 + .012 * np.cos(rad(np.clip(th * 1.6, -90, 90))) + .012 * suave(.0, .07, y) + .004 * suave(-.09, -.14, y) + h * u, y)
    T.mapas['r'] = rodilla; cara('r', 'r', M['r'], 2600, canto=16)
    for s, e in ((1, .00037), (-1, .00027)): aleta(f'ala{s}', 'w', 73, 321, (s * .070, -.020, -.012), (s * .22, 1, 0), (s * .16, 0, 1), e, 1400, '', 1.3)
    X0 = .1392; zz = np.array([-.10, -.06, 0, .04, .08, .12, .15, .175, .200]); an = np.array([.046, .048, .048, .050, .056, .060, .054, .036, .002]); al = np.array([.118, .128, .134, .106, .079, .066, .054, .036, .003]); S0 = -.004; fan, fal = Pch(zz, an), Pch(zz, al)
    def pie(c, f, h):
        t = np.clip((c - 660) / 226., -1.02, 1.02) * np.pi / 2; z = .012 + (f - 20) * (.186 / 620); w, a = fan(z), fal(z); k = .66; sx, cx_ = np.sign(np.sin(t)) * np.abs(np.sin(t))**k, np.abs(np.cos(t))**k
        n = h * .00042 * suave(.198, .183, z); return np.stack([X0 + (w + n) * sx - .004 * suave(.05, .20, z), -(z + n * .25), S0 + (a - S0 + n) * cx_], -1)
    T.mapas['e'] = pie; cara('e', 'e', M['e'], 3200, canto=8, grupo='_pie')
    def talon(c, f, h): t = np.pi + (c - 660) / 236 * 2.35; y = S0 + (300 - f) * .00047; rr = .056 + .006 * suave(.05, 0, y) + h * .00042; return np.stack([X0 + rr * np.sin(t) * 1.02, -(-.022 + rr * 1.22 * np.cos(t)), y], -1)
    T.mapas['t'] = talon; cara('t', 't', M['t'], 1300, canto=7, grupo='_pie')
    def suela(U, V): z = -.082 + .281 * U; w = np.where(z < 0, .055 * np.sqrt(np.clip(1 - (np.minimum(z, 0) / -.084)**2, 0, 1)), fan(np.maximum(z, 0)) + .005); return np.stack([X0 + (2 * V - 1) * w - .004 * suave(.05, .20, z), -z, S0 - .004 * np.sin(np.pi * V)**.3], -1)
    tira('suela', suela, (25, 5), (101, 21), SUE, '_pie'); tira('tobillo', lambda U, V: polar(360 * U, .043 + .012 * V, .190 - .120 * V, (X0, -.016)), (29, 4), (161, 41), TEL, '_pie')
    A = reposo([.9992, .04, 0], [-.04, .9984, .04], [.0016, -.04, .9992], [.117, .6031, 0]); K = reposo([.9992, .04, 0], [-.04, .9992, 0], [0, 0, 1], [.1378, .0817, -.0209])
    for p in T.piezas:
        if p.get('grupo') != '_pie':
            for k in ('lo', 'hi'): q = p[k]; p[k] = (q[0] @ A[:3, :3].T + A[:3, 3], q[1], q[2])
    a, b = malla_cuerpo(pi, -.52, .1); T.montar('Bota_Arquero', igual, distancia_ao=.04, cuerpo=(a @ A[:3, :3].T + A[:3, 3], b), px=u * 1.7); T.pintar(tinta=TINTAS)
    T.exportar({**par('Shin', A, '', np.linalg.inv(A)), **par('Ankle', K, '_pie', np.linalg.inv(K))}, REFV)

elif CUAL == 'tiara':                              # ------------------------------ dos hilos de oro que se cruzan alrededor de la cabeza y la joya de la frente
    T.unidad = u = .00022; cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']; T.colocar('m', 8, 8, 2.4, (10, 0, 410, 220)); MET = r4(8, 600, 1900, 120); metal(MET)
    alto = lambda th: 1.938 + .010 * (1 - np.cos(rad(th))) / 2; w = np.linspace(0, 360, 145)
    for i, (f, a) in enumerate(((0, .0034), (180, .0034), (90, .0020))):
        y = alto(w) + .0065 * np.sin(rad(w * 7 + f)); q = cab(w, 1.935) + .0105 + .0055 * suave(15, 60, np.minimum(w, 360 - w)) + .003 * np.cos(rad(w * 7 + f)); tira(f'hilo{i}', cordon(polar(w, q, y, C0), a), (145, 7), (433, 17), MET)
    e = .00022; fr = float(cab(0, 1.935)[0]); T.mapas['m'] = lambda c, f, h: polar(np.degrees((c - 210) * e / fr), fr + .012 + h * e * 1.4 - 1.5 * ((c - 210) * e)**2, 1.940 - (f - 112) * e, C0); cara('m', 'm', M['m'], 1600, canto=14)
    T.montar('Tiara_Arquero', igual, distancia_ao=.02, cuerpo=malla_cuerpo(cab, 1.89, 2.02, C0), px=u * 2.5); T.pintar(tinta=TINTAS); A = hueso('Head'); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})

elif CUAL == 'arco':                               # ------------------------------ ejes del puño: y hacia arriba, z hacia donde se dispara. Tres mallas: el estudio dobla las palas
    ES = .0017; e = ES / 4; T.unidad = u = e; T.colocar('a', 8, 8, 1.50, (0, 0, 740, 1330)); CUE, MET, GEM = r4(1200, 8, 800, 420), r4(1200, 450, 800, 300), r4(1200, 780, 300, 300); metal(MET); x, y, w, hh = GEM; T.pegar(x, y, np.ones((hh, w, 3)) * [.1, .3, .8], gema=np.ones((hh, w)))
    def trenza(d, m): d.cuero_(m, 0, 1, 0, 1.0, 0); b = np.maximum(np.abs(((d.C / d.AN * 5 + d.F / d.AL * 4) % 1) - .5), np.abs(((d.C / d.AN * 5 - d.F / d.AL * 4) % 1) - .5)) * 2; d.h += 5 * (1 - b**3); d.col *= (.45 + .75 * (1 - b**4))[..., None]
    rect_de(CUE, trenza)
    for g, sg in (('_up', 1), ('_lo', -1)):
        for s in (1, -1):
            T.mapas['a'] = lambda c, f, h, s=s, sg=sg: np.stack([s * h * e * 1.5, (30 + c / 4 - 108) * ES, sg * (499.5 - 112 - f / 4) * ES], -1)
            cara(f'pala{g}{s}', 'a', M['a'], 6500, canto=-.1, grupo=g)
    eje = lambda z: (0, .006 - .9 * z * z, z)
    tira('puno', cordon([eje(z) for z in np.linspace(-.070, .070, 11)], [.0165, .0172, .0180, .0186, .0190, .0190, .0190, .0186, .0180, .0172, .0165]), (11, 15), (121, 65), CUE)
    for s in (1, -1): tira(f'collar{s}', cordon([eje(s * z) for z in (.066, .070, .076, .082, .096, .108, .120, .126)], [.017, .0235, .0245, .020, .0185, .019, .021, .012]), (8, 17), (61, 65), MET)
    T.nombres.update({'': 'Arco_Centro', '_up': 'Arco_Arriba', '_lo': 'Arco_Abajo'}); A = N['agarre']['espada']; mano, loc = C4 @ np.array(A['mano']) @ C4.T, C4 @ np.array(A['local']) @ C4.T
    huesos = {'ArcoCentro': '', 'ArcoArriba': '_up', 'ArcoAbajo': '_lo'}; T.padres.update({n: ('hand_L' + g, espejo(mano)) for n, g in huesos.items()})
    T.montar('Arco', igual, distancia_ao=.03, px=u); T.pintar(tinta=TINTAS); T.exportar({n: (espejo(loc), False, g, None) for n, g in huesos.items()})

elif CUAL == 'carcaj':                             # ------------------------------ a la espalda, con la boca hacia el hombro derecho
    T.unidad = u = .00046; tr, C0 = cuerpo(N['tronco'], liso_=1.4), N['tronco']['centro']; T.colocar('v', 8, 8, 1.42, (4, 0, 396, 1360)); T.colocar('p', 600, 8, 1.8, (0, 0, 160, 330)); CUE, MET, MAD = r4(900, 8, 600, 900), r4(900, 930, 600, 120), r4(900, 1080, 600, 80); cuero(CUE, .8); metal(MET); cuero(MAD, 1.2)
    inc = rad(24); A_, B_ = np.array([np.cos(inc), 0, np.sin(inc)]), np.array([-np.sin(inc), 0, np.cos(inc)]); A_, B_ = -A_ * [1, 1, -1], B_; A_ = np.array([-np.cos(inc), 0, -np.sin(inc)]); P0 = np.array([-.012, .200, 1.46]); NN = np.array([0, 1., 0]); e = .00046
    izq = lambda f: 14 + np.interp(f, [0, 300, 1100, 1330], [4, 48, 60, 200]); der = lambda f: 14 + np.interp(f, [0, 150, 1100, 1330], [352, 352, 272, 264])
    def tubo(c, f, h, fondo):
        a, b = izq(f), der(f); m, w = (a + b) / 2, (b - a) / 2; k = np.clip((c - m) / np.maximum(w, 1), -1, 1); return P0 + A_ * ((c - 180) * e)[..., None] + B_ * ((680 - f) * e)[..., None] + NN * (fondo * np.sqrt(np.clip(1 - k * k, 0, 1)) + np.sign(fondo) * h * u)[..., None]
    T.mapas['v'] = lambda c, f, h: tubo(c, f, h, .048); cara('v', 'v', M['v'], 5200, canto=10)
    def detras(U, V): f = 170 + 1090 * V; a, b = izq(f) + 6, der(f) - 6; c = a + (b - a) * U; return tubo(c, f, np.zeros_like(c), -.030)
    tira('detras', detras, (13, 13), (61, 81), CUE)
    tira('fondo', lambda U, V: tubo(izq(1180) + 6 + (der(1180) - izq(1180) - 12) * U, np.full_like(U, 1180.), 0 * U, .046) * (1 - V[..., None]) + tubo(izq(1180) + 6 + (der(1180) - izq(1180) - 12) * U, np.full_like(U, 1180.), 0 * U, -.028) * V[..., None], (9, 3), (31, 9), CUE)
    for i, (x, y, z, l, t) in enumerate(((110, 430, .012, 520, 4), (180, 430, -.006, 560, 0), (240, 430, .014, 500, -4), (150, 430, -.012, 470, 2), (215, 430, .002, 540, -2))):      # flechas
        d = A_ * np.sin(rad(-t)) + B_ * np.cos(rad(t)); b = P0 + A_ * (x - 180) * e + B_ * (680 - y) * e + NN * z; L = l * e; tira(f'asta{i}', cordon([b, b + d * L * .5, b + d * L], .0040), (4, 7), (13, 17), MAD); g = rad(35 * i + 10); lado = A_ * np.cos(g) + NN * np.sin(g)
        for j, w in enumerate((lado, np.cross(d, lado))): aleta(f'pluma{i}{j}', 'p', 80, 326, b + d * (L - .118), w, d, .00036, 90, '', .5)
    T.montar('Carcaj_Arquero', igual, distancia_ao=.04, cuerpo=malla_cuerpo(tr, 1.08, 1.74, C0), px=u * 1.8); T.pintar(tinta=TINTAS); al_hueso('Torso')
