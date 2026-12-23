#!/usr/bin/env python3
"""★ Halcón Dorado (explorador): coraza con águila y correas cruzadas, hombreras desiguales (acero con ala y cuero repujado), brazales, fajín con cinto del león, paños grana y crema, calzas, grebas, arco alado y carcaj.

Los dibujos están en laminas_halcon.py (sacados de referencias/halcon); aquí se enrollan sobre el cuerpo, se hornean y se cuelgan de
los huesos. Se trabaja en metros y en ejes de Blender (x a la izquierda del personaje, -y delante, z arriba).

Uso: python tools/blender/crear_conjunto_halcon.py peto|hombrera|brazal|cinturon|falda|muslera|bota|arco|carcaj salida.glb [--rapido]
"""
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dibujo import ORO
from enrollar import C4, N, REF, REFV, VIEJO, cordon, cuerpo, espejo, hueso, malla_cuerpo, par, polar, rad, reposo
from hoja_placas import Taller, suave
from laminas_orco import Hierro
from temas import elegir

L = elegir('laminas_halcon'); SUF = L.SUF; CREMA, NOCHE, TODAS, colcha = L.CREMA, L.NOCHE, L.TODAS, L.colcha

CUAL = [a for a in sys.argv[1:] if a in TODAS][0]
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
D, M = TODAS[CUAL]()
if CUAL == 'peto': d_, m_ = TODAS['gola'](); D.update(d_); M.update(m_)
AL, AN = max(d.AL for d in D.values()), max(d.AN for d in D.values())
crece = lambda A: np.pad(A, [(0, AL - A.shape[0]), (0, AN - A.shape[1])] + [(0, 0)] * (A.ndim - 2), mode='edge' if A.dtype != bool else 'constant')
VISTAS, H = {}, {}
for k, d in D.items():
    v = d.V(); v['al'] = v['al'].astype(bool) & M[k]; VISTAS[k] = {c: (crece(q) if isinstance(q, np.ndarray) and q.ndim >= 2 else q) for c, q in v.items()}; H[k] = crece(d.h); M[k] = crece(np.asarray(M[k], bool))
T = Taller('', {k: (v, 0) for k, v in VISTAS.items()}, 0, SALIDA, '--rapido' in sys.argv)
T.puentes = True; T.METAL = .30
T.ACERO_R = [(0, '#08090b'), (.35, '#151719'), (.62, '#2c2e32'), (.84, '#54575c'), (1, '#9b9ea4')]                      # acero claro y usado
T.PLATA_R = [(0, '#0a0b0e'), (.35, '#191b1f'), (.62, '#33363a'), (.84, '#5d6066'), (1, '#a2a5aa')]
T.ORO_R = [(0, '#1f1105'), (.3, '#4e3210'), (.58, '#855f22'), (.8, '#b88c3e'), (.94, '#e2bb6c'), (1, '#f8e2a4')]
T.CUERO_R = [(0, '#020101'), (.35, '#070302'), (.65, '#100704'), (.88, '#1d0f09'), (1, '#352015')]
ROJA = [(0, '#100103'), (.5, '#4a030a'), (.85, '#8e0a18'), (1, '#d84a48')]; AZULADA = [(0, '#00020c'), (.5, '#010a2c'), (.85, '#03164a'), (1, '#143f8c')]
T.GEMA_R = ROJA if CUAL == 'brazal' else AZULADA
L.rampas(T)
r4 = lambda *q: tuple(int(v * T.ESC) for v in q)
igual = lambda q: q
TINTAS = (.08, .60)


def rect_de(R, dibujar):
    """Rectángulo del atlas pintado con las mismas herramientas de las láminas."""
    x, y, w, h = R; d = Hierro(w, h, 90); dibujar(d, np.ones((h, w))); c = {k: d.V()[k] * 1.0 for k in ('oro', 'cuero', 'tela', 'malla', 'gema')}; T.pegar(x, y, d.col, **c); T.ALTURA[y:y + h, x:x + w] = d.h * .8


def cuero(R, tono=1.5): rect_de(R, lambda d, m: d.cuero_(m, 0, 1, 0, tono, 0))
def tela(R, col): rect_de(R, lambda d, m: d.pano(m, col, 0, 1, 0))
def metal(R): rect_de(R, lambda d, m: d.placa(m, 0, 1, 0, 'oro', ORO * .92))


def cara(nombre, v, m, tris, h=None, uv=None, grupo='', **k):
    T.anadir(nombre, lambda p: T.lamina(v, m, H[v] if h is None else h, uv or T.uv(v), p, **k), tris); T.piezas[-1]['grupo'] = grupo


def tira(nombre, f, lo, hi, R, grupo=''): T.anadir_tira(nombre, f, lo, hi, R); T.piezas[-1]['grupo'] = grupo


def aleta(nombre, v, c0, f0, p, A, B, e, tris, grupo='', grueso=1.0, comba=0.0):
    """Dibujo suelto (ala) clavado en el punto p: las columnas siguen A, las filas -B; se ve igual por los dos lados. comba: cuánto se curva hacia fuera."""
    p, A, B = (np.asarray(q, float) for q in (p, A, B)); A = A / np.linalg.norm(A); B = B - A * (A @ B); B /= np.linalg.norm(B); n = np.cross(A, B)
    for s in (1, -1):
        def f(c, q, h, s=s): a, b = (c - c0) * e, (f0 - q) * e; return p + A * a[..., None] + B * b[..., None] + n * (s * np.asarray(h) * e * grueso + comba * (a * a + b * b))[..., None]
        T.mapas[v] = f; T.anadir(f'{nombre}{s}', lambda q: T.lamina(v, M[v], H[v], T.uv(v), q, canto=-.1), tris); T.piezas[-1]['grupo'] = grupo


def al_hueso(n): A = hueso(n); T.exportar({n: (A, False, '', np.linalg.inv(A))}, REF if n == 'Torso' else None)


if CUAL == 'peto':
    T.unidad = u = .0005; tr, C0 = cuerpo(N['tronco'], liso_=1.4), N['tronco']['centro']; Y0 = 1.712
    liso = lambda th, y: sum(tr(np.asarray(th) + g, np.minimum(np.asarray(y) + d, 1.70)) * w for g, w in ((-4, .25), (0, .5), (4, .25)) for d in (-.012, -.007, -.0025, .0025, .007, .012)) / 6      # el cuerpo está medido cada centímetro: sin esto el acero sale a bandas
    r = lambda th, y: np.minimum(liso(th, y), .186) + .008 + .004 * suave(1.30, 1.22, y) + .007 * suave(1.55, 1.64, y); ang = lambda c: (c - 480) / 4.9
    T.colocar('f', 8, 8, 1.03, (6, 0, 954, 1010)); T.colocar('b', 1010, 8, 1.03, (6, 0, 954, 1010)); T.colocar('g', 8, 1100, 1.80, (0, 0, 1100, 460)); TEL = r4(8, 1950, 900, 90); tela(TEL, NOCHE)
    T.mapas['f'] = lambda c, f, h: polar(ang(c), r(ang(c), Y0 - f * u) + h * u, Y0 - f * u, C0); T.mapas['b'] = lambda c, f, h: polar(180 + ang(c), r(180 + ang(c), Y0 - f * u) - .0025 * suave(82, 90, np.abs(ang(c))) + h * u, Y0 - f * u, C0)
    cara('f', 'f', M['f'], 8200, canto=6); cara('b', 'b', M['b'], 6000, canto=6)
    s_ = np.array([0, .34, .52, .76, 1]); PF = np.array([[.083, 1.762], [.089, 1.736], [.114, 1.724], [.150, 1.696], [.176, 1.655]]); PL = np.array([[.080, 1.774], [.088, 1.750], [.114, 1.744], [.146, 1.730], [.184, 1.700]]); PB = np.array([[.080, 1.774], [.086, 1.750], [.112, 1.740], [.148, 1.718], [.178, 1.674]])      # (radio, altura) de arriba abajo: delante, al lado y detrás
    F_, L_, B_ = (Pch(s_, q) for q in (PF, PL, PB))
    def gola(c, f, h):
        th = (c - 550) / 550 * 180.8; w = np.cos(rad(th)); a, b = np.clip(w, 0, 1)**1.6, np.clip(-w, 0, 1)**1.6; l = 1 - a - b; s = np.clip(f / 460., 0, 1); q = lambda s: F_(s) * a[..., None] + B_(s) * b[..., None] + L_(s) * l[..., None]
        P, d = q(s), q(np.clip(s + .02, 0, 1)) - q(np.clip(s - .02, 0, 1)); d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9); k = h * u; return polar(th, P[..., 0] - d[..., 1] * k, P[..., 1] + d[..., 0] * k, (0, .004))
    T.mapas['g'] = gola; cara('g', 'g', M['g'], 5400, canto=6)
    tira('forro', lambda U, V: polar(360 * U, r(360 * U, 1.70 - .20 * V) - .008, 1.70 - .20 * V, C0), (41, 6), (161, 31), TEL)
    T.montar('Peto_Halcon', igual, distancia_ao=.05, cuerpo=malla_cuerpo(tr, 1.08, 1.74, C0), px=u * 1.7); T.pintar(tinta=TINTAS); al_hueso('Torso')


elif CUAL == 'hombrera':                           # ------------------------------ izquierda («_i») de acero con ala; derecha («_d») de cuero; láminas y manga, iguales
    T.unidad = u = .00042; br = cuerpo(N['brazo'], liso_=1.2); S_ = [0, .035, .075, .12, .165, .21, .235, .26, .36]
    perf = lambda s: (Pch(S_, [.030, .064, .094, .115, .124, .126, .123, .121, .119])(s), Pch(S_, [.112, .100, .074, .035, -.010, -.055, -.080, -.105, -.205])(s))
    def chapa(s0, vuelo, cx, gx, e):
        def f(c, q, h):
            th = 90 + (c - cx) / gx; s = np.clip(s0 + q * e, 0, .357); a, y = perf(s); a2, y2 = perf(s + .003); dr, dy = a2 - a, y2 - y; k = np.maximum(np.hypot(dr, dy), 1e-6); n = h * u + vuelo(s, th); return polar(th, a - dy / k * n, y + dr / k * n - .004)
        return f
    T.colocar('a', 8, 8, 1.35, (0, 0, 620, 560)); T.colocar('k', 860, 8, 1.30, (0, 0, 620, 560)); T.colocar('j', 8, 780, 1.30, (0, 0, 620, 340)); T.colocar('w', 1680, 8, .56, (0, 0, 640, 760)); T.colocar('l', 830, 780, 1.45, (18, 0, 402, 300)); T.colocar('c', 8, 1236, 1.25, (0, 0, 760, 190)); T.colocar('v', 8, 1486, 1.25, (0, 0, 760, 120)); T.colocar('o', 1400, 780, 1.4, (0, 0, 240, 240)); T.colocar('r', 1400, 1130, 1.4, (0, 0, 240, 240)); TEL, BOR = r4(970, 1480, 1060, 540), r4(8, 1650, 900, 70)
    rect_de(TEL, lambda d, m: (d.pano(m, NOCHE, 0, 1, 0), [d.trazo([(d.AN * x, 0), (d.AN * x, d.AL)], 1.6, -2.4, None, NOCHE * .4, 'tela', .6) for x in (.02, .52)])); cuero(BOR, 1.7)
    T.mapas['a'] = chapa(.004, lambda s, th: .006 + .024 * suave(.15, .235, s), 310, 3.2, .00043); cara('a', 'a', M['a'], 5200, canto=12, grupo='_i')
    T.mapas['k'] = chapa(.004, lambda s, th: .005 + .018 * suave(.15, .235, s), 310, 3.2, .00043); cara('k', 'k', M['k'], 3000, canto=10, grupo='_d')
    T.mapas['j'] = chapa(.004, lambda s, th: .012 + .026 * suave(.06, .14, s), 310, 3.1, .00043); cara('j', 'j', M['j'], 2400, canto=12, grupo='_d')
    T.mapas['l'] = chapa(.200, lambda s, th: .003 + .004 * suave(.24, .33, s), 210, 2.7, .00043); cara('l', 'l', M['l'], 1700, canto=10)
    A_ = np.array([0, .22, .44, .66, .84, 1]); ar, az = Pch(A_, [0, .046, .086, .114, .126, .131]), Pch(A_, [.112, .104, .078, .038, -.008, -.052])
    def guarda(q0, k0, x0):                        # arco que protege el cuello: sigue el borde de la cúpula de delante atrás
        def g(c, q, h):
            t = (c - 380) / 372.; a = np.clip(np.abs(t), 0, 1); sg = np.where(t < 0, 1., -1.); y, z = ar(a), az(a); dy, dz = ar(np.minimum(a + .02, 1)) - ar(np.maximum(a - .02, 0)), az(np.minimum(a + .02, 1)) - az(np.maximum(a - .02, 0)); k = np.hypot(dy, dz); n = (np.where(a < .02, 0, -dz / k), np.where(a < .02, 1, dy / k)); b = (q0 - q) * k0
            return np.stack([x0 + .020 * (1 - a) + .50 * b - .5 * h * u, -sg * (y + n[0] * (.87 * b + .8 * h * u)), z + n[1] * (.87 * b + .8 * h * u)], -1)
        return g
    T.mapas['c'] = guarda(176, .00042, -.020); cara('c', 'c', M['c'], 1900, canto=12, grupo='_i')
    def banda(c, q, h): t = (c - 380) / 372.; a = np.clip(np.abs(t), 0, 1); sg = np.where(t < 0, 1., -1.); y, z = ar(a), az(a); return np.stack([-.012 + .014 * (1 - a) + (60 - q) * -.00036, -sg * y * (1.10 + h * u * 9), z * 1.02 + .017 * (1 - a) + h * u + .004], -1)
    T.mapas['v'] = banda; cara('v', 'v', M['v'], 1300, canto=12, grupo='_d')
    def broche(v, e, s, g):
        no = np.array([-.10, -s, .16]); no /= np.linalg.norm(no); xo = np.cross([0, 0, 1.], no); xo /= np.linalg.norm(xo); zo = np.cross(no, xo); Po = np.array([.012, -s * .143, -.030])
        T.mapas[v] = lambda c, q, h: Po + xo * ((c - 120) * e)[..., None] + zo * ((120 - q) * e)[..., None] + no * (h * u + .010 - 1.6 * (((c - 120) * e)**2 + ((q - 120) * e)**2))[..., None]; cara(f'{v}{s}', v, M[v], 1500, canto=22, grupo=g)
    for s in (1, -1): broche('o', .00036, s, '_i'); broche('r', .00031, s, '_d')
    for s in (1, -1): aleta(f'ala{s}', 'w', 90, 650, (.020, -s * .150, -.034), (.88, s * .34, 0), (-.04, s * .30, 1), .00037 if s > 0 else .00033, 2600, '_i', 1.0)
    def manga(U, V): th, y = 360 * U, .050 - .350 * V; k = suave(-.030, -.105, y); base = np.maximum(br(th, y), .040) * k + (np.sqrt(np.clip(.066**2 - np.maximum(y, 0)**2, 1e-6, 1)) - .016) * (1 - k); return polar(th, base + .009 + .0022 * np.sin(V * 34 + 2 * np.sin(rad(th))) * suave(.45, .7, V) - .007 * suave(.95, 1, V), y)
    tira('manga', manga, (25, 21), (161, 141), TEL); tira('correa', lambda U, V: polar(360 * U, np.maximum(br(360 * U, -.200), .040) + .013 + .003 * np.sin(np.pi * V), -.196 - .030 * V), (25, 4), (121, 13), BOR)
    import copy
    base = [p for p in T.piezas if p['grupo'] == '']                                          # cada hombro lleva su copia de lo común
    for p in base: q = copy.copy(p); q['nombre'] += '_i'; q['grupo'] = '_i'; T.piezas.append(q)
    for p in base: p['grupo'] = '_d'
    T.montar('Hombrera_Halcon', igual, distancia_ao=.045, cuerpo=malla_cuerpo(br, -.29, .08), px=u * 1.6); T.pintar(tinta=TINTAS); A = hueso('UpperArm_L'); T.exportar({'UpperArm_L': (A, False, '_i', None), 'UpperArm_R': (espejo(A), True, '_d', None)}, REF)

elif CUAL == 'brazal':
    T.unidad = u = .0004; an = cuerpo(N['antebrazo'], liso_=1.2); E_ = .00047; Y0 = -.006; r = lambda th, y: np.maximum(an(th, np.maximum(y, -.275)), .026) + .007 + .008 * suave(-.045, -.004, y) + .003 * suave(-.24, -.27, y)
    T.colocar('g', 8, 8, 1.84, (0, 0, 1100, 560)); T.colocar('p', 8, 1060, 1.28, (10, 0, 390, 760)); T.colocar('n', 520, 1060, 1.9, (46, 0, 354, 300))
    T.mapas['g'] = lambda c, f, h: polar(90 + (c - 550) / 550 * 180.5, r(90 + (c - 550) / 550 * 180.5, Y0 - f * E_) + h * u * .8, Y0 - f * E_); cara('g', 'g', M['g'], 3400, canto=8)
    def placa(c, f, h): y = .056 - f * .000425; x = (c - 200) * .00046; th = 90 + np.degrees(x / .064); return polar(th, r(90 + (th - 90) * .8, np.minimum(y, -.004)) + .010 + .034 * suave(-.04, .06, y) + .008 * suave(-.20, -.27, y) + .008 * np.cos(rad(np.clip((th - 90) * 1.5, -90, 90))) + h * u, y)
    T.mapas['p'] = placa; cara('p', 'p', M['p'], 4600, canto=16)
    def mano(c, f, h): x = (c - 200) * .00026; y = -.246 - f * .00030; return np.stack([.040 - .001 * suave(-.29, -.345, y) + h * u * 1.1 - 9.0 * x * x, x + .004, y], -1)
    T.mapas['n'] = mano; cara('n', 'n', M['n'], 900, canto=10, grupo='_mano')
    T.montar('Guantelete_Halcon', igual, distancia_ao=.04, cuerpo=malla_cuerpo(an, -.28, .04), px=u * 1.6); T.pintar(tinta=TINTAS); A, B = hueso('Forearm_L'), hueso('hand_L'); T.exportar({**par('Forearm', A), **par('hand', B, '_mano', np.linalg.inv(B) @ A)}, REF)

elif CUAL == 'cinturon':
    T.unidad = u = .0005; cad, C0 = cuerpo(N['tronco'], liso_=1.5), N['tronco']['centro']; r = lambda th, y: np.maximum(cad(th, np.clip(y, 1.19, 1.30)), cad(th, np.clip(y, 1.13, 1.30))) + .10 * np.maximum(1.215 - y, 0)
    vuelta = lambda y, sep: (lambda c, f, h, g=0: polar(g + (c - 640) / 640 * 90.4, r(g + (c - 640) / 640 * 90.4, y(g + (c - 640) / 640 * 90.4, f)) + sep(g + (c - 640) / 640 * 90.4) + h * u, y(g + (c - 640) / 640 * 90.4, f), C0))
    def aro(v, w, g, y, sep, tris, canto): F = vuelta(y, sep); T.mapas[v] = lambda c, f, h: F(c, f, h, g); cara(w, v, M[v], tris, canto=canto, espejo=bool(g))          # la mitad de detrás va reflejada: así casan las puntas
    T.colocar('s', 8, 8, 1.0, (0, 30, 1280, 396)); T.colocar('f', 8, 390, 1.55, (0, 28, 1280, 216)); T.colocar('b', 8, 700, 1.55, (0, 28, 1280, 216)); T.colocar('x', 8, 1010, 1.55, (0, 12, 1280, 118)); T.colocar('y', 8, 1190, 1.55, (0, 12, 1280, 118)); T.colocar('m', 8, 1380, 1.35, (0, 0, 480, 480))
    baja = lambda th, s: s * np.sin(rad(th))                                                                    # correas que se cruzan delante y detrás
    for g in (0, 180):
        aro('s', f'fajin{g}', g, lambda th, f: 1.330 - f * .00042 + .003 * np.cos(rad(th * 4)), lambda th: .010, 2600, 4)
        aro('fb'[g > 0], f'cinto{g}', g, lambda th, f: 1.297 - f * .0005, lambda th: .024 - .002 * (g > 0), 2600, 9)
        for v, s in (('x', 1 if g == 0 else -1), ('y', -1 if g == 0 else 1)): aro(v, f'correa{v}{g}', g, lambda th, f, s=s: 1.176 - .050 * baja(th, -s) - (f - 65) * .00036, lambda th, v=v, s=s: .026 + .023 * np.clip(baja(th, -s), -.8, 1) + .004 * (v == 'x'), 1300, 8)
    e = .000275; frente = C0[1] + float(r(0, 1.238)[0]) + .026; T.mapas['m'] = lambda c, f, h: np.stack([(c - 240) * e, -(frente + .012 + h * e * 1.1 - 1.4 * ((c - 240) * e)**2), 1.226 - (f - 240) * e], -1); cara('m', 'm', M['m'], 5200, canto=34)
    T.montar('Cinturon_Halcon', igual, distancia_ao=.03, cuerpo=malla_cuerpo(cad, 1.08, 1.35, C0), px=u * 1.8); T.pintar(tinta=TINTAS); al_hueso('Torso')

elif CUAL == 'falda':                              # ------------------------------ tela (la mueve el estudio) y, en cada muslo, la chapa de la cadera
    T.unidad = u = .0005; B = dict(N['falda']); cad, C0 = cuerpo(B, True, 1.2), B['centro']
    def r(th, y, s, k=.07): b = np.maximum(1.205 - y, 0); return np.maximum(cad(th, np.maximum(y, .82)), .10) + s + k * b**1.12
    T.colocar('b', 8, 8, 1.45, (0, 0, 556, 900)); T.colocar('d', 840, 8, 1.5, (4, 0, 326, 720)); T.colocar('h', 1340, 8, 1.6, (4, 0, 296, 520)); T.colocar('p', 840, 1110, 1.7, (20, 0, 580, 414))
    def pano(g, x0, ex, ey, sep, k, onda=.004, ciñe=0.0):                                   # ciñe: cuánto se estrecha arriba, para no pasar por debajo de la chapa del muslo
        def f(c, q, h): y = 1.200 - q * ey; x = (c - 8) * ex * (1 - ciñe * suave(.90, 1.09, y)) + x0; R = r(g + np.degrees(x / .22), y, sep , k); return polar(g + np.degrees(x / R), R + onda * np.sin(x * 55) * suave(1.1, .7, y) + h * u, y, C0)
        return f
    for s in (False, True):
        T.mapas['b'] = pano(180, .003, .00062, .00077, .018, .20, .006, .26); cara(f'b{s}', 'b', M['b'], 2600, canto=4, espejo=s)
        T.mapas['h'] = pano(0, .108, .00046, .00068, .010, .14, .004, .36); cara(f'h{s}', 'h', M['h'], 1200, canto=4, espejo=s)
        T.mapas['d'] = pano(0, .006, .00040, .00069, .022, .15); cara(f'd{s}', 'd', M['d'], 1900, canto=4, espejo=s)
    def placa(c, q, h): y = 1.174 - (q - 4) * .00050; x = (c - 300) * .00043; th = 87 - np.degrees(x / .165); return polar(th, r(87 + (th - 87) * .9, np.minimum(y, 1.21), .042, .16) + .010 * np.cos(rad(np.clip((th - 87) * 1.6, -90, 90))) + h * u, y, C0)
    T.mapas['p'] = placa; cara('p', 'p', M['p'], 2600, canto=11, grupo='_esc')
    T.nombres['_esc'] = 'Escarcela_Halcon'; T.montar('Falda_Halcon', igual, distancia_ao=.05, cuerpo=malla_cuerpo(cuerpo(B), .10, 1.3, C0, 40), px=u * 1.7); T.pintar(tinta=TINTAS); A, Q = hueso('Torso'), hueso('Thigh_L')
    T.exportar({'Torso': (A, False, '', np.linalg.inv(A)), **par('Thigh', Q, '_esc', np.linalg.inv(Q))}, REF)

elif CUAL == 'muslera':
    T.unidad = u = .0005; mu = cuerpo(N['muslo'], liso_=1.2); E_ = .00074; Y0 = .010; r = lambda th, y: mu(th, np.clip(y, -.54, .02)) + .0070 + .004 * suave(-.40, -.44, y)
    T.colocar('m', 8, 8, 1.84, (0, 0, 1100, 660)); an_ = lambda c: 90 - (c - 550) / 550 * 180.5; T.mapas['m'] = lambda c, f, h: polar(an_(c), r(an_(c), Y0 - f * E_) + h * u, Y0 - f * E_); cara('m', 'm', M['m'], 4400, canto=7)
    T.montar('Muslera_Halcon', igual, distancia_ao=.04, cuerpo=malla_cuerpo(mu, -.54, .05), px=u * 1.4); T.pintar(tinta=TINTAS); T.exportar(par('Thigh', hueso('Thigh_L')), REF)

elif CUAL == 'bota':
    T.unidad = u = .0005; pi = cuerpo(VIEJO['pierna']); E_ = .00053; Y0 = -.070; TOP = 94.0
    r = lambda th, y: np.maximum(pi(th, y), .043) + .008 + .014 * suave(-.42, -.52, y) + .006 * suave(-.13, -.08, y); gir = lambda c, W: (c - 230) / W * TOP
    T.colocar('f', 8, 8, 1.45, (14, 0, 446, 860)); T.colocar('b', 650, 8, 1.45, (0, 20, 460, 860)); T.colocar('e', 1330, 8, 1.50, (424, 10, 896, 652)); T.colocar('t', 1330, 990, 1.45, (414, 30, 906, 308)); T.colocar('r', 8, 1270, 1.35, (22, 0, 378, 480)); T.colocar('v', 540, 1270, 1.5, (20, 0, 380, 414))
    TEL, SUE = r4(1330, 1410, 700, 220), r4(1330, 1650, 700, 140); cuero(TEL, 1.3); cuero(SUE, .6)
    T.mapas['f'] = lambda c, f, h: polar(gir(c, 206), r(gir(c, 206), Y0 - f * E_) + .005 + .005 * suave(-.40, -.50, Y0 - f * E_) * suave(25, 50, np.abs(gir(c, 206))) + h * u, Y0 - f * E_); T.mapas['b'] = lambda c, f, h: polar(180 - gir(c, 206), r(180 - gir(c, 206), Y0 - f * E_) - .0015 - .010 * suave(-.445, -.49, Y0 - f * E_) + h * u, Y0 - f * E_)
    cara('f', 'f', M['f'], 3800, canto=9); cara('b', 'b', M['b'], 2800, canto=8)
    def rodilla(c, f, h):
        x, y = (c - 200) * .00044, .104 - (f - 6) * .00038; th = np.degrees(np.arctan2(x, .062)); return polar(th * 1.05, np.maximum(pi(th, np.clip(y, -.5, .02)), .050) + .018 + .012 * np.cos(rad(np.clip(th * 1.6, -90, 90))) + .020 * suave(.01, .10, y) + .004 * suave(-.09, -.14, y) + h * u, y)
    T.mapas['r'] = rodilla; cara('r', 'r', M['r'], 4200, canto=14)
    def pico(c, f, h): x, y = (c - 200) * .00042, -.040 - (f - 6) * .00040; th = np.degrees(np.arctan2(x, .060)); return polar(th * 1.05, np.maximum(pi(th, y), .050) + .017 + .007 * np.cos(rad(np.clip(th * 1.6, -90, 90))) + .010 * suave(-.10, -.04, y) + h * u, y)
    T.mapas['v'] = pico; cara('v', 'v', M['v'], 2200, canto=12)
    X0 = .1392; zz = np.array([-.10, -.06, 0, .04, .08, .12, .15, .175, .200]); an = np.array([.046, .048, .050, .054, .060, .062, .054, .034, .002]); al = np.array([.118, .128, .134, .106, .079, .066, .054, .036, .003]); S0 = -.004; fan, fal = Pch(zz, an), Pch(zz, al)
    def pie(c, f, h):
        t = np.clip((c - 660) / 226., -1.02, 1.02) * np.pi / 2; z = .012 + (f - 20) * (.186 / 620); w, a = fan(z), fal(z); k = .66; sx, cx_ = np.sign(np.sin(t)) * np.abs(np.sin(t))**k, np.abs(np.cos(t))**k
        n = h * .00042 * suave(.198, .183, z); return np.stack([X0 + (w + n) * sx - .004 * suave(.05, .20, z), -(z + n * .25), S0 + (a - S0 + n) * cx_], -1)
    T.mapas['e'] = pie; cara('e', 'e', M['e'], 3200, canto=8, grupo='_pie')
    def talon(c, f, h): t = np.pi + (c - 660) / 236 * 2.35; y = S0 + (300 - f) * .00047; rr = .056 + .006 * suave(.05, 0, y) + h * .00042; return np.stack([X0 + rr * np.sin(t) * 1.02, -(-.022 + rr * 1.22 * np.cos(t)), y], -1)
    T.mapas['t'] = talon; cara('t', 't', M['t'], 1300, canto=7, grupo='_pie')
    def suela(U, V): z = -.082 + .281 * U; w = np.where(z < 0, .055 * np.sqrt(np.clip(1 - (np.minimum(z, 0) / -.084)**2, 0, 1)), fan(np.maximum(z, 0)) + .005); return np.stack([X0 + (2 * V - 1) * w - .004 * suave(.05, .20, z), -z, S0 - .004 * np.sin(np.pi * V)**.3], -1)
    tira('suela', suela, (25, 5), (101, 21), SUE, '_pie'); tira('tobillo', lambda U, V: polar(360 * U, .033 + .022 * V**.6, .172 - .102 * V, (X0, -.016)), (29, 4), (161, 41), TEL, '_pie')
    A = reposo([.9992, .04, 0], [-.04, .9984, .04], [.0016, -.04, .9992], [.117, .6031, 0]); K = reposo([.9992, .04, 0], [-.04, .9992, 0], [0, 0, 1], [.1378, .0817, -.0209])
    for p in T.piezas:
        if p.get('grupo') != '_pie':
            for k in ('lo', 'hi'): q = p[k]; p[k] = (q[0] @ A[:3, :3].T + A[:3, 3], q[1], q[2])
    a, b = malla_cuerpo(pi, -.52, .1); T.montar('Bota_Halcon', igual, distancia_ao=.04, cuerpo=(a @ A[:3, :3].T + A[:3, 3], b), px=u * 1.7); T.pintar(tinta=TINTAS)
    T.exportar({**par('Shin', A, '', np.linalg.inv(A)), **par('Ankle', K, '_pie', np.linalg.inv(K))}, REFV)

elif CUAL == 'arco':                               # ------------------------------ ejes del puño: y hacia arriba, z hacia donde se dispara. Tres mallas: el estudio dobla las palas
    ES = .00084; e = ES / 1.62; T.unidad = u = e; T.colocar('a', 8, 8, 1.50, (0, 0, 520, 1330)); CUE, MET, GEM = r4(1200, 8, 800, 420), r4(1200, 450, 800, 300), r4(1200, 780, 300, 300); metal(MET); x, y, w, hh = GEM; T.pegar(x, y, np.ones((hh, w, 3)) * [.1, .3, .8], gema=np.ones((hh, w)))
    def trenza(d, m):
        d.pano(m, NOCHE * np.array([1.2, 1.7, 3.4]), 0, 1, 0); z = np.minimum(np.abs(((d.C / d.AN * 5 + d.F / d.AL * 4) % 1) - .5), np.abs(((d.C / d.AN * 5 - d.F / d.AL * 4) % 1) - .5)); d._capa(suave(.045, .03, z), ORO * .85, oro=1.0); b = np.maximum(np.abs(((d.C / d.AN * 5 + d.F / d.AL * 4) % 1) - .5), np.abs(((d.C / d.AN * 5 - d.F / d.AL * 4) % 1) - .5)) * 2; d.h += 5 * (1 - b**3); d.col *= (.45 + .75 * (1 - b**4))[..., None]
    rect_de(CUE, trenza)
    for g, sg in (('_up', 1), ('_lo', -1)):
        for s in (1, -1):
            T.mapas['a'] = lambda c, f, h, s=s, sg=sg: np.stack([s * h * e * 1.5, (192 - c / 1.62) * ES, sg * (820 - f / 1.62) * ES], -1)
            cara(f'pala{g}{s}', 'a', M['a'], 7500, canto=-.1, grupo=g)
    eje = lambda z: (0, .006 - .9 * z * z, z)
    tira('puno', cordon([eje(z) for z in np.linspace(-.070, .070, 11)], [.0165, .0172, .0180, .0186, .0190, .0190, .0190, .0186, .0180, .0172, .0165]), (11, 15), (121, 65), CUE)
    for s in (1, -1): tira(f'collar{s}', cordon([eje(s * z) for z in (.066, .070, .076, .082, .096, .108, .120, .126)], [.017, .0235, .0245, .020, .0185, .019, .021, .012]), (8, 17), (61, 65), MET)
    T.nombres.update({'': 'Arco_Centro', '_up': 'Arco_Arriba', '_lo': 'Arco_Abajo'}); A = N['agarre']['espada']; mano, loc = C4 @ np.array(A['mano']) @ C4.T, C4 @ np.array(A['local']) @ C4.T
    huesos = {'ArcoCentro': '', 'ArcoArriba': '_up', 'ArcoAbajo': '_lo'}; T.padres.update({n: ('hand_L' + g, espejo(mano)) for n, g in huesos.items()})
    T.montar('Arco', igual, distancia_ao=.03, px=u); T.pintar(tinta=TINTAS); T.exportar({n: (espejo(loc), False, g, None) for n, g in huesos.items()})

elif CUAL == 'carcaj':                             # ------------------------------ a la espalda, con la boca hacia el hombro derecho
    T.unidad = u = .00046; tr, C0 = cuerpo(N['tronco'], liso_=1.4), N['tronco']['centro']; T.colocar('v', 8, 8, 1.42, (4, 0, 396, 1360)); T.colocar('p', 600, 8, 1.8, (0, 0, 160, 330)); CUE, MET, MAD = r4(900, 8, 600, 900), r4(900, 930, 600, 120), r4(900, 1080, 600, 80); cuero(CUE, 1.25); metal(MET); cuero(MAD, 1.2)
    inc = rad(24); A_, B_ = np.array([np.cos(inc), 0, np.sin(inc)]), np.array([-np.sin(inc), 0, np.cos(inc)]); A_, B_ = -A_ * [1, 1, -1], B_; A_ = np.array([-np.cos(inc), 0, -np.sin(inc)]); P0 = np.array([-.012, .200, 1.46]); NN = np.array([0, 1., 0]); e = .00046
    izq = lambda f: 14 + np.interp(f, [10, 535, 991, 1337], [2, 37, 44, 37]); der = lambda f: 14 + np.interp(f, [0, 154, 421, 763, 1337], [364, 364, 339, 322, 311])
    def tubo(c, f, h, fondo):
        a, b = izq(f), der(f); m, w = (a + b) / 2, (b - a) / 2; k = np.clip((c - m) / np.maximum(w, 1), -1, 1); return P0 + A_ * ((c - 180) * e)[..., None] + B_ * ((680 - f) * e)[..., None] + NN * (fondo * np.sqrt(np.clip(1 - k * k, 0, 1)) + np.sign(fondo) * h * u)[..., None]
    T.mapas['v'] = lambda c, f, h: tubo(c, f, h, .048); cara('v', 'v', M['v'], 5200, canto=10)
    alto, bajo = lambda c: np.interp(c, [16, 93, 186, 278, 378], [10, 45, 113, 147, 154]), lambda c: np.interp(c, [51, 128, 232, 325], [1196, 1258, 1313, 1328])
    def detras(U, V): c0 = 26 + (330 - 26) * U; f = alto(c0) + 8 + (bajo(c0) - alto(c0) - 14) * V; a, b = izq(f) + 6, der(f) - 6; c = a + (b - a) * U; return tubo(c, f, np.zeros_like(c), -.030)
    tira('detras', detras, (13, 13), (61, 81), CUE)
    def fondo(U, V): c0 = 58 + (318 - 58) * U; f = bajo(c0) - 12; a, b = izq(f) + 6, der(f) - 6; c = a + (b - a) * U; return tubo(c, f, 0 * U, .046) * (1 - V[..., None]) + tubo(c, f, 0 * U, -.029) * V[..., None]
    tira('fondo', fondo, (13, 3), (31, 9), CUE)
    for i, (x, y, z, l, t) in enumerate(((110, 430, .012, 520, 4), (180, 430, -.006, 560, 0), (240, 430, .014, 500, -4), (150, 430, -.012, 470, 2), (215, 430, .002, 540, -2))):      # flechas
        d = A_ * np.sin(rad(-t)) + B_ * np.cos(rad(t)); b = P0 + A_ * (x - 180) * e + B_ * (680 - y) * e + NN * z; L = l * e; tira(f'asta{i}', cordon([b, b + d * L * .5, b + d * L], .0040), (4, 7), (13, 17), MAD); g = rad(35 * i + 10); lado = A_ * np.cos(g) + NN * np.sin(g)
        for j, w in enumerate((lado, np.cross(d, lado))): aleta(f'pluma{i}{j}', 'p', 80, 326, b + d * (L - .118), w, d, .00036, 90, '', .5)
    T.montar('Carcaj_Halcon' + SUF, igual, distancia_ao=.04, cuerpo=malla_cuerpo(tr, 1.08, 1.74, C0), px=u * 1.8); T.pintar(tinta=TINTAS); al_hueso('Torso')
