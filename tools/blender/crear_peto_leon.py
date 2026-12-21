#!/usr/bin/env python3
"""Peto del león: de la hoja de dibujos a placas limpias en Blender, ajustado al maniquí del estudio (ver hoja_placas.py).

Frente, espalda, costados y hombros salen cada uno de la vista que mejor los enseña; las tres láminas del
vientre van sueltas y solapadas, y la cota de malla asoma por debajo. Al final se pasa de las proporciones de la
hoja a las del cuerpo: hombros anchos, cintura estrecha y holgura para que la piel nunca asome.

Uso: python tools/blender/crear_peto_leon.py salida.glb [--rapido] [--hoja]     (--hoja: sin ajustar al cuerpo)
"""
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline, PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hoja_placas import INK, TINTA, Taller, cargar_cuerpo, escalar, mayor, rellenar, suave

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
T = Taller(os.path.join(AQUI, 'referencias', 'peto_leon'), {'f': ('frente', 287.0), 'b': ('espalda', 286.5), 'l': ('lado', 290.0), 't': ('arriba', (287.0, 383.0, 0.98, 1.10))},
           925 - 110, SALIDA, '--rapido' in sys.argv)
FIL, COL, ESC, SUELO = T.FIL, T.COL, T.ESC, T.suelo
Vf, Vb, Vl, Vt = (T.V[k] for k in 'fblt')
Xf, Xb = COL - T.EJE['f'], T.EJE['b'] - COL
linea = lambda xs, ys: (lambda x: np.interp(np.abs(x), xs, ys))



def enderezar(h, X):
    """La integración deja la vista un poco girada: se quita la pendiente de cada fila (la pieza es simétrica)."""
    m = (np.abs(X) < 200) & (np.abs(X) > 20); p = (h * X * m).sum(1) / np.maximum((X**2 * m).sum(1), 1)
    return h - ndi.gaussian_filter1d(p, 25)[:, None] * X


Vf['h'], Vb['h'] = enderezar(Vf['h'], Xf), enderezar(Vb['h'], Xb)

# Fondo en píxeles: la hoja es métrica, basta con anclar cada vista al perfil lateral
yf = lambda h: -233 - (h - Vf['h'][500, 287])
yb = lambda h: 178 + (h - Vb['h'][500, 287])
xl = lambda h: 260 + (h - Vl['h'][520, 290])
fondo = {'f': yf, 'b': yb}

# ------------------------------------------------------------------ capas
CF = T.capas('f', [('peto', (51, 524, 544, 598))])
LA = T.capas('f', [('peto', (51, 524, 544, 598)), ('lama1', (132, 441, 570, 671)), ('lama2', (147, 426, 632, 741)), ('lama3', (163, 411, 699, 811))])
CB = T.capas('b', [('dorso', (50, 524, 524, 584))])
# ancho del costado allí donde se une con el frente y con la espalda
Xl0 = xl(rellenar(Vl['h'], ndi.binary_erosion(Vl['al'], iterations=2)))
LADO = {k: ndi.gaussian_filter1d(Xl0[np.clip(np.arange(T.AL), 432, 670), 290 + d], 10) for k, d in (('f', -95), ('b', 95))}
BASE_CUELLO = {'f': linea([0, 60, 100, 130, 150, 162], [192, 176, 148, 110, 76, 56]), 'b': linea([0, 14, 60, 100, 130, 165], [95, 93, 87, 80, 73, 60])}
bajo_f, bajo_b = T.borde_inferior(T.oro_en('f', (51, 524, 544, 598))), T.borde_inferior(T.oro_en('b', (50, 524, 524, 584)))
# fuera la malla de las sisas: se corta en el ribete de oro de cada lado
for C, nom, k, X, izq, der in ((CF, 'peto', 'f', Xf, (12, 77, 93, 472), (497, 563, 93, 472)), (CB, 'dorso', 'b', Xb, (10, 71, 93, 472), (504, 564, 93, 471))):
    a, b = T.oro_en(k, izq), T.oro_en(k, der); m = C[nom]
    iz = np.where(a.any(1), np.argmax(a, 1), 0); de = np.where(b.any(1), T.AN - 1 - np.argmax(b[:, ::-1], 1), T.AN)
    sisa = (FIL >= 93) & (FIL < 440)
    m = m & ~(sisa & ((COL < iz[:, None] + 2) | (COL > de[:, None] - 2))) & ~((FIL >= 390) & (np.abs(X) > LADO[k][:, None] + np.where((FIL < 450) & (k == 'b'), -8, 6))) & ~((FIL < 93) & (np.abs(X) > 236))
    m &= ~(FIL < BASE_CUELLO[k](X))                # el cuello va aparte, de una pieza
    m &= ~((np.abs(X) > 170) & (FIL < 84))        # la cresta del hombro la pone la vista cenital
    C[nom] = m
CF['peto'] &= Vf['pro'] > 165                     # dentro del cuello se ve la cara interior de la espalda
CF['peto'] = mayor(ndi.binary_opening(CF['peto'], iterations=2)); CB['dorso'] = mayor(ndi.binary_opening(CB['dorso'], iterations=2))
CF['vientre'] = Vf['al'] & (FIL > bajo_f[None]) & (FIL < linea([0, 125, 237], [738, 722, 682])(Xf)) & (np.abs(Xf) < 228)
CB['lumbar'] = Vb['al'] & (FIL > bajo_b[None]) & (FIL < linea([0, 237], [726, 686])(Xb)) & (np.abs(Xb) < 228)
Yl = COL - T.EJE['l']
costado = Vl['al'] & (np.abs(Yl) < 97) & (FIL > np.interp(COL, [190, 200, 225, 250, 275, 290, 310, 350, 375, 400], [369, 376, 394, 408, 417, 420, 416, 406, 394, 381]) - INK) & \
    (FIL < np.interp(COL, [190, 270, 290, 310, 390], [690, 674, 678, 674, 684]))
costado = ndi.binary_fill_holes(ndi.binary_closing(costado, iterations=9))
Xt = (COL - 287) * 0.98
hombro = Vt['al'] & (FIL > np.interp(COL, [400, 480, 520], [264, 270, 300])) & (FIL < np.interp(COL, [400, 480, 520], [451, 448, 424])) & (Xt > 0) & (Vt['pro'] > 180) & (COL < np.interp(FIL, [240, 383, 480], [513, 517, 512])) & \
    (COL > np.interp(FIL, [233, 245, 270, 310, 350, 383, 420, 455, 500], [287, 350, 395, 425, 440, 443, 440, 425, 400]) - 8)
hombro = mayor(ndi.binary_opening(hombro, iterations=2))
if os.environ.get('VER_CAPAS'):
    r = os.environ['VER_CAPAS']
    T.ver_capas('f', {**CF, **{k: v for k, v in LA.items() if k != 'peto'}}, r + 'f.png'); T.ver_capas('b', CB, r + 'b.png'); T.ver_capas('l', {'costado': costado}, r + 'l.png'); T.ver_capas('t', {'hombro': hombro}, r + 't.png')

# ------------------------------------------------------------------ atlas
# el costado lleva su propio marco de oro: así su unión con frente y espalda es una junta de placas
for a, b, v in ((-97, -86, 1), (86, 97, 1), (-86, -83, 0), (83, 86, 0)):
    m = costado & (Yl >= a) & (Yl <= b); Vl['col'][m] = np.median(Vl['col'][Vl['oro']], 0) if v else .05; Vl['oro'][m] = bool(v); Vl['cuero'][m] = False
T.colocar('f', 14, 8, 1.72); T.colocar('b', 1034, 8, 1.72)
T.colocar('l', 14, 1452, 1.75, (185, 362, 400, 700)); T.colocar('t', 410, 1452, 1.75, (390, 255, 535, 460))
MAL = tuple(int(q * ESC) for q in (1340, 1455, 690, 330)); CUE = tuple(int(q * ESC) for q in (690, 1820, 1340, 210))
T.dibujar_malla(MAL, 40, 9)
ACERO = np.median(Vb['col'][620:680, 200:380].reshape(-1, 3), 0); ORO_C = np.median(Vf['col'][Vf['oro']], 0)
# cuello: ribetes de oro y las runas de la banda inferior del frente, repartidas alrededor
x, y, w, h = CUE; v = np.linspace(0, 1, h)[:, None] * np.ones((1, w)); o = ((v < .17) | (v > .86)) * 1.0
raya = np.min([np.abs(v - q) for q in (.17, .105, .86)], 0) < .012; t = T.acero(w, h, ACERO)
lab, n = ndi.label(ndi.binary_dilation(Vf['oro'], iterations=2)); glifos = []
for i, q in enumerate(ndi.find_objects(lab)):
    al, an = q[0].stop - q[0].start, q[1].stop - q[1].start
    if q[0].start > 505 and q[0].stop < 575 and 12 < al < 36 and 8 < an < 36: glifos.append((q[1].start, (Vf['oro'] & (lab == i + 1))[q] * 1.0))
glifos = [g for _, g in sorted(glifos, key=lambda g: g[0])]; print('[cuello]', len(glifos), 'runas')
for i in range(26):
    g = glifos[i * 7 % len(glifos)]; e = 0.40 * h / g.shape[0]; g = np.clip(escalar(g, max(3, int(g.shape[1] * e * .55)), int(.40 * h)), 0, 1)
    cx, cy = int((i + .5) / 26 * w - g.shape[1] / 2), int(.32 * h); q = (slice(cy, cy + g.shape[0]), slice(cx, cx + g.shape[1])); o[q] = np.maximum(o[q], g)
cerca = ndi.gaussian_filter(ndi.maximum_filter(o, 3), .7); t = t * (1 - .8 * cerca)[..., None]; t = t * (1 - o[..., None]) + ORO_C * o[..., None]; t[raya] = TINTA; o[raya] = 0
T.pegar(x, y, t, o); T.relieve_oro(CUE)

# ------------------------------------------------------------------ placas
er = lambda m, i=2: ndi.binary_erosion(m, iterations=i)
Yp = T.sin_puas(yf(rellenar(Vf['h'], er(CF['peto'], 1))), CF['peto'], 1)
Yd = T.sin_puas(yb(rellenar(Vb['h'], er(CB['dorso'], 4))), CB['dorso'], -1)


def encajar(Y, k, X):
    """Lleva la placa a encontrarse con el costado."""
    s = -1 if k == 'f' else 1; a = np.abs(X); eje = int(T.EJE[k]); f = np.arange(T.AL); d = LADO[k].astype(int)
    borde = 0.5 * (Y[f, eje + d] + Y[f, eje - d]); q = np.clip(s * 95 - borde, -70, 70) * suave(400, 440, f)
    Y = Y + ndi.gaussian_filter1d(q, 12)[:, None] * suave(120, LADO[k][:, None], a)
    return Y


Yp, Yd = encajar(Yp, 'f', Xf), encajar(Yd, 'b', Xb)
T.anadir('peto', lambda p: T.lamina('f', CF['peto'], Yp, T.uv('f'), p, canto=8), 6200)
T.anadir('dorso', lambda p: T.lamina('b', CB['dorso'], Yd, T.uv('b'), p, canto=8), 2600)
for k, C, nom, t in (('f', CF, 'vientre', 500), ('b', CB, 'lumbar', 600), ('f', LA, 'lama1', 620), ('f', LA, 'lama2', 560), ('f', LA, 'lama3', 560)):
    ext, h, fila = T.con_solape(C[nom], T.V[k]['h'])
    Y = T.sin_puas(fondo[k](h), ext, 1 if k == 'f' else -1)
    if not nom.startswith('lama'): Y = encajar(Y, k, Xf if k == 'f' else Xb)
    if nom == 'vientre':                          # detrás de las láminas la hoja no lo enseña: se tiende liso
        vis = er(C[nom] & (np.abs(Xf) > 158), 2); Y = rellenar(Y, vis); Y = ndi.gaussian_filter(np.where(np.abs(Xf) > 158, Y, -185 + 0.0016 * Xf**2), 6) + 6
    if nom.startswith('lama'): Y = Y - 5
    T.anadir(nom, (lambda k, ext, Y, fila: lambda p: T.lamina(k, ext, Y, T.uv_solape(k, fila), p, canto=6))(k, ext, Y, fila), t)
Xc = T.sin_puas(xl(rellenar(Vl['h'], er(costado))), costado, -1) + 3 - 20 * suave(470, 385, FIL)
Zh = 727 + (Vt['h'] - Vt['h'][440, 480]); Zh = T.sin_puas(rellenar(Zh, er(hombro, 4)), hombro, -1) - 5 * suave(38, 64, np.abs(FIL - 357) * 0.8)
for esp in (False, True):
    T.anadir(f'costado{int(esp)}', (lambda e: lambda p: T.lamina('l', costado, Xc, T.uv('l'), p, espejo=e, canto=5))(esp), 620)
    T.anadir(f'hombro{int(esp)}', (lambda e: lambda p: T.lamina('t', hombro, Zh, T.uv('t'), p, espejo=e, canto=6))(esp), 420)

# cuello de una pieza: óvalos de arriba (vista cenital y lateral) y de abajo. (ancho, fondo, fila)
ARRIBA = np.array([(0, -147, 122), (32, -133, 112), (71, -104, 92), (96, -70, 70), (111, -30, 50), (114, 0, 38), (111, 28, 29), (96, 61, 22), (62, 96, 18), (0, 107, 17)], float)
ABAJO = np.array([(0, -182, 206), (60, -166, 190), (100, -130, 160), (130, -84, 122), (148, -38, 92), (153, 0, 80), (149, 50, 77), (128, 122, 88), (74, 176, 106), (0, 194, 118)], float)


def ovalo(P, a):
    """Punto del óvalo en el ángulo a (0 = delante, π = detrás)."""
    s = np.linspace(0, np.pi, len(P)); q = np.abs(a); return np.stack([np.sign(a) * np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1]), np.interp(q, s, P[:, 2])])


def suavizar(P, n=61):
    s = np.linspace(0, np.pi, len(P)); t = np.linspace(0, np.pi, n)
    return np.stack([CubicSpline(s, P[:, 0])(t), PchipInterpolator(s, P[:, 1])(t), PchipInterpolator(s, P[:, 2])(t)], -1)


ARRIBA, ABAJO = suavizar(ARRIBA), suavizar(ABAJO)


def f_cuello(mete):
    def f(U, V):
        a = 2 * np.pi * U - np.pi; A, B = ovalo(ARRIBA, a), ovalo(ABAJO, a); q = V + 0.10 * np.sin(np.pi * V)      # se abre un poco hacia arriba
        P = A + (B - A) * V; P[:2] = A[:2] + (B[:2] - A[:2]) * (2 * V - q); P[0] *= 1 - mete / 130; P[1] *= 1 - mete / 130
        return np.stack([P[0], P[1], SUELO - P[2]], -1)
    return f


def f_canto(U, V):                                # grosor del borde de arriba
    v = np.zeros_like(U); a, b = f_cuello(0)(U, v), f_cuello(7)(U, v); q = np.pi * V
    P = (a + b) / 2 + (a - b) / 2 * np.cos(q)[..., None]; P[..., 2] += 4 * np.sin(q); return P


T.anadir_tira('cuello', f_cuello(0), (65, 5), (513, 65), CUE)
T.anadir_tira('cuello_canto', f_canto, (65, 4), (257, 9), (CUE[0], CUE[1], CUE[2], int(CUE[3] * .1)))


def f_malla(U, V):
    """Faldón de malla: parte de detrás del ribete inferior y se abre un poco."""
    q = 2 * np.pi * U - np.pi;  c, s = np.cos(q), np.sin(q); ab = 1 + 0.07 * V
    z = SUELO - (655 + V * (762 - 655) + 26 * np.abs(c)**2 * V)
    return np.stack([208 * ab * s, -4 - np.where(c > 0, 150, 142) * ab * c, z - 4 * np.abs(np.sin(q * 14)) * (V > .98)], -1)


T.anadir_tira('malla', f_malla, (49, 5), (289, 61), MAL)

# ------------------------------------------------------------------ de la hoja al cuerpo
REFC, radio = cargar_cuerpo(os.path.join(AQUI, 'referencias', 'torso_base.json')); ZC = REFC['zc']; CX, CY, CZ = REFC['hueso_torso']
FILAS = np.array([132, 190, 300, 410, 490, 540, 625, 710, 830, 924], float)
ALT = np.array([1.745, 1.692, 1.618, 1.535, 1.487, 1.452, 1.405, 1.357, 1.290, 1.236])
WS = np.array([235, 235, 236, 236, 252, 276, 270, 245, 232, 240], float)             # medio ancho en la hoja
WB = np.array([.190, .200, .210, .212, .214, .214, .198, .180, .176, .190])          # y en el cuerpo


def curva(q):
    return PchipInterpolator(FILAS, q)


def z_piel(x, y, lado, zs=np.linspace(0, .19, 191)):
    """Fondo del cuerpo por delante (lado 1) o por detrás (-1) en cada (x, y); para el pecho y la espalda altos."""
    m = np.zeros(x.shape); yy = np.minimum(y, 1.705)
    for v in zs: m = np.where(radio(np.abs(np.degrees(np.arctan2(x, lado * v))), yy) >= np.hypot(x, v), v, m)
    return m


XG, YG = np.linspace(0, .24, 49), np.linspace(1.50, 1.76, 53)
PIEL = {k: ndi.gaussian_filter(ndi.maximum_filter(z_piel(*np.meshgrid(XG, YG), k), 3), 2.2) for k in (1, -1)}


def y_piel(x, z, ys=np.linspace(1.50, 1.72, 89)):
    """Altura del hombro (trapecio) del maniquí en cada (x, z)."""
    r, th = np.hypot(x, z - ZC), np.abs(np.degrees(np.arctan2(x, z - ZC))); alto = np.full(x.shape, ys[0])
    for v in ys: alto = np.where(radio(th, np.full_like(r, v)) >= r - 0.002, v, alto)
    return alto


SUBE = [np.linspace(.06, .22, 17), None]            # cuánto hay que levantar el hombro, según la distancia al centro


def al_cuerpo(P):
    if '--hoja' in sys.argv: return P * 0.00055
    fila = 925 - P[:, 2]; y = curva(ALT)(np.clip(fila, FILAS[0], FILAS[-1])) + np.minimum(0, (924 - fila)) * 0.0006 + np.maximum(0, 132 - fila) * 0.0009
    a = np.abs(P[:, 0]); s0 = 0.00069; ws, wb = (curva(q)(np.clip(fila, FILAS[0], FILAS[-1])) for q in (WS, WB))
    x = np.sign(P[:, 0]) * np.maximum(s0 * a + (wb - s0 * ws) * np.minimum(a / ws, 1.06)**2.2, 0.0005 * a)
    z = ZC - np.where(P[:, 1] < 0, P[:, 1] * 0.00077, P[:, 1] * 0.00066)
    # holgura: nunca por dentro de la piel
    r, th = np.hypot(x, z - ZC), np.arctan2(x, z - ZC); rb = radio(np.abs(np.degrees(th)), np.minimum(y, 1.70)) + 0.008
    rb = rb + np.minimum(0.206 + 0.06 * (1 - np.abs(np.sin(th))) - rb, 0) * suave(1.42, 1.47, y)      # ahí nace el brazo, no hay costado que cubrir
    k = 0.010; h = np.clip(0.5 + 0.5 * (r - rb) / k, 0, 1); r2 = rb * (1 - h) + r * h + k * h * (1 - h)
    r2 = r + (r2 - r) * suave(1.60, 1.53, y)
    x, z = r2 * np.sin(th), ZC + r2 * np.cos(th)
    lado = np.where(z >= ZC, 1, -1); zp = sum(ndi.map_coordinates(PIEL[k], [(y - YG[0]) / (YG[1] - YG[0]), np.abs(x) / (XG[1] - XG[0])], order=1, mode='nearest') * (lado == k) for k in (1, -1)) + 0.009
    d = np.abs(z - ZC); h = np.clip(0.5 + 0.5 * (d - zp) / k, 0, 1); d2 = zp * (1 - h) + d * h + k * h * (1 - h)
    z = ZC + lado * (d + np.maximum(d2 - d, 0) * suave(1.53, 1.58, y) * suave(1.70, 1.66, y) * suave(.012, .05, d))
    if SUBE[1] is not None: y = y + np.interp(np.abs(x), *SUBE) * suave(1.60, 1.675, y)
    return np.stack([x, -z, y], -1)


th, yy = np.meshgrid(np.linspace(-180, 180, 73), np.linspace(1.13, 1.71, 40)); r = radio(np.abs(th), yy); q = np.radians(th)
PC = np.stack([r * np.sin(q), -(ZC + r * np.cos(q)), yy], -1).reshape(-1, 3); i = np.arange(len(PC)).reshape(th.shape)
QC = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
hoja = '--hoja' in sys.argv
if not hoja:
    P = np.concatenate([al_cuerpo(p['hi'][0]) for p in T.piezas if p['nombre'].startswith('hombro')]); falta = y_piel(P[:, 0], -P[:, 1]) + 0.009 - P[:, 2]
    i = np.round((np.abs(P[:, 0]) - .06) / .01).astype(int); v = np.array([max(0, falta[i == j].max()) if (i == j).any() else np.nan for j in range(17)])
    ok = np.isfinite(v); v = np.interp(np.arange(17), np.nonzero(ok)[0], v[ok]); SUBE[1] = ndi.gaussian_filter1d(ndi.maximum_filter1d(v, 3), 1.2); print('[hombro] sube mm', np.round(SUBE[1] * 1000, 1))
T.marcar_boca('f', (250, 335, 324, 400))
base = np.array([CX, -CZ, CY])
T.montar('Peto_Leon', (lambda P: al_cuerpo(P)) if hoja else (lambda P: al_cuerpo(P) - base), cuerpo=None if hoja else (PC - base, QC), px=0.00075)
T.pintar(tinta=(0.015, 0.13))
M = np.eye(4); M[:3, 3] = base
T.exportar(None if hoja else {'Torso': (M, False)}, {'caja_torso': REFC['caja_torso']})
