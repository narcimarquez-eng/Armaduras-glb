#!/usr/bin/env python3
"""Guantelete y muslera del león: de sus hojas de dibujos a placas en Blender (ver hoja_placas.py).

Las dos hojas comparten el brazal con el león y los cuernos. Como el antebrazo y el muslo son casi cilindros, cada
vista se enrolla alrededor del miembro: el dibujo manda en el centro y se estira un poco hacia los lados, donde un
ribete de oro tapa la unión de la placa de delante con la de detrás. Los cuernos son cuchillas aparte, y lo que
tapaban en la hoja se recupera de la mitad izquierda (la pieza es simétrica).

Uso: python tools/blender/crear_extremidades_leon.py guantelete|muslera salida.glb [--rapido]
"""
import json
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hoja_placas import INK, TINTA, Taller, mayor, rellenar, suave

AQUI = os.path.dirname(os.path.abspath(__file__))
CUAL = 'muslera' if 'muslera' in sys.argv else 'guantelete'
MUSLO = CUAL == 'muslera'
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
T = Taller(os.path.join(AQUI, 'referencias', CUAL + '_leon'), {'f': ('frente', 296.5), 'b': ('espalda', 299.0)}, 0, SALIDA, '--rapido' in sys.argv)
FIL, COL, ESC = T.FIL, T.COL, T.ESC
Vf, Vb = T.V['f'], T.V['b']
Xf, Xb = COL - 296.5, 299.0 - COL
pch = lambda xs, ys: (lambda q: PchipInterpolator(xs, ys)(np.clip(q, xs[0], xs[-1])))
er = lambda m, i=2: ndi.binary_erosion(m, iterations=i)

# ------------------------------------------------------------------ medidas: fila de la hoja → altura en el hueso (m)
if MUSLO:
    ESCALA, GIRO, META = 0.00053, 24.0, 97.0       # m por píxel, giro del león hacia fuera, hasta qué ángulo llega el frente
    BAJA = .078                                    # el león va justo encima de la rodilla; arriba deja sitio a las escarcelas
    ALTO_F = pch([20, 36, 180, 262, 482, 565, 655, 862], np.array([-.012, -.018, -.066, -.103, -.222, -.266, -.308, -.402]) - BAJA)
    ALTO_B = pch([110, 170, 440, 520, 545, 700, 740], np.array([-.052, -.074, -.180, -.216, -.200, -.300, -.325]) - BAJA)
    ANCHO = pch([36, 180, 280, 330, 430, 475, 560, 640, 730, 862], [196, 196, 168, 162, 238, 270, 260, 240, 234, 232])
    TOPE = pch([36, 180, 330, 475, 862], [80, 84, 88, 97, 97])                       # ángulo del borde del frente
    HOLGURA = pch(np.array([-.40, -.30, -.24, -.10, -.02]) - BAJA, [.024, .020, .015, .012, .016])
else:
    ESCALA, GIRO, META = 0.00043, 0.0, 88.0
    ALTO_F = pch([20, 36, 180, 262, 482, 570, 655, 728], [.022, .016, -.045, -.088, -.214, -.262, -.327, -.386])
    ALTO_B = pch([110, 170, 440, 520], [-.022, -.050, -.205, -.250])
    ANCHO = pch([36, 180, 280, 400, 500, 542, 560, 600, 728], [196, 196, 168, 145, 148, 143, 139, 150, 152])
    TOPE = pch([36, 180, 400, 728], [84, 88, 88, 88])
    HOLGURA = pch([-.39, -.29, -.24, -.20, -.10, -.03, .02], [.012, .013, .014, .016, .013, .017, .026])
T.unidad = ESCALA

BASE = json.load(open(os.path.join(AQUI, 'referencias', 'miembros_base.json')))['muslo' if MUSLO else 'antebrazo']
TB, YB, RB = (np.array(BASE[k], float) for k in ('theta', 'y', 'r'))
RB = ndi.gaussian_filter(np.maximum(RB, ndi.gaussian_filter(RB, (1, 2), mode=('nearest', 'wrap'))), (1, 1), mode=('nearest', 'wrap'))


def radio(th, y):
    """Superficie sobre la que se apoyan las placas. th en grados: 0 = donde mira el león."""
    th, y = np.atleast_1d(np.asarray(th, float)), np.asarray(y, float)
    b = (np.asarray(th, float) + GIRO + (0 if MUSLO else 90)) % 360; b = np.where(b > 180, b - 360, b)
    if not MUSLO:                                  # la mano es plana: el dorso sigue la palma, no la muñeca
        cuerpo = ndi.map_coordinates(RB, np.broadcast_arrays((np.maximum(y, -.285) - YB[0]) / (YB[1] - YB[0]), (b - TB[0]) / 10), order=1, mode='nearest')
        t = np.radians(th); mano = 1 / np.sqrt((np.cos(t) / .033)**2 + (np.sin(t) / .058)**2); k = suave(-.235, -.30, y)
        return cuerpo * (1 - k) + mano * k + HOLGURA(y)
    cuerpo = ndi.map_coordinates(RB, np.broadcast_arrays((np.asarray(y, float) - YB[0]) / (YB[1] - YB[0]), (b - TB[0]) / 10), order=1, mode='nearest')
    dentro = 0.5 - 0.5 * np.sin(np.radians(b))     # 1 hacia la otra pierna: ahí las placas van pegadas
    return cuerpo + HOLGURA(y) * (1 - 0.72 * suave(.55, .95, dentro))


def angulo(x, f, y, cara='f'):
    """Del píxel al ángulo: a tamaño real en el centro, repartiendo lo que sobra hacia los bordes."""
    W, tope = (ANCHO(f, x), TOPE(f)) if cara == 'f' else (ANCHO_B(f), 180 - TOPE_B(y) + 5)
    t = np.clip(np.abs(x) / W, 0, 1.1); R = radio(0 if cara == 'f' else 180, y); a = np.clip(ESCALA * W / (R * np.radians(tope)), .25, 1.0)
    return np.sign(x) * tope * (a * t + (1 - a) * t**2.6)


def poner(th, y, sale):
    r = radio(th, y) + sale; q = np.radians(th); return np.stack([r * np.sin(q), -r * np.cos(q), y], -1)


filas = np.linspace(36, 862 if MUSLO else 570, 200)
TOPE_B = lambda y: np.interp(y, ALTO_F(filas)[::-1], TOPE(filas)[::-1])
ANCHO_B = pch([110, 170, 270, 400, 500, 520, 545, 640, 740], [168, 166, 156, 136, 134, 134, 268, 244, 236] if MUSLO else [168, 166, 156, 136, 134, 134, 134, 134, 134])

# ------------------------------------------------------------------ cuernos
im = Image.new('L', (T.AN, T.AL)); ImageDraw.Draw(im).polygon(
    [(318, 262), (300, 236), (395, 199), (440, 168), (500, 118), (528, 80), (546, 15), (562, 55), (560, 115), (545, 165), (508, 226), (482, 222), (462, 246),
     (520, 236), (575, 185), (572, 220), (545, 265), (512, 296), (484, 296), (505, 300), (545, 294), (522, 330), (482, 347), (455, 340), (425, 345), (402, 352), (404, 330), (394, 300), (372, 276), (345, 270)], fill=255)
cuerno = np.asarray(im) > 0
cuerno = mayor(ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_dilation(Vf['oro'] & cuerno, iterations=4)) & Vf['al'] & ndi.binary_dilation(cuerno, iterations=3), iterations=2))
# lo que tapan los cuernos se copia, en espejo, del otro lado
P = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in Vf.items()}; ce = np.clip((593 - COL), 0, T.AN - 1)
tapa = ndi.binary_dilation(cuerno | (Vf['oro'] & (Xf > 60) & (FIL < 300) & (FIL > 190)), iterations=8) & (Xf > 12); tapa |= (Xf > 60) & (FIL < 262)
if not MUSLO: tapa |= (Xf > 100) & (FIL > 520)       # el pulgar no es de la pieza
for k in ('col', 'nor', 'oro', 'gema', 'cuero', 'h', 'al'): P[k] = np.where(tapa[..., None] if Vf[k].ndim == 3 else tapa, Vf[k][FIL, ce], Vf[k])
P['nor'][tapa, 0] *= -1
T.V['p'], T.EJE['p'], T.V['c'], T.EJE['c'], T.V['d'], T.EJE['d'] = P, 296.5, Vf, 296.5, Vf, 296.5


def silueta(tope, al, eje, desde, hasta):
    """Medio ancho real de la placa en cada fila y a cada lado, para que su borde caiga justo bajo el ribete."""
    f = np.arange(T.AL); a = al & (np.abs(COL - eje) < tope(FIL)); W = {}
    for lado, w in ((-1, eje - np.argmax(a, 1)), (1, T.AN - 1 - np.argmax(a[:, ::-1], 1) - eje)):
        w = np.where((f < desde) | (f > hasta) | ~a.any(1) | (w < 0.7 * tope(f)), tope(f), w); W[lado] = ndi.gaussian_filter1d(ndi.median_filter(w, 9), 4)
    return lambda q, x=-1.0: np.where(np.asarray(x) > 0, np.interp(q, f, W[1]), np.interp(q, f, W[-1]))


ANCHO = silueta(ANCHO, P['al'], 296.5, 184, 725 if MUSLO else 690)


def relieve(V, m, s=45, bajo=-10, alto=70):
    """Altura sobre la superficie general de la pieza: se le resta la curva suave que forma el acero."""
    b = m & ~ndi.binary_dilation(V['oro'], iterations=2) & (V['al'] > 0); w = ndi.gaussian_filter(b * 1.0, s); h = rellenar(V['h'], er(m))
    g = ndi.gaussian_filter(np.where(b, h, 0), s) / np.maximum(w, 1e-5); d = h - rellenar(g, w > 1e-3)
    alto = 14 + max(alto - 14, 0) * suave(150, 115, np.abs(COL - 297)) * suave(225, 250, FIL) * suave(560, 525, FIL)      # sólo el león sobresale mucho
    return bajo + np.log1p(np.exp((np.clip(d, -60, alto) - bajo) / 3)) * 3


# ------------------------------------------------------------------ atlas
r4 = lambda *q: tuple(int(v * ESC) for v in q)
T.colocar('p', 8, 8, 1.70, (22, 24, 574, 872)); T.colocar('b', 960, 8, 1.70, (22, 104, 574, 752)); T.colocar('c', 960, 1124, 1.70, (290, 10, 580, 356)); T.colocar('d', 960, 1730, .88, (290, 10, 580, 356))
MAL, ORB = r4(1470, 1124, 570, 380), r4(1470, 1520, 570, 70); T.dibujar_malla(MAL, 34 if MUSLO else 26, 8)

# ------------------------------------------------------------------ placas de delante y de detrás
dentro_f = P['al'] & (np.abs(Xf) < ANCHO(FIL, Xf) - 1)
if MUSLO:
    m_f = dentro_f & (FIL < np.where(np.abs(Xf) < 122, T.borde_inferior(T.oro_en('f', (173, 420, 750, 861)))[None] - 1, np.interp(np.abs(Xf), [122, 126, 240], [815, 764, 722])))
else:
    m_f = dentro_f & (FIL <= T.borde_inferior(T.oro_en('f', (157, 426, 530, 570)))[None])
cresta = ndi.binary_dilation(P['oro'], iterations=INK) | (FIL > 175)
sup = np.where((P['oro'] & (np.abs(Xf) < 196)).any(0), np.argmax(P['oro'], 0), 175) - INK      # por encima del ribete sólo hay malla
m_f = mayor(ndi.binary_fill_holes(ndi.binary_opening(m_f & (FIL >= np.minimum(sup, 180)[None]), iterations=2)))
T.mapas['p'] = lambda c, f, h: poner(angulo(c - 296.5, f, ALTO_F(f)), ALTO_F(f), h * ESCALA)
Rf = relieve(P, m_f) * suave(1.0, .86, np.abs(Xf) / ANCHO(FIL, Xf))
T.anadir('placa', lambda p: T.lamina('p', m_f, Rf, T.uv('p'), p, canto=7), 6400 if MUSLO else 5000)

aro = T.oro_en('b', (128, 474, 113, 167)); borde_b = ndi.median_filter(np.where(aro.any(0), np.argmax(aro, 0) - INK + 1, 0), 5)
m_b = Vb['al'] & (np.abs(Xb) < ANCHO_B(FIL) - 2) & (FIL >= np.where(borde_b > 0, borde_b, 150)[None])
if MUSLO:
    m_b &= (FIL < np.interp(np.abs(Xb), [0, 240], [738, 722])) & ~((FIL > 505) & (FIL < 541))
    m_b2 = mayor(ndi.binary_opening(m_b & (FIL >= 541), iterations=2)); m_b = m_b & (FIL <= 505)
else: m_b &= FIL <= T.borde_inferior(T.oro_en('b', (173, 421, 471, 516)))[None]
m_b = mayor(ndi.binary_opening(m_b, iterations=2))
T.mapas['b'] = lambda c, f, h: poner(180 - angulo(299.0 - c, f, ALTO_B(f), 'b'), ALTO_B(f), h * ESCALA)
T.anadir('dorso', lambda p: T.lamina('b', m_b, relieve(Vb, m_b, alto=14), T.uv('b'), p, canto=6), 1500)
if MUSLO:
    T.anadir('dorso2', lambda p: T.lamina('b', m_b2, np.minimum(relieve(Vb, m_b2), 6) - 8, T.uv('b'), p, canto=6), 1100)
else:                                              # dorso de la mano: banda de runas y nudillos
    fin = np.where((P['oro'] & (FIL > 640) & (FIL < 730)).any(0), T.AL - 1 - np.argmax((P['oro'] & (FIL > 640) & (FIL < 730))[::-1], 0), -1).astype(float); ok = fin > 0
    fin = np.interp(np.arange(T.AN), np.nonzero(ok)[0], fin[ok]) + INK
    m_m = mayor(ndi.binary_opening(P['al'] & (np.abs(Xf) < ANCHO(FIL, Xf) - 1) & (FIL > T.borde_inferior(T.oro_en('f', (157, 426, 530, 570)))[None]) & (FIL < fin[None]), iterations=2))
    ext, _, fila = T.con_solape(m_m, P['h'], alto=30); Rm = relieve(P, m_m, alto=30); Rm = Rm[np.clip(fila, 0, T.AL - 1), COL] - 5 * suave(12, 0, FIL - np.argmax(m_m, 0)[None])
    T.anadir('mano', lambda p: T.lamina('p', ext, Rm, T.uv_solape('p', fila), p, canto=6), 1700); T.piezas[-1]['grupo'] = '_mano'

# ------------------------------------------------------------------ cuernos: siguen la placa y se separan de ella
X0 = 62.0; y0 = float(ALTO_F(270)); th0 = float(angulo(X0, 270., y0)[0]); R0 = float(radio(th0, y0)[0]); th0 = np.radians(th0)


def en_cuerno(c, f, h):
    y = ALTO_F(f) + .004 * suave(60, 20, f); u = (c - 296.5 - X0) * ESCALA; k = (.50 if MUSLO else .42) / R0
    k = np.where(u > 0, k, 1 / R0); a = th0 + k * u           # la raíz se pega a la placa; el resto se va separando
    x = R0 * np.sin(th0) + (np.sin(a) - np.sin(th0)) / k; z = R0 * np.cos(th0) + (np.cos(a) - np.cos(th0)) / k
    s = h * ESCALA + .0085; return np.stack([x + s * np.sin(a), -(z + s * np.cos(a)), y], -1)


T.mapas['c'] = T.mapas['d'] = en_cuerno
Rc = relieve(Vf, cuerno, 30, -6, 16); Rc = np.where(np.isfinite(Rc), Rc, 0); Hc = Vf['h'] - ndi.gaussian_filter(np.where(cuerno, Vf['h'], 0), 14) / np.maximum(ndi.gaussian_filter(cuerno * 1.0, 14), 1e-4)
grosor = 9 * np.sqrt(np.clip(ndi.distance_transform_edt(cuerno) / 26, 0, 1)); Rc = rellenar(np.clip(Hc, -5, 9), er(cuerno)) * .8 + grosor
T.anadir('cuernos', lambda p: T.lamina('c', cuerno, Rc, T.uv('c'), p), 1500)
T.anadir('cuernos_detras', lambda p: T.lamina('d', cuerno, -grosor * .9 - .5, T.uv('d'), p, True), 420)

# ------------------------------------------------------------------ tiras: ribetes de los lados y cota de malla
x, y, w, h = ORB; v = np.abs(np.linspace(-1, 1, h))[:, None] * np.ones((1, w)); t = np.median(Vf['col'][Vf['oro']], 0) * np.ones((h, w, 3)); t[v > .86] = TINTA; T.pegar(x, y, t, (v <= .86) * 1.0)
f0, f1 = (52, 712) if MUSLO else (60, 556)


def f_ribete(lado):
    def f(U, V):
        q = f0 + U * (f1 - f0); q = np.where(q < 178, 178 - (178 - q) * .25, q); y = ALTO_F(q); a = np.pi * (V - .5); an = .0042 if MUSLO else .0034
        th = lado * (TOPE(q) - 2.0) + np.degrees(an * 1.5 * np.sin(a) / radio(90 * lado, y)) * lado; return poner(th, y, .0005 + an * np.cos(a))
    return f


for lado in (1, -1): T.anadir_tira(f'ribete{lado}', f_ribete(lado), (26, 5), (241, 25), ORB)
if MUSLO:
    T.anadir_tira('malla', lambda U, V: poner(360 * U - 180, -.300 - BAJA - .066 * V, -.012 + .002 * V), (45, 4), (241, 41), MAL)
    T.anadir_tira('malla_alta', lambda U, V: poner(360 * U - 180, -.042 - BAJA - .06 * V, -.006), (45, 3), (241, 31), MAL)
else:
    T.anadir_tira('malla', lambda U, V: poner(360 * U - 180, .012 - .075 * V, -.010 - .002 * V), (41, 4), (241, 41), MAL)
if os.environ.get('VER_CAPAS'):
    r = os.environ['VER_CAPAS']; T.ver_capas('p', {'placa': m_f}, r + 'p.png'); T.ver_capas('b', {'d': m_b, **({'d2': m_b2} if MUSLO else {})}, r + 'b.png'); T.ver_capas('f', {'cuernos': cuerno, **({} if MUSLO else {'mano': m_m})}, r + 'f.png')

# ------------------------------------------------------------------ hornear, pintar y colgar de los huesos
T.marcar_boca('p', (270, 395, 325, 440))
G = np.radians(GIRO)
if MUSLO:                                          # canónico (x derecha, -y león, z arriba) → hueso del muslo izquierdo en ejes de Blender
    al_hueso = lambda q: np.stack([q[:, 0] * np.cos(G) - q[:, 1] * np.sin(G), q[:, 0] * np.sin(G) + q[:, 1] * np.cos(G), q[:, 2]], -1)
else:                                              # el león mira hacia fuera (+x) y los cuernos hacia delante: cambia de mano
    al_hueso = lambda q: np.stack([-q[:, 1], -q[:, 0], q[:, 2]], -1)
th, yy = np.meshgrid(np.linspace(-180, 180, 37), YB); q = np.radians(th); PC = np.stack([RB * np.sin(q), -RB * np.cos(q), yy], -1).reshape(-1, 3); i = np.arange(len(PC)).reshape(th.shape)
QC = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
T.montar('Muslera_Leon' if MUSLO else 'Guantelete_Leon', al_hueso, distancia_ao=0.05, cuerpo=(PC, QC), px=ESCALA, espejo=not MUSLO)
T.pintar(tinta=(0.02, 0.22))


def reposo(X, Y, Z, t):
    """Matriz de un hueso del estudio (columnas X, Y, Z, traslación; ejes y arriba) en ejes de Blender."""
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = X, Y, Z, t; C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]); return C @ M @ C.T


def espejo(M):
    S = np.diag([-1., 1, 1, 1]); return S @ M @ S


REF = json.load(open(os.path.join(AQUI, 'referencias', 'torso_base.json')))['caja_torso']
if MUSLO:
    M = reposo([.9992, .04, 0], [-.04, .9992, 0], [0, 0, 1], [.095, 1.1511, 0]); H = {'Thigh_L': (M, False), 'Thigh_R': (espejo(M), True)}
else:
    e = np.array([[.8308, .5566, .005], [-.5534, .8269, -.0997], [-.0596, .0801, .995]]); M = reposo(*e, [.3723, 1.3838, -.004]); k = 1.5428; N = reposo(*(e * k), [.5309, 1.1468, .0246])
    L = np.diag([1 / k, 1 / k, 1 / k, 1.]); L[2, 3] = .2866 / k                  # del antebrazo a la mano, que el estudio lleva escalada
    H = {'Forearm_L': (M, False, '', None), 'Forearm_R': (espejo(M), True, '', None), 'hand_L': (N, False, '_mano', L), 'hand_R': (espejo(N), True, '_mano', None)}
T.exportar(H, {'caja_torso': REF})
