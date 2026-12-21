#!/usr/bin/env python3
"""Peto de Dinastía (estilo Lineage 2) modelado y horneado con Blender.

Flujo de videojuego: cada placa se construye dos veces con la misma superficie, una muy detallada
(filigrana en relieve) y otra ligera. Cycles hornea el relieve y la oclusión de la primera en las
texturas de la segunda, y con esos datos se pinta el color (nácar y oro rosa con luz y sombra propias).

Sólo se modela la mitad derecha; al final se refleja, así la textura tiene el doble de resolución.
Coordenadas de trabajo: las del estudio (metros, Y arriba, Z al frente), en pose de reposo.

Uso (con `pip install bpy pillow` o dentro de Blender):
    python tools/blender/crear_peto_dinastia.py [salida.glb] [--rapido]
"""
import json
import math
import os
import sys
import tempfile
import time

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, '..', '..'))
ARGS = [a for a in sys.argv[1:] if not a.startswith('-')]
SALIDA = os.path.abspath(ARGS[0]) if ARGS and ARGS[0].endswith('.glb') else os.path.join(RAIZ, 'piezas', 'torso', '25.glb')
RAPIDO = '--rapido' in sys.argv
TAM = 1024 if RAPIDO else 2048
TMP = tempfile.mkdtemp(prefix='peto_dinastia_')
DU, DV = (14, 18) if RAPIDO else (26, 32)      # subdivisión de la malla detallada
T0 = time.time()

# ------------------------------------------------------------------ cuerpo de referencia
REF = json.load(open(os.path.join(AQUI, 'referencias', 'torso_base.json'), encoding='utf-8'))
ZC, HUESO = REF['zc'], np.array(REF['hueso_torso'])
_TH, _Y, _R = np.array(REF['theta'], float), np.array(REF['y']), np.array(REF['r'])


def cuerpo(th, y):
    """Radio del cuerpo en el ángulo th (grados, 0 = frente) y altura y."""
    th, y = np.broadcast_arrays(np.asarray(th, float), np.asarray(y, float))
    i = np.clip((th - _TH[0]) / (_TH[1] - _TH[0]), 0, len(_TH) - 1.001)
    j = np.clip((y - _Y[0]) / (_Y[1] - _Y[0]), 0, len(_Y) - 1.001)
    i0, j0 = i.astype(int), j.astype(int)
    a, b = i - i0, j - j0
    return ((_R[j0, i0] * (1 - a) + _R[j0, i0 + 1] * a) * (1 - b) + (_R[j0 + 1, i0] * (1 - a) + _R[j0 + 1, i0 + 1] * a) * b)


def suave(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def curva(x, xs, ys):
    """Interpolación monótona suave (Hermite con pendientes limitadas)."""
    xs, ys = np.array(xs, float), np.array(ys, float)
    d = np.diff(ys) / np.diff(xs)
    m = np.concatenate([[0], np.where(d[1:] * d[:-1] > 0, 2 * d[1:] * d[:-1] / (d[1:] + d[:-1] + 1e-12 * (d[1:] + d[:-1] == 0)), 0), [0]])
    x = np.clip(np.asarray(x, float), xs[0], xs[-1])
    k = np.clip(np.searchsorted(xs, x, side='right') - 1, 0, len(xs) - 2)
    h = xs[k + 1] - xs[k]
    t = (x - xs[k]) / h
    return ((2 * t**3 - 3 * t**2 + 1) * ys[k] + (t**3 - 2 * t**2 + t) * h * m[k] + (-2 * t**3 + 3 * t**2) * ys[k + 1] + (t**3 - t**2) * h * m[k + 1])


def gauss(M, sigma):
    """Desenfoque gaussiano separable."""
    k = int(math.ceil(sigma * 3)); g = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma)**2); g /= g.sum()
    for eje in (0, 1):
        A = np.pad(M, [(k, k) if e == eje else (0, 0) for e in (0, 1)], mode='edge')
        M = sum(w * (A[i:i + M.shape[0]] if eje == 0 else A[:, i:i + M.shape[1]]) for i, w in enumerate(g))
    return M.astype(np.float32)


def smax(a, b, k=0.012):
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b * (1 - h) + a * h + k * h * (1 - h)


def elipse(th, a, f, b, n=2.35):
    q = np.radians(th)
    s, c = np.abs(np.sin(q)), np.cos(q)
    d = np.where(c >= 0, f, b)
    return ((s / a)**n + (np.abs(c) / d)**n) ** (-1 / n)


# ------------------------------------------------------------------ superficies
def r_coraza(th, y):
    """Coraza superior: pecho heroico, dos volúmenes de pectoral y caída limpia hacia la cintura."""
    ys = [1.36, 1.42, 1.47, 1.54, 1.60, 1.70]
    a = curva(y, ys, [0.172, 0.200, 0.232, 0.254, 0.242, 0.205])
    f = curva(y, ys, [0.146, 0.157, 0.172, 0.182, 0.168, 0.128])
    b = curva(y, ys, [0.112, 0.120, 0.130, 0.137, 0.132, 0.122])
    r = elipse(th, a, f, b)
    x = r * np.sin(np.radians(th))
    frente = suave(100, 70, th)
    r = r + 0.020 * np.exp(-((x - 0.090) / 0.062)**2 - ((y - 1.540) / 0.052)**2) * frente
    r = r - 0.008 * np.exp(-(x / 0.020)**2) * suave(1.50, 1.60, y) * frente          # canal del esternón
    r = r + 0.012 * np.exp(-(x / 0.016)**2) * suave(1.50, 1.43, y) * frente          # quilla inferior
    omo = suave(90, 120, th)
    r = r + 0.012 * np.exp(-((x - 0.095) / 0.055)**2 - ((y - 1.575) / 0.060)**2) * omo   # omóplatos
    r = r - 0.007 * np.exp(-(x / 0.018)**2) * omo * suave(1.44, 1.50, y)
    return smax(r, cuerpo(th, y) + 0.012, 0.010)


def r_cintura(th, y):
    a = curva(y, [1.29, 1.36, 1.42, 1.50], [0.176, 0.164, 0.184, 0.222])
    f = curva(y, [1.29, 1.36, 1.42, 1.50], [0.140, 0.132, 0.142, 0.158])
    b = curva(y, [1.29, 1.36, 1.42, 1.50], [0.106, 0.098, 0.104, 0.112])
    return smax(elipse(th, a, f, b, 2.2), cuerpo(th, y) + 0.006, 0.006)


def polar(th, r, y):
    q = np.radians(th)
    return np.stack([r * np.sin(q), y, ZC + r * np.cos(q)], -1)


# ------------------------------------------------------------------ dibujo de relieve en espacio (s, y) de cada placa
class Lienzo:
    """Mapa de altura (m) y máscara de oro de una placa, en metros."""

    def __init__(self, ancho, y0, y1, ppm):
        self.ppm, self.y0, self.y1, self.ancho = ppm, y0, y1, ancho
        self.w, self.h = max(8, int(round(ancho * ppm))), max(8, int(round((y1 - y0) * ppm)))
        self.alt = np.zeros((self.h, self.w), np.float32)
        self.oro = np.zeros((self.h, self.w), np.float32)
        self.S, self.YY = np.meshgrid((np.arange(self.w) + .5) / ppm, y0 + (np.arange(self.h) + .5) / ppm)   # fila 0 = abajo

    def trazo(self, pts, anchos, alto=0.0032, oro=1.0):
        pts = np.asarray(pts, float)
        for sg in (1, -1):                       # el trazo que cruza el eje de simetría se completa solo
            for (s, y), w in zip(pts, anchos):
                s = s * sg
                if w * self.ppm < 0.5 or s < -w:
                    continue
                i0, i1 = int((s - w) * self.ppm), int((s + w) * self.ppm) + 2
                j0, j1 = int((y - w - self.y0) * self.ppm), int((y + w - self.y0) * self.ppm) + 2
                i0, j0, i1, j1 = max(0, i0), max(0, j0), min(self.w, i1), min(self.h, j1)
                if i0 >= i1 or j0 >= j1:
                    continue
                d = np.hypot(self.S[j0:j1, i0:i1] - s, self.YY[j0:j1, i0:i1] - y) / w
                h = np.sqrt(np.clip(1 - d * d, 0, 1)) * alto * min(1.0, 0.35 + w / 0.006)
                np.maximum(self.alt[j0:j1, i0:i1], h, out=self.alt[j0:j1, i0:i1])
                if oro:
                    np.maximum(self.oro[j0:j1, i0:i1], np.clip((1 - d) * w * self.ppm, 0, 1), out=self.oro[j0:j1, i0:i1])

    def rama(self, s, y, ang, largo, k0, k1, w, hojas=4, nivel=0, alto=0.0034):
        """Tallo de acanto: engorda, se enrolla y echa hojas alternas."""
        n = max(24, int(largo / 0.0009))
        t = np.linspace(0, 1, n)
        a = math.radians(ang) + np.cumsum((k0 + (k1 - k0) * t**1.6) * largo / n)
        P = np.stack([s + np.cumsum(np.cos(a)) * largo / n, y + np.cumsum(np.sin(a)) * largo / n], -1)
        W = w * np.power(np.sin(np.pi * np.clip(0.16 + 0.80 * t, 0, 1)), 0.75)
        self.trazo(P, W, alto)
        self.trazo(P[-1:], [w * 0.95], alto * 1.15)            # voluta: botón final
        if nivel < 1:
            for h in range(hojas):
                i = int(n * (0.16 + 0.62 * h / max(1, hojas - 1)))
                lado = 1 if h % 2 == 0 else -1
                self.rama(P[i, 0], P[i, 1], math.degrees(a[i]) + lado * 38, largo * (0.36 - 0.045 * h), -lado * 6, -lado * 46, w * 0.72, 0, nivel + 1, alto * 0.85)


PIEZAS = []       # cada una: nombre, malla ligera, malla detallada, lienzo, rect en el atlas


def rejilla(P, UV):
    nv, nu = P.shape[:2]
    idx = np.arange(nv * nu).reshape(nv, nu)
    q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    return P.reshape(-1, 3), q, UV.reshape(-1, 2)


def normales(P):
    du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0)
    n = np.cross(du, dv)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def anillo(nombre, radio, ybot, ytop, th0, th1, nu, nint, banda, ppm, dibujo=None, realce=0.0055, vuelo=None, su=DU, sv=DV, bandas=(1, 1)):
    """Placa que rodea el cuerpo, con contorno libre arriba y abajo y un reborde moldurado de oro."""
    ths = np.linspace(th0, th1, 721)
    ym = 0.5 * (np.mean(ybot(ths)) + np.mean(ytop(ths)))
    p = polar(ths, radio(ths, np.full_like(ths, ym)), np.full_like(ths, ym))
    arco = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    y0, y1 = ybot(ths).min() - 0.004, ytop(ths).max() + 0.004
    L = Lienzo(arco[-1], y0, y1, ppm)

    def comp(f, th):       # ancho vertical necesario para que la banda mida lo mismo en contornos inclinados
        e = 0.5
        ds = np.interp(np.clip(th + e, th0, th1), ths, arco) - np.interp(np.clip(th - e, th0, th1), ths, arco)
        dy = f(np.clip(th + e, th0, th1)) - f(np.clip(th - e, th0, th1))
        return np.minimum(np.sqrt(1 + (dy / np.maximum(ds, 1e-6))**2), 2.6)

    thp = np.interp(L.S[0], arco, ths)
    bb, bt = ybot(thp), ytop(thp)
    wb, wt = banda * comp(ybot, thp), banda * comp(ytop, thp)
    lim = 0.42 * (bt - bb)
    wb, wt = np.minimum(wb, lim), np.minimum(wt, lim)
    db, dt = (L.YY - bb) / wb, (bt - L.YY) / wt
    if dibujo:
        dibujo(L)
        dentro = np.clip(np.minimum((db - 1.10) * 8, (dt - 1.10) * 8), 0, 1)
        L.alt *= dentro
        L.oro *= dentro > 0.4
    if bandas[0]:
        L.oro = np.maximum(L.oro, (db < 1.0))
    if bandas[1]:
        L.oro = np.maximum(L.oro, (dt < 1.0))
    # Moldura: dos cordones y una media caña dentro de la banda
    for d, act in ((db, bandas[0]), (dt, bandas[1])):
        if act:
            m = (d > 0) & (d < 1)
            L.alt = np.where(m, 0.0016 * np.abs(np.cos(np.clip(d, 0, 1) * np.pi * 1.5))**0.7, L.alt)
    # Filo blanco paralelo a la banda
    for d, act in ((db, bandas[0]), (dt, bandas[1])):
        if act:
            L.alt = np.maximum(L.alt, 0.0010 * np.exp(-((d - 1.42) / 0.10)**2))

    def perfil(d):          # realce geométrico de la banda; d en anchos de banda desde el borde
        return realce * suave(-0.02, 0.22, d) * (1 - suave(0.80, 1.05, d))

    def construir(nth, densidad):
        th = np.linspace(th0, th1, nth)
        a, b = ybot(th), ytop(th)
        lm = 0.42 * (b - a)
        ab, at = np.minimum(banda * comp(ybot, th), lm), np.minimum(banda * comp(ytop, th), lm)
        kb = [0, .22, .80, 1.06]
        filas = []           # (tipo, valor): distancia al borde inferior, interior o al superior
        for i in range(3):
            filas += [('b', v) for v in np.linspace(kb[i], kb[i + 1], densidad, endpoint=False)]
        filas += [('m', v) for v in np.linspace(0, 1, nint * densidad + 1)]
        for i in (2, 1, 0):
            filas += [('t', v) for v in np.linspace(kb[i + 1], kb[i], densidad, endpoint=False)[1 if i == 2 and densidad > 1 else (1 if i == 2 else 0):]]
        filas += [('t', 0.0)]
        F, U = [], []
        u = np.interp(th, ths, arco) / arco[-1]

        def fila(y, hundir=0.0):
            d1, d2 = (y - a) / ab, (b - y) / at
            r = radio(th, y) + (perfil(d1) if bandas[0] else 0) + (perfil(d2) if bandas[1] else 0) - hundir
            if vuelo:
                r = r + vuelo(th, (y - a) / (b - a))
            return polar(th, r, y)
        for h, dy in ((0.011, 0.006), (0.004, 0.0)):          # canto inferior: grosor visible
            F.append(fila(a + dy, h)); U.append(np.stack([u, (a + 0.0015 - y0) / (y1 - y0)], -1))
        for t, v in filas:
            y = a + v * ab if t == 'b' else (b - v * at if t == 't' else (a + 1.06 * ab) * (1 - v) + (b - 1.06 * at) * v)
            F.append(fila(y)); U.append(np.stack([u, (y - y0) / (y1 - y0)], -1))
        for h, dy in ((0.004, 0.0), (0.011, 0.006)):
            F.append(fila(b - dy, h)); U.append(np.stack([u, (b - 0.0015 - y0) / (y1 - y0)], -1))
        return np.array(F), np.array(U)
    lo, hi = construir(nu, 1), construir((nu - 1) * su + 1, sv)
    PIEZAS.append(dict(nombre=nombre, lo=lo, hi=hi, L=L, y=(y0, y1)))
    return PIEZAS[-1]


def libre(nombre, f, nu, nv, ancho, alto, ppm, dibujo=None, su=8, sv=8, oro=0.0, nodos_v=None):
    """Placa libre f(s, t) -> xyz con s, t en [0, 1]."""
    L = Lienzo(ancho, 0, alto, ppm)
    L.oro += oro
    if dibujo:
        dibujo(L)

    def construir(a, b, dens):
        s = np.linspace(0, 1, a)
        t = np.linspace(0, 1, b)
        if nodos_v is not None:
            t = np.interp(np.linspace(0, len(nodos_v) - 1, (len(nodos_v) - 1) * dens + 1), np.arange(len(nodos_v)), nodos_v)
        S, T = np.meshgrid(s, t)
        return f(S, T), np.stack([S, T], -1)
    PIEZAS.append(dict(nombre=nombre, lo=construir(nu, nv, 1), hi=construir((nu - 1) * su + 1, (nv - 1) * sv + 1, sv), L=L, y=None))
    return PIEZAS[-1]


# ------------------------------------------------------------------ 1. coraza superior (pecho y espalda)
PPM = 2750 * TAM / 2048
grados = lambda xs, ys: (lambda th: curva(th, xs, ys))
c_top = grados([0, 18, 38, 50, 62, 75, 90, 105, 118, 130, 146, 180], [1.612, 1.622, 1.655, 1.664, 1.612, 1.515, 1.474, 1.500, 1.590, 1.662, 1.676, 1.668])
c_bot = grados([0, 14, 40, 90, 140, 166, 180], [1.392, 1.418, 1.440, 1.424, 1.438, 1.418, 1.398])


def d_coraza(L):
    A = L.ancho
    # Pecho: acantos que nacen de la quilla y abrazan los pectorales
    L.rama(0.006, 1.425, 62, 0.185, -6, -30, 0.0062, 5)
    L.rama(0.030, 1.448, 24, 0.170, 6, 34, 0.0054, 5)
    L.rama(0.012, 1.468, 74, 0.085, -10, -70, 0.0044, 2)
    L.rama(0.200, 1.480, 78, 0.115, 6, 46, 0.0050, 4)
    L.rama(0.085, 1.628, -10, 0.080, 14, 70, 0.0038, 2)
    # Espalda: simétrica respecto a la columna (s = A)
    B = Lienzo(A, L.y0, L.y1, L.ppm)
    B.rama(0.008, 1.425, 76, 0.200, -5, -34, 0.0064, 5)
    B.rama(0.030, 1.452, 26, 0.140, 8, 42, 0.0052, 4)
    B.rama(0.010, 1.535, 66, 0.135, -9, -46, 0.0052, 4)
    B.trazo(np.stack([np.zeros(60), np.linspace(1.42, 1.64, 60)], -1), 0.0052 * np.sin(np.linspace(0.3, 2.9, 60)))
    L.alt = np.maximum(L.alt, B.alt[:, ::-1])
    L.oro = np.maximum(L.oro, B.oro[:, ::-1])


anillo('coraza', r_coraza, c_bot, c_top, 0, 180, 41, 7, 0.0150, PPM, d_coraza)

# ------------------------------------------------------------------ 2. tres láminas de cintura, solapadas
for i, (y, sale) in enumerate([(1.306, -0.003), (1.342, 0.0025), (1.384, 0.005)]):
    pico = 0.020
    bot = grados([0, 16, 45, 90, 135, 164, 180], [y - pico, y - pico * 0.25, y + 0.004, y - 0.002, y + 0.004, y - pico * 0.2, y - pico * 0.8])
    top = (lambda b: (lambda th: b(th) * 0 + b(np.asarray(th, float)) + 0.066))(bot)

    def d_lama(L, i=i, y=y):
        L.rama(0.020, y + 0.020, 12, 0.110, 10, 60, 0.0040, 3)
        L.rama(0.165, y + 0.030, -4, 0.095, 8, 62, 0.0036, 3)
    anillo(f'lama_{i}', (lambda s: (lambda th, yy: r_cintura(th, yy) + s))(sale), bot, top, 0, 180, 29, 2, 0.0105, PPM * 0.80, d_lama,
           realce=0.0035, vuelo=lambda th, t, i=i: 0.0060 * (1 - t)**2 * (0.3 if i == 0 else 1) - 0.008 * suave(0.35, 1.0, t), bandas=(1, 0))

# ------------------------------------------------------------------ 3. gola: cuello alto abierto por delante
g_bot = grados([34, 90, 180], [1.648, 1.672, 1.650])
g_top = grados([34, 44, 90, 140, 180], [1.672, 1.704, 1.728, 1.752, 1.762])


def r_gola(th, y):
    base = curva(th, [34, 90, 180], [0.136, 0.138, 0.112])
    return base + 0.030 * suave(1.66, 1.77, y) + 0.004


anillo('gola', r_gola, g_bot, g_top, 34, 180, 19, 2, 0.0105, PPM * 0.75,
       lambda L: (L.rama(0.05, 1.690, 8, 0.10, 8, 66, 0.0036, 3), L.rama(0.19, 1.700, 14, 0.09, 8, 66, 0.0036, 3)), realce=0.0035, bandas=(0, 1))


# ------------------------------------------------------------------ 4. hombreras interiores que unen pecho y espalda
def y_trapecio(x, z):
    r, th = np.hypot(x, z - ZC), np.degrees(np.arctan2(x, z - ZC))
    ys = np.linspace(1.50, 1.70, 80)
    c = np.stack([cuerpo(th, np.full_like(r, v)) for v in ys], -1) >= r[..., None] - 0.002
    return np.where(c.any(-1), ys[np.where(c.any(-1), c.shape[-1] - 1 - np.argmax(c[..., ::-1], -1), 0)], 1.50)


def f_tirante(S, T):
    pf, pb = (polar(np.array(g), r_coraza(np.array(g), np.array(y)), np.array(y)) for g, y in ((49.0, 1.650), (131.0, 1.650)))
    z = pf[2] * (1 - S) + pb[2] * S
    ancho = 0.052 + 0.010 * np.cos(S * 2 * np.pi)
    borde = np.minimum(T, 1 - T)
    x = 0.137 + (np.clip(T, 0.0, 1.0) - 0.5) * ancho
    arco = np.sin(np.pi * np.clip(S, 0, 1)) ** 0.55
    y = 1.648 + 0.058 * arco + 0.006 * (1 - (2 * T - 1)**2)
    y = np.maximum(y, y_trapecio(x, z) + 0.010 * arco)
    return np.stack([x, y - 0.010 * (borde <= 0), z], -1)


def d_tirante(L):
    n = 80
    for t in (0.14, 0.86):
        L.trazo(np.stack([np.linspace(0, L.ancho, n), np.full(n, L.y1 * t)], -1), np.full(n, 0.0050), 0.0022)
    L.rama(0.02, L.y1 * .5, 0, 0.09, 8, 60, 0.0036, 2)


libre('tirante', f_tirante, 11, 6, 0.24, 0.062, PPM * 0.62, d_tirante, nodos_v=[0, .06, .25, .75, .94, 1])

# ------------------------------------------------------------------ 5. emblema: corazón alado
_ang, _yt, _xt = np.linspace(0, 88, 265), np.linspace(1.40, 1.72, 161), np.linspace(0, 0.24, 193)
_tab = np.empty((len(_yt), len(_xt)))             # ángulo que cae en cada (y, x) visto de frente
for _k, _v in enumerate(_yt):
    _X = r_coraza(_ang, np.full_like(_ang, _v)) * np.sin(np.radians(_ang))
    _m = int(np.argmax(_X))
    _tab[_k] = np.interp(_xt, _X[:_m + 1], _ang[:_m + 1])


def sobre_pecho(x, y, h):
    """Punto a distancia h de la coraza, dado (x, y) visto de frente (x >= 0)."""
    x, y, h = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(h, float))
    i = np.clip(x / _xt[1], 0, len(_xt) - 1.001); j = np.clip((y - _yt[0]) / (_yt[1] - _yt[0]), 0, len(_yt) - 1.001)
    i0, j0 = i.astype(int), j.astype(int); a, b = i - i0, j - j0
    t = (_tab[j0, i0] * (1 - a) + _tab[j0, i0 + 1] * a) * (1 - b) + (_tab[j0 + 1, i0] * (1 - a) + _tab[j0 + 1, i0 + 1] * a) * b
    P = lambda th, v: polar(th, r_coraza(np.abs(th), v), v)
    p, e = P(t, y), 0.6
    n = np.cross(P(t + e, y) - P(t - e, y), P(t, y + .004) - P(t, y - .004))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return p + n * h[..., None]


CORAZON = (0.0, 1.538)


def pluma(nombre, x0, y0, ang, largo, ancho, curv, capa):
    n = 40
    t = np.linspace(0, 1, n)
    a = math.radians(ang) + curv * t**1.3
    cx, cy = x0 + np.cumsum(np.cos(a)) * largo / n, y0 + np.cumsum(np.sin(a)) * largo / n

    def f(S, T):
        px, py, pa = np.interp(S, t, cx), np.interp(S, t, cy), np.interp(S, t, a)
        w = ancho * np.power(np.clip(np.sin(np.pi * np.power(S * 0.985 + 0.012, 0.62)), 0, 1), 0.62)
        c = np.clip(2 * T - 1, -1, 1)
        x, y = px - np.sin(pa) * c * w, py + np.cos(pa) * c * w
        h = 0.0045 + capa + 0.0062 * (1 - np.abs(c)**1.5) + 0.010 * S**2 - 0.0060 * (np.abs(c) >= 1)
        return sobre_pecho(np.maximum(x, 0.0008), y, h)

    def d(L):
        m = 90
        L.trazo(np.stack([np.linspace(0, L.ancho * .97, m), np.full(m, L.y1 / 2)], -1), np.linspace(0.0030, 0.0009, m), 0.0016)
        for k in range(7):             # barbas de la pluma
            s0 = L.ancho * (0.10 + 0.125 * k)
            for sg in (1, -1):
                q = np.linspace(0, 1, 26)
                L.trazo(np.stack([s0 + q * L.ancho * 0.13, L.y1 / 2 + sg * q**0.85 * L.y1 * 0.5], -1), 0.0008 * (1 - 0.6 * q), 0.0004)
    libre(nombre, f, 7, 5, largo, ancho * 2, PPM * 0.72, d, su=6, sv=6, oro=1.0, nodos_v=[0, .10, .5, .90, 1])


# De abajo arriba: primarias largas, secundarias y coberteras, cada capa por encima de la anterior
for i in range(6):
    u = i / 5
    pluma(f'prim_{i}', 0.030 + 0.012 * u, 1.514 + 0.030 * u, -8 + 47 * u, 0.120 + 0.034 * math.sin(math.pi * (0.25 + 0.6 * u)), 0.0132, 0.42, 0.0015 * i)
for i in range(5):
    u = i / 4
    pluma(f'secu_{i}', 0.026 + 0.010 * u, 1.522 + 0.028 * u, 2 + 46 * u, 0.074 + 0.020 * math.sin(math.pi * (0.25 + 0.6 * u)), 0.0114, 0.50, 0.0085 + 0.0012 * i)
for i in range(4):
    u = i / 3
    pluma(f'cobe_{i}', 0.022 + 0.006 * u, 1.530 + 0.024 * u, 10 + 48 * u, 0.044 + 0.010 * math.sin(math.pi * u), 0.0098, 0.55, 0.0150 + 0.0010 * i)


def corazon(phi, k):
    """Contorno de corazón, mitad derecha: phi 0 = hendidura superior, pi = punta."""
    x = 16 * np.sin(phi)**3
    y = 13 * np.cos(phi) - 5 * np.cos(2 * phi) - 2 * np.cos(3 * phi) - np.cos(4 * phi)
    return CORAZON[0] + x * k / 16, CORAZON[1] + (y + 2.5) * k / 16


_zc = sobre_pecho(np.array([0.0]), np.array([CORAZON[1]]), np.array([0.0]))[0]


def f_marco(S, T):
    q = 2 * np.pi * T
    k = 0.0375 + 0.0068 * np.cos(q)
    x, y = corazon(np.pi * S, k)
    z = _zc[2] + 0.024 + 0.0062 * np.sin(q) - 0.22 * np.abs(x)
    return np.stack([x, y, z], -1)


def d_marco(L):
    n = 26
    for i in range(n):
        L.trazo([[L.ancho * (i + .5) / n, L.y1 * 0.27]], [0.0017], 0.0014)


libre('marco', f_marco, 17, 7, 0.13, 0.036, PPM * 0.9, d_marco, su=6, sv=6, oro=1.0)


# ------------------------------------------------------------------ atlas
def empaquetar():
    orden = sorted(PIEZAS, key=lambda p: -p['L'].h)
    esc = 1.0
    while True:
        x = y = alto = 0
        ok, pad = True, 10 * TAM / 2048
        for p in orden:
            w, h = p['L'].w * esc + pad, p['L'].h * esc + pad
            if w > TAM:
                ok = False; break
            if x + w > TAM:
                x, y, alto = 0, y + alto, 0
            if y + h > TAM:
                ok = False; break
            p['rect'] = (x + pad / 2, y + pad / 2, p['L'].w * esc, p['L'].h * esc)
            x += w; alto = max(alto, h)
        if ok:
            return esc
        esc *= 0.985


ESC = empaquetar()
print(f'[{time.time()-T0:5.1f}s] {len(PIEZAS)} placas, escala de atlas {ESC:.2f}', flush=True)

# ------------------------------------------------------------------ mallas en Blender
bpy.ops.wm.read_factory_settings(use_empty=True)
esc = bpy.context.scene
esc.render.engine = 'CYCLES'
esc.cycles.device = 'CPU'
esc.render.bake.margin = 8


def a_blender(P):
    return np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)


def crear(nombre, P, caras, uv, mat):
    me = bpy.data.meshes.new(nombre)
    n = len(caras)
    me.vertices.add(len(P)); me.vertices.foreach_set('co', a_blender(P).astype(np.float32).ravel())
    me.loops.add(n * 4); me.loops.foreach_set('vertex_index', caras.astype(np.int32).ravel())
    me.polygons.add(n); me.polygons.foreach_set('loop_start', np.arange(0, n * 4, 4, dtype=np.int32))
    me.update(calc_edges=True)
    capa = me.uv_layers.new(name='UVMap')
    v = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', v)
    capa.data.foreach_set('uv', uv[v].astype(np.float32).ravel())
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    me.materials.append(mat)
    me.update()
    o = bpy.data.objects.new(nombre, me)
    esc.collection.objects.link(o)
    return o


mat = bpy.data.materials.new('Dinastia_Placa'); mat.use_nodes = True
nt = mat.node_tree
img_nodo = nt.nodes.new('ShaderNodeTexImage')
pos_mat = bpy.data.materials.new('pos'); pos_mat.use_nodes = True


def imagen(n, color=(0, 0, 0, 1)):
    im = bpy.data.images.new(n, TAM, TAM, float_buffer=True, is_data=True)
    im.generated_color = color
    return im


IM = {'tan': imagen('tan', (.5, .5, 1, 1)), 'obj': imagen('obj'), 'ao': imagen('ao', (1, 1, 1, 1))}
ALT, ORO, GRAD, OCUPA = (np.zeros((TAM, TAM), np.float32) for _ in range(4))
bajas = []
for p in PIEZAS:
    x, y, w, h = p['rect']
    L = p['L']
    # Lienzos -> atlas
    X0, Y0, X1, Y1 = int(x), int(y), int(math.ceil(x + w)), int(math.ceil(y + h))
    red = lambda M: np.asarray(Image.fromarray(M).resize((X1 - X0, Y1 - Y0), Image.LANCZOS if ESC < 1 else Image.BICUBIC))
    ALT[Y0:Y1, X0:X1], ORO[Y0:Y1, X0:X1] = red(L.alt), red(L.oro.astype(np.float32))
    GRAD[Y0:Y1, X0:X1] = np.linspace(0, 1, Y1 - Y0)[:, None] if p['y'] else (np.linspace(0.05, 0.95, X1 - X0)[None] if p['nombre'][:4] in ('prim', 'secu', 'cobe') else 0.7)
    OCUPA[Y0:Y1, X0:X1] = 1

    uvm = lambda U: np.stack([(x + U[..., 0] * w) / TAM, (y + np.clip(U[..., 1], 0, 1) * h) / TAM], -1)
    P, U = p['lo']
    V, C, T = rejilla(P, uvm(U))
    p['obj_lo'] = crear(p['nombre'], V, C, T, mat)
    Ph, Uh = p['hi']
    # Relieve: se levanta la malla detallada según el lienzo
    i = np.clip((Uh[..., 0] * L.w).astype(int), 0, L.w - 1)
    j = np.clip((Uh[..., 1] * L.h).astype(int), 0, L.h - 1)
    suavizada = gauss(L.alt, 1.1)
    Ph = Ph + normales(Ph) * suavizada[j, i][..., None]
    V, C, T = rejilla(Ph, uvm(Uh))
    p['obj_hi'] = crear(p['nombre'] + '_hi', V, C, T, pos_mat)
    bajas.append(p['obj_lo'])

for o in bajas:
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
    m = o.modifiers.new('tri', 'TRIANGULATE'); bpy.ops.object.modifier_apply(modifier=m.name)
    o.data.set_sharp_from_angle(angle=math.radians(62))
print(f'[{time.time()-T0:5.1f}s] mallas: ligera {sum(len(o.data.polygons) for o in bajas)} tri (mitad), detallada {sum(len(p["obj_hi"].data.polygons) for p in PIEZAS)} caras', flush=True)

# ------------------------------------------------------------------ horneado en Cycles
for p in PIEZAS:
    p['obj_lo'].hide_render = p['obj_hi'].hide_render = True


def hornear(clave, tipo, **k):
    img_nodo.image = IM[clave]; nt.nodes.active = img_nodo
    bpy.ops.object.bake(type=tipo, use_clear=False, margin=8, **k)


esc.cycles.samples = 4
for p in PIEZAS:
    lo, hi = p['obj_lo'], p['obj_hi']
    lo.hide_render = hi.hide_render = False
    bpy.ops.object.select_all(action='DESELECT'); hi.select_set(True); lo.select_set(True)
    bpy.context.view_layer.objects.active = lo
    k = dict(use_selected_to_active=True, cage_extrusion=0.007, max_ray_distance=0.016)
    hornear('tan', 'NORMAL', normal_space='TANGENT', **k)
    hornear('obj', 'NORMAL', normal_space='OBJECT', **k)
    lo.hide_render = hi.hide_render = True
print(f'[{time.time()-T0:5.1f}s] normales horneadas', flush=True)

# Oclusión con todo el peto montado (más su reflejo y el cuerpo)
espejo = []
for o in bajas:
    o.hide_render = False
    c = o.copy(); c.data = o.data.copy(); c.scale.x = -1; esc.collection.objects.link(c); espejo.append(c)
th, yy = np.meshgrid(np.linspace(-180, 180, 73), np.linspace(1.13, 1.71, 40))
V, C, _ = rejilla(polar(th, cuerpo(np.abs(th), yy), yy), np.zeros(th.shape + (2,)))
espejo.append(crear('cuerpo', V, C, np.zeros((len(V), 2)), pos_mat))
mundo = bpy.data.worlds.new('m'); esc.world = mundo
mundo.light_settings.distance = 0.10
esc.cycles.samples = 24 if RAPIDO else 96
bpy.ops.object.select_all(action='DESELECT')
for o in bajas:
    o.select_set(True)
bpy.context.view_layer.objects.active = bajas[0]
hornear('ao', 'AO')
print(f'[{time.time()-T0:5.1f}s] oclusión horneada', flush=True)


def leer(k):
    a = np.empty(TAM * TAM * 4, np.float32); IM[k].pixels.foreach_get(a)
    return a.reshape(TAM, TAM, 4)[..., :3]


# ------------------------------------------------------------------ pintura
def blur(M, r):
    return gauss(M, r * TAM / 2048)


def hexa(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def rampa(t, paradas):
    ts, cs = [p[0] for p in paradas], np.array([hexa(p[1]) for p in paradas])
    return np.stack([np.interp(t, ts, cs[:, k]) for k in range(3)], -1)


N = leer('obj') * 2 - 1
N = np.stack([N[..., 0], N[..., 2], -N[..., 1]], -1)            # de ejes de Blender a los del estudio
N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
AO = np.clip(leer('ao')[..., 0], 0, 1)
cav = blur(ALT, 5) - ALT                                        # >0 en los fondos junto al relieve
hueco = np.clip(cav / 0.0009, 0, 1)
filo = np.clip((ALT - blur(ALT, 2.2)) / 0.00045, 0, 1)
frente = np.where(np.abs(N[..., 2:3]) > 0, np.sign(N[..., 2:3]), 1)[..., 0]
luz = N[..., 1] * 0.62 + np.abs(N[..., 2]) * 0.52 + N[..., 0] * 0.12     # luz pintada: alta y frontal (o dorsal, en la espalda)
rng = np.random.default_rng(5)


def ruido(px, inclinado=0.0):
    k = max(2, int(TAM / px))
    a = Image.fromarray(rng.random((k, k)).astype(np.float32)).resize((TAM, TAM), Image.BICUBIC)
    return np.asarray(a)


# Pinceladas diagonales de nácar (frías y rosadas)
yy, xx = np.mgrid[0:TAM, 0:TAM] * 2048 / TAM
onda = np.sin((xx * 0.55 + yy) * 0.030 + 5.5 * ruido(300)) * 0.5 + 0.5
onda2 = np.sin((xx * 0.75 - yy * 0.4) * 0.055 + 7 * ruido(220)) * 0.5 + 0.5
abierto = suave(0.10, 0.95, AO)
g = suave(0.0, 0.85, GRAD)
L_b = np.clip(0.10 + 0.80 * suave(-0.45, 0.95, luz) * (0.62 + 0.38 * g) + 0.10 * (onda2 - 0.5), 0, 1) * (0.35 + 0.65 * abierto)
L_b = np.clip(L_b - 0.45 * hueco + 0.28 * filo, 0, 1)
blanco = rampa(L_b, [(0, '#352b45'), (.28, '#696c8c'), (.55, '#a9b0c6'), (.80, '#dfe2ea'), (1, '#ffffff')])
rosa = (onda * 0.55 + 0.45 * suave(0.2, -0.5, N[..., 1]))[..., None] * 0.30
blanco = blanco * (1 - rosa) + blanco * np.array([1.0, 0.80, 0.77]) * rosa
L_o = np.clip(0.10 + 0.86 * suave(-0.35, 0.98, luz) * (0.58 + 0.46 * g) + 0.10 * (onda - 0.5), 0, 1) * (0.40 + 0.60 * abierto)
L_o = np.clip(L_o - 0.40 * hueco + 0.42 * filo, 0, 1)
dorado = rampa(L_o, [(0, '#26100f'), (.25, '#592517'), (.52, '#8f4629'), (.76, '#bb7146'), (.92, '#eab786'), (1, '#ffe9c6')])
M = np.clip(ORO, 0, 1)[..., None]
sombra = np.clip(blur(ORO, 6) * 1.5, 0, 1)[..., None] * (1 - M)  # contorno oscuro bajo cada adorno
blanco = blanco * (1 - 0.55 * sombra) + blanco * np.array([.62, .45, .50]) * 0.55 * sombra
COL = np.clip(blanco * (1 - M) + dorado * M, 0, 1)
ORM = np.stack([0.4 + 0.6 * AO, 0.50 - 0.10 * M[..., 0] + 0.15 * hueco, 0.22 + 0.22 * M[..., 0]], -1)
TAN = leer('tan')


def guardar(nombre, A, calidad, tam=None):
    im = Image.fromarray((np.clip(A[::-1], 0, 1) * 255 + .5).astype(np.uint8))
    if tam and tam != im.width:
        im = im.resize((tam, tam), Image.LANCZOS)
    r = os.path.join(TMP, nombre + '.jpg'); im.save(r, quality=calidad, subsampling=0)
    return r


rutas = {'col': guardar('Dinastia_color', COL, 90), 'nor': guardar('Dinastia_normal', TAN, 90, min(TAM, 1024)), 'orm': guardar('Dinastia_orm', ORM, 84, min(TAM, 1024))}
print(f'[{time.time()-T0:5.1f}s] texturas pintadas', flush=True)

# ------------------------------------------------------------------ gema (geometría propia, facetada)
for o in espejo:
    bpy.data.objects.remove(o)
for p in PIEZAS:
    bpy.data.objects.remove(p['obj_hi'])
gem = bpy.data.materials.new('Dinastia_Rubi'); gem.use_nodes = True
b = gem.node_tree.nodes['Principled BSDF']
b.inputs['Base Color'].default_value = (0.62, 0.012, 0.05, 1)
b.inputs['Metallic'].default_value, b.inputs['Roughness'].default_value = 0.1, 0.12
b.inputs['Emission Color'].default_value = (0.55, 0.01, 0.06, 1); b.inputs['Emission Strength'].default_value = 0.35
nphi = 9
filas = []
for k, dz in ((0.0345, 0.022), (0.0265, 0.033), (0.0150, 0.0365)):
    x, y = corazon(np.pi * np.linspace(0, 1, nphi), k)
    y = CORAZON[1] + 0.002 + (y - CORAZON[1] - 0.002)
    filas.append(np.stack([x, y, _zc[2] + dz - 0.22 * x], -1))
filas.append(np.repeat([[0, CORAZON[1] + 0.004, _zc[2] + 0.0375]], nphi, 0))
G = np.array(filas)[:, ::-1]
V, C, T = rejilla(G, np.zeros(G.shape[:2] + (2,)))
ogema = crear('gema', V, C, T, gem)
ogema.data.polygons.foreach_set('use_smooth', [False] * len(ogema.data.polygons))

# ------------------------------------------------------------------ material final, espejo y exportación
nt.nodes.clear()
sal, bs = nt.nodes.new('ShaderNodeOutputMaterial'), nt.nodes.new('ShaderNodeBsdfPrincipled')
nt.links.new(bs.outputs[0], sal.inputs[0])
tex = {}
for k, r in rutas.items():
    n = nt.nodes.new('ShaderNodeTexImage'); n.image = bpy.data.images.load(r); n.image.colorspace_settings.name = 'sRGB' if k == 'col' else 'Non-Color'
    tex[k] = n
sep, nm = nt.nodes.new('ShaderNodeSeparateColor'), nt.nodes.new('ShaderNodeNormalMap')
nt.links.new(tex['col'].outputs[0], bs.inputs['Base Color'])
nt.links.new(tex['orm'].outputs[0], sep.inputs[0])
nt.links.new(sep.outputs[1], bs.inputs['Roughness']); nt.links.new(sep.outputs[2], bs.inputs['Metallic'])
nt.links.new(tex['nor'].outputs[0], nm.inputs['Color']); nt.links.new(nm.outputs[0], bs.inputs['Normal'])
mat.use_backface_culling = gem.use_backface_culling = False

bpy.ops.object.select_all(action='DESELECT')
for o in bajas:
    o.select_set(True)
bpy.context.view_layer.objects.active = bajas[0]; bpy.ops.object.join()
placa = bpy.context.view_layer.objects.active
placa.name = placa.data.name = 'Torso_Dinastia_placa'; ogema.name = ogema.data.name = 'Torso_Dinastia_rubi'
raiz = bpy.data.objects.new('CreadorHumano_hombre', None); hueso = bpy.data.objects.new('Torso', None)
for e in (raiz, hueso):
    esc.collection.objects.link(e)
hueso.parent = raiz
desp = Vector((HUESO[0], -HUESO[2], HUESO[1]))
hueso.location = desp
for o in (placa, ogema):
    for v in o.data.vertices:                    # el eje, exacto: sin rendija al reflejar
        if abs(v.co.x) < 0.0006:
            v.co.x = 0
    m = o.modifiers.new('espejo', 'MIRROR'); m.use_axis[0] = True; m.use_clip = True; m.merge_threshold = 0.0004
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier='espejo')
    for v in o.data.vertices:
        v.co -= desp
    o.parent = hueso
hueso['caja_torso'] = json.dumps(REF['caja_torso'])
os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=SALIDA, export_format='GLB', export_yup=True, export_apply=True, export_image_format='JPEG', export_jpeg_quality=90,
                          export_tangents=False, export_animations=False, export_skins=False, export_extras=True)
tris = sum(len(p.vertices) - 2 for o in (placa, ogema) for p in o.data.polygons)
print(f'[{time.time()-T0:5.1f}s] {SALIDA}: {tris} triángulos, {os.path.getsize(SALIDA)/1e6:.2f} MB', flush=True)
