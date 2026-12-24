"""Capas dibujadas que comparten los temas de mago: esclavinas y hombreras por hileras, plumas, pétalos, llamas y bordes."""
import copy
import functools

import numpy as np

from dibujo import CAPAS, ORO, dentro, espejar
from hoja_placas import suave


def largo(t): return np.interp(t, [0, 14, 45, 90, 135, 180], [255, 268, 306, 338, 408, 505])


def esclavina(B, Lienzo, capas, semilla=63):
    """capas: [(escala del largo, picos, grados libres delante, borde(v, i), pintar(D, P, puntos))], de abajo arriba; puntos: centros (x, y del bajo) de cada pico. Conserva el cuello."""
    V, M = B.esclavina(); D = Lienzo(1100, 700, semilla); th = lambda t: t * 6.0; T = np.zeros((700, 1100))
    for esc, n, corte, borde, pintar in capas:
        t = np.linspace(corte, 182, 500); v = (180 - t) / (180 - corte) * n + .5; P = D.poli([(1400, 0), (th(corte), 0)] + [(th(a), largo(a) * esc * borde(b % 1, int(b))) for a, b in zip(t, v)] + [(1400, largo(180) * esc)])
        c = [180 - (180 - corte) / n * i for i in range(n + 1)]; T = np.maximum(T, P); pintar(D, P, [(th(a), largo(a) * esc) for a in c])
    V['m'], M['m'] = D, D.al & (D.F < 690) & (D.C < th(180.2)); return V, M


def hombrera(Lienzo, capas):
    """capas: [(clave c|q|a, fila, medio ancho, picos, borde, pintar(D, P, cx, puntos), semilla)]."""
    V, M = {}, {}; cx = 480
    for k, fila, an, n, borde, pintar, sem in capas:
        D = Lienzo(960, 640, sem); x = np.linspace(-an, an, 400); v = (x + an) / (2 * an) * n; baja = lambda q: fila * (1 - .20 * (q / an)**2); P = D.poli([(cx + an, 0), (cx - an, 0)] + [(cx + a, baja(a) * borde(b % 1, int(b))) for a, b in zip(x, v)])
        pintar(D, P, cx, [(cx - an + 2 * an * (i + .5) / n, baja(-an + 2 * an * (i + .5) / n)) for i in range(n)]); V[k], M[k] = D, D.al & (P > .5)
    return V, M


# bordes: v recorre el pico de 0 a 1, i es su número
def recto(v, i=0): return .97 + 0 * v
def ondas(v, i=0): return .86 + .14 * np.sqrt(np.clip(1 - (2 * v - 1)**2, 0, 1))
def picos(v, i=0): return .74 + .26 * (1 - np.abs(2 * v - 1))
def lenguas(v, i=0): return .62 + (.38 if i % 2 == 0 else .26) * np.clip(1 - np.abs(2 * v - 1)**1.6, 0, 1)
def rotos(v, i=0): return .70 + .30 * np.abs(np.sin(v * 9.1 + i * 2.7)) * (1 - np.abs(2 * v - 1)) + .10 * np.sin(i * 5.1)


def contorno(P, w):
    P = np.asarray(P, float); n = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); w = np.asarray(w)[:, None]; return np.concatenate([P + n * w, (P - n * w)[::-1]]).tolist(), n


def linea(a, b, dob=0.0, n=22):
    """De a hasta b, con la panza desplazada `dob` píxeles."""
    a, b = np.asarray(a, float), np.asarray(b, float); t = np.linspace(0, 1, n)[:, None]; v = b - a; m = np.array([-v[1], v[0]]) / max(np.hypot(*v), 1e-6); return a + v * t + m * dob * np.sin(np.pi * t)


def ventana(D, P, margen):
    """Recorte del lienzo alrededor de los puntos P: se dibuja dentro y `vuelca` lo devuelve. None si cae fuera."""
    P = np.asarray(P, float); x0, y0 = np.maximum(np.floor(P.min(0) - margen), 0).astype(int); x1, y1 = np.minimum(np.ceil(P.max(0) + margen), (D.AN, D.AL)).astype(int)
    if x1 - x0 < 3 or y1 - y0 < 3: return None, None, None
    q = (slice(y0, y1), slice(x0, x1)); V = copy.copy(D); V.AN, V.AL = int(x1 - x0), int(y1 - y0); V.C, V.F = D.C[q] - x0, D.F[q] - y0
    for k in ('col', 'al', 'h', 'base') + CAPAS: setattr(V, k, getattr(D, k)[q].copy())
    return V, np.array([x0, y0], float), q


def vuelca(D, V, q):
    for k in ('col', 'al', 'h') + CAPAS: getattr(D, k)[q] = getattr(V, k)


def en_ventana(margen):
    """Dibuja sólo en el recorte que ocupa la figura: los puntos van primero y `donde` se recorta igual."""
    def deco(f):
        @functools.wraps(f)
        def g(D, P, *a, donde=None, **k):
            P = np.asarray(P, float); m = margen(P, *a, **k); V, o, q = ventana(D, P, m)
            if V is not None: f(V, P - o, *a, donde=None if donde is None else np.asarray(donde, float)[q], **k); vuelca(D, V, q)
        return g
    return deco


@en_ventana(lambda P, w, *a, **k: w + 9)
def pluma(D, P, w, nivel=0.0, col=(.05, .05, .07), raquis=None, capa='tela', filo=None, donde=None):
    """Pluma dibujada a lo largo de P, de la raíz a la punta."""
    u = np.linspace(0, 1, len(P)); W = w * (np.clip(u / .35, 0, 1)**.6 * .7 + .3) * np.sqrt(np.clip(1 - np.clip((u - .62) / .38, 0, 1)**2.2, 0, 1)) + .5; p, n = contorno(P, W); m = D.poli(p); m = m if donde is None else m * donde
    if (m > .5).sum() < 20: return m
    col = np.asarray(col, float); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); d0 = np.hypot(D.C - P[0][0], D.F - P[0][1]) / max(L, 1); D.placa(m, nivel, max(w * .7, 3), 5, capa, col * (.70 + .55 * np.clip(d0, 0, 1) + .12 * D.g.random())[..., None])
    for k in range(1, 12):
        j = int(k / 13 * len(P)); e = P[min(j + max(len(P) // 7, 1), len(P) - 1)] - P[j]
        for q in (1, -1): D.trazo([P[j], P[j] + e * .9 + n[j] * W[j] * .9 * q], [1.5, .5], -1.8, m, col * .45, capa, 0)
    if filo: D.ribete(m, filo, 2)
    D.trazo(P[:-2], np.linspace(max(w * .13, 1.5), .7, len(P) - 2), 3, m, col * 2.4 if raquis is None else np.asarray(raquis), capa if raquis is None else 'oro', .5); return m


@en_ventana(lambda P, w, *a, **k: w + 9)
def petalo(D, P, w, nivel, col, donde=None):
    """Pétalo ancho con escotadura en la punta."""
    u = np.linspace(0, 1, len(P)); W = w * np.sin(np.pi * np.clip(.10 + .80 * u, 0, 1))**.8 + .5; p, n = contorno(P, W); m = D.poli(p); m = m if donde is None else m * donde
    if (m > .5).sum() < 12: return m
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); d = np.clip(np.hypot(D.C - P[0][0], D.F - P[0][1]) / max(L, 1), 0, 1); D.placa(m, nivel, max(w * .5, 3), max(w * .22, 2), 'tela', np.asarray(col)[None, None] * (.55 + .55 * d)[..., None]); [D.trazo([P[2], P[len(P) * 3 // 4] + n[len(P) // 2] * w * q], [1.2, .5], -1.2, m, np.asarray(col) * .5, 'tela', 0) for q in (-.45, 0, .45)]; return m


def flor(D, x, y, r, col, centro=ORO, donde=None, giro=0.0, nivel=6): _flor(D, [(x, y)], r, col, centro, giro, nivel, donde=donde)


@en_ventana(lambda P, r, *a, **k: r * 1.3 + 9)
def _flor(D, P, r, col, centro, giro, nivel, donde=None):
    """Flor de cinco pétalos vista de frente."""
    x, y = P[0]
    z = float(D.h[int(np.clip(y, 0, D.AL - 1)), int(np.clip(x, 0, D.AN - 1))]) + nivel
    for i in range(5): a = 2 * np.pi * i / 5 - np.pi / 2 + giro; petalo(D, linea((x, y), (x + r * np.cos(a), y + r * np.sin(a)), 0, 12), r * .44, z + (i % 2) * 1.5, col, donde=donde)
    for i in range(7): a = 2 * np.pi * i / 7 + giro; D.trazo([(x, y), (x + r * .34 * np.cos(a), y + r * .34 * np.sin(a))], [max(r * .03, .8), max(r * .055, 1.1)], 2, donde, centro)
    D.trazo([(x, y), (x + .1, y)], max(r * .11, 1.6), 4, donde, centro)


def fuego(D, x, y, h, donde=None, fuera=(.62, .30, .05), dentro_=(1.0, .80, .40), nivel=5): _fuego(D, [(x, y)], h, fuera, dentro_, nivel, donde=donde)


@en_ventana(lambda P, h, *a, **k: h * 1.1 + 6)
def _fuego(D, P, h, fuera, dentro_, nivel, donde=None):
    """Llama encendida con la base en (x, y) y altura h."""
    x, y = P[0]
    z = float(D.h[int(np.clip(y - h * .3, 0, D.AL - 1)), int(np.clip(x, 0, D.AN - 1))]) + nivel
    for k, col in ((1.0, fuera), (.58, dentro_)):
        t = np.linspace(0, 1, 26); P = np.stack([x + h * .07 * np.sin(t * 5) * t, y - h * k * t], 1); p, _ = contorno(P, h * k * .24 * np.sin(np.pi * np.clip(t * .86 + .14, 0, 1))**.9 * (1 - .35 * t) + .4); m = D.poli(p); m = m if donde is None else m * donde; D._capa(m, np.asarray(col) * np.ones((D.AL, D.AN, 1)), gema=1.0); D.h = np.where(m > .5, np.maximum(D.h, z) + 1.5, D.h); D.al |= m > .5


def tunica(B, Lienzo, delante, detras=None, semilla=61):
    """Cambia el delantero (y, si se da, la espalda) de la túnica de mago: delante(D, C, cx) dibuja dentro del contorno C."""
    from dibujo import bez
    V, M = B.tunica(); cx = 480; sisa = [(300, 60)] + bez((300, 60), (300, 230), (350, 330), (466, 352))
    for v, f, cuello in (('f', delante, [(0, 150), (60, 118), (150, 20), (250, 10)]), ('b', detras, [(0, 6), (150, 0)])):
        if f is None: continue
        D = Lienzo(960, 1010, semilla + (v == 'b')); C = D.poli(espejar(cuello + sisa + [(466, 940), (240, 962), (0, 1000)], cx)); f(D, C, cx); V[v], M[v] = D, C > .5
    return V, M


def cruzado(D, C, cx, col, solapa, ancho=92, cruce=560):
    """Delantero cruzado de kimono: la solapa derecha monta sobre la izquierda."""
    from dibujo import bez
    for s, n in ((1, 8), (-1, 18)):
        borde = bez((cx + s * 150, 10), (cx + s * 96, 190), (cx - s * 40, cruce - 160), (cx - s * 150, cruce + 60), 40); P = D.poli([(cx + s * 480, -10), (cx + s * 150, -10)] + borde + [(cx - s * 170, 1010), (cx + s * 480, 1010)]) * C; D.pano(P, col, n, 6, 3, damasco=74)
        L, _ = contorno([(x + s * ancho * .42, y) for x, y in borde], np.full(40, ancho * .5)); L = D.poli(L) * P; D.pano(L, solapa, n + 5, 6, 4, damasco=40, contra=.8 if np.mean(solapa) > .2 else 1.4); D.ribete(L, 7, 4)


def jubon(Lienzo, delante, detras, semilla=91):
    """Jubón ligero con dibujo propio por delante y por detrás: f(D, C, cx) pinta dentro del contorno C."""
    from dibujo import bez
    V, M = {}, {}; cx = 480; sisa = [(300, 60)] + bez((300, 60), (300, 230), (350, 330), (466, 352))
    for v, f, cuello in (('f', delante, [(0, 150), (60, 118), (150, 20), (250, 10)]), ('b', detras, [(0, 6), (150, 0)])):
        D = Lienzo(960, 1010, semilla + (v == 'b')); C = D.poli(espejar(cuello + sisa + [(466, 960), (240, 976), (0, 1004)], cx)); f(D, C, cx); D.ribete(C, 10, 5, 1.0 * (D.F > 360)); V[v], M[v] = D, C > .5
    return V, M


def faja(D, C, cx, y0, y1, col, pliegues=5, nivel=14, dy=0):
    """Fajín plisado de lado a lado."""
    P = D.poli([(cx - 480, y0 + dy), (cx, y0 - 8), (cx + 480, y0 - dy), (cx + 480, y1 - dy), (cx, y1 + 8), (cx - 480, y1 + dy)]) * C; D.pano(P, col, nivel, 8, 5, contra=1.2); q = (D.F - y0 - 5 * np.sin(D.C / 90)) / max(y1 - y0, 1) * pliegues; b = np.sin(np.pi * (q % 1)); D.h += np.where(P > .5, 6 * b, 0); D.col = np.where((P > .5)[..., None], D.col * (.62 + .55 * b)[..., None], D.col); return P


def peto(Dragon, delante, detras, semilla=171):
    """Peto pesado: hojas de 960 × 1010 con el dibujo propio de cada tema; f(d, m, X)."""
    D, M = {}, {}
    for v, f, s in (('f', delante, 0), ('b', detras, 1)): d = Dragon(960, 1010, semilla + s); m = d.poli([(4, 0), (956, 0), (956, 1008), (4, 1008)]); f(d, m, 480); D[v], M[v] = d, m > .5
    return D, M


def disco(d, x, y, r): return np.clip(r - np.hypot(d.C - x, d.F - y) + .5, 0, 1)


def falda(base, Dragon, f, semilla=184):
    """Falda pesada del tema `base` con los dos paños (delante «d», 400 × 900; detrás «b», 660 × 760) dibujados por f(d, m, ancho, bajo)."""
    D, M = base()
    for k, w, h, y0 in (('d', 400, 900, 860), ('b', 660, 760, 725)): d = Dragon(w, h, semilla + ord(k) % 9); a = 14 if k == 'd' else 52; m = d.poli([(a, 4), (w - a, 4), (w - 8, h * .6), (w - 8, y0), (8, y0), (8, h * .6)]); q = f(d, m, w, y0); D[k], M[k] = d, (m if q is None else q) > .5
    return D, M
