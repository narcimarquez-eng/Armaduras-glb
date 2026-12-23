"""Piezas en volumen que comparten varios conjuntos: capucha, cristales, plumas, esferas, sombrero y halo.

Todas devuelven posiciones en metros y ejes de Blender (x a la izquierda del personaje, -y delante, z arriba).
"""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch

from enrollar import cordon, polar, rad
from hoja_placas import suave

YC = 1.895                                         # altura de la frente, donde se apoya la capucha


def punto_capucha(a, f):
    """a: de -1 a 1, de un lado del cuello al otro por encima de la cabeza; f: de 0 (borde de la cara) a 500 (nuca)."""
    a, f = np.broadcast_arrays(np.clip(a, -1.02, 1.02), f); s = np.sign(a); q = np.abs(a); arco = .56; ph = np.clip(q / arco, 0, 1) * np.pi / 2; baja = np.clip((q - arco) / (1 - arco), 0, 1.05); t = np.clip(f / 500., 0, 1); ti = .30      # hasta ti, recto
    de = np.clip(1 - t / ti, 0, 1); R = .119 - .026 * suave(.35, 1, baja) - .034 * de**1.3 * (1 - .4 * baja); alto = .130 + .010 * np.cos(ph)**6 - .044 * de**1.4; ps = np.clip((t - ti) / (1 - ti), 0, 1) * np.pi / 2
    k = np.cos(ps)**.80; x = s * R * np.sin(ph) * k; y = YC + alto * np.cos(ph) * k - .160 * baja; vue = np.cos(ph)
    z = .058 + de * (.086 * vue**.8 + .050 - .066 * baja) - (.158 - .030 * baja) * np.sin(ps) - .030 * vue**3 * np.sin(2 * ps)**2; y = y + .022 * vue**3 * np.sin(2 * ps)**2 + .010 * de * vue**8; return x, -z, y


def tela_capucha(u):
    """Lleva el dibujo (1100 columnas, la 550 es la costura de arriba) a la forma de la capucha; u: metros por píxel de altura."""
    def capucha(c, f, h):
        a = (c - 550) / 526; P = np.stack(punto_capucha(a, f), -1); da = np.stack(punto_capucha(a + .01, f), -1) - np.stack(punto_capucha(a - .01, f), -1); df = np.stack(punto_capucha(a, np.minimum(f + 4, 494)), -1) - np.stack(punto_capucha(a, np.clip(f - 4, 0, 486)), -1); n = np.cross(da, df); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        w = np.where((n * (P - [0, .02, YC - .03])).sum(-1, keepdims=True) < 0, -1, 1); return P + n * w * (h * u * suave(500, 455, f))[..., None]
    return capucha


def _ejes(d):
    d = np.asarray(d, float); d = d / np.linalg.norm(d); a = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0]); a /= np.linalg.norm(a); return d, a, np.cross(d, a)


def cristal(T, nombre, p, d, largo, a, R, grupo='', giro=0.0, hombro=.62, fino=(12, 13)):
    """Prisma de seis caras acabado en punta: nace en p y crece hacia d."""
    p = np.asarray(p, float); d, A, B = _ejes(d)
    def f(U, V):
        t = 2 * np.pi * V + giro; q = np.cos(np.pi / 6) / np.cos((2 * np.pi * V + 1e-6) % (np.pi / 3) - np.pi / 6); w = a * np.interp(U, [0, .10, hombro, 1], [.55, .92, 1, .015]); return p + d * (largo * U)[..., None] + A * (w * q * np.cos(t))[..., None] + B * (w * q * np.sin(t))[..., None]
    T.anadir_tira(nombre, f, fino, (61, 91), R); T.piezas[-1]['grupo'] = grupo


def esfera(T, nombre, c, r, R, grupo='', fino=(13, 21)):
    c = np.asarray(c, float); r = np.broadcast_to(np.asarray(r, float), 3)
    T.anadir_tira(nombre, lambda U, V: c + np.stack([r[0] * np.sin(np.pi * U) * np.cos(2 * np.pi * V), r[1] * np.sin(np.pi * U) * np.sin(2 * np.pi * V), r[2] * np.cos(np.pi * U)], -1), fino, (91, 121), R); T.piezas[-1]['grupo'] = grupo


def rama(T, nombre, P, a, R, grupo='', lados=9, n=16):
    """Tallo en volumen por los puntos P; a: grosor en la raíz y en la punta."""
    P = np.asarray(P, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); t = np.linspace(0, L[-1], 26); Q = np.stack([Pch(L, P[:, i])(t) for i in range(3)], 1); u = t / L[-1]
    T.anadir_tira(nombre, cordon(Q, a[0] + (a[1] - a[0]) * u**.8), (n, lados), (121, 41), R); T.piezas[-1]['grupo'] = grupo


def sombrero(T, cabeza, C0, u):
    """Mapas de un sombrero de ala ancha y copa en pico caída hacia atrás: «copa» (fila 0, la punta) y «ala» (fila 0, la cinta)."""
    ALTO, PIC = 1.955, .36
    def copa(c, f, h):
        th = (c - 550) / 550 * 180.6; v = np.clip(1 - f / 700., 0, 1); base = cabeza(th, 1.955) + .010; r = base * np.interp(v, [0, .12, .35, .6, .82, 1], [1, .93, .66, .38, .18, .02]) + .004 * np.sin(v * 38 + 2 * np.sin(rad(th))) * suave(.12, .4, v) * suave(1, .8, v)
        eje_y = .0 + .20 * v**2.1; eje_z = ALTO + PIC * (v - .30 * v**3.2); P = polar(th, r + h * u, 0 * r, C0); P[..., 1] += eje_y; P[..., 2] = eje_z + .10 * v * (P[..., 1] - eje_y) * -1.2 - (.004 + .012 * (1 - np.cos(rad(th)))) * suave(.30, 0, v); return P       # la cinta baja con el ala por detrás
    def ala(g):
        def f(c, q, h):
            th = g + (c - 550) / 550 * 90.5; t = np.clip(q / 420., 0, 1); r = cabeza(th, 1.955) + .006 + .165 * t * (1 - .10 * np.cos(rad(th))); z = ALTO + .004 + .030 * t**1.4 * np.cos(rad(2 * th)) - .042 * t**1.6 + .012 * np.sin(rad(3 * th + 40)) * t**2; P = polar(th, r, 0 * r, C0); P[..., 2] = z + h * u + .012 * (1 - np.cos(rad(th))) * -1; return P
        return f
    return copa, ala


def madera(T, R, col, vetas=26):
    """Corteza: rellena un rectángulo del atlas con vetas a lo largo de las filas."""
    x, y, w, h = R; F, C = np.mgrid[0:h, 0:w].astype(float); g = np.random.default_rng(6); o = C / w * 2 * np.pi; v = np.sin(vetas / 2 * 2 * o + 3 * np.sin(F / 60 + 2 * np.sin(o)) + 1.5 * np.sin(F / 23)); v = v + .5 * np.sin(vetas * o * 2 + 2 * np.sin(F / 41)); r = g.random((h, w)); k = np.clip(.5 + .33 * v, 0, 1)
    T.pegar(x, y, np.asarray(col) * (.50 + .75 * k + .08 * (r - .5))[..., None], cuero=np.ones((h, w))); T.ALTURA[y:y + h, x:x + w] = 5 * T.ESC * k
