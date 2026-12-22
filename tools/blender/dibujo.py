"""Láminas dibujadas por programa, en el estilo de las hojas del león (ver hoja_placas.py).

Para las piezas que no tienen hoja: placas de acero con ribete de oro, volutas, runas, gemas, remaches y correas, y
sellos recortados de las hojas que sí existen (el león, sus láminas en punta, los cuernos). Cada dibujo lleva color,
capas y altura, así que entra en el mismo taller que las hojas. Se pinta de abajo arriba: lo último tapa lo anterior.
Coordenadas en píxeles: x (columna) hacia la derecha, y (fila) hacia abajo.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from hoja_placas import leer_vista, rellenar, suave, volumen

ACERO, ORO, CUERO, GEMA, TINTA = (np.array(c) for c in ((.165, .175, .20), (.80, .64, .33), (.42, .24, .16), (.25, .68, .92), (.05, .04, .04)))
CAPAS = ('oro', 'gema', 'cuero', 'malla', 'tela', 'plata')


def bez(a, b, c, d, n=20):
    t = np.linspace(0, 1, n)[:, None]; a, b, c, d = (np.array(q, float) for q in (a, b, c, d))
    return ((1 - t)**3 * a + 3 * t * (1 - t)**2 * b + 3 * t * t * (1 - t) * c + t**3 * d).tolist()


def espejar(der, eje):
    """Contorno cerrado y simétrico a partir de su mitad derecha, de arriba abajo, en (dx, y)."""
    return [(eje + x, y) for x, y in der] + [(eje - x, y) for x, y in der[::-1]]


def dentro(m):
    """Distancia al contorno, sin los dientes de sierra de los píxeles."""
    b = m > .5; d = ndi.distance_transform_edt(b); return np.where(b, np.maximum(ndi.gaussian_filter(d - ndi.distance_transform_edt(~b), 1.6), .3), 0)


class Hoja:
    """Vista de una hoja existente, con su altura integrada y el relieve sobre la curva general del acero."""

    def __init__(s, carpeta, vista='frente', alto=42):
        V = leer_vista(carpeta, vista); s.V = V; V['h'] = volumen(V); m = V['al']
        b = m & ~ndi.binary_dilation(V['oro'], iterations=2); w = ndi.gaussian_filter(b * 1.0, 45); h = rellenar(V['h'], ndi.binary_erosion(m, iterations=3))
        g = ndi.gaussian_filter(np.where(b, h, 0), 45) / np.maximum(w, 1e-5); s.rel = np.clip(h - rellenar(g, w > 1e-3), -8, alto)

    def leon(s, caja):
        """Máscara de la cabeza del león: todo el oro que cabe entero en la caja (x0, x1, y0, y1)."""
        o = s.V['oro'] | s.V['gema']; lab, _ = ndi.label(o); m = np.zeros(o.shape, bool)
        for i, q in enumerate(ndi.find_objects(lab)):
            if q[1].start >= caja[0] and q[1].stop <= caja[1] and q[0].start >= caja[2] and q[0].stop <= caja[3]: m |= lab == i + 1
        m = ndi.binary_erosion(ndi.binary_fill_holes(ndi.binary_dilation(m, iterations=5)), iterations=2); lab, n = ndi.label(m)
        return lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))


class Dibujo:
    def __init__(s, an, al, semilla=1):
        s.AN, s.AL = an, al; s.F, s.C = np.mgrid[0:al, 0:an].astype(float); g = np.random.default_rng(semilla)
        ruido = sum(np.asarray(Image.fromarray(g.random((al // k + 2, an // (k * 2) + 2)).astype(np.float32)).resize((an, al), Image.BICUBIC)) * a for k, a in ((60, .5), (14, .3), (4, .2)))
        s.base = ACERO * (0.82 + 0.36 * ruido)[..., None]; s.col = s.base.copy(); s.al = np.zeros((al, an), bool); s.h = np.zeros((al, an)); s.g = g
        for k in CAPAS: setattr(s, k, np.zeros((al, an)))

    def V(s):
        return dict(col=np.clip(s.col, 0, 1), al=s.al, h=s.h, borde=1, **{k: np.clip(getattr(s, k), 0, 1) for k in CAPAS})

    # ------------------------------------------------------------------ formas
    def poli(s, pts):
        k = 4; im = Image.new('L', (s.AN * k, s.AL * k)); ImageDraw.Draw(im).polygon([(x * k, y * k) for x, y in pts], fill=255)
        return np.asarray(im.resize((s.AN, s.AL), Image.BOX)) / 255.0

    def _capa(s, a, col, **capas):
        """Mezcla un color con cobertura a y fija las capas en esa zona."""
        a = np.clip(a, 0, 1); s.col = s.col * (1 - a[..., None]) + col * a[..., None]
        for k in CAPAS: M = getattr(s, k); setattr(s, k, M * (1 - a) + capas.get(k, 0.0) * a)

    def _entintar(s, d, ancho=2.6, fuerza=.8):
        """Línea de tinta donde 0 < d < ancho."""
        s.col *= (1 - fuerza * suave(ancho + .8, ancho - .8, d) * (d > 0))[..., None]

    def placa(s, m, nivel=0.0, bisel=7, caida=3.0, capa=None, col=None):
        """Plancha nueva encima de lo que haya. nivel: altura (número o matriz)."""
        b = m > .5; fuera = ndi.distance_transform_edt(~b); s._entintar(np.where(s.al, fuera, 0), 4, .75)
        s._capa(m, s.base if col is None else col, **({capa: 1.0} if capa else {})); d = dentro(m)
        s.h = np.where(b, nivel - caida * (1 - np.sqrt(np.clip(d / bisel, 0, 1))), s.h); s.al |= b

    def ribete(s, m, w=12, alto=5.0, donde=None):
        """Marco de oro por dentro del contorno de m; donde: máscara que lo limita."""
        d = dentro(m) - .5; z = np.ones_like(d) if donde is None else donde * 1.0; b = (d > -.5) & (z > .5)
        p = np.sqrt(np.sin(np.pi * np.clip(d / w, 0, 1))); s._capa(np.clip(w - d + .5, 0, 1) * (d > -.5) * z, ORO * (0.62 + 0.38 * p)[..., None], oro=1.0)
        s.h += np.where(b & (d < w), alto * p, 0); s._entintar(np.where(b, d - w, 0))

    def _sdf(s, pts, w):
        P = np.asarray(pts, float); w = np.broadcast_to(np.asarray(w, float), len(P)); g = float(w.max()) + 6
        x0, y0 = np.maximum(np.floor(P.min(0) - g), 0).astype(int); x1, y1 = np.minimum(np.ceil(P.max(0) + g).astype(int), (s.AN, s.AL)); q = (slice(y0, y1), slice(x0, x1))
        X, Y = s.C[q], s.F[q]; D = np.full(X.shape, 1e3); W = np.ones(X.shape)
        for a, b, wa, wb in zip(P[:-1], P[1:], w[:-1], w[1:]):
            v = b - a; t = np.clip(((X - a[0]) * v[0] + (Y - a[1]) * v[1]) / max(v @ v, 1e-9), 0, 1); e = wa + (wb - wa) * t
            d = np.hypot(X - a[0] - t * v[0], Y - a[1] - t * v[1]) - e; m = d < D; D[m] = d[m]; W[m] = e[m]
        return q, D, W

    def trazo(s, pts, w=5.0, alto=4.0, donde=None, col=ORO, capa='oro', tinta=.8):
        """Cordón de medio círculo a lo largo de una curva; w: medio ancho (número o lista)."""
        q, d, W = s._sdf(pts, w); z = np.ones_like(d) if donde is None else (donde[q] > .5) * 1.0; a = np.clip(.5 - d, 0, 1) * z
        p = np.sqrt(np.clip(1 - ((d + W) / np.maximum(W, .6))**2, 0, 1)); f = np.zeros((s.AL, s.AN)); f[q] = a
        k = 1 - tinta * suave(3.2, 1.6, d) * (d > 0) * z; s.col[q] *= k[..., None]
        s.col[q] = s.col[q] * (1 - a[..., None]) + col * (0.66 + 0.34 * p)[..., None] * a[..., None]
        for c in CAPAS: M = getattr(s, c); M[q] = M[q] * (1 - a) + (1.0 if c == capa else 0.0) * a
        s.h[q] += np.where(d < 0, alto * p * np.minimum(1, W / 4) * z, 0)

    def voluta(s, x, y, ang, largo, giro, w=6.0, alto=4.5, cola=.30, donde=None, bola=True):
        """Tallo que se va cerrando en espiral. ang: rumbo en grados (0 = derecha, 90 = abajo); giro: grados en total."""
        t = np.linspace(0, 1, 70); a = np.radians(ang + giro * (0.25 * t + 0.75 * t**2.6)); ds = largo / 69
        P = np.stack([x + np.cumsum(np.cos(a)) * ds, y + np.cumsum(np.sin(a)) * ds], 1); W = w * (cola + (1 - cola) * np.sin(np.pi * (0.12 + 0.80 * (1 - t)))**.8)
        s.trazo(P, W, alto, donde)
        if bola: s.trazo([P[-1], P[-1] + .1], w * .62, alto, donde)
        return P

    def hojas(s, P, i, lado, largo, w=4.0, donde=None):
        """Hoja de acanto que brota del punto i de una voluta."""
        i = int(i * (len(P) - 1)); v = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; a = np.arctan2(v[1], v[0]); t = np.linspace(0, 1, 16)
        r = a + lado * (0.25 + 0.95 * t); Q = P[i] + np.cumsum(np.stack([np.cos(r), np.sin(r)], 1), 0) * largo / 16; s.trazo(Q, w * (1 - t)**.7 + .7, 3.5, donde)

    def joya(s, x, y, rx, ry, marco=8):
        """Rombo azul tallado con engaste de oro."""
        f = lambda k: s.poli([(x, y - ry - k * 1.35), (x + rx + k, y), (x, y + ry + k * 1.35), (x - rx - k, y)])
        M = f(marco); s.placa(M, s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))] + 4, 4, 3, 'oro', ORO); m = f(0); e = np.abs(s.C - x) / rx + np.abs(s.F - y) / ry
        luz = np.where((s.C < x) == (s.F < y), 1.12, .80); s._capa(m, GEMA * (luz * (1 - .25 * e))[..., None], gema=1.0); b = m > .5
        s.h += np.where(b, 7 * (1 - e) + 1, 0); s._entintar(np.where(b, dentro(m) - .5, 0), 1.6, .8)

    def remache(s, x, y, r=5):
        s.trazo([(x, y), (x + .1, y)], r, 3.5)

    LETRAS = (((0, 0), (0, 1), (.6, .7), (0, .4)), ((.5, 0), (0, .3), (.6, .6), (.1, 1)), ((0, 1), (.3, 0), (.6, 1)), ((.6, .1), (.1, .2), (.1, .8), (.6, 1)), ((0, 0), (.6, .4), (0, .7), (.6, 1)),
              ((.3, 0), (.3, 1), (.7, .6)), ((0, 0), (.5, .5), (0, 1), (.6, .9)), ((.6, 0), (.1, .5), (.6, .5), (.2, 1)), ((0, .2), (.35, 0), (.6, .4), (.1, 1), (.6, 1)))

    def runas(s, pts, alto=20, paso=1.25, w=1.7, donde=None):
        """Inscripción de oro a lo largo de una curva (la línea media de las letras)."""
        P = np.asarray(pts, float); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); n = int(L[-1] / (alto * paso * .8))
        for i in range(n):
            u = (i + .5) / n * L[-1]; p = np.array([np.interp(u, L, P[:, k]) for k in (0, 1)]); q = np.array([np.interp(u + 2, L, P[:, k]) for k in (0, 1)]); v = q - p; v /= max(np.hypot(*v), 1e-6)
            if u + 2 > L[-1]: continue
            z = np.array(s.LETRAS[s.g.integers(len(s.LETRAS))]) - (.3, .5); e = alto * (.88 + .2 * s.g.random()); s.trazo([p + e * (a * v + b * np.array([-v[1], v[0]])) for a, b in z], w, 1.6, donde, tinta=.35)

    def correa(s, x0, x1, y, alto=30, hebilla=None, donde=None):
        """Correa de cuero horizontal con pespunte y, si se pide, hebilla de oro en la columna indicada."""
        m = s.poli([(x0, y - alto / 2), (x1, y - alto / 2), (x1, y + alto / 2), (x0, y + alto / 2)]) * (1 if donde is None else donde); s.placa(m, rellenar(s.h, s.al) + 5, 5, 3, 'cuero', CUERO)
        for k in (-1, 1): z = np.abs(s.F - (y + k * (alto / 2 - 4))) < .9; s.col[z & (m > .5) & (s.C.astype(int) // 5 % 2 == 0)] *= .55
        if hebilla is not None:
            a, b = alto * .62, alto * .78; q = [(hebilla - a, y - b), (hebilla + a, y - b), (hebilla + a, y + b), (hebilla - a, y + b), (hebilla - a, y - b)]; s.trazo(q, 3.4, 6); s.trazo([(hebilla - a, y), (hebilla + a * .8, y)], 2.4, 7)
            for i in range(1, 4): s.trazo([(hebilla + a + 13 * i, y), (hebilla + a + 13 * i + .1, y)], 2.2, -2, col=TINTA, capa='cuero', tinta=0)

    def grieta(s, x, y, dx, dy):
        """Muesca de batalla."""
        s.trazo([(x, y), (x + dx * .5 + dy * .12, y + dy * .5), (x + dx, y + dy)], [.6, 1.5, .5], -1.5, col=TINTA * 1.5, capa=None, tinta=0)

    def estampa(s, hoja, m, ox, oy, x, y, esc=1.0, giro=0.0, espejo=False, realce=1.0, nivel=None):
        """Sello: copia la zona m de una hoja con su punto (ox, oy) en (x, y)."""
        a = np.radians(giro); dx, dy = s.C - x, s.F - y; u, v = (np.cos(a) * dx + np.sin(a) * dy) / esc, (-np.sin(a) * dx + np.cos(a) * dy) / esc; u = -u if espejo else u
        g = [oy + v, ox + u]; mc = lambda A, o=1: ndi.map_coordinates(A.astype(float), g, order=o, mode='constant'); V = hoja.V; k = np.clip(mc(m) * 2 - .5, 0, 1); b = k > .5
        s._entintar(np.where(s.al, ndi.distance_transform_edt(~b), 0), 3, .7); s._capa(k, np.stack([mc(V['col'][..., i]) for i in range(3)], -1), **{c: mc(V[c]) for c in ('oro', 'gema', 'cuero')})
        r = rellenar(mc(hoja.rel), ndi.binary_erosion(b, iterations=2) | (~b)) if b.any() else 0; s.h = np.where(b, (s.h if nivel is None else nivel) + r * esc * realce, s.h); s.al |= b
        return k


def cota_acolchada(an, al, paso=70, col=(.075, .105, .20), orla=26):
    """Faldilla de tela acolchada en rombos con orla de oro: (color, tela, oro, altura)."""
    F, C = np.mgrid[0:al, 0:an].astype(float); a, b = (C + F * .8) / paso, (C - F * .8) / paso; d = np.minimum(np.abs(a - np.round(a)), np.abs(b - np.round(b))) * paso
    p = suave(0, paso * .42, d); g = np.random.default_rng(5).random((al, an)); col = np.array(col) * (0.45 + 0.75 * p + .10 * g)[..., None]; h = 7 * p
    n = (np.abs(a - np.round(a)) + np.abs(b - np.round(b))) * paso; bot = n < 5.5; col[bot] = ORO * .9; t = F - (al - orla); z = t > 0
    col[z] = (ORO * (0.62 + 0.38 * np.sin(np.pi * np.clip(t / orla, 0, 1)))[..., None])[z]; h[z] = 7 * np.sin(np.pi * np.clip(t / orla, 0, 1))[z]; col[(t > -3) & (t <= 0)] *= .25
    oro = (bot & (t < 0)) | z; return col, 1.0 * ~oro, 1.0 * oro, h + 3 * bot


def ver(D, ruta, luz=(-.45, -.65, .62)):
    """Vista previa plana con luz rasante."""
    h = ndi.gaussian_filter(D.h, .7); gy, gx = np.gradient(h); n = np.stack([-gx, -gy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); L = np.clip(n @ (np.array(luz) / np.linalg.norm(luz)), 0, 1)
    c = D.col * (0.35 + 1.15 * L)[..., None] * 1.25; c[~D.al] = (.30, .32, .42); Image.fromarray((np.clip(c, 0, 1) * 255).astype(np.uint8)).save(ruta)
