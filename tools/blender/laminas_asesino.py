"""Los dibujos del conjunto de asesino (★ Sombra Carmesí): cuero negro cosido, escamas y cuchillas de acero, tela carmesí y rubíes.

El metal se dibuja en la capa «oro» y crear_conjunto_asesino.py la pinta con una rampa de acero viejo.
Cada función devuelve {vista: Dibujo} y las máscaras de las piezas.
"""
import numpy as np
from scipy import ndimage as ndi

from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_mago import Lienzo

CARMESI, SOMBRA, GRANATE = (np.array(c) for c in ((.30, .018, .032), (.052, .046, .060), (.15, .014, .024)))
PIEL = np.array([.235, .225, .225])


def recorte(m, al, an, g=12):
    f, c = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    return (slice(max(f[0] - g, 0), min(f[-1] + g + 1, al)), slice(max(c[0] - g, 0), min(c[-1] + g + 1, an))) if len(f) else None


class Sombra(Lienzo):
    def _en(s, m, hacer):
        """Ejecuta hacer(vista recortada, m recortada): mismo resultado que en la hoja entera, pero sin recorrerla."""
        q = recorte(m, s.AL, s.AN)
        if q is None: return
        v = object.__new__(Lienzo); v.__dict__.update({k: (a[q] if isinstance(a, np.ndarray) and a.shape[:2] == (s.AL, s.AN) else a) for k, a in s.__dict__.items()}); v.AL, v.AN = m[q].shape
        hacer(v, m[q], q)
        for k, a in v.__dict__.items():
            if isinstance(a, np.ndarray) and a.shape[:2] == (v.AL, v.AN): getattr(s, k)[q] = a

    def placa(s, m, nivel=0.0, bisel=7, caida=3.0, capa=None, col=None):
        r = lambda a, q: a[q] if isinstance(a, np.ndarray) and a.shape[:2] == (s.AL, s.AN) else a
        s._en(m, lambda v, w, q: Lienzo.placa(v, w, r(nivel, q), bisel, caida, capa, r(col, q)))

    def ribete(s, m, w=12, alto=5.0, donde=None):
        s._en(m, lambda v, z, q: Lienzo.ribete(v, z, w, alto, None if donde is None else (donde * 1.0)[q]))

    def cuero_(s, m, nivel=0.0, bisel=8, caida=4.0, tono=1.0, cosido=11, ribete=0):
        """Pieza de cuero: grano, bordes gastados y pespunte claro a `cosido` píxeles del borde."""
        g = s.g.random((s.AL, s.AN)); n = ndi.gaussian_filter(g, 1.6); n = (n - n.mean()) / n.std(); v = ndi.gaussian_filter(g, 26); v = (v - v.mean()) / v.std()
        d = dentro(m); s.placa(m, nivel, bisel, caida, 'cuero', PIEL * (tono * (1 + .10 * n + .10 * v) + .35 * suave(9, 1, d))[..., None]); b = m > .5; s.h += np.where(b, .35 * n + 1.2 * v, 0)
        if ribete: s.ribete(m, ribete, ribete * .5)
        if cosido: s.pespunte(m, cosido + ribete)

    def pespunte(s, m, d0, paso=13, largo=7.5, donde=None):
        d = dentro(m); gy, gx = np.gradient(ndi.gaussian_filter(d, 2)); z = np.abs(d - d0) < .8
        if donde is not None: z &= donde > .5
        Q = np.argwhere(z).astype(float); q = Q[0] if len(Q) else None
        while len(Q):
            y, x = q; t = np.array([-gy[int(y), int(x)], gx[int(y), int(x)]]); t /= max(np.hypot(*t), 1e-6); a, b = np.array([x, y]) - t * largo / 2, np.array([x, y]) + t * largo / 2
            s.trazo([a, b], 1.7, 2.2, col=np.array([.55, .50, .47]), capa='tela', tinta=.7); e = np.hypot(*(Q - q).T); Q = Q[e >= paso]; e = e[e >= paso]
            if len(Q): q = Q[np.argmin(e)]

    def banda(s, pts, ancho=40, tono=.8, hebilla=None, donde=None, nivel=9, remaches=0, tela=None):
        """Correa que sigue una línea. hebilla: en qué parte del recorrido (0-1) va la hebilla."""
        P = np.asarray(pts, float); q, d, _ = s._sdf(P, ancho / 2); m = np.zeros((s.AL, s.AN)); m[q] = np.clip(.5 - d, 0, 1); m = m if donde is None else m * donde; base = ndi.gaussian_filter(np.where(s.al, s.h, 0), 6) + nivel
        if tela is None: s.cuero_(m, base, 6, 5, tono, 7)
        else: s.pano(m, tela, base, 6, 5)
        L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); en = lambda u: np.array([np.interp(u * L[-1], L, P[:, k]) for k in (0, 1)])
        for i in range(remaches): s.remache(*en((i + .5) / remaches), 4.5)
        if hebilla is not None:
            c = en(hebilla); v = en(min(hebilla + .02, 1)) - en(max(hebilla - .02, 0)); v /= np.hypot(*v); w = np.array([-v[1], v[0]]); a, b = ancho * .55, ancho * .72; f = lambda x, y: c + v * x + w * y
            s.trazo([f(-a, -b), f(a, -b), f(a, b), f(-a, b), f(-a, -b)], 4.6, 9); s.trazo([f(-a, 0), f(a * 1.15, 0)], 3.2, 11)
            for i in range(1, 4): s.trazo([f(a + 15 * i, 0), f(a + 15 * i + .1, 0)], 2.6, -2, col=np.array([.03, .03, .03]), capa='cuero', tinta=0)
        return m

    def acero_(s, m, nivel=0.0, bisel=9, caida=6, ribete=6, tono=.42):
        """Lámina de acero oscuro con el canto claro."""
        s.placa(m, nivel, bisel, caida, None, s.base * (tono / .19)); s.ribete(m, ribete, ribete * .6) if ribete else None

    def escamas(s, m, x0, x1, y0, y1, w=52, alto=64, nivel=4, acero=False, ribete=4):
        """Hileras de láminas en punta que se pisan de arriba abajo."""
        filas = int(np.ceil((y1 - y0) / (alto * .62)))
        for j in range(filas)[::-1]:
            y = y0 + j * alto * .62; n = int((x1 - x0) / w) + 2; ox = (x0 + x1) / 2 - n * w / 2 + (w / 2 if j % 2 else 0)
            for i in range(n):
                x = ox + (i + .5) * w; q = s.poli([(x - w * .49, y - alto * .35), (x + w * .49, y - alto * .35), (x + w * .49, y + alto * .34), (x, y + alto * .74), (x - w * .49, y + alto * .34)]) * m
                if (q > .5).sum() < 60: continue
                r = nivel + 5 * suave(y - alto * .3, y + alto * .7, s.F) + 4 * (1 - np.abs(s.C - x) / (w * .5))
                if acero: s.acero_(q, r, 5, 4, ribete)
                else: s.placa(q, r, 5, 4, 'cuero', PIEL * (1.0 + .30 * suave(.5, 0, np.abs(s.C - x) / w))[..., None]); s.ribete(q, ribete, 2.5)

    def filo(s, P, w, nivel=6, alto=9, donde=None):
        """Cuchilla de acero que sigue la curva P: w, medio ancho a lo largo; con nervio y canto claro."""
        P = np.asarray(P, float); w = np.broadcast_to(np.asarray(w, float), len(P)); n = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        m = s.poli(np.concatenate([P + n * w[:, None], (P - n * w[:, None])[::-1]]).tolist()); m = m if donde is None else m * donde; s.placa(m, nivel, max(w.max(), 2), alto, 'oro', ORO * .72); s.ribete(m, max(w.max() * .28, 2.2), 1.5); s.trazo(P[1:-1].tolist(), np.maximum(w[1:-1] * .10, .8), 2, m); return m

    def garra(s, x, y, ang, largo, curva, w, nivel=8, **k):
        """Filo en curva desde (x, y). ang: rumbo en grados; curva: cuánto gira hasta la punta."""
        t = np.linspace(0, 1, 26); a = np.radians(ang + curva * t); P = np.stack([x + np.cumsum(np.cos(a)) * largo / 26, y + np.cumsum(np.sin(a)) * largo / 26], 1); return s.filo(P, w * np.sin(np.pi * np.clip(.30 + .70 * t, 0, 1))**.8 + .6, nivel, **k)

    def emblema(s, x, y, r, donde=None, alas=2):
        """Ojo de víbora: dos hojas curvas que cierran sobre un rubí alargado, y colmillos a los lados."""
        z = s.h[int(y), int(x)]
        for q in (1, -1):
            for i in range(alas): s.garra(x + q * r * (.52 + .10 * i), y - r * (.10 - .55 * i), (90 - q * 90) - q * (20 + 26 * i), r * (1.25 - .25 * i), -q * 40, r * .15, z + 4 + 3 * i, donde=donde)
            s.garra(x + q * r * .04, y + r * 1.25, -90 + q * 48, r * 2.5, -q * 96, r * .20, z + 12, donde=donde)
        s.joya(x, y, r * .26, r * .60, r * .09)

    def vuelos(s, m, onda, hondo=9.0):
        """Pliegues que caen: onda(columna, fila) en radianes."""
        f = np.sin(onda(s.C, s.F)); f = np.sign(f) * np.abs(f)**.7; b = m > .5; s.h += np.where(b, hondo * f, 0); s.col = np.where(b[..., None], s.col * (.80 + .42 * f)[..., None], s.col)

    def tajos(s, x, y, ang, largo, n=3, sep=16, w=5, donde=None):
        """Marcas de zarpa grabadas."""
        a = np.radians(ang); v, p = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        for i in range(n): c = np.array([x, y]) + p * sep * (i - (n - 1) / 2); l = largo * (1 - .22 * abs(i - (n - 1) / 2)); s.trazo([c - v * l / 2, c, c + v * l / 2], [.6, w, .6], 3.5, donde)

    def cuchillo(s, x, y, ang, largo=150, nivel=16):
        """Cuchillo arrojadizo metido en su funda."""
        a = np.radians(ang); v, p = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); f = lambda u, w: tuple(np.array([x, y]) + v * u * largo + p * w); k = s.h[int(y), int(x)] + nivel * .4
        s.filo([f(u, 0) for u in np.linspace(.0, .62, 12)], 13 * np.interp(np.linspace(0, 1, 12), [0, .15, .7, 1], [.8, 1, .75, .05]), k, 7); m = s.poli([f(-.02, -17), f(.30, -14), f(.30, 14), f(-.02, 17)]); s.cuero_(m, k + 9, 5, 4, .8, 0); s.trazo([f(.02, -17), f(.02, 17)], 3.4, 5)
        s.trazo([f(-.04, 0), f(-.30, 0)], [5.5, 4.5], 8, col=np.array([.16, .02, .03]), capa='tela'); s.trazo([f(-.34, 0), f(-.341, 0)], 8.5, 7)


def jubon():
    """Delante y detrás, desenrollados alrededor del tronco: 4,9 px por grado, 0,5 mm por fila."""
    M = {}; cx = 480; D = Sombra(960, 1010, 91)
    C = D.poli(espejar([(0, 150), (60, 118), (150, 20), (250, 10), (300, 60)] + bez((300, 60), (300, 230), (350, 330), (466, 352)) + [(466, 960), (240, 976), (0, 1004)], cx)); D.cuero_(C, 0, 8, 4, .80, 0)
    V = D.poli([(cx - 120, 20), (cx + 120, 20), (cx + 34, 330), (cx - 12, 520)]) * C; D.pano(V, CARMESI, -5, 4, 1, pliegue=0)
    for i in range(7): D.h += np.where(V > .5, 5 * np.exp(-((D.F - 130 - i * 52 - .5 * np.abs(D.C - cx)) / 11)**2), 0)
    A = D.poli([(cx - 122, 520), (cx + 122, 520), (cx + 150, 990), (cx - 150, 990)]) * C; D.escamas(A, cx - 160, cx + 160, 500, 980, 58, 74, 4, True)       # vientre de láminas de acero
    for s in (1, -1):                              # costados acolchados y sus correas
        L = D.poli([(cx + s * 140, 470), (cx + s * 480, 372), (cx + s * 480, 966), (cx + s * 150, 990)]) * C; D.cuero_(L, 6, 9, 6, .95, 11, 6)
        for k in range(5): D.trazo(bez((cx + s * (205 + 52 * k), 440 - 12 * k), (cx + s * (190 + 52 * k), 600), (cx + s * (196 + 52 * k), 800), (cx + s * (206 + 52 * k), 980), 24), 1.8, -2.5, L, np.array([.05, .05, .05]), 'cuero', .5)
        for y in (560, 700, 840): D.banda([(cx + s * 128, y + 26), (cx + s * 300, y), (cx + s * 480, y - 8)], 42, .62, .42, C, 9)
    P1 = D.poli([(cx - 62, 112), (cx - 152, 14), (cx - 252, 8), (cx - 304, 60)] + bez((cx - 304, 60), (cx - 300, 230), (cx - 350, 330), (cx - 470, 352)) + [(cx - 470, 420), (cx - 300, 520), (cx - 130, 560), (cx - 8, 470)]) * C
    P2 = D.poli([(cx + 62, 112), (cx + 152, 14), (cx + 252, 8), (cx + 304, 60)] + bez((cx + 304, 60), (cx + 300, 230), (cx + 350, 330), (cx + 470, 352)) + [(cx + 470, 420), (cx + 300, 520), (cx + 120, 590), (cx - 40, 640), (cx - 60, 560), (cx + 20, 330)]) * C
    for m, n, s in ((P1, 12, -1), (P2, 20, 1)):     # pectorales cruzados: el izquierdo monta sobre el derecho
        D.cuero_(m, n, 11, 8, 1.12, 13, 10); i = 1.0 * (dentro(m) > 26); q = D.poli([(cx + s * 128, 130), (cx + s * 250, 70), (cx + s * 262, 250), (cx + s * 330, 360), (cx + s * 200, 440), (cx + s * 90, 400)]) * i; D.cuero_(q, n + 7, 8, 6, .85, 9, 5)
        D.tajos(cx + s * 208, 270, 90 + s * 24, 190, 3, 24, 7, q); D.remache(cx + s * 236, 104, 7); D.remache(cx + s * 118, 384, 7)
    D.banda(bez((cx + 268, 4), (cx + 120, 260), (cx - 120, 480), (cx - 400, 700), 30), 62, .60, .10, C, 13)                                 # bandolera con cuchillos
    for t in (.34, .50, .66, .82): p = np.array(bez((cx + 268, 4), (cx + 120, 260), (cx - 120, 480), (cx - 400, 700), 101))[int(t * 100)]; D.cuchillo(p[0] - 6, p[1] - 14, 62, 150)
    D.emblema(cx + 24, 196, 44, C, 1); D.ribete(C, 10, 5, D.F > 360); M['f'] = C > .5
    E = Sombra(960, 1010, 92); B = E.poli(espejar([(0, 6), (150, 0), (300, 60)] + bez((300, 60), (300, 230), (350, 330), (466, 352)) + [(466, 960), (240, 976), (0, 1004)], cx)); E.cuero_(B, 0, 8, 4, .80, 0)
    for s in (1, -1):
        L = E.poli([(cx + s * 70, 640), (cx + s * 480, 480), (cx + s * 480, 966), (cx + s * 80, 996)]) * B; E.cuero_(L, 5, 9, 6, .95, 11, 6)
        for y in (650, 770, 890): E.banda([(cx + s * 60, y + 24), (cx + s * 260, y), (cx + s * 480, y - 6)], 42, .62, .55, B, 9)
        O = E.poli([(cx + s * 30, 40), (cx + s * 200, 16), (cx + s * 296, 64)] + bez((cx + s * 296, 64), (cx + s * 296, 240), (cx + s * 340, 330), (cx + s * 470, 360)) + [(cx + s * 470, 440), (cx + s * 280, 560), (cx + s * 60, 640)]) * B; E.cuero_(O, 11, 11, 8, 1.12, 13, 10)
        q = E.poli([(cx + s * 90, 110), (cx + s * 240, 90), (cx + s * 262, 290), (cx + s * 330, 390), (cx + s * 220, 480), (cx + s * 96, 520)]) * O; E.cuero_(q, 18, 8, 6, .85, 9, 5); E.tajos(cx + s * 190, 300, 90 + s * 22, 230, 3, 26, 7, q)
    E.banda(bez((cx - 268, 4), (cx - 100, 260), (cx + 140, 500), (cx + 420, 700), 30), 62, .60, .74, B, 12)
    for i in range(12)[::-1]:                      # espinazo de láminas
        y = 70 + i * 76; w = 74 - 2.4 * i; q = E.poli(espejar([(0, y - 34), (w, y - 46), (w * .82, y + 26), (0, y + 74)], cx)) * B; E.acero_(q, 24 + 5 * (1 - np.abs(E.C - cx) / w) + 5 * suave(y - 40, y + 70, E.F), 7, 6, 6); E.joya(cx, y + 6, 8, 15, 4) if i % 3 == 1 else None
    E.ribete(B, 10, 5, E.F > 360); M['b'] = B > .5; return {'f': D, 'b': E}, M


def bufanda():
    """Tela enrollada al cuello (0 a 360°)."""
    D = Sombra(1100, 420, 93); P = D.poli([(0, 0), (1100, 0), (1100, 400), (0, 400)]); D.pano(P, CARMESI, 0, 2, 0); a = D.C / 1100 * 2 * np.pi
    f = sum(k * (1 - np.abs(np.sin(np.pi * (D.F / p + 1.1 * np.sin(a + q) + .35 * np.sin(2 * a + 2 * q))))**.7) for k, p, q in ((15, 122, .4), (7, 67, 2.1), (3, 34, 4.))); D.h += f - 12; D.col *= (.55 + .62 * np.clip(f / 20, 0, 1))[..., None]
    for y in (16, 384): D.trazo([(0, y), (1100, y)], 4, 3, P, np.array([.10, .02, .03]), 'tela')
    return {'m': D}, {'m': P > .5}


def hombrera():
    """Izquierda: tres láminas de acero con cuchillas. Derecha: tres solapas de cuero. 90° (fuera) en la columna 480."""
    V, M = {}, {}; cx = 480
    for n, fila, an, sem in (('c', 610, 430, 94), ('q', 470, 420, 95), ('a', 330, 400, 96)):
        D = Sombra(960, 660, sem); P = D.poli(espejar([(0, 0), (an, 0)] + bez((an, 0), (an + 26, fila * .40), (an - 20, fila * .66), (an * .62, fila * .72)) + [(an * .34, fila * .80), (0, fila)], cx)); D.acero_(P, 0, 14, 10, 14, .40); I = 1.0 * (dentro(P) > 18)
        if n == 'a': D.emblema(cx, 150, 62, I); [D.tajos(cx + s * 236, 140, 90 + s * 26, 170, 3, 26, 7, I) for s in (1, -1)]
        else:
            D.joya(cx, fila * .76, 16, 30, 7)
        for s in (1, -1): D.remache(cx + s * (an - 40), fila * .30, 9)
        V[n], M[n] = D, P > .5
        E = Sombra(960, 660, sem + 20); Q = E.poli(espejar([(0, 0), (an * .9, 0)] + bez((an * .9, 0), (an * .95, fila * .4), (an * .9, fila * .6), (an * .5, fila * .74)) + [(0, fila * .90)], cx)); E.cuero_(Q, 0, 10, 7, 1.05, 14, 9)
        if n == 'a': E.emblema(cx, 150, 50, Q, 1); E.banda([(cx - 420, 44), (cx + 420, 44)], 40, .62, .30, Q)
        else: E.banda([(cx - 420, fila * .62), (cx, fila * .74), (cx + 420, fila * .62)], 34, .60, None, Q, 7, 9)
        V[n + '2'], M[n + '2'] = E, Q > .5
    D = Sombra(960, 660, 97); A = np.zeros((660, 960))                                          # cuchillas sueltas de la izquierda
    for i, (y, l) in enumerate(((560, 520), (370, 420), (190, 320))): A = np.maximum(A, D.garra(60, y, -6 - 4 * i, l, -40, 50 - 7 * i, 4 * i, alto=20))
    V['k'], M['k'] = D, A > .5; return V, M


def brazal():
    """Antebrazo entero (90°, hacia fuera, en la columna 550; 0,4 mm por fila), aletas y dorso de la mano."""
    V, M = {}, {}; cx = 550; D = Sombra(1100, 760, 98); P = D.poli([(0, 60), (330, 40), (cx, 0), (770, 40), (1100, 60), (1100, 690), (770, 690), (cx, 716), (330, 690), (0, 690)]); D.cuero_(P, 0, 8, 5, .90, 0)
    for x in (40, 1060): [D.trazo([(x - 34, y), (x + 34, y + 40)], 3, 4, P, np.array([.42, .05, .06]), 'tela') for y in range(80, 680, 46)]
    Q = D.poli(espejar([(0, 6), (150, 50), (236, 170), (210, 420), (240, 560), (120, 640), (0, 700)], cx)); D.cuero_(Q, 9, 11, 8, 1.15, 13, 10)
    R = D.poli(espejar([(0, 90), (84, 150), (120, 270), (96, 430), (110, 540), (0, 640)], cx)); D.acero_(R, 18, 12, 9, 9, .42)
    for y in (180, 360, 560): [D.banda([(cx + s * 128, y), (cx + s * 330, y + 12), (cx + s * 545, y)], 44, .60, .36, P, 10) for s in (1, -1)]
    D.emblema(cx, 260, 56, R, 1); D.tajos(cx, 500, 90, 150, 3, 28, 7, R); D.ribete(P, 9, 5, 1.0 * (D.C > 12) * (D.C < 1088)); V['g'], M['g'] = D, P > .5
    E = Sombra(1100, 760, 99); A = np.zeros((760, 1100))
    for i, (y, l) in enumerate(((640, 420), (440, 380), (250, 320))): A = np.maximum(A, E.garra(40, y, -28, l, -38, 34 - 3 * i, 0, alto=16))
    V['k'], M['k'] = E, A > .5
    H = Sombra(1100, 760, 100); c = 330; K = H.poli(espejar([(0, 0), (150, 10), (200, 90), (170, 200), (90, 230), (0, 270)], c)); H.cuero_(K, 0, 9, 6, 1.1, 11, 8); r = H.poli(espejar([(0, 40), (74, 70), (60, 160), (0, 214)], c)); H.acero_(r, 10, 9, 7, 7); H.joya(c, 118, 13, 28, 6); V['n'], M['n'] = H, K > .5; return V, M


def cinturon():
    V, M = {}, {}; cx = 640
    for v in 'fb':
        D = Sombra(1280, 460, 101 + (v == 'b')); F = np.maximum(D.poli([(0, 60), (1280, 60), (1280, 184), (0, 184)]), D.poli([(x, 250 + (62 if v == 'f' else -62) * np.sin((x - cx) / 640 * np.pi / 2) + a) for x, a in [(x, -44) for x in range(0, 1300, 40)] + [(x, 44) for x in range(1280, -40, -40)]]))
        D.banda([(x, 250 + (62 if v == 'f' else -62) * np.sin((x - cx) / 640 * np.pi / 2)) for x in range(-40, 1330, 30)], 84, .60, None, None, 0, 22); D.banda([(-40, 122), (1320, 122)], 124, .95, None, None, 10)
        for y in (72, 172): D.trazo([(0, y), (1280, y)], 5, 5)
        for x in range(60, 1280, 116):
            if abs(x - cx) > 170 or v == 'b': D.acero_(D.poli([(x, 88), (x + 24, 122), (x, 156), (x - 24, 122)]), D.h[122, min(x, 1279)] + 4, 6, 5, 5)
        if v == 'f':                               # cuchillos a un lado, bolsas al otro
            for i in range(3): D.cuchillo(300 + 62 * i, 190, 84, 160, 22)
            for x in (930, 1090): bolsa(D, x, 236, 128, 170); F = np.maximum(F, D.poli([(x - 66, 150), (x + 66, 150), (x + 66, 320), (x - 66, 320)]))
        else:
            for x in (250, 430, 850): bolsa(D, x, 230, 140, 170); F = np.maximum(F, D.poli([(x - 72, 144), (x + 72, 144), (x + 72, 314), (x - 72, 314)]))
            for i in range(2): D.cuchillo(1010 + 64 * i, 186, 90, 160, 22)
        V[v], M[v] = D, ndi.binary_opening(D.al & (D.F < 400), iterations=2); lab, n = ndi.label(M[v]); M[v] = lab == 1 + int(np.argmax(ndi.sum(M[v], lab, range(1, n + 1))))
    D = Sombra(1280, 460, 103); c = 210; P = D.poli(espejar([(0, 20), (60, 70), (150, 96), (190, 190), (130, 290), (60, 330), (0, 400)], c)); D.acero_(P, 0, 20, 14, 14, .42); D.emblema(c, 190, 88, P, 2); V['m'], M['m'] = D, P > .5; return V, M


def bolsa(D, x, y, w, h):
    f = lambda k, a, b: D.poli([(x - w / 2 + k, a), (x + w / 2 - k, a), (x + w / 2 - k * .4, b - 14), (x + w / 2 - 14, b), (x - w / 2 + 14, b), (x - w / 2 + k * .4, b - 14)])
    D.cuero_(f(4, y - h / 2, y + h / 2), 34, 22, 20, 1.05, 10); t = D.poli([(x - w / 2 - 3, y - h / 2), (x + w / 2 + 3, y - h / 2), (x + w / 2, y + 4), (x, y + 30), (x - w / 2, y + 4)]); D.cuero_(t, 44, 12, 10, .8, 9, 0); D.remache(x, y + 8, 9)


def faldon():
    """Media (0 a 180°): solapas de cuero en la cadera y cola larga partida. Y el paño de delante. 0,9 mm por fila."""
    V, M = {}, {}; g = 1150 / 180.0; th = lambda t: t * g; D = Sombra(1200, 1240, 104)
    pic = [(180, 640), (176, 860), (168, 1090), (163, 1000), (154, 1170), (148, 1040), (139, 1080), (133, 930), (126, 960), (119, 760), (110, 640)]; T_ = D.poli([(th(92), 0), (1400, 0), (1400, 600)] + [(th(a), b) for a, b in pic] + [(th(104), 300)]); D.pano(T_, CARMESI, 0, 5, 2, damasco=0); D.vuelos(T_, lambda c, f: (c / g - 92) / 88 * 2 * np.pi * 4.5 + .9 * np.sin(f / 330) + 1.3, 11 )
    q = 1.0 * (D.F > 14); d = dentro(T_); b = (T_ > .5) & (d < 40) & (q > 0); D.col[b] = SOMBRA; D.ribete(T_, 7, 4, q); D.trazo([(th(180), 0), (th(180), 700)], 8, 5, T_, SOMBRA, 'tela')
    D.tajos(th(147), 820, 97, 300, 3, 44, 10, 1.0 * (d > 44))
    for t0, t1, y1, n in ((104, 134, 400, 10), (74, 108, 470, 18), (42, 78, 420, 26)):               # tres solapas que se pisan
        m = (t0 + t1) / 2; P = D.poli([(th(t0), 0), (th(t1), 0), (th(t1 + 2), y1 * .72), (th(m), y1), (th(t0 - 2), y1 * .72)]); D.cuero_(P, n, 12, 9, 1.05, 14, 11); I = 1.0 * (dentro(P) > 26); D.escamas(D.poli([(th(m - 11), 90), (th(m + 11), 90), (th(m + 11), y1 * .60), (th(m), y1 * .80), (th(m - 11), y1 * .60)]), th(m - 11), th(m + 11), 90, y1 * .8, 46, 62, n + 5, True, 4); D.banda([(th(t0 - 1), 60), (th(t1 + 1), 60)], 40, .60, .5, I, 8)
        D.joya(th(m), y1 * .86, 12, 22, 6)
    al = D.al & (D.C < th(180.3)); V['s'], M['s'] = D, al
    H = Sombra(1200, 1240, 105); cx = 260; K = H.poli([(cx - 130, 0), (cx + 130, 0), (cx + 140, 420), (cx + 150, 690), (cx + 96, 640), (cx + 62, 790), (cx + 22, 720), (cx - 16, 880), (cx - 50, 740), (cx - 96, 800), (cx - 118, 660), (cx - 150, 720), (cx - 140, 420)]); H.pano(K, CARMESI, 0, 5, 2); H.vuelos(K, lambda c, f: (c - cx) / 150 * 2 * np.pi * 1.5 + .7 * np.sin(f / 260), 8)
    q = 1.0 * (H.F > 10); d = dentro(K); b = (K > .5) & (d < 34) & (q > 0); H.col[b] = SOMBRA; H.ribete(K, 7, 4, q); I = 1.0 * (d > 38)
    H.emblema(cx, 330, 66, I, 2); H.tajos(cx, 540, 90, 190, 3, 32, 8, I); V['d'], M['d'] = H, K > .5; return V, M


def muslera():
    """Pernera de cuero (90°, hacia fuera, en la columna 550; 0,5 mm por fila) con la vaina de la daga."""
    D = Sombra(1100, 900, 106); cx = 550; P = D.poli([(0, 190), (200, 120), (400, 20), (cx, 0), (700, 20), (900, 120), (1100, 190), (1100, 830), (0, 830)]); D.cuero_(P, 0, 8, 4, .82, 0)
    for s in (1, -1): D.trazo(bez((cx + s * 330, 60), (cx + s * 300, 300), (cx + s * 320, 560), (cx + s * 300, 830), 30), 2.4, -3, P, np.array([.05, .05, .05]), 'cuero'); D.trazo(bez((cx + s * 342, 60), (cx + s * 312, 300), (cx + s * 332, 560), (cx + s * 312, 830), 30), 1.6, 2, P, np.array([.5, .46, .43]), 'tela')
    A = D.poli([(190, 230), (380, 150), (420, 480), (380, 690), (290, 790), (200, 690)]) * P; D.cuero_(A, 7, 9, 6, 1.05, 12, 8); D.escamas(D.poli([(230, 262), (350, 214), (380, 480), (350, 650), (290, 740), (235, 660)]), 220, 390, 260, 740, 52, 68, 13, True)      # láminas delante
    for y, h in ((300, .60), (470, .86), (650, .14)): D.banda([(0, y + 30), (280, y + 10), (cx, y), (820, y + 10), (1100, y + 30)], 46, .60, h, P, 9)
    S = D.poli([(cx + 6, 150), (cx + 112, 150), (cx + 104, 560), (cx + 60, 690), (cx + 16, 560)]); D.cuero_(S, 40, 20, 18, .95, 12, 8); D.trazo([(cx + 59, 200), (cx + 59, 620)], [3, 1.5], 4, S)
    for y in (240, 440): D.banda([(cx - 26, y), (cx + 146, y)], 38, .55, None, P, 5, 2)
    c = cx + 59; D.filo([(c - 70, 138), (c - 40, 122), (c, 128), (c + 40, 122), (c + 70, 138)], [2, 11, 13, 11, 2], 44); G = D.poli([(c - 13, 14), (c + 13, 14), (c + 11, 116), (c - 11, 116)]); D.pano(G, GRANATE, 46, 12, 12); [D.trazo([(c - 13, y), (c + 13, y + 12)], 3, 4) for y in range(24, 112, 22)]; D.joya(c, 126, 8, 12, 4)
    D.banda([(0, 800), (1100, 800)], 44, .70, None, P, 6, 24); M = P > .5; M |= (G > .5) | (dentro(D.al * 1.0) > 0) & (D.F < 200) & (np.abs(D.C - c) < 76); return {'m': D}, {'m': M}


def bota():
    """Las mismas vistas que la bota del mago (caña delante y detrás, empeine y talón) más la rodillera."""
    M = {}; D = Sombra(900, 900, 107); cx = 230; G = D.poli(espejar([(0, 0), (90, 40), (200, 60), (204, 300)] + bez((204, 300), (200, 520), (174, 640), (172, 760)) + [(184, 872), (120, 858), (0, 812)], cx)); D.cuero_(G, 0, 8, 5, .88, 0)
    q = D.poli(espejar([(0, 60), (112, 110), (126, 300), (96, 560), (70, 720), (0, 790)], cx)) * G; D.cuero_(q, 8, 10, 8, 1.10, 12, 8); D.escamas(D.poli(espejar([(0, 90), (82, 134), (92, 300), (66, 540), (0, 700)], cx)), cx - 96, cx + 96, 130, 700, 50, 74, 14, True)
    for y, h in ((210, .22), (400, .78), (590, .22), (760, .78)): D.banda([(cx - 214, y), (cx, y + 18), (cx + 214, y)], 38, .60, h, G, 9)
    D.ribete(G, 10, 5); M['f'] = G > .5
    E = Sombra(900, 900, 108); H = E.poli(espejar([(0, 60), (200, 60), (206, 300)] + bez((206, 300), (202, 520), (178, 640), (174, 760)) + [(186, 872), (0, 880)], cx)); E.cuero_(H, 0, 8, 5, .88, 0); L = E.poli(espejar([(0, 60), (46, 60), (40, 880), (0, 880)], cx)) * H; E.pano(L, GRANATE, -3, 4, 1)
    for s in (1, -1): E.pespunte(1.0 * (s * (E.C - cx) > 46) * H, 9, donde=1.0 * (np.abs(E.C - cx) < 66))
    for y in range(110, 840, 62): E.trazo([(cx - 52, y), (cx + 52, y + 40)], 3.6, 5, H, np.array([.30, .27, .26]), 'cuero'); E.trazo([(cx + 52, y), (cx - 52, y + 40)], 3.6, 5, H, np.array([.30, .27, .26]), 'cuero')
    for y in (210, 400, 590, 760): [E.banda([(cx + s * 80, y), (cx + s * 214, y)], 38, .60, None, H, 8, 2) for s in (1, -1)]
    E.ribete(H, 10, 5, E.F < 120); M['b'] = H > .5
    S = Sombra(900, 900, 109); c = 660; W = 226; T = S.poli(espejar([(0, 20), (W, 20), (W, 640), (0, 640)], c)); S.cuero_(T, 0, 6, 3, .52, 0)
    for i in range(4)[::-1]: y = 150 + 88 * i; m = S.poli(espejar([(0, y - 60), (150, y - 90), (170, y - 6), (0, y + 74)], c)); S.cuero_(m, 8 + 6 * suave(y - 60, y + 70, S.F), 8, 6, .66, 10, 5)
    p = S.poli(espejar([(0, 640), (W, 640), (W, 590)] + bez((W, 590), (150, 580), (70, 540), (0, 470)), c)); S.acero_(p, 8, 12, 8, 9, .26); S.tajos(c, 580, 90, 80, 3, 40, 5, p); S.banda([(c - W, 210), (c, 236), (c + W, 210)], 42, .58, .74, T, 12); M['e'] = S.al.copy()
    K = Sombra(900, 900, 110); Q = K.poli(espejar([(0, 40), (70, 60)] + bez((70, 60), (150, 90), (190, 150), (236, 180)) + [(236, 300), (0, 300)], c)); K.cuero_(Q, 0, 8, 5, 1.0, 11, 8); r = K.poli(espejar([(0, 60), (60, 84), (96, 200), (80, 296), (0, 296)], c)) * Q; K.acero_(r, 8, 9, 7, 8); K.joya(c, 180, 12, 26, 6); M['t'] = Q > .5
    R = Sombra(900, 900, 111); c = 330; A = R.poli(espejar([(0, 10), (90, 70), (190, 130), (232, 250), (150, 330), (110, 420), (0, 520)], c)); R.cuero_(A, 0, 10, 8, 1.0, 12, 9); B = R.poli(espejar([(0, 40), (70, 110), (130, 210), (90, 320), (0, 460)], c)); R.acero_(B, 16 + 16 * (1 - np.abs(R.C - c) / 130), 16, 14, 11, .44); R.joya(c, 230, 17, 38, 8); [R.garra(c + s * 60, 240, 90 - s * 100, 130, -s * 40, 14, 14) for s in (1, -1)]
    M['r'] = ndi.binary_opening(A > .5, iterations=2); return {'f': D, 'b': E, 'e': S, 't': K, 'r': R}, M


def capucha():
    """Capucha (la columna 550 es la costura de arriba; fila 0, el borde de la cara) y máscara de media cara."""
    V, M = {}, {}; cx = 550; D = Sombra(1100, 520, 112); P = D.poli([(24, 0), (1076, 0), (1076, 500), (24, 500)]); D.pano(P, SOMBRA * 1.35, 0, 4, 2, damasco=60, contra=1.22)
    a = np.abs(D.C - cx) / 526; k = suave(50, 130, D.F) * suave(.10, .5, a); o = np.sin(D.F / 30 + 6 * a + 1.2 * np.sin(5 * a)) * k + .55 * np.sin(D.F / 14 - 7 * a) * suave(.4, .9, a) * k; D.h += 7 * o; D.col *= (1.0 + .24 * o)[..., None]
    b = D.poli(espejar([(0, -10), (560, -10), (560, 40), (300, 40), (60, 60), (0, 128)], cx)) * P; D.cuero_(b, 5, 7, 5, 1.0, 7, 7); D.trazo([(cx, 128), (cx, 500)], 4, 5, P); D.pespunte(1.0 * (np.abs(D.C - cx) < 17) * P, 4, 9, 5, 1.0 * (D.F > 136))
    D.emblema(cx, 56, 25, b, 1)
    for s in (1, -1): D.tajos(cx + s * 250, 20, 0, 100, 2, 12, 3, b)
    V['k'], M['k'] = D, P > .5; E = Sombra(1100, 900, 113); c = 550; Q = E.poli(espejar([(0, 34), (70, 22), (150, 58), (300, 60), (440, 40), (470, 60), (470, 420), (0, 460)], c)); E.cuero_(Q, 0, 9, 5, 1.05, 12, 8)
    n = E.poli(espejar([(0, 44), (54, 44), (120, 190), (90, 330), (0, 450)], c)) * Q; E.cuero_(n, 5, 10, 6, .85, 10, 6)
    for s in (1, -1):
        for i in range(3): E.trazo([(c + s * (150 + 16 * i), 170 + 44 * i), (c + s * (290 - 10 * i), 150 + 44 * i)], [6, 2.5], 4, Q)
        E.remache(c + s * 400, 110, 8); E.remache(c + s * 400, 250, 8)
    E.joya(c, 330, 11, 26, 5); E.al = Q > .5; V['m'], M['m'] = E, Q > .5; return V, M


def daga():
    """Hoja curva de un filo con runas encendidas y guarda de garras. La punta, arriba."""
    D = Sombra(620, 1100, 114); cx = 300; t = np.linspace(0, 1, 60); L = 800; x = cx + 14 * np.sin(np.pi * t) - 62 * t**2.2; y = 880 - L * t; w = np.interp(t, [0, .06, .30, .62, .85, 1], [40, 37, 34, 44, 30, .5]); P = np.stack([x, y], 1)
    m = D.poli(np.concatenate([P + [1, 0] * np.stack([w, w], 1), (P - [1, 0] * np.stack([w * .72, w], 1))[::-1]]).tolist())
    for q in ((262, 760), (262, 700), (264, 640)): m = m * (1 - D.poli([(q[0] - 26, q[1] - 16), (q[0] + 8, q[1]), (q[0] - 26, q[1] + 12)]))           # muescas del lomo
    D.placa(m, 0, 30, 13, 'plata', np.array([.62, .64, .68])); d = dentro(m); D.col *= (1 - .55 * suave(15, 17, d) * suave(23, 21, d))[..., None]; D.col[(d > 17) & (m > .5)] = np.array([.13, .13, .15]); D.h -= 3 * suave(15, 19, d) * (m > .5)
    Q = np.stack([np.interp(np.linspace(.10, .74, 40), t, x) + 3, 880 - L * np.linspace(.10, .74, 40)], 1); al = 34; n = 13
    for i in range(n):
        p = Q[int((i + .5) / n * 39)]; z = np.array(D.LETRAS[D.g.integers(len(D.LETRAS))]) - (.3, .5); D.trazo([p + al * .95 * a for a in z], 2.6, 2, m, np.array([.95, .16, .16]), 'gema', .5)
    for s in (1, -1): D.garra(cx + s * 20, 900, 90 - s * 78, 190, -s * 74, 23, 8, alto=13); D.garra(cx + s * 24, 930, 90 - s * 50, 110, s * 40, 15, 6, alto=10)
    q = D.poli(espejar([(0, 820), (40, 868), (52, 910), (34, 960), (0, 1000)], cx)); D.placa(q, 20, 18, 13, 'oro', ORO * .8); D.ribete(q, 7, 5); D.joya(cx, 906, 17, 34, 7)
    m = ndi.binary_opening(D.al, iterations=1); lab, n = ndi.label(m); m = lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))); return {'c': D}, {'c': m}


TODAS = dict(jubon=jubon, bufanda=bufanda, hombrera=hombrera, brazal=brazal, cinturon=cinturon, faldon=faldon, muslera=muslera, bota=bota, capucha=capucha, daga=daga)
