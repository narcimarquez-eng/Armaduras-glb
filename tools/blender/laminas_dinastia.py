"""Tema «dinastia» (★ Paladín Dinastía Celestial, pesada de grado A): placas de nácar, oro rosa, seda esmeralda, el corazón alado y plumas de metal en volumen."""
import numpy as np
from scipy import ndimage as ndi

import formas
from dibujo import ORO, dentro, espejar
from hoja_placas import suave
from laminas_arquero import curva, simetrica
from laminas_dragon import Dragon as Base
from laminas_halcon import cenefa, rama

SUF, SIN_CUERNOS, CON_ALETAS = 'Dinastia', True, True
ESMERALDA, HONDO = np.array([.010, .150, .098]), np.array([.006, .050, .036]); SANGRE, NOCHE = HONDO, HONDO
NACAR, ROSA = np.array([.60, .585, .60]), np.array([.85, .10, .30])


class Dragon(Base):
    def __init__(s, an, al, semilla=1):
        super().__init__(an, al, semilla); g = s.g; b = lambda k: ndi.zoom(g.random((al // k + 3, an // k + 3)), k, order=1)[:al, :an]
        s.base = NACAR * (.90 + .10 * b(60) + .05 * b(17))[..., None]; s.col = s.base.copy()

    def arista(s, x, alto=8, ancho=60, donde=None): s.h += alto * np.exp(-np.abs(s.C - x) / ancho * 1.7) * (1 if donde is None else donde > .5)      # lomo que se funde con la placa

    def nacar(s, m, nivel=0.0, bisel=14, caida=9, rib=10, alto=6, donde=None, doble=True):
        """Placa de nácar con ribete de oro rosa y un hilo de oro por dentro."""
        s.placa(m, nivel, bisel, caida)
        if rib: s.ribete(m, rib, alto, donde)
        if rib and doble: d = dentro(m); k = suave(2.0, .8, np.abs(d - rib - 9)) * (m > .5) * (1 if donde is None else donde); s._capa(k, ORO * .82, oro=1.0); s.h += 1.4 * k

    def seda(s, m, nivel=0.0, col=ESMERALDA, paso=64, bisel=5, caida=3, tono=1.0):
        """Seda esmeralda adamascada: hojas en rombo, un poco más claras que el fondo."""
        s.pano(m, col * tono, nivel, bisel, caida); a, b = s.C / paso, s.F / (paso * 1.35); j = np.round(b); u, v = a - np.round(a - .5 * (j % 2)) - .5 * (j % 2), b - j
        r = np.abs(u) * 2.3 + np.abs(v) * 2.1; q = suave(.92, .80, r) - suave(.66, .54, r) + suave(.36, .26, r); s.col = np.where((m > .5)[..., None], s.col * (.80 + .62 * np.clip(q, 0, 1))[..., None], s.col); s.h += np.where(m > .5, 1.2 * q, 0)

    def plumon(s, P, w, nivel, fuera=None, oro=False, filo=3.2, abre=.20):
        """Pluma de nácar con el filo y el raquis de oro (o toda de oro). P: de la raíz a la punta."""
        P = np.asarray(P, float); u = np.linspace(0, 1, len(P)); W = w * (np.clip(u / .5, 0, 1)**.5 * (1 - abre) + abre) * np.sqrt(np.clip(1 - np.clip((u - .60) / .40, 0, 1)**2.0, 0, 1)) + .5; N = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
        f = s.poli(np.concatenate([P + N * W[:, None], (P - N * W[:, None])[::-1]]).tolist()); f = f if fuera is None else f * (1 - fuera); s.placa(f, nivel, max(w * .8, 5), 7, 'oro' if oro else None, ORO * .90 if oro else None)
        for k in range(1, 9):                      # barbas
            j = int(k / 10 * len(P)); e = P[min(j + max(len(P) // 7, 1), len(P) - 1)] - P[j]
            for q in (1, -1): s.trazo([P[j], P[j] + e * .8 + N[j] * W[j] * .86 * q], [1.3, .5], -1.6, f, (ORO * .35 if oro else NACAR * .66), 'oro' if oro else None, 0)
        if not oro: s.ribete(f, filo, 2.4)
        s.trazo(P[: -2], np.linspace(max(w * .15, 1.8), .8, len(P) - 2), 3, f); return f

    def abanico(s, L, nivel, fuera=None, oro=False, paso=2.4, filo=3.2):
        """Varias plumas (raíz, codo, punta, ancho): la última queda encima. Devuelve su silueta."""
        m = np.zeros((s.AL, s.AN))
        for i, (a, b, c, w) in enumerate(L): m = np.maximum(m, s.plumon(curva([a, b, c]), w, nivel + paso * i, fuera, oro, filo))
        return m

    def corazon(s, x, y, K=1.0, nivel=None, estrecho=1.0):
        """El rubí rosa en forma de corazón, tallado, con su engaste de oro."""
        t = np.linspace(0, 2 * np.pi, 80)[:-1]; f = lambda k: s.poli([(x + k * K * 2.65 * 16 * np.sin(a)**3 * .92 * estrecho, y - k * K * 2.65 * (13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a) - 3 * (a > 2.6) * (a < 3.7))) for a in t])
        n = (s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))] if nivel is None else nivel) + 5; M = f(1.30); s.placa(M, n, 9 * K, 6 * K, 'oro', ORO * .92); s.ribete(M, 4.5 * K, 3); m = f(1.0); b = m > .5; e = dentro(m)
        a = np.arctan2(s.F - y, s.C - x); fac = np.cos(np.floor(a / (np.pi / 5)) * 2.4) * .16; tabla = suave(17 * K, 18.5 * K, e); luz = np.where(tabla > .5, 1.05, .82 + fac); s._capa(m, ROSA * luz[..., None], gema=1.0); s.h += np.where(b, 11 * K * np.clip(e / (18 * K), 0, 1), 0); s._entintar(np.where(b, e - .5, 0), 1.8 * K, .75); s._entintar(np.where(b, np.abs(e - 18 * K) + .4, 0), 1.2, .35)
        for q in (1, -1): s.trazo([(x + q * 58 * K * estrecho, y - 16 * K), (x + q * 40 * K * estrecho, y - 8 * K)], [3 * K, 5.5 * K], 8, None)
        return M

    def lagrima(s, x, y, K=1.0): s.joya(x, y, 11 * K, 20 * K, 6 * K**.5)

    def arabesco(s, x, y, K=1.0, donde=None, giro=0.0, lado=1, w=4.4):
        """Dos roleos que nacen juntos y se abren, con sus hojas."""
        for a, l, g in ((-62, 215, 320), (-12, 180, -300)): P = s.voluta(x, y, (a + giro if lado > 0 else 180 - a - giro), l * K, lado * g, w * K**.6, 4, donde=donde); s.hojas(P, .34, -lado * np.sign(g), 30 * K, w * .7, donde)


def _alas_pecho(d, X, Y, K, nivel, fuera=None, abre=1.0):
    """El corazón alado: plumas largas de oro debajo y cobertoras de nácar encima."""
    m = np.zeros((d.AL, d.AN))
    for q in (1, -1):
        p = lambda x, y: (X + q * x * K, Y + y * K); L = []
        for i in range(8): t = i / 7; g = np.radians(-74 + 84 * t * abre); l = 262 - 66 * t; L.append((p(26, 4 + 6 * t), p(26 + .50 * l * np.cos(g) + 26 * (1 - t), .50 * l * np.sin(g) + 32 - 8 * t), p(20 + l * np.cos(g) + 10, l * np.sin(g) + 8), 15.5 * K))
        m = np.maximum(m, d.abanico(L, nivel, fuera, True, 2.0)); L = []
        for i in range(6): t = i / 5; g = np.radians(-60 + 80 * t * abre); l = 146 - 32 * t; L.append((p(20, 6 + 6 * t), p(24 + .5 * l * np.cos(g) + 14 * (1 - t), .5 * l * np.sin(g) + 24 - 6 * t), p(24 + l * np.cos(g), l * np.sin(g) + 10), 14.5 * K))
        m = np.maximum(m, d.abanico(L, nivel + 14, fuera, False, 2.0, 2.6 * K**.5))
    return m


# ---------------------------------------------------------------------------- peto y cuello
def peto():
    X = 480; yy = lambda v: (v - 384) * 2.08; xx = lambda x: np.sign(x) * (1.90 * abs(x) + .0015 * x * x); p = lambda T: [(xx(x), yy(y)) for x, y in T]; D, M = {}, {}; todo = [(4, 0), (956, 0), (956, 1008), (4, 1008)]
    d = Dragon(960, 1010, 201); m = d.poli(todo); d.seda(m)
    c = d.poli(simetrica(X, p([(0, 590), (150, 590)]), curva(p([(150, 700), (124, 740), (116, 790), (122, 870)])), p([(122, 870), (0, 870)])))
    w = lambda f: np.interp(f, [yy(600), yy(740), yy(870)], [xx(146), xx(118), xx(126)])
    for i in range(5)[::-1]:                       # vientre: cinco láminas en pico, cada una con su lágrima
        a = (yy(872) - yy(636)) / 5; t, f = yy(636) + a * i - 26, yy(636) + a * (i + 1); q = d.poli(simetrica(X, [(0, t), (w(t), t)], curva([(w(f), f - 34), (w(f) * .62, f - 16), (w(f) * .34, f - 14)]), curva([(w(f) * .34, f - 14), (w(f) * .14, f), (0, f + 24)]))) * m; d.nacar(q, 12 + (5 - i) * 5, 13, 9, 8, 5, doble=False); d.arista(X, 13, 90, q)
        for s in (1, -1): d.voluta(X + s * 34, f - 20, (-14 if s > 0 else 194), 92, -s * 250, 3.6, 3.4, donde=q)
        d.lagrima(X, f - 12, .74)
    t = d.poli(simetrica(X, p([(0, 370), (205, 370)]), curva(p([(205, 370), (190, 450), (189, 530), (206, 610), (209, 716)])), curva(p([(209, 716), (182, 700), (150, 672), (112, 656), (70, 656)])), curva(p([(70, 656), (34, 664), (0, 712)]))))
    d.nacar(t, 40 + 15 * np.exp(-((np.abs(d.C - X) - 195) / 150.)**2 - ((d.F - yy(530)) / 150.)**2), 17, 12, 15, 8); d.arista(X, 12, 80, t)
    for s in (1, -1): d.trazo([(X + s * x, y) for x, y in curva(p([(182, 392), (174, 470), (176, 560), (190, 660)]))], np.linspace(2, 5, len(curva(p([(182, 392), (174, 470), (176, 560), (190, 660)])))), 4, t); d.arabesco(X + s * xx(70), yy(636), 1.0, t * (dentro(t) > 26), 24, s); d.arabesco(X + s * xx(164), yy(690), .62, t * (dentro(t) > 26), -50, s, 3.8)
    Y = yy(560); _alas_pecho(d, X, Y, 1.42, 58)
    for q in (1, -1): d.voluta(X + q * 16, Y + 56, 60 if q > 0 else 120, 120, -q * 330, 6, 7); d.voluta(X + q * 12, Y - 58, -72 if q > 0 else -108, 90, q * 320, 5, 7)
    z = d.poli(simetrica(X, curva([(0, Y + 30), (30, Y + 50), (20, Y + 96), (0, Y + 164)]))); d.placa(z, 80, 10, 8, 'oro', ORO * .92); d.ribete(z, 5, 3); d.lagrima(X, Y + 94, .72); z = d.poli(simetrica(X, curva([(0, Y - 142), (15, Y - 96), (24, Y - 62), (0, Y - 30)]))); d.placa(z, 80, 10, 8, 'oro', ORO * .92); d.ribete(z, 4, 3); d.corazon(X, Y, 1.25, 84); D['f'], M['f'] = d, m > .5
    d = Dragon(960, 1010, 202); m = d.poli(todo); d.seda(m)                                                                                                            # espalda
    for i in range(5)[::-1]: a = (yy(872) - yy(640)) / 5; t, f = yy(640) + a * i - 26, yy(640) + a * (i + 1); q = d.poli(simetrica(X, [(0, t), (w(t) * .92, t)], curva([(w(f) * .92, f - 34), (w(f) * .5, f - 14), (0, f + 20)]))) * m; d.nacar(q, 12 + (5 - i) * 5, 13, 9, 8, 5, doble=False); d.arista(X, 12, 90, q)
    t = d.poli(simetrica(X, p([(0, 370), (205, 370)]), curva(p([(205, 370), (190, 450), (189, 540), (206, 620), (209, 722)])), curva(p([(209, 722), (170, 700), (110, 676), (50, 676), (0, 716)])))); d.nacar(t, 38 + 14 * np.exp(-((np.abs(d.C - X) - 190) / 130.)**2 - ((d.F - yy(500)) / 150.)**2), 17, 12, 15, 8); d.arista(X, 12, 60, t)
    for s in (1, -1): d.arabesco(X + s * xx(84), yy(662), 1.0, t * (dentro(t) > 26), 8, s); d.arabesco(X + s * xx(160), yy(690), .7, t * (dentro(t) > 26), -40, s, 3.8)
    _alas_pecho(d, X, yy(560), 1.36, 54); z = d.poli(simetrica(X, curva([(0, yy(420)), (18, yy(480)), (34, yy(560)), (18, yy(620)), (0, yy(690))]))); d.placa(z, 78, 13, 10, 'oro', ORO * .92); d.ribete(z, 6, 4); [d.lagrima(X, yy(v), k) for v, k in ((500, .7), (560, 1.1), (618, .7))]; D['b'], M['b'] = d, m > .5; return D, M


def gola():
    """Cuello alto de pétalos de nácar y hombros de placa con filigrana (550 = delante)."""
    d = Dragon(1100, 460, 203); cs = np.abs(d.C - 550); m0 = d.poli([(0, 60), *curva([(0, 30), (300, 34), (470, 74), (550, 150)]), *curva([(550, 150), (630, 74), (800, 34), (1100, 30)]), (1100, 456), (0, 456)]); d.seda(m0); M = m0.copy()
    q = d.poli([(0, 0), *curva([(0, 30), (300, 34), (440, 70), (528, 236)]), (572, 236), *curva([(572, 236), (660, 70), (800, 34), (1100, 30)]), (1100, 0), (1100, 456), (0, 456)]) * m0 * (1 - d.poli([(500, 0), (600, 0), (572, 240), (528, 240)])); d.nacar(q, 14, 12, 8, 13, 8); d.arista(550, 0, 1)
    for x in range(46, 1100, 92): d.lagrima(x, 128, 1.15) if abs(x - 550) > 100 else None
    L = curva([(-10, 226), (170, 218), (330, 232), (450, 266), (550, 326)], [(550, 326), (650, 266), (770, 232), (930, 218), (1110, 226)]); q = d.poli([(-10, 470), (1110, 470)] + L[::-1]) * m0; d.nacar(q, 26, 13, 9, 0); d.trazo(L, 10, 9, None); d.trazo([(-10, 446), (1110, 446)], 9, 6, m0); cenefa(d, [(-10, 330), (170, 322), (330, 336), (440, 366)], 5, 40, 4.6, q); cenefa(d, [(1110, 330), (930, 322), (770, 336), (660, 366)], 5, 40, 4.6, q); d.corazon(550, 352, .52, 40); M = np.where(d.F < 4, 0, M); return dict(g=d), dict(g=M > .5)


# ---------------------------------------------------------------------------- hombreras y brazales
def hombrera():
    """Casquete de plumas que caen desde el cuello («a») y tres launas de pétalos («l»). Las plumas de pie se ponen en volumen."""
    X = 310; d = Dragon(620, 560, 204); m = d.poli(simetrica(X, [(0, 4), (304, 4)], [(304, 4), (304, 350)], curva([(304, 350), (258, 430), (150, 470), (0, 480)]))); d.nacar(m, 0, 16, 11, 0); S = m.copy()
    for fila, (y0, l, n, w, oro) in enumerate(((200, 330, 7, 36, True), (120, 330, 8, 36, False), (30, 300, 7, 40, False))):          # tres pisos: abajo, oro; encima, nácar
        L = []
        for i in sorted(range(n), key=lambda i: -abs(i - (n - 1) / 2)): t = (i - (n - 1) / 2) / ((n - 1) / 2); a = np.radians(90 - 40 * t); x = X + t * (232 - 20 * fila); L.append(((x * .8 + X * .2, y0 - 30 * t * t), (x, y0 + l * .5 - 22 * t * t), (x + np.cos(a) * 46, y0 + l - 74 * t * t), w))
        S = np.maximum(S, d.abanico(L, 8 + 12 * fila, None, oro, 1.4, 4))
    q = d.poli(simetrica(X, [(0, 4), (250, 4)], curva([(250, 4), (214, 66), (128, 96), (92, 150)]), curva([(92, 150), (70, 220), (0, 268)]))); d.nacar(q, 50, 16, 12, 11, 7); d.arista(X, 12, 70, q)
    for s in (1, -1): d.arabesco(X + s * 78, 60, .74, q * (dentro(q) > 18), 30, s)
    d.corazon(X, 158, .92, 64)
    for s in (1, -1): d.voluta(X + s * 12, 224, 64 if s > 0 else 116, 84, -s * 320, 5, 6)
    l = Dragon(420, 420, 205); Z = np.zeros((l.AL, l.AN))
    for i, (a, b, w) in enumerate(((246, 404, 176), (132, 288, 182), (6, 170, 186))):
        q = l.poli(simetrica(210, [(0, a), (w, a)], curva([(w, a), (w, b - 56), (w - 30, b - 20), (w - 62, b - 30)]), curva([(w - 62, b - 30), (w - 96, b - 4), (w - 128, b - 18)]), curva([(w - 128, b - 18), (30, b - 10), (0, b + 12)]))); l.nacar(q, 12.0 * i, 12, 8, 9, 5); l.arista(210, 10, 50, q); l.lagrima(210, b - 34, .8)
        for s in (1, -1): l.voluta(210 + s * 34, b - 40, -10 if s > 0 else 190, 96, -s * 280, 3.6, 3.4, donde=q)
        Z = np.maximum(Z, q)
    return dict(a=d, l=l), dict(a=(S > .5) & (d.F < 552), l=Z > .5)


def brazal():
    X = 200; d = Dragon(400, 760, 206); S = np.zeros((760, 400))
    for i, (a, b, w) in enumerate(((452, 742, 128), (250, 560, 150), (12, 380, 172))): q = d.poli(simetrica(X, curva([(0, a), (w * .6, a + 18), (w, a + 96)]), curva([(w, a + 96), (w * .98, b - 160), (w * .60, b - 76)]), curva([(w * .60, b - 76), (w * .26, b - 40), (0, b)]))); d.nacar(q, 14 * i, 14, 10, 10, 6); d.arista(X, 16, 80, q); S = np.maximum(S, q)
    I = d.poli(simetrica(X, [(0, 60), (130, 100), (120, 260), (0, 350)]))
    for s in (1, -1): d.abanico([((X + s * 20, 178), (X + s * (62 + 10 * i), 150 - 26 * i + 34), (X + s * (138 - 12 * i), 176 - 42 * i), 13) for i in range(4)][::-1], 44, None, True, 2.2); d.arabesco(X + s * 14, 330, .62, S, 40, s, 3.6); d.arabesco(X + s * 12, 520, .56, S, 40, s, 3.4)
    d.corazon(X, 170, .74, 58); d.lagrima(X, 440, 1.0); d.lagrima(X, 640, .9)
    g = Dragon(1100, 560, 207); q = g.poli([(0, 26), (550, 4), (1100, 26), (1100, 530), (550, 552), (0, 530)]); g.nacar(q, 0, 10, 6, 0)
    for a, b in ((130, 226), (330, 426)): z = g.poli([(-9, a), (1109, a), (1109, b), (-9, b)]) * q; g.seda(z, -5, ESMERALDA, 54); g.trazo([(-9, a), (1109, a)], 6, 6, q); g.trazo([(-9, b), (1109, b)], 6, 6, q)
    g.ribete(q, 15, 7); n = Dragon(560, 380, 208); M = np.zeros((n.AL, n.AN)); w = n.poli(simetrica(280, [(0, 90), (176, 90)], [(176, 90), (184, 250), (176, 300)], [(176, 300), (0, 306)])); n.cuero_(w, 0, 9, 6, 1.0, 0); M = np.maximum(M, w)
    for i, (a, b, e) in enumerate(((112, 262, 170), (58, 192, 176), (6, 124, 176))): q = n.poli(simetrica(280, [(0, a), (e, a)], curva([(e + 4, b - 50), (e * .5, b - 22), (0, b + 10)]))); n.nacar(q, 8 + 8 * i, 10, 7, 8, 5, doble=False); n.arista(280, 10, 70, q); M = np.maximum(M, q)
    n.lagrima(280, 92, .9)
    for i in range(4): c = 280 + (i - 1.5) * 86; e = np.hypot((n.C - c) / 40, (n.F - 306) / 46); q = np.clip((1 - e) * 40 + .5, 0, 1); n.nacar(q, 10, 18, 12, 6, 4, doble=False); n.h += 12 * np.sqrt(np.clip(1 - e * e, 0, 1)); M = np.maximum(M, q)
    return dict(p=d, g=g, n=n), dict(p=S > .5, g=g.al.copy(), n=M > .5)


# ---------------------------------------------------------------------------- cinturón y falda
def cinturon():
    D, M = {}, {}
    for k in 'fb':
        d = Dragon(1280, 240, 209 + (k == 'b')); m = d.poli([(0, 40), (1280, 40), (1280, 204), (0, 204)]); d.nacar(m, 0, 10, 6, 0); z = d.poli([(-9, 74), (1289, 74), (1289, 170), (-9, 170)]) * m; d.seda(z, -4, ESMERALDA, 50); [d.trazo([(-9, y), (1289, y)], w, 6, m) for y, w in ((48, 8), (76, 5), (168, 5), (196, 8))]
        for i in range(-5, 6):
            c = 640 + i * 128; q = d.poli([(c + x, 122 + y) for x, y in simetrica(0, curva([(0, -82), (22, -52), (46, -28), (48, 0)]), curva([(48, 0), (46, 28), (22, 52), (0, 82)]))]); d.nacar(q, 12, 11, 8, 8, 5, doble=False); d.lagrima(c, 122, 1.05)
            if i < 5: [d.voluta(c + 64, 122, a, 58, g, 3.4, 4, donde=z) for a, g in ((-90, 330), (90, 330))]
        D[k], M[k] = d, m > .5
    d = Dragon(480, 480, 211); X, Y = 240, 236; Z = np.zeros((480, 480))                                       # hebilla: el corazón alado
    q = d.poli([(X + x, Y + y) for x, y in simetrica(0, curva([(0, -176), (50, -120), (112, -112), (138, -60)]), curva([(138, -60), (150, 10), (110, 80), (60, 120)]), curva([(60, 120), (28, 150), (0, 214)]))]); d.nacar(q, 0, 16, 12, 12, 7); Z = np.maximum(Z, q)
    for s in (1, -1): Z = np.maximum(Z, d.abanico([((X + s * 40, Y + 10), (X + s * (100 + 12 * i), Y + 46 - 34 * i), (X + s * (176 + 12 * i - 5 * i * i), Y + 60 - 50 * i), 19) for i in range(5)], 14, None, True, 3)); Z = np.maximum(Z, d.abanico([((X + s * 34, Y + 14), (X + s * (76 + 6 * i), Y + 34 - 20 * i), (X + s * (122 + 6 * i - 3 * i * i), Y + 40 - 32 * i), 16) for i in range(4)], 34, None, False, 3))
    d.corazon(X, Y - 6, 1.30, 52); d.lagrima(X, Y + 128, 1.1); d.lagrima(X, Y - 124, .8); D['m'], M['m'] = d, Z > .5
    d = Dragon(560, 300, 212); m = d.poli(simetrica(280, [(0, 4), (150, 4)], curva([(150, 4), (170, 80), (120, 160), (60, 190)]), curva([(60, 190), (30, 220), (0, 292)]))); d.nacar(m, 0, 14, 10, 11, 7); d.arista(280, 12, 60, m); [d.arabesco(280 + s * 18, 170, .7, m * (dentro(m) > 18), 10, s, 4) for s in (1, -1)]; d.lagrima(280, 210, 1.1); D['v'], M['v'] = d, m > .5
    d = Dragon(520, 420, 213); Z = np.zeros((420, 520))
    for i, (a, b) in enumerate(((160, 400), (6, 250))): q = d.poli(simetrica(260, [(0, a), (242, a)], curva([(242, a), (246, b - 110), (180, b - 56), (110, b - 44)]), curva([(110, b - 44), (40, b - 34), (0, b)]))); d.nacar(q, 20 + 11 * i, 13, 9, 11, 6); d.arista(260, 14, 60, q); Z = np.maximum(Z, q); [d.arabesco(260 + s * 22, b - 66, .82, q * (dentro(q) > 18), 14, s, 4) for s in (1, -1)]; d.lagrima(260, b - 58, 1.1)
    D['z'], M['z'] = d, Z > .5; return D, M


def _bordado(d, X, Y, K, m):
    """El corazón alado bordado en oro, con su tallo."""
    for s in (1, -1):
        for i in range(6): t = i / 5; g = np.radians(-72 + 82 * t); l = 150 - 34 * t; P = curva([(X + s * 16 * K, Y + 6 * K), (X + s * (18 + .55 * l * np.cos(g) + 12) * K, Y + (.5 * l * np.sin(g) + 22) * K), (X + s * (14 + l * np.cos(g)) * K, Y + (l * np.sin(g) + 6) * K)]); d.trazo(P, np.linspace(7 * K, 1.2, len(P)) * np.sin(np.linspace(.5, 2.9, len(P)))**.4, 2.8, m, ORO * .86, 'oro', .4)
        P = d.voluta(X + s * 6 * K, Y + 40 * K, 74 if s > 0 else 106, 170 * K, -s * 320, 5.5 * K, 3, donde=m); d.hojas(P, .3, s, 40 * K, 4 * K, m); P = d.voluta(X + s * 5 * K, Y + 130 * K, 66 if s > 0 else 114, 130 * K, -s * 320, 4.6 * K, 3, donde=m); d.hojas(P, .3, s, 32 * K, 3.4 * K, m)
        P = d.voluta(X + s * 5 * K, Y - 40 * K, -74 if s > 0 else -106, 90 * K, s * 320, 4 * K, 3, donde=m)
    d.trazo([(X, Y + 30 * K), (X, Y + 270 * K)], [6 * K, 2], 3, m); d.corazon(X, Y, .62 * K, 0)


def falda():
    D, M = {}, {}
    for k, (w, h) in dict(d=(400, 900), b=(660, 760)).items():
        d = Dragon(w, h, 214); a = 14 if k == 'd' else 52; X = w / 2; e = w / 2 - 8
        bajo = curva([(e, h * .80), (e * .80, h * .845), (e * .52, h * .87)], [(e * .52, h * .87), (e * .22, h * .90), (0, h * .985)]) if k == 'd' else curva([(e, h * .985), (e * .80, h * .93), (e * .62, h * .90)], [(e * .62, h * .90), (e * .44, h * .94), (e * .33, h * .975)], [(e * .33, h * .975), (e * .18, h * .92), (0, h * .985)])
        m = d.poli(simetrica(X, [(0, 4), (X - a, 4)], [(X - a, 4), (e, h * .55), (e, h * .8)], bajo)); d.seda(m, 0, ESMERALDA, 74); d.h += np.where(m > .5, 3.4 * np.sin(d.C / 26 + .6 * np.sin(d.F / 120)) * suave(0, 300, d.F), 0); q = dentro(m); z = (d.F > 12) * 1.0
        d._capa(suave(27, 25, q) * (q > .2) * z, NACAR * .82, tela=1.0); d.ribete(m, 9, 4, z); k_ = suave(3.6, 2.2, np.abs(q - 29)) * (m > .5) * z; d._capa(k_, ORO * .9, oro=1.0); d.h += 2 * k_; k_ = suave(1.6, .8, np.abs(q - 38)) * (m > .5) * z; d._capa(k_, ORO * .8, oro=1.0)
        I = m * (q > 44); K = 1.0 if k == 'd' else 1.45; _bordado(d, X, h * (.42 if k == 'd' else .38), K, I); d.lagrima(X, h * (.90 if k == 'd' else .86), 1.1)
        for s in (1, -1): d.voluta(X + s * 12, h * .82, -20 if s > 0 else 200, 150 * K, -s * 320, 5, 3, donde=I); d.voluta(X + s * e * .62, h * .16, 90, 120 * K, s * 330, 4, 3, donde=I)
        D[k], M[k] = d, m > .5
    d = Dragon(1180, 560, 215); m = d.poli([(0, 0), (1180, 0), (1180, 552), (0, 552)]); d.escamas(m, 62, 0, 1.9, 11, .92)
    F = d.F; dy = 62 * .62; D['q'], M['q'] = d, m > .5
    for k, (w0, w1, b) in dict(p=(196, 236, 320), t=(232, 260, 326), k=(240, 268, 350)).items():
        d = Dragon(600, 380, 216 + ord(k) % 7); m = d.poli(simetrica(300, [(0, 4), (w0, 4)], [(w0, 4), (w1, b - 100)], curva([(w1, b - 100), (w1 - 34, b - 50), (w1 - 86, b - 56)]), curva([(w1 - 86, b - 56), (w1 - 130, b - 16), (60, b - 22)]), [(60, b - 22), (0, b + 24)])); d.nacar(m, 0, 15, 10, 12, 7); d.arista(300, 13, 80, m); I = m * (dentro(m) > 24)
        for s in (1, -1): d.abanico([((300 + s * 22, b - 96), (300 + s * (70 + 14 * i), b - 84 - 26 * i), (300 + s * (150 - 14 * i), b - 96 - 44 * i), 14) for i in range(4)][::-1], 14, 1 - (m > .5), True, 2.2); d.arabesco(300 + s * 60, 78, .8, I, -30, s, 4)
        d.corazon(300, b - 104, .70, 26); d.lagrima(300, b - 30, .9); D[k], M[k] = d, m > .5
    return D, M


# ---------------------------------------------------------------------------- piernas
def muslera():
    d = Dragon(1100, 660, 218); m = d.poli([(0, 60), (1100, 60), (1100, 656), (0, 656)]); d.seda(m, 0, ESMERALDA, 60)
    for y in (300, 510): d.banda([(-10, y), (300, y + 6), (600, y)], 42, 1.0, .5, m, 9); d.banda([(1020, y), (1110, y)], 42, 1.0, None, m, 9)
    X = 824
    for i, (a, b, w) in enumerate(((420, 648, 214), (270, 520, 228), (100, 400, 240))): q = d.poli(simetrica(X, curva([(0, a), (w * .6, a + 14), (w, a + 80)]), curva([(w, a + 80), (w * 1.0, b - 90), (w * .62, b - 40)]), curva([(w * .62, b - 40), (w * .24, b - 22), (0, b + 6)]))) * m; d.nacar(q, 6 + 8 * i, 15, 10, 12, 7); d.arista(X, 11, 110, q)
    for s in (1, -1): d.abanico([((X + s * 22, 596), (X + s * (70 + 12 * i), 596 - 28 * i), (X + s * (150 - 10 * i - 4 * i * i), 590 - 40 * i), 13) for i in range(3)][::-1], 18, None, True, 2); d.arabesco(X + s * 20, 366, .7, m, 30, s, 4); d.arabesco(X + s * 18, 474, .62, m, 30, s, 4)
    d.corazon(X, 590, .72, 22); return dict(m=d), dict(m=m > .5)


def bota():
    D, M = {}, {}; X = 230; f = Dragon(460, 860, 219); m = f.poli(simetrica(X, [(0, 6), (150, 6)], curva([(150, 6), (190, 40), (208, 110), (212, 200)]), [(212, 200), (206, 420), (202, 700)], curva([(202, 700), (214, 800), (170, 836), (0, 848)]))); f.nacar(m, 0, 15, 10, 13, 7)
    for i, (a, b, w) in enumerate(((520, 800, 118), (300, 600, 130), (60, 390, 142))): q = f.poli(simetrica(X, curva([(0, a), (w * .6, a + 20), (w, a + 90)]), curva([(w, a + 90), (w * .92, b - 130), (w * .5, b - 60)]), [(w * .5, b - 60), (0, b)])) * m; f.nacar(q, 12 + 9 * i, 14, 10, 10, 6, doble=False); f.arista(X, 22, 80, q); f.lagrima(X, b - 56, 1.0); [f.arabesco(X + s * 16, b - 104, 1.05, q * (dentro(q) > 14), 34, s, 4.6) for s in (1, -1)]; [f.voluta(X + s * 10, a + 50, 76 if s > 0 else 104, 130, -s * 330, 4.4, 4, donde=q * (dentro(q) > 14)) for s in (1, -1)] if i == 2 else None
    D['f'], M['f'] = f, m > .5; b = Dragon(460, 860, 220); m = b.poli([(14, 30), (446, 30), (446, 822), (230, 850), (14, 822)]); b.nacar(m, 0, 12, 7, 13, 6); z = m * (dentro(m) > 34); b.seda(z, -4, ESMERALDA, 56); b.ribete(z, 6, 4)
    for v in (200, 430, 660): b.banda([(4, v), (230, v + 8), (456, v)], 42, 1.0, .5, m, 9)
    D['b'], M['b'] = b, m > .5; r = Dragon(400, 800, 221)
    g = r.poli(simetrica(200, [(0, 330), (150, 400), (158, 540)], curva([(158, 540), (120, 610), (70, 660)]), [(70, 660), (0, 770)])); r.nacar(g, 0, 14, 10, 11, 6); r.arista(200, 14, 80, g); [r.arabesco(200 + s * 16, 640, .8, g, 30, s, 4) for s in (1, -1)]; r.lagrima(200, 690, 1.0)
    c = r.poli(simetrica(200, curva([(0, 20), (40, 110), (110, 150), (150, 220)]), curva([(150, 220), (166, 330), (120, 440), (60, 480)]), curva([(60, 480), (28, 500), (0, 560)]))); r.nacar(c, 22, 42, 26, 13, 8); r.arista(200, 14, 80, c)
    for s in (1, -1): r.abanico([((200 + s * 24, 330), (200 + s * (76 + 8 * i), 330 - 34 * i), (200 + s * (128 - 9 * i), 316 - 60 * i), 14) for i in range(4)][::-1], 50, None, True, 2.4)
    r.corazon(200, 312, 1.04, 62, .70); r.lagrima(200, 444, 1.0); r.lagrima(200, 150, .9); D['r'], M['r'] = r, np.maximum(g, c) > .5
    w = Dragon(330, 440, 222); O = np.array([44., 240.]); A = w.abanico([(tuple(O), tuple(O + np.array([.55 * l * np.cos(np.radians(a)), .55 * l * np.sin(np.radians(a)) + 16])), tuple(O + np.array([l * np.cos(np.radians(a)), l * np.sin(np.radians(a))])), 23) for a, l in ((24, 170), (4, 215), (-16, 250), (-35, 268), (-54, 262), (-72, 232))], 0, None, False, 5, 4.5)
    A = np.maximum(A, w.abanico([(tuple(O), tuple(O + np.array([.55 * l * np.cos(np.radians(a)), .55 * l * np.sin(np.radians(a)) + 10])), tuple(O + np.array([l * np.cos(np.radians(a)), l * np.sin(np.radians(a))])), 18) for a, l in ((14, 100), (-12, 124), (-38, 132), (-62, 122))], 26, None, True, 5)); q = np.clip(34 - np.hypot(w.C - O[0], w.F - O[1]) + .5, 0, 1); w.placa(q, 50, 14, 9, 'oro', ORO * .9); w.lagrima(*O, 1.1); w.h *= .42; D['w'], M['w'] = w, np.maximum(A, q) > .5
    e = Dragon(1320, 660, 223); X = 660; m = e.poli([(428, 14), (892, 14), (892, 648), (428, 648)]); e.nacar(m, 0, 8, 5, 0)
    for i, (a, b_) in enumerate(((430, 660), (310, 500), (200, 380), (90, 260), (10, 140))): q = e.poli(simetrica(X, [(0, a), (190, a + 6)], curva([(190, a + 6), (200, b_ - 60), (120, b_ - 30)]), curva([(120, b_ - 30), (40, b_ - 14), (0, b_ + 12)]))) * m; e.nacar(q, 6 + 6.0 * i, 12, 8, 9, 5, doble=False); e.arista(X, 14, 90, q); e.lagrima(X, b_ - 34, .8)
    D['e'], M['e'] = e, m > .5; t = Dragon(1320, 330, 224); m = t.poli([(418, 40), (902, 40), (902, 304), (418, 304)]); t.nacar(m, 0, 10, 6, 12, 6); [t.arabesco(660 + s * 16, 220, .9, m, 10, s, 4.4) for s in (1, -1)]; t.lagrima(660, 170, 1.2); D['t'], M['t'] = t, m > .5; return D, M


# ---------------------------------------------------------------------------- tiara, espada y escudo
def corona():
    D, M = {}, {}; X = 550; y0, y1 = 318, 382; d = Dragon(1100, 420, 225)
    c = d.poli(simetrica(X, curva([(0, 96), (26, 190), (66, 236), (110, 232)]), curva([(110, 232), (150, 226), (176, 176)]), curva([(176, 176), (200, 250), (260, 284), (330, 296)]), curva([(330, 296), (420, y0), (551, y0)]), [(551, y1)], curva([(551, y1), (300, y1), (130, 388), (0, 419)]))); d.placa(c, 0, 12, 8, 'oro', ORO * .90); d.ribete(c, 7, 5); z = c * (dentro(c) > 15); d.placa(z, 1, 7, 4); d.ribete(z, 3, 2)
    for s in (1, -1): d.abanico([((X + s * 24, 306), (X + s * (70 + 20 * i), 312 - 15 * i), (X + s * (176 - 24 * i), 288 - 24 * i), 11) for i in range(4)][::-1], 16, 1 - (c > .5), True, 2.2); [d.lagrima(X + s * x, 350 - 0 * x, .62) for x in (222, 310, 398, 486)]; [d.voluta(X + s * x, 350, 0 if s > 0 else 180, 50, s * 330, 2.6, 3, donde=z) for x in (240, 328, 416)]
    d.corazon(X, 300, .86, 30); d.lagrima(X, 176, 1.0); D['f'], M['f'] = d, c > .5
    d = Dragon(1100, 420, 226); c = d.poli([(0, y0), (1100, y0), (1100, y1), (0, y1)]); d.placa(c, 0, 9, 6, 'oro', ORO * .9); d.ribete(c, 7, 5); z = c * (dentro(c) > 14); d.placa(z, 1, 6, 4); [d.lagrima(x, 350, .62) for x in range(62, 1100, 122)]; D['b'], M['b'] = d, c > .5; return D, M


def espada():
    """Hoja de acero claro con el alma de oro («h»), guarda alada con el corazón («g») y pomo («q»)."""
    d = Dragon(240, 1640, 227); W = lambda y: np.interp(y, [6, 60, 160, 420, 1200, 1420, 1500, 1560, 1630], [1, 20, 36, 42, 36, 44, 60, 44, 40]); E = d.poli(espejar([(W(y), y) for y in np.linspace(6, 1630, 160)], 120)); e = dentro(E); d.placa(E, 0, 1, 0, 'plata', np.array([.62, .62, .66]) * (d.base / d.base.mean())); w = W(d.F); d.h = np.where(E > .5, 1 + 13 * np.clip(e / np.maximum(w * .62, 1), 0, 1), 0); d._entintar(np.where(E > .5, np.abs(e - w * .62) + .5, 0), 1.6, .4)
    n = d.poli([(120 + x, y) for x, y in ((0, 330), (13, 470), (15, 1600), (-15, 1600), (-13, 470))]); d.placa(n, 7, 5, 4, 'plata', np.array([.30, .30, .33]) * np.ones((d.AL, d.AN, 1))); d.ribete(n, 3, 2.4)
    z = d.poli([(120 + x, y) for x, y in simetrica(0, curva([(0, 1010), (20, 1120), (30, 1300), (34, 1620)]))]); d.placa(z, 15, 6, 4, 'oro', ORO * .30); d.ribete(z, 4, 3)
    for i, y in enumerate(range(1590, 1130, -92)): [d.voluta(120 + s * 3, y, -72 if s > 0 else -108, 66, s * 320, 3.2, 3, donde=z) for s in (1, -1)]
    d.trazo([(120, 1040), (120, 1620)], [1.4, 4], 4, z); d.lagrima(120, 1480, .9); D, M = {'h': d}, {'h': E > .5}
    g = Dragon(1160, 520, 228); X, Y = 580, 270; Z = np.zeros((520, 1160))
    for s in (1, -1):
        L = [((X + s * 40, Y + 26), (X + s * (190 - 6 * i), Y + 40 - 34 * i), (X + s * (400 - 14 * i - 10 * i * i), Y - 20 - 46 * i), 25) for i in range(5)]; Z = np.maximum(Z, g.abanico(L, 0, None, False, 4, 5)); L = [((X + s * 40, Y + 30), (X + s * (120 - 4 * i), Y + 34 - 24 * i), (X + s * (232 - 10 * i - 7 * i * i), Y - 6 - 36 * i), 20) for i in range(4)]; Z = np.maximum(Z, g.abanico(L, 26, None, True, 4))
    q = g.poli(simetrica(X, curva([(0, Y - 190), (34, Y - 110), (84, Y - 70), (90, Y)]), curva([(90, Y), (86, Y + 60), (50, Y + 110), (44, Y + 190)]), [(44, Y + 190), (0, Y + 200)])); g.placa(q, 40, 18, 14, 'oro', ORO * .92); g.ribete(q, 9, 6); g.corazon(X, Y + 4, 1.20, 58); g.lagrima(X, Y - 104, 1.0); g.lagrima(X, Y + 126, .9); D['g'], M['g'] = g, np.maximum(Z, q) > .5
    g = Dragon(300, 330, 229); m = g.poli([(x, 330 - y) for x, y in simetrica(150, curva([(0, 14), (60, 40), (104, 100), (106, 160)]), curva([(106, 160), (90, 236), (54, 262), (50, 322)]), [(50, 322), (0, 322)])]); g.placa(m, 0, 18, 13, 'oro', ORO * .92); g.ribete(m, 9, 6); g.corazon(150, 186, 1.0, 16); D['q'], M['q'] = g, m > .5; return D, M


def escudo():
    """Escudo de lágrima con dos alas que lo abrazan y el corazón en el centro («f»), y su dorso («b»)."""
    AN, AL, X = 900, 1240, 450; d = Dragon(AN, AL, 230)
    C = simetrica(X, curva([(0, 86), (50, 50), (90, 60), (130, 92)]), curva([(130, 92), (210, 70), (300, 40), (404, 14)]), curva([(404, 14), (420, 200), (418, 420), (384, 640)]), curva([(384, 640), (330, 880), (200, 1080), (0, 1230)])); E = d.poli(C); d.placa(E, 0, 20, 14, 'oro', ORO * .92); d.ribete(E, 12, 8); z = E * (dentro(E) > 40); d.nacar(z, 4, 14, 10, 8, 6); I = z * (dentro(z) > 24)
    c = d.poli(simetrica(X, curva([(0, 150), (100, 170), (170, 260), (176, 420)]), curva([(176, 420), (170, 700), (110, 920), (0, 1110)]))) * z; d.seda(c, 10, ESMERALDA, 84, 9, 6); d.ribete(c, 11, 7)                        # campo de seda esmaltada
    for s in (1, -1):
        P = d.voluta(X + s * 190, 150, -14 if s > 0 else 194, 330, s * 330, 8, 6, donde=I); d.hojas(P, .3, s, 60, 6, I); P = d.voluta(X + s * 268, 740, 112 if s > 0 else 68, 330, -s * 330, 8, 6, donde=I); d.hojas(P, .3, s, 60, 6, I); d.voluta(X + s * 190, 940, 112 if s > 0 else 68, 190, -s * 320, 6, 5, donde=I); d.voluta(X + s * 330, 380, -92 if s > 0 else -88, 210, s * 320, 6, 5, donde=I)
        P = d.voluta(X + s * 12, 800, 70 if s > 0 else 110, 260, -s * 320, 8, 5, donde=c * (dentro(c) > 14)); d.hojas(P, .3, s, 60, 6, c); P = d.voluta(X + s * 10, 940, 70 if s > 0 else 110, 170, -s * 320, 6.5, 5, donde=c * (dentro(c) > 14)); P = d.voluta(X + s * 12, 330, -70 if s > 0 else -110, 200, s * 320, 7, 5, donde=c * (dentro(c) > 14))
    d.trazo([(X, 640), (X, 1070)], [10, 3], 7, c); Y = 560
    for s in (1, -1):
        p = lambda x, y: (X + s * x, Y + y); L = []
        for i in range(9): t = i / 8; g = np.radians(-80 + 116 * t); l = 420 - 60 * t - 60 * np.sin(np.pi * t)**2; L.append((p(40, 10), p(40 + .5 * l * np.cos(g) + 50 * (1 - t), .5 * l * np.sin(g) + 60 - 20 * t), p(20 + l * np.cos(g) * .92, l * np.sin(g) + 10), 34))
        d.abanico(L, 24, 1 - (E > .5), True, 3); L = []
        for i in range(7): t = i / 6; g = np.radians(-70 + 106 * t); l = 262 - 40 * t; L.append((p(34, 10), p(36 + .5 * l * np.cos(g) + 30 * (1 - t), .5 * l * np.sin(g) + 40 - 14 * t), p(30 + l * np.cos(g), l * np.sin(g) + 12), 29))
        d.abanico(L, 48, None, False, 3, 5)
    q = d.poli(simetrica(X, curva([(0, Y - 180), (40, Y - 110), (100, Y - 70), (106, Y)]), curva([(106, Y), (96, Y + 76), (40, Y + 120), (0, Y + 210)]))); d.placa(q, 68, 22, 16, 'oro', ORO * .92); d.ribete(q, 11, 7); d.corazon(X, Y, 1.62, 82); d.lagrima(X, Y + 140, 1.4); d.lagrima(X, Y - 118, 1.2)
    b = Dragon(AN, AL, 231); b.cuero_(E, 0, 12, 6, .9, 16); [b.banda([(20, y), (X, y + 5), (880, y)], 60, 1.2, None, E, 8, 7) for y in (420, 760)]; return dict(f=d, b=b), dict(f=E > .5, b=E > .5)


TODAS = dict(peto=peto, gola=gola, hombrera=hombrera, brazal=brazal, cinturon=cinturon, falda=falda, muslera=muslera, bota=bota, corona=corona, espada=espada, escudo=escudo)


# ---------------------------------------------------------------------------- piezas en volumen
def plumas(T, L, R):
    """Plumas de metal: L = [(nombre, puntos de la raíz a la punta, eje del ancho, medio ancho)]; R: rectángulo del atlas (columnas: de la raíz a la punta)."""
    from scipy.interpolate import PchipInterpolator as Pch
    x, y, w, h = R; d = Dragon(w, h, 90); m = np.ones((h, w)); d.placa(m, 0, 1, 0); v = d.F / h; t = d.C / w; e = np.abs(np.cos(2 * np.pi * v)); q = np.abs(((v * 2) % 1) - .5) * 2       # q: 0 en el raquis, 1 en el filo
    b = (t * 15 - q * 1.6) % 1; k = suave(.86, .98, b) * suave(1, .9, q); d.col *= (1 - .34 * k)[..., None]; d.h -= 2.2 * T.ESC * k; o = np.maximum(suave(.905, .935, e), suave(.11, .07, q)); o = np.maximum(o, suave(.10, .07, t)); d._capa(o, ORO * .92, oro=1.0); d.h += 3 * T.ESC * o; c = {n: d.V()[n] * 1.0 for n in ('oro', 'cuero', 'tela', 'malla', 'gema')}; T.pegar(x, y, d.col, **c); T.ALTURA[y:y + h, x:x + w] = d.h * .8
    for nombre, P, A, ancho in L:
        P = np.asarray(P, float); D = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); F = [Pch(D, P[:, i]) for i in range(3)]; e_ = np.asarray(A, float)
        def f(U, V, D=D, F=F, e_=e_, ancho=ancho):
            p = lambda s: np.stack([g(np.clip(s, 0, 1) * D[-1]) for g in F], -1); Q = p(U); t = p(U + .01) - p(U - .01); t /= np.linalg.norm(t, axis=-1, keepdims=True); a = e_ - t * (t @ e_)[..., None]; a /= np.linalg.norm(a, axis=-1, keepdims=True); n = np.cross(t, a)
            w = ancho * (.24 + .76 * np.clip(U / .5, 0, 1)**.6) * np.sqrt(np.clip(1 - np.clip((U - .58) / .42, 0, 1)**2.1, 0, 1)) + .0004; an = 2 * np.pi * V; return Q + a * (w * np.cos(an))[..., None] + n * (w * .17 * np.sin(an) + .0011 * np.sign(np.sin(an)) * np.sqrt(np.abs(np.sin(an))) * suave(1, .9, U))[..., None]
        T.anadir_tira(nombre, f, (15, 13), (141, 61), R); T.piezas[-1]['grupo'] = ''


def _espada(k):
    from enrollar import C4, N, cordon
    T, M = k.T, k.M; T.unidad = u = .0005; T.colocar('h', 8, 8, 1.22, (30, 0, 210, 1640)); T.colocar('g', 240, 8, 1.5, (0, 0, 1160, 520)); T.colocar('q', 240, 800, 1.8, (20, 0, 280, 330)); CUE, MET = k.r4(760, 800, 700, 500), k.r4(760, 1320, 700, 120); k.metal(MET); Y = .098 + 1630 * u; e = .000265
    def trenza(d, m): d.pano(m, ESMERALDA * 1.2, 0, 1, 0); b = (d.F / d.AL * 9 + d.C / d.AN) % 1; o = suave(.10, .05, np.minimum(b, 1 - b)); d.h += 6 * np.sin(np.pi * b)**.5; d.col *= (.45 + .7 * np.sin(np.pi * b)**.5)[..., None]; d._capa(o, ORO * .85, oro=1.0)
    k.rect_de(CUE, trenza); T.mapas['h'] = lambda c, f, h: np.stack([(c - 120) * u * .92, -h * .00042, Y - f * u], -1); T.mapas['g'] = lambda c, f, h: np.stack([(c - 580) * e, -(.002 + h * .00020), .104 + (270 - f) * e], -1); T.mapas['q'] = lambda c, f, h: np.stack([(c - 150) * .00023, -(.002 + h * .00036), -.090 - (f - 8) * .00023], -1)
    def dos(): T.piezas[-1]['doble'] = 1
    k.cara('hoja', 'h', M['h'], 2600); dos(); k.cara('guarda', 'g', M['g'], 6400, canto=10); dos(); k.cara('pomo', 'q', M['q'], 1300, canto=12); dos()
    k.tira('mango', cordon([(0, 0, z) for z in np.linspace(.080, -.092, 13)], .0145 + .0015 * np.sin(np.linspace(0, 2 * np.pi, 13))**2), (13, 13), (161, 65), CUE)
    for i, z in enumerate((.066, -.086)): k.tira(f'virola{i}', cordon([(0, 0, z + d) for d in (-.007, -.003, .003, .007)], [.0165, .0195, .0195, .0165]), (4, 13), (31, 49), MET)
    A = N['agarre']['espada']; mano, loc = C4 @ np.array(A['mano']) @ C4.T, C4 @ np.array(A['local']) @ C4.T; T.padres['Mano_Espada'] = ('hand_R', mano); T.montar('Espada_Dragon' + SUF, k.igual, distancia_ao=.03, px=u); T.pintar(tinta=k.TINTAS); T.exportar({'Mano_Espada': (loc, False)})


def _escudo(k):
    from enrollar import C4, N, cordon
    T, M, H = k.T, k.M, k.H; T.unidad = u = .00060; T.colocar('f', 8, 8, 1.62, (20, 4, 880, 1240)); T.colocar('b', 1420, 8, .70, (20, 4, 880, 1240)); CUE = k.r4(1420, 900, 600, 300); k.cuero(CUE, .8)
    z = lambda c, q: ((c - 450) * u)**2 / 1.35 + ((q - 590) * u)**2 / 4.2; f = lambda c, q, h, s: np.stack([(c - 450) * u, -(.122 - z(c, q) + s + h * u * .70), (590 - q) * u], -1); T.mapas['f'] = lambda c, q, h: f(c, q, h, 0); T.mapas['b'] = lambda c, q, h: f(c, q, -np.asarray(h) * .6, -.018)
    k.cara('cara', 'f', M['f'], 11000, canto=24); T.anadir('dorso', lambda p: T.lamina('b', M['b'], H['b'], T.uv('b'), p), 1500); T.piezas[-1]['grupo'] = ''
    k.tira('asa', cordon([(0, .052, z) for z in (-.0851, -.085, -.04, 0, .04, .085, .0851)], (0, .016, .016, .016, .016, .016, 0)), (7, 13), (41, 49), CUE)
    for s in (1, -1): k.tira(f'soporte{s}', cordon([(0, .058, s * .078), (0, .02, s * .080), (0, -.04, s * .086), (0, -.102, s * .092)], .0085), (9, 9), (41, 33), CUE)
    A = N['agarre']['escudo']; T.padres['Mano_Escudo'] = (A['hueso'], C4 @ np.array(A['mano']) @ C4.T); T.montar('Escudo_Dragon' + SUF, k.igual, distancia_ao=.06, px=u); T.pintar(tinta=k.TINTAS); T.exportar({'Mano_Escudo': (C4 @ np.array(A['local']) @ C4.T, False)})


FORMAS = {'espada': _espada, 'escudo': _escudo}


def rampas(T):
    T.BRASA = False; T.METAL = .50
    T.ACERO_R = [(0, '#1f1c25'), (.35, '#575160'), (.62, '#928a96'), (.84, '#b9b0b4'), (1, '#e4dcd9')]                                   # nácar
    T.PLATA_R = [(0, '#14171c'), (.35, '#434951'), (.62, '#7f868f'), (.84, '#b9bfc7'), (1, '#f4f6f8')]
    T.ORO_R = [(0, '#1e0904'), (.3, '#5c2412'), (.58, '#99492a'), (.8, '#c87a4c'), (.94, '#ecab7c'), (1, '#ffdfc2')]                       # oro rosa
    T.CUERO_R = [(0, '#060303'), (.35, '#1c0f0b'), (.65, '#3c2118'), (.88, '#66402f'), (1, '#a67a60')]
    T.GEMA_R = [(0, '#1c0109'), (.4, '#5e0624'), (.7, '#98093a'), (.9, '#cc2459'), (1, '#ff7fa6')]                                        # rubí rosa
    import sys
    cual = next(a for a in sys.argv[1:] if a in TODAS); r4 = lambda *q: tuple(int(v * T.ESC) for v in q); g = np.radians
    def antes():
        if cual == 'hombrera':                     # ala de pie: seis plumas en abanico, de casi vertical a casi horizontal
            L = []
            for i, (a, l, w) in enumerate(((20, .235, .0215), (36, .240, .0220), (52, .222, .0215), (68, .195, .0205), (84, .160, .0190))):
                c, s = np.sin(g(a)), np.cos(g(a)); p = np.array([.052 + .010 * i, .012 + .007 * i, .082 - .012 * i]); L.append((f'pluma{i}', [p, p + (c * l * .5 + .012, .010, s * l * .5 - .004), p + (c * l - .012 * s, .034, s * l + .010 * c)], (s, .10, -c), w))
            for i, (a, l, w) in enumerate(((34, .135, .0165), (56, .128, .0160), (78, .108, .0150))): c, s = np.sin(g(a)), np.cos(g(a)); p = np.array([.060 + .010 * i, -.006 + .006 * i, .082 - .012 * i]); L.append((f'cobertora{i}', [p, p + (c * l * .5 + .008, .002, s * l * .5), p + (c * l, .014, s * l)], (s, .10, -c), w))
            plumas(T, L, r4(1110, 830, 900, 300))
        if cual == 'brazal':                       # tres plumas que salen del codo
            q = T.mapas['p'](np.array([[200.]]), np.array([[150.]]), np.array([[20.]]))[0, 0]; plumas(T, [(f'pluma{i}', [q + (-.014, .010 * i, -.030 + .006 * i), q + (np.sin(g(a)) * l * .5 + .006, .010 * i, np.cos(g(a)) * l * .5 - .02), q + (np.sin(g(a)) * l, .012 * i + .01, np.cos(g(a)) * l - .01)], (np.cos(g(a)), .2, -np.sin(g(a))), w) for i, (a, l, w) in enumerate(((58, .098, .0135), (36, .125, .0145), (16, .135, .0145)))], r4(520, 1880, 900, 160))
        if cual == 'corona':                       # alas en las sienes
            from enrollar import N, cuerpo, polar
            cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']; L = []
            for s in (1, -1):
                p = polar(np.array([[s * 74.]]), cab(np.array([[s * 74.]]), 1.935) + .012, 1.944, C0)[0, 0]; n = np.array([s * .82, -.57, 0])
                for i, (a, l, w) in enumerate(((14, .150, .0135), (32, .158, .0140), (50, .142, .0135), (68, .112, .0125))): d = np.array([s * .30, .95 * np.sin(g(a)), np.cos(g(a))]); d /= np.linalg.norm(d); q = p + n * .002 * (4 - i) + (0, .005 * i, -.003 * i); L.append((f'ala{s}{i}', [q - d * .010, q + d * l * .5 + np.array([s * .010, 0, -.006]), q + d * l], np.cross(d, n), w))
            plumas(T, L, r4(8, 960, 1300, 260))
    T.antes = antes
