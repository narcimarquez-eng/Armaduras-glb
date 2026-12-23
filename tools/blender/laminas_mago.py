"""Los dibujos del conjunto de mago (★ Archimago del Eclipse): terciopelo violeta con damasco, seda marfil bordada, filigrana de oro, runas y amatistas.

Cada función devuelve {vista: Dibujo} y las máscaras de las piezas. Dentro de un conjunto todos los dibujos miden lo mismo.
"""
import numpy as np
from scipy import ndimage as ndi

from dibujo import ORO, Dibujo, bez, dentro, espejar
from hoja_placas import suave

VIOLETA, NOCHE, MARFIL, LILA = (np.array(c) for c in ((.088, .030, .180), (.036, .022, .085), (.62, .53, .41), (.42, .22, .62)))


LARGO, BAJO = 1.0, None                            # falda: qué parte del largo cubre y, si se da, el perfil de su orilla (un tema puede cambiarlos)


class Lienzo(Dibujo):
    """Dibujo con telas: fondo de color, damasco, pliegues y cenefas."""

    def pano(s, m, col, nivel=0.0, bisel=6, caida=2.0, damasco=0, pliegue=0, contra=1.5):
        g = np.random.default_rng(9).random((s.AL, s.AN)); hilo = .94 + .06 * np.sin(s.C * 2.1) * np.sin(s.F * 2.1) + .06 * (g - .5); c = np.asarray(col) * hilo[..., None]; h = 0
        if damasco:
            p = float(damasco); v = s.F / (p * 1.5); fila = np.round(v); u = s.C / p + .5 * (fila % 2); du, dv = (u - np.round(u)) * 2, (v - fila) * 2; r, a = np.hypot(du, dv), np.arctan2(du, -dv)
            k = np.clip(s.trama(du, dv, r, a), 0, 1); c = c * (1 + (contra - 1) * k)[..., None]; h = 1.1 * k
        s.placa(m, nivel, bisel, caida, 'tela', c); b = m > .5
        if pliegue: s.h += np.where(b, pliegue * np.sin(s.C / s.AN * 2 * np.pi * 7 + 1.5 * np.sin(s.F / 160)), 0)
        s.h += np.where(b, h, 0)

    def trama(s, du, dv, r, a):
        """Dibujo del damasco dentro de su casilla (du, dv de -1 a 1; r, a en polares)."""
        return suave(.05, -.02, r - (.46 + .20 * np.cos(4 * a) + .10 * np.cos(8 * a))) * suave(.10, .16, r) + suave(.10, .05, np.abs(np.abs(du) + np.abs(dv) - 1.0))

    def cenefa(s, m, w=12, banda=34, alto=6, fondo=NOCHE, donde=None, paso=46):
        """Ribete de oro y, por dentro, una banda oscura con puntadas en rombo y su filete."""
        z = np.ones_like(s.h) if donde is None else donde * 1.0; d = dentro(m) - .5; b = (d > w) & (d < w + banda) & (z > .5)
        s.col[b] = np.asarray(fondo) * .9; linea = (np.abs(d - w - banda / 2) < .8) & (z > .5) if banda else np.zeros_like(b); Q = np.argwhere(linea).astype(float); r = banda * .24
        while len(Q):                              # puntadas en rombo, a la misma distancia una de otra a lo largo de la orla
            q = Q[0]; y, x = q
            for _ in range(4000):
                k = suave(r + .8, r - .8, np.abs(s.C - x) + np.abs(s.F - y)); s._capa(k, ORO * .9, oro=1.0); s.h += 2.0 * k
                e = np.hypot(*(Q - q).T); Q = Q[e >= paso * .98]; e = e[e >= paso * .98]
                if not len(Q) or e.min() > paso * 2.2: break
                q = Q[np.argmin(e)]; y, x = q
        fil = suave(2.4, 1.4, np.abs(d - w - banda)) * z * (d > 0); s._capa(fil, ORO, oro=1.0); s.h += 2.5 * fil; s.ribete(m, w, alto, donde)

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """Luna creciente de oro con la amatista en el hueco y rayos alrededor."""
        a = np.linspace(0, 2 * np.pi, 60); c, k = np.cos(giro), np.sin(giro); f = lambda q: [(x + c * u - k * v, y + k * u + c * v) for u, v in q]
        fuera = np.stack([r * np.cos(a), r * np.sin(a)], 1); m = s.poli(f(fuera)); hueco = s.poli(f(fuera * .76 + [0, -r * .30])); L = m * (1 - hueco) * (1 if donde is None else donde)
        for i in range(16):
            t = 2 * np.pi * i / 16; q = r * (1.62 if i % 2 == 0 else 1.32); s.trazo([(x + r * 1.10 * np.cos(t), y + r * 1.10 * np.sin(t)), (x + q * np.cos(t), y + q * np.sin(t))], [r * .055, .7], 3, donde)
        s.placa(L, s.h[int(y), int(x)] + 6, r * .16, r * .12, 'oro', ORO); s.joya(x, y - r * .22, r * .27, r * .42, r * .10)

    def volutas(s, cx, y, dx, ang, largo, giro, w, donde=None, hojas=()):
        for q in (1, -1):
            P = s.voluta(cx + q * dx, y, ang if q > 0 else 180 - ang, largo, q * giro, w, donde=donde)
            for i, l, g in hojas: s.hojas(P, i, q * l, g, w * .7, donde)

    def ondas(s, cx, y, x0, x1, n, w=4.5, alto=26, donde=None):
        """Roleo que corre a lo largo de una orla, igual a ambos lados del eje."""
        for q in (1, -1):
            for i in range(n):
                x = x0 + (x1 - x0) * (i + .5) / n; g = 1 if i % 2 else -1; s.voluta(cx + q * (x - (x1 - x0) / n * .5), y + g * alto * .25, 0 if q > 0 else 180, (x1 - x0) / n * 1.7, q * g * 330, w, 3.5, donde=donde)


def tunica():
    """Delante y detrás, desenrolladas alrededor del tronco: 4,9 px por grado, 0,5 mm por fila."""
    M = {}; cx = 480
    D = Lienzo(960, 1010, 61); C = D.poli(espejar([(0, 150), (60, 118), (150, 20), (250, 10), (300, 60)] + bez((300, 60), (300, 230), (350, 330), (466, 352)) + [(466, 940), (240, 962), (0, 1000)], cx))
    D.pano(C, VIOLETA, damasco=74)
    for s in (1, -1):                              # costuras de oro del hombro a la cintura
        D.trazo(bez((cx + s * 236, 14), (cx + s * 250, 360), (cx + s * 330, 520), (cx + s * 190, 960), 50), 6, 5, C); D.trazo(bez((cx + s * 262, 40), (cx + s * 280, 370), (cx + s * 372, 540), (cx + s * 236, 960), 50), 2.4, 3, C)
        D.runas([(cx + s * 330, 640), (cx + s * 268, 880)][::1], 26, w=2.0, donde=C)
        P = D.voluta(cx + s * 262, 470, 90 - s * 40, 330, -s * 330, 7.5, donde=C); [D.hojas(P, i, l * s, 34, 5, C) for i, l in ((.22, 1), (.36, -1), (.5, 1))]
    S = D.poli(espejar([(0, 150), (60, 118), (150, 20), (196, 14)] + bez((196, 14), (190, 260), (176, 420), (118, 600)) + bez((118, 600), (92, 760), (96, 860), (106, 975)) + [(0, 1000)], cx)); D.pano(S * C, MARFIL, 7, damasco=58, contra=.74); D.ribete(S * C, 13, 7)
    I = S * C; D.volutas(cx, 250, 34, -50, 230, -320, 7, I, ((.3, 1, 34), (.5, -1, 28))); D.volutas(cx, 420, 30, 40, 200, 320, 6.5, I, ((.3, -1, 30),)); D.media_luna(cx, 332, 62, I)
    for y, r in ((560, 16), (690, 14), (810, 13)):
        q = D.poli(espejar([(0, y - 34), (74, y - 22), (100, y), (60, y + 14), (0, y + 44)], cx)) * I; D.placa(q, 12, 8, 5, 'oro', ORO * .92); D.ribete(q, 6, 4); D.joya(cx, y + 2, r, r * 1.6, 6)
        for s in (1, -1): D.trazo(bez((cx + s * 26, y + 50), (cx + s * 60, y + 74), (cx + s * 74, y + 60), (cx + s * 96, y + 76)), [3] * 20, 3, I)
    e = D.poli(espejar([(0, 150), (60, 118), (150, 20), (196, 14), (186, 60), (86, 150), (0, 196)], cx)) * C; D.placa(e, 16, 8, 5, 'oro', ORO * .9); D.ribete(e, 7, 4); D.ribete(C, 10, 5, D.F > 300); M['f'] = C > .5
    E = Lienzo(960, 1010, 62); B = E.poli(espejar([(0, 6), (150, 0), (300, 60)] + bez((300, 60), (300, 230), (350, 330), (466, 352)) + [(466, 940), (240, 962), (0, 1000)], cx)); E.pano(B, VIOLETA, damasco=74)
    for s in (1, -1):
        E.trazo(bez((cx + s * 226, 20), (cx + s * 220, 380), (cx + s * 180, 600), (cx + s * 120, 980), 50), 6, 5, B); E.trazo(bez((cx + s * 250, 30), (cx + s * 246, 390), (cx + s * 208, 610), (cx + s * 150, 980), 50), 2.4, 3, B)
        P = E.voluta(cx + s * 250, 520, 90 - s * 40, 330, -s * 330, 7.5, donde=B); [E.hojas(P, i, l * s, 34, 5, B) for i, l in ((.22, 1), (.36, -1), (.5, 1))]
    E.media_luna(cx, 400, 84, B); E.volutas(cx, 560, 26, 60, 300, 330, 8, B, ((.25, -1, 40), (.45, 1, 32)))
    for y in range(640, 960, 46): E.trazo([(cx - 66, y - 20), (cx, y), (cx + 66, y - 20)], 4, 4, B)
    E.runas([(cx - 200, 150), (cx, 190), (cx + 200, 150)], 34, w=2.4, donde=B); E.ribete(B, 10, 5, E.F > 300); M['b'] = B > .5
    return {'f': D, 'b': E}, M


def esclavina():
    """Media esclavina (0° delante, 180° detrás): dos capas en picos. Más media tira del cuello alto."""
    M = {}; g = 6.0; D = Lienzo(1100, 700, 63); th = lambda x: x * g; largo = lambda t: np.interp(t, [0, 14, 45, 90, 135, 180], [250, 262, 300, 330, 400, 500])
    def capa(k, picos, corte):
        P = [(th(corte), 0), (1400, 0), (1400, largo(180) * k * .98), (th(181), largo(180) * k * .98)]; b = np.linspace(192, corte, picos + 1)
        for a, c in zip(b[:-1], b[1:]):
            m = (a + c) / 2; y0, y1, yb = largo(a) * k, largo(m) * k, largo(c) * k; P += bez((th(a), y0 * .86), (th(a - (a - m) * .3), y0 * .97), (th(m + (a - m) * .25), y1 * .96), (th(m), y1 * 1.07), 10) + bez((th(m), y1 * 1.07), (th(m - (m - c) * .25), y1 * .96), (th(c + (m - c) * .3), yb * .97), (th(c), yb * .86), 10)
        return D.poli(P), b
    A, _ = capa(1.0, 9, 17); D.pano(A, MARFIL, 0, damasco=52, contra=.74); D.cenefa(A, 10, 24, 5, VIOLETA, None, 40)
    B, b = capa(.70, 7, 15); D.pano(B, VIOLETA, 12, damasco=60); D.cenefa(B, 12, 0, 6)
    for a, c in zip(b[:-1], b[1:]):
        m = (a + c) / 2; y = largo(m) * .70; D.joya(th(m), y - 34, 11, 19, 6)
        for s in (1, -1): D.voluta(th(m) + s * 14, y - 60, -90 + s * 46, 120, -s * 300, 5, 4, donde=B)
    D.trazo([(th(15), 34), (th(181), 34)], 6, 6, B); D.trazo([(th(15), 52), (th(181), 52)], 2.4, 3, B)
    M['m'] = D.al & (D.F < 690) & (D.C < th(180.2)); H = Lienzo(1100, 700, 64); K = H.poli([(th(20), 186)] + bez((th(20), 186), (th(24), 90), (th(30), 50), (th(48), 34)) + bez((th(48), 34), (th(90), 20), (th(130), 6), (1400, 4)) + [(1400, 190), (th(20), 190)])
    H.pano(K, VIOLETA, 0, damasco=46); H.cenefa(K, 11, 0, 6)
    for i, t in enumerate((48, 78, 108, 138, 168)): H.voluta(th(t) - 40, 120, -20 if i % 2 else 20, 150, (-1 if i % 2 else 1) * 330, 5, 4, donde=K); H.joya(th(t) + 42, 112, 9, 15, 5)
    M['c'] = (K > .5) & (H.C < th(180.2)); return {'m': D, 'c': H}, M


def hombrera():
    """Tres pétalos escalonados; 90° (hacia fuera) en la columna 480, 4,4 px por grado, 0,4 mm por fila."""
    V, M = {}, {}; cx = 480
    for n, col, fila, an, la, sem in (('c', VIOLETA, 610, 440, 520, 65), ('q', MARFIL, 470, 420, 380, 66), ('a', VIOLETA, 310, 400, 0, 67)):
        D = Lienzo(960, 640, sem); P = D.poli(espejar([(0, 0), (an, 0)] + bez((an, 0), (an + 20, fila * .45), (an - 60, fila * .74), (an * .52, fila * .80)) + bez((an * .52, fila * .80), (an * .30, fila * .82), (40, fila * .88), (0, fila)), cx)); D.pano(P, col, 0, 10, 4, damasco=56, contra=1.45 if n != 'q' else .74)
        D.cenefa(P, 15, 26 if n != 'a' else 0, 8, NOCHE if n != 'q' else VIOLETA); d = dentro(P); I = 1.0 * (d > (46 if n != 'a' else 17))
        if n == 'a':
            D.volutas(cx, 200, 40, -30, 330, -330, 10, I, ((.2, 1, 46), (.36, -1, 40), (.5, 1, 30))); D.volutas(cx, 90, 60, 20, 300, 330, 8, I, ((.3, -1, 34),)); D.media_luna(cx, 166, 58, I)
        else:
            y = fila * .72; D.volutas(cx, y, 34, -26, 260, -330, 8, I, ((.25, 1, 38), (.45, -1, 30))); D.joya(cx, y, 20, 34, 9); D.volutas(cx, y - 20, 200, -10, 200, 320, 6, I)
        V[n], M[n] = D, P > .5
    return V, M


def manga():
    """Manga ancha desenrollada (0 a 360°, con el pico largo en 180°) y brazal de oro."""
    M = {}; D = Lienzo(1100, 760, 68); x = np.linspace(0, 1100, 90); t = x / 1100 * 360; y = 330 + 390 * suave(40, 180, t) * suave(320, 180, t); P = D.poli([(0, 0), (1100, 0)] + [(a, b) for a, b in zip(x[::-1], y[::-1])]); D.pano(P, VIOLETA, damasco=70)
    dy = np.interp(D.C, x, y) - D.F; b = (P > .5) & (dy > 16) & (dy < 74); D.col[b] = NOCHE * .9
    for k, w in ((8, 8), (78, 3), (92, 1.6)): D.trazo([(a, c - k) for a, c in zip(x, y)], w, 5, P)
    for i in range(14):
        a = (i + .5) * 1100 / 14; c = float(np.interp(a, x, y)); q = np.degrees(np.arctan2(np.interp(a + 20, x, y) - np.interp(a - 20, x, y), 40)); D.voluta(a - 34, c - 45, q + (35 if i % 2 else -35), 118, (-1 if i % 2 else 1) * 330, 4.6, 4, donde=P)
    for a in (360, 550, 740): D.joya(a, float(np.interp(a, x, y)) - 118, 14, 24, 8)
    D.volutas(550, 470, 26, -60, 320, -330, 9, P, ((.25, 1, 44), (.42, -1, 36))); D.runas([(40, 200), (1060, 200)], 34, w=2.4, donde=P)
    for v, w in ((16, 9), (40, 3)): D.trazo([(0, v), (1100, v)], w, 6, P)
    M['m'] = P > .5; H = Lienzo(1100, 760, 69); cx = 330; Q = H.poli(espejar([(0, 0), (150, 34), (300, 40), (306, 330), (150, 352), (0, 400)], cx)); H.placa(Q, 0, 10, 5, 'oro', ORO * .72); H.ribete(Q, 14, 7); I = 1.0 * (dentro(Q) > 15)
    p = H.poli(espejar([(0, 40), (110, 74), (120, 290), (0, 350)], cx)); H.pano(p, VIOLETA, 6, damasco=40); H.ribete(p, 9, 6); H.volutas(cx, 200, 26, -60, 170, -320, 6, p, ((.3, 1, 26),)); H.volutas(cx, 210, 26, 60, 150, 320, 5.5, p); H.joya(cx, 196, 26, 46, 11)
    H.volutas(cx, 190, 150, -50, 200, 320, 6.5, I); H.volutas(cx, 210, 150, 50, 200, -320, 6.5, I); M['z'] = Q > .5
    return {'m': D, 'z': H}, M


def faja():
    M = {}; V = {}
    for v in 'fb':
        D = Lienzo(1280, 420, 71); cx = 640; F = D.poli(espejar([(0, 30), (645, 60), (645, 236), (300, 250), (0, 300)] if v == 'f' else [(0, 40), (645, 60), (645, 236), (0, 262)], cx)); D.pano(F, MARFIL, 0, damasco=0)
        for i in range(6): y = 74 + i * 30; D.h += np.where(F > .5, 6 * np.exp(-((D.F - y - 10 * np.sin(D.C / 170 + i)) / 9)**2), 0)
        for y in (60, 236): D.trazo([(0, y + 12 * (1 if y < 100 else -1)), (1280, y + 12 * (1 if y < 100 else -1))], 8, 7, F)
        for s in (1, -1):
            for x in (250, 470):
                q = D.poli([(cx + s * x + a, 148 + b) for a, b in ((0, -92), (44, -60), (56, 0), (44, 60), (0, 92), (-44, 60), (-56, 0), (-44, -60))]); D.placa(q, 14, 9, 6, 'oro', ORO * .9); D.ribete(q, 9, 5); D.joya(cx + s * x, 148, 16, 28, 7)
        if v == 'b': D.media_luna(cx, 156, 62, F)
        V[v], M[v] = D, F > .5
    D = Lienzo(1280, 420, 72); c = 210; a = np.linspace(0, 2 * np.pi, 121)[:-1]; r = 176 + 22 * np.cos(8 * a); P = D.poli([(c + q * np.sin(t), c - q * np.cos(t)) for q, t in zip(r, a)]); D.placa(P, 10, 22, 12, 'oro', ORO * .85); D.ribete(P, 14, 8)
    q = D.poli([(c + 126 * np.sin(t), c - 126 * np.cos(t)) for t in a]); D.pano(q, NOCHE, 14); D.ribete(q, 10, 7); D.media_luna(c, c + 4, 70, q)
    for i in range(8): t = np.pi * 2 * i / 8; D.joya(c + 158 * np.sin(t), c - 158 * np.cos(t), 9, 13, 4)
    V['m'], M['m'] = D, P > .5; return V, M


def falda():
    """Sobrefalda (media, de 0 a 180°), delantal de seda y picos de cadera. 0,9 mm por fila."""
    V, M = {}, {}; D = Lienzo(1200, 1240, 73); g = 1150 / 180.0; th = lambda t: t * g
    borde = [(th(np.interp(q, [0, .25, 1], [16, 27, 40])), q * 1150) for q in np.linspace(0, LARGO, 30)]; P = D.poli([(1400, 0)] + borde + ([(th(t), BAJO(t) * LARGO) for t in np.linspace(42, 182, 400)] if BAJO else bez(borde[-1], (th(70), 1150), (th(130), 1190), (th(180), 1222), 30)) + [(1400, 1222 * LARGO)]); D.pano(P, VIOLETA, damasco=92)
    D.cenefa(P, 16, 62, 8, NOCHE, 1.0 * (D.F > 14), 74); X = np.interp(np.arange(0, int(1150 * LARGO), 1), [q[1] for q in borde], [q[0] for q in borde]); I = 1.0 * (dentro(P) > 84)
    for i, y in enumerate(range(180, int(1080 * LARGO), 150)): Q = D.voluta(X[y] + 104, y + 60, -60, 300, (1 if i % 2 else -1) * 330, 7, 5, donde=I); D.hojas(Q, .3, 1, 36, 5, I)
    for i in range(5): x = th(58) + i * (th(166) - th(58)) / 5; y = (1090 + 8 * i) * LARGO; Q = D.voluta(x, y, -30, 330, (-1 if i % 2 else 1) * 330, 8, 5, donde=I); D.hojas(Q, .3, -1, 40, 6, I); D.hojas(Q, .45, 1, 34, 5, I)
    D.runas([(th(52), 846 * LARGO), (th(176), 890 * LARGO)], 46, w=3.2, donde=I); x = th(180); D.media_luna(x, 640, 118, I); D.volutas(x, 850, 34, -40, 380, -330, 10, I, ((.25, 1, 50), (.45, -1, 40))); D.trazo([(x, 220), (x, 420)], [2, 6], 5, I); D.trazo([(x, 800), (x, 1040)], [6, 2], 5, I); D.joya(x, 1000, 22, 40, 10)
    V['s'], M['s'] = D, (P > .5) & (D.C < th(180.3))
    H = Lienzo(1200, 1240, 74); cx = 260; K = H.poli(espejar([(0, 0), (150, 0)] + bez((150, 0), (160, 400), (190, 700), (214, 930)) + [(214, 930), (120, 1010), (0, 1130)], cx)); H.pano(K, MARFIL, damasco=80, contra=.74); H.cenefa(K, 15, 40, 8, VIOLETA, 1.0 * (H.F > 10), 58); I = 1.0 * (dentro(K) > 58)
    H.media_luna(cx, 260, 92, I); H.volutas(cx, 430, 24, -50, 250, -330, 8, I, ((.25, 1, 40), (.45, -1, 32))); H.volutas(cx, 450, 22, 50, 250, 330, 8, I, ((.3, -1, 38),)); H.trazo([(cx, 400), (cx, 600), (cx, 720)], [5, 4, 1.5], 5, I)
    for s in (1, -1): H.runas([(cx + s * 104, 540), (cx + s * 124, 860)], 40, w=3.0, donde=I)
    H.media_luna(cx, 800, 60, I); H.volutas(cx, 930, 20, -40, 200, -330, 7, I); H.joya(cx, 960, 20, 36, 9)
    c2 = 760; L = H.poli(espejar([(0, 0), (150, 0)] + bez((150, 0), (166, 200), (150, 330), (92, 420)) + bez((92, 420), (60, 470), (20, 500), (0, 560)), c2)); H.pano(L, VIOLETA, 0, damasco=54); H.cenefa(L, 14, 0, 8, donde=1.0 * (H.F > 8)); J = 1.0 * (dentro(L) > 16)
    H.volutas(c2, 300, 26, -56, 260, -330, 8, J, ((.25, 1, 36), (.45, -1, 30))); H.volutas(c2, 330, 24, 60, 180, 320, 7, J); H.joya(c2, 316, 22, 40, 10); H.volutas(c2, 120, 40, 0, 190, -330, 7, J); H.trazo([(c2, 390), (c2, 500)], [5, 1.5], 5, J)
    V['d'] = H; M['d'] = (K > .5) & (H.C < 500); M['p'] = L > .5; return V, M


def bota():
    M = {}; D = Lienzo(900, 900, 75); cx = 230; G = D.poli(espejar([(0, 0), (90, 70), (200, 84), (204, 300)] + bez((204, 300), (200, 520), (174, 640), (172, 760)) + [(184, 872), (120, 858), (0, 812)], cx)); D.pano(G, NOCHE * 1.3, damasco=56); D.ribete(G, 13, 6)
    B = D.poli(espejar([(0, 0), (90, 70), (200, 84), (200, 170), (96, 176), (0, 260)], cx)); D.placa(B, 10, 8, 5, 'oro', ORO * .85); D.ribete(B, 10, 6); D.joya(cx, 116, 22, 40, 10); D.volutas(cx, 130, 34, 0, 170, -320, 6.5, B)
    for s in (1, -1): D.trazo(bez((cx + s * 150, 190), (cx + s * 120, 420), (cx + s * 40, 470), (cx + s * 60, 800), 40), 5, 5, G)
    D.volutas(cx, 380, 26, -40, 230, -330, 7, G, ((.25, 1, 34), (.45, -1, 28))); D.volutas(cx, 400, 22, 60, 210, 320, 6.5, G); D.joya(cx, 386, 17, 30, 8); D.trazo([(cx, 440), (cx, 760)], [5, 1.5], 4, G); M['f'] = G > .5
    E = Lienzo(900, 900, 76); H = E.poli(espejar([(0, 60), (200, 84), (206, 300)] + bez((206, 300), (202, 520), (178, 640), (174, 760)) + [(186, 872), (0, 880)], cx)); E.pano(H, NOCHE * 1.3, damasco=56); E.ribete(H, 12, 6)
    for y in range(150, 840, 74): E.trazo([(cx - 46, y), (cx + 46, y + 44)], 3.4, 4, H); E.trazo([(cx + 46, y), (cx - 46, y + 44)], 3.4, 4, H)
    for s in (1, -1): E.trazo([(cx + s * 54, 90), (cx + s * 50, 860)], 5, 5, H)
    M['b'] = H > .5; S = Lienzo(900, 900, 77); c = 660; W = 226; T = S.poli(espejar([(0, 20), (W, 20), (W, 640), (0, 640)], c)); S.pano(T, NOCHE * 1.3, damasco=50); S.ribete(T, 16, 7, 1.0 * (np.abs(S.C - c) > W - 22))
    p = S.poli(espejar([(0, 640), (W, 640), (W, 590)] + bez((W, 590), (150, 580), (70, 540), (0, 450)), c)); S.placa(p, 6, 9, 5, 'oro', ORO * .85); S.ribete(p, 12, 6, S.F < 620); S.joya(c, 548, 13, 24, 7); S.volutas(c, 470, 40, -10, 230, 330, 6.5, T); S.volutas(c, 330, 30, 30, 200, -330, 6, T)
    q = S.poli(espejar([(0, 20), (W, 20), (W, 110)] + bez((W, 110), (140, 120), (50, 160), (0, 250)), c)); S.placa(q, 8, 9, 5, 'oro', ORO * .85); S.ribete(q, 12, 6, S.F > 30); S.joya(c, 150, 18, 32, 8); S.volutas(c, 120, 40, 0, 170, -320, 6, q); S.trazo([(c, 270), (c, 396)], [5, 2], 4)
    M['e'] = S.al.copy(); K = Lienzo(900, 900, 78); hx = 660; Q = K.poli(espejar([(0, 40), (70, 60)] + bez((70, 60), (150, 90), (190, 150), (236, 180)) + [(236, 300), (0, 300)], hx)); K.placa(Q, 0, 8, 4, 'oro', ORO * .85); K.ribete(Q, 13, 6); K.volutas(hx, 190, 22, -40, 170, -310, 6, Q, ((.3, 1, 28),)); K.joya(hx, 176, 15, 26, 8); M['t'] = Q > .5
    return {'f': D, 'b': E, 'e': S, 't': K}, M


def tiara():
    """Diadema con luna y gema al frente, y alas que salen de las sienes."""
    V, M = {}, {}; cx = 550
    for v in 'fb':
        D = Lienzo(1100, 420, 79); y0, y1 = 330, 376
        if v == 'f': C = D.poli(espejar([(0, 60)] + bez((0, 60), (24, 170), (60, 230), (130, 262)) + bez((130, 262), (210, 292), (300, 250), (330, 210)) + bez((330, 210), (350, 290), (420, y0), (551, y0)) + [(551, y1)] + bez((551, y1), (300, y1), (150, 392), (0, 419)), cx))
        else: C = D.poli([(0, y0), (1100, y0), (1100, y1), (0, y1)])
        D.placa(C, 0, 8, 5, 'oro', ORO * .86); D.ribete(C, 8, 5, 1.0 * (np.abs(D.C - cx) < 545))
        if v == 'f':
            D.media_luna(cx, 268, 56, C); D.trazo([(cx, 72), (cx, 176)], [2, 8], 7, C); D.volutas(cx, 350, 66, -20, 190, -330, 6.5, C, ((.3, 1, 28),)); D.volutas(cx, 300, 330, -100, 90, 200, 5, C)
            for s in (1, -1): D.joya(cx + s * 330, 300, 14, 26, 7); D.joya(cx + s * 470, 353, 9, 13, 5); D.joya(cx + s * 200, 330, 10, 17, 5)
        else: [D.joya(x, 353, 9, 13, 5) for x in range(100, 1100, 150)]
        V[v], M[v] = D, C > .5
    W = Lienzo(1100, 420, 80); A = np.zeros((420, 1100))                   # ala: cuatro plumas desde la izquierda
    for i, (a, l) in enumerate(((-8, 330), (-24, 390), (-42, 380), (-62, 300))):
        r = np.radians(a); t = np.linspace(0, 1, 24); x = 70 + l * t * np.cos(r) + 30 * t**2; y = 330 + l * t * np.sin(r) - 50 * t**2; w = 30 * np.sin(np.pi * np.clip(t * .82 + .16, 0, 1))**.8 + 1; n = np.stack([-np.gradient(y), np.gradient(x)], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); P = np.stack([x, y], 1)
        m = W.poli(np.concatenate([P + n * w[:, None], (P - n * w[:, None])[::-1]]).tolist()); W.placa(m, 4 * i, 9, 6, 'oro', ORO * (.80 + .05 * i)); W.ribete(m, 6, 4); W.trazo(P[2:-2].tolist(), np.linspace(4, 1, 20), 4, m); A = np.maximum(A, m)
    q = W.poli([(70 + 46 * np.sin(t), 326 - 46 * np.cos(t)) for t in np.linspace(0, 2 * np.pi, 40)[:-1]]); W.placa(q, 18, 12, 8, 'oro', ORO * .9); W.ribete(q, 8, 5); W.joya(70, 326, 16, 24, 6); V['w'], M['w'] = W, (np.maximum(A, q) > .5); return V, M


def baculo():
    """Cabeza del báculo: luna abierta con alas y rayos; el cristal va en el centro."""
    D = Lienzo(1100, 1100, 81); cx, cy = 550, 520; a = np.linspace(np.radians(-58), np.radians(238), 90); R = 330; w = 58 * np.sin((a - a[0]) / (a[-1] - a[0]) * np.pi)**.55 + 3; f = lambda r, t: (cx + r * np.cos(t), cy + r * np.sin(t))
    L = D.poli([f(R + q * .55, t) for q, t in zip(w, a)] + [f(R - q, t) for q, t in zip(w[::-1], a[::-1])]); T = D.al.copy()
    for s in (1, -1):                              # alas a los lados
        for i, (g, l) in enumerate(((22, 330), (2, 300), (-20, 250), (-42, 190))):
            r = np.radians(g); t = np.linspace(0, 1, 24); x = 270 + l * t * np.cos(r) * .72; y = 40 + 30 * i - l * t * (np.sin(r) + .55 * t); P = np.stack([cx + s * x, cy + y], 1); ww = 26 * np.sin(np.pi * np.clip(t * .8 + .18, 0, 1))**.8 + 1; n = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)
            m = D.poli(np.concatenate([P + n * ww[:, None], (P - n * ww[:, None])[::-1]]).tolist()); D.placa(m, 3 * i, 9, 6, 'oro', ORO * (.78 + .05 * i)); D.ribete(m, 6, 4); D.trazo(P[2:-2].tolist(), np.linspace(4, 1, 20), 4, m)
    D.placa(L, 16, 24, 16, 'oro', ORO * .9); D.ribete(L, 11, 7); D.runas([f(R - 14, t) for t in np.linspace(a[14], a[-14], 40)], 44, 1.2, 3.2, L)
    for t in (np.radians(90), np.radians(20), np.radians(160)): D.joya(*f(R - 12, t), 17, 27, 8)
    b = D.poli(espejar([(0, 800), (70, 830), (92, 880), (60, 930), (54, 1010), (0, 1060)], cx)); D.placa(b, 22, 20, 14, 'oro', ORO * .9); D.ribete(b, 10, 6); D.joya(cx, 900, 24, 40, 9); D.volutas(cx, 810, 40, -30, 200, -330, 9, None, ((.3, 1, 34),))
    for s in (1, -1): D.trazo(bez((cx + s * 40, 800), (cx + s * 150, 740), (cx + s * 120, 660), (cx + s * 40, 700), 30), np.linspace(11, 4, 30), 10)
    m = D.al & (D.h > -50); m = ndi.binary_opening(m, iterations=2); lab, n = ndi.label(m); m = lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))); return {'c': D}, {'c': m}


def grimorio():
    D = Lienzo(620, 820, 82); cx = 310; P = D.poli([(20, 20), (600, 20), (600, 800), (20, 800)]); D.pano(P, VIOLETA * .85, damasco=70); D.cenefa(P, 16, 40, 8, NOCHE, None, 56); I = 1.0 * (dentro(P) > 60)
    for sx in (1, -1):
        for sy in (1, -1):
            x, y = cx + sx * 290, 410 + sy * 390; q = D.poli([(x, y), (x - sx * 170, y), (x - sx * 120, y - sy * 60), (x - sx * 60, y - sy * 60), (x - sx * 60, y - sy * 130), (x, y - sy * 180)]); D.placa(q, 14, 12, 8, 'oro', ORO * .9); D.ribete(q, 9, 6); D.joya(x - sx * 38, y - sy * 40, 14, 20, 6)
    D.media_luna(cx, 400, 120, I); D.volutas(cx, 640, 30, -40, 300, -330, 9, I, ((.25, 1, 40), (.45, -1, 30))); D.volutas(cx, 180, 30, 40, 280, 330, 9, I, ((.3, -1, 38),)); D.runas([(cx - 190, 710), (cx + 190, 710)], 36, w=2.8, donde=I); return {'f': D}, {'f': P > .5}


TODAS = dict(tunica=tunica, esclavina=esclavina, hombrera=hombrera, manga=manga, faja=faja, falda=falda, bota=bota, tiara=tiara, baculo=baculo, grimorio=grimorio)
