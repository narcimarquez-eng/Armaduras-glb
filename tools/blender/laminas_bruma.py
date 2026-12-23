"""Tema «bruma» (★ Herbolario de la Bruma, mago de grado D): lana salvia y lino, cuero cosido, hojas, bolsas de hierbas, capucha y un cayado de raíces."""
import numpy as np
from scipy import ndimage as ndi

import formas
from dibujo import bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import Sombra, bolsa
from temas import copia

SUF = 'Bruma'
SALVIA, TIERRA, LINO, HILO, HOJA = (np.array(c) for c in ((.080, .125, .062), (.075, .046, .028), (.44, .375, .265), (.60, .53, .38), (.17, .30, .075)))
MADERA = np.array([.36, .26, .17])


def feston(v, i=0): return .86 + .14 * np.clip(1 - np.abs(2 * v - 1)**2.2, 0, 1)


class Lienzo(Sombra):
    def trama(s, du, dv, r, a): return .5 * suave(.12, .04, np.abs(np.abs(dv) - .5)) * (np.abs(du) < .92)      # jaspeado de la lana

    def ribete(s, m, w=12, alto=5.0, donde=None):
        """Vivo de cuero en lugar de oro."""
        d = dentro(m); z = 1.0 if donde is None else donde * 1.0; p = np.sqrt(np.sin(np.pi * np.clip(d / w, 0, 1))); s._capa(suave(w + .7, w - .7, d) * (m > .5) * z, np.array([.40, .30, .22]) * (.55 + .45 * p)[..., None], cuero=1.0); s.h += alto * p * (m > .5) * z; s._entintar(np.where((m > .5) * (z > .5), d - w, 0))

    def cenefa(s, m, w=12, banda=34, alto=6, fondo=None, donde=None, paso=46):
        s.ribete(m, w, alto, donde); s.pespunte(m, w + 9, 15, 9, donde)
        if banda: s.pespunte(m, w + 20, 22, 6, donde)

    def hoja(s, x, y, ang, l, col=HOJA, donde=None, nivel=4, capa='tela'):
        """Hoja con nervio, desde (x, y)."""
        a = np.radians(ang); v, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); t = np.linspace(0, 1, 18); w = l * .24 * np.sin(np.pi * t**.75)**.9; c = np.array([x, y], float); C = c + v * (l * t)[:, None] + n * (l * .10 * np.sin(np.pi * t))[:, None]
        m = s.poli(np.concatenate([C + n * w[:, None], (C - n * w[:, None])[::-1]]).tolist()) * (1 if donde is None else donde)
        if (m > .5).sum() < 12: return m
        z = s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))]; s.placa(m, z + nivel, max(l * .10, 2), max(l * .05, 1.5), capa, np.asarray(col) * (.82 + .3 * s.g.random())); s.trazo(C[1:-1], np.linspace(max(l * .022, 1.1), .5, 16), 1.6, m, np.asarray(col) * 1.7, capa, .5)
        if l > 40: [s.trazo([C[i], C[min(i + 3, 17)] + q * n * w[min(i + 3, 17)] * .8], [.9, .4], .8, m, np.asarray(col) * 1.5, capa, .3) for i in (3, 6, 9, 12) for q in (1, -1)]
        return m

    def voluta(s, x, y, ang, largo, giro, w=6.0, alto=4.5, cola=.30, donde=None, bola=True):
        """Ramita bordada con hojas alternas."""
        t = np.linspace(0, 1, 40); a = np.radians(ang + np.sign(giro) * 95 * t); L = largo * .62; P = np.stack([x + np.cumsum(np.cos(a)) * L / 39, y + np.cumsum(np.sin(a)) * L / 39], 1); s.trazo(P, w * .36 * (1 - .6 * t) + .5, 2.5, donde, HOJA * .75, 'tela', .5)
        for j, i in enumerate(range(5, 38, 6)): s.hoja(*P[i], np.degrees(a[i]) + (48 if j % 2 else -48), L * .24 * (1 - .45 * t[i]), donde=donde, nivel=2)
        s.hoja(*P[-1], np.degrees(a[-1]), L * .20, donde=donde, nivel=2); return P

    def hojas(s, P, i, lado, largo, w=4.0, donde=None): pass

    def runas(s, *a, **k): pass

    def joya(s, x, y, rx, ry, marco=8):
        if rx < 13: s.remache(x, y, max(rx * .8, 4)); return
        r = rx * 1.15; m = s.poli([(x + (r + marco) * np.cos(t), y + (r + marco) * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 40)[:-1]]); s.placa(m, s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))] + 4, 6, 4, 'oro', np.array([.62, .50, .28])); q = s.poli([(x + r * np.cos(t), y + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 40)[:-1]]); e = np.hypot(s.C - x, s.F - y) / r; s._capa(q, np.array([.3, .6, .35]) * (1.15 - .5 * e)[..., None], gema=1.0); s.h += np.where(q > .5, 9 * np.sqrt(np.clip(1 - e * e, 0, 1)), 0)

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """Broche de cobre con cinco hojas y una piedra verde."""
        for i, (g, l) in enumerate(((-150, .95), (-30, .95), (-122, 1.25), (-58, 1.25), (-90, 1.5))): s.hoja(x, y, g, r * l, np.array([.62, .50, .30]), donde, 4 + 2 * i, 'oro')
        for q in (1, -1): s.hoja(x, y, 90 + q * 34, r * .85, np.array([.62, .50, .30]), donde, 5, 'oro')
        Lienzo.joya(s, x, y, max(r * .27, 13.1 if r > 30 else r * .27), r * .3, r * .10)

    def corteza(s, m, nivel=0.0, bisel=16, caida=12):
        v = np.sin(s.C / 5.2 + 2.2 * np.sin(s.F / 34) + 1.1 * np.sin(s.F / 13 + s.C / 40)); s.placa(m, nivel, bisel, caida, 'cuero', MADERA * (.80 + .30 * v)[..., None]); s.h += np.where(m > .5, 2.2 * v, 0)


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=SALVIA, NOCHE=TIERRA, MARFIL=LINO, LARGO=.80, BAJO=lambda t: 1222 * feston(((t - 42) / 17.25) % 1) + (t - 180) * .4)
VIOLETA, NOCHE, MARFIL = SALVIA, TIERRA, LINO


def tunica():
    """Camisa de lino, chaleco de lana con lazada y bandolera de cuero con frascos."""
    V, M = {}, {}; cx = 480; D = Lienzo(960, 1010, 61); C = D.poli(espejar([(0, 150), (60, 118), (150, 20), (250, 10), (300, 60)] + bez((300, 60), (300, 230), (350, 330), (466, 352)) + [(466, 940), (240, 962), (0, 1000)], cx)); D.pano(C, LINO, damasco=22, contra=.9)
    for i in range(6): D.h += np.where(C > .5, 5 * np.exp(-((D.C - cx - 24 * (i - 2.5) - 8 * np.sin(D.F / 90 + i)) / 7)**2), 0)
    for s in (1, -1):
        L = D.poli([(cx + s * 480, 340)] + bez((cx + s * 480, 340), (cx + s * 330, 330), (cx + s * 300, 230), (cx + s * 304, 40)) + [(cx + s * 236, 10)] + bez((cx + s * 200, 14), (cx + s * 150, 260), (cx + s * 96, 420), (cx + s * 48, 560)) + [(cx + s * 40, 1010), (cx + s * 480, 1010)]) * C; D.pano(L, SALVIA, 12, 9, 6, damasco=26, contra=1.25); D.cenefa(L, 12, 0, 5); I = 1.0 * (dentro(L) > 22)
        D.voluta(cx + s * 300, 900, -90 + s * 12, 560, -s, 8, donde=I); D.voluta(cx + s * 214, 380, -90 + s * 30, 380, -s, 7, donde=I)
        for y in range(600, 960, 60): D.remache(cx + s * 62, y, 7)
    for y in range(600, 930, 60): [D.trazo([(cx + s * 62, y), (cx - s * 62, y + 60)], 4, 5, None, HILO * .8, 'tela') for s in (1, -1)]
    D.banda(bez((cx - 268, 4), (cx - 120, 260), (cx + 120, 480), (cx + 500, 730), 30), 60, 1.0, .12, C, 13)
    for t in (.36, .52, .68, .84):                 # frascos con tapón de corcho
        p = np.array(bez((cx - 268, 4), (cx - 120, 260), (cx + 120, 480), (cx + 500, 730), 101))[int(t * 100)]; x, y = p; z = D.h[int(y), int(x)]; q = D.poli([(x - 13, y - 22), (x + 13, y - 22), (x + 19, y), (x + 19, y + 58), (x + 10, y + 68), (x - 10, y + 68), (x - 19, y + 58), (x - 19, y)]); D.placa(q, z + 12, 14, 12, 'gema', np.array([.25, .5, .3])); D.col *= (1 - .3 * q * suave(y + 14, y + 6, D.F))[..., None]; k = D.poli([(x - 11, y - 44), (x + 11, y - 44), (x + 11, y - 18), (x - 11, y - 18)]); D.placa(k, z + 14, 7, 6, 'cuero', np.array([.62, .48, .32])); D.trazo([(x - 20, y + 4), (x + 20, y + 4)], 4, 5, None, np.array([.35, .24, .16]), 'cuero')
    M['f'] = C > .5; V['f'] = D
    E = Lienzo(960, 1010, 62); Q = E.poli(espejar([(0, 6), (150, 0), (300, 60)] + bez((300, 60), (300, 230), (350, 330), (466, 352)) + [(466, 940), (240, 962), (0, 1000)], cx)); E.pano(Q, SALVIA, damasco=26, contra=1.25); E.trazo([(cx, 0), (cx, 1000)], 3, -4, Q, TIERRA, 'tela')
    for s in (1, -1): E.pespunte(1.0 * (s * (E.C - cx) > 0) * Q, 14, 16, 9, 1.0 * (np.abs(E.C - cx) < 40)); E.voluta(cx + s * 60, 880, -90 + s * 14, 700, -s, 10, donde=Q)
    E.media_luna(cx, 330, 86, Q); E.banda(bez((cx + 268, 4), (cx + 100, 260), (cx - 140, 500), (cx - 500, 730), 30), 60, 1.0, None, Q, 12, 9); M['b'] = Q > .5; V['b'] = E; return V, M


def esclavina():
    """Capa corta en tres hileras de hojas de lana, con un cuello de lino."""
    V, M = B.esclavina(); g = 6.0; D = Lienzo(1100, 700, 63); th = lambda x: x * g; largo = lambda t: np.interp(t, [0, 14, 45, 90, 135, 180], [255, 262, 300, 340, 400, 470])
    for j, (k, n, col) in enumerate(((1.0, 11, SALVIA * .8), (.76, 10, SALVIA * 1.25), (.52, 9, SALVIA * .95))):
        P = D.poli([(1400, 0), (th(16), 0)] + [(th(t), largo(t) * k * .80) for t in np.linspace(16, 182, 60)]); D.pano(P, col, 10 * j, 4, 2, damasco=26, contra=1.2)
        for i in range(n + 1): t = 180 - (180 - 18) / n * i; y1 = largo(t) * k; w = (180 - 18) / n * g * .60; m = D.poli(espejar([(0, max(y1 - 190, 0)), (w, max(y1 - 170, 0)), (w, y1 - 70)] + bez((w, y1 - 70), (w * .9, y1 - 30), (w * .3, y1 - 6), (0, y1 + 14)), th(t))) * (D.C > th(15)); D.pano(m, col * (.88 + .24 * D.g.random()), 10 * j + 4, 10, 7, damasco=26, contra=1.2); D.ribete(m, 6, 3); D.trazo([(th(t), max(y1 - 180, 0)), (th(t), y1 - 8)], [3, 1.2], 3, m, HILO * .6, 'tela'); [D.trazo([(th(t), y1 - d), (th(t) + s * w * .62, y1 - d - 26)], [1.8, .7], 2, m, HILO * .55, 'tela') for d in (28, 58, 88) for s in (1, -1)]
    D.ribete(1.0 * (D.al & (D.C > th(15))), 9, 4, 1.0 * (D.C < th(22))); V['m'], M['m'] = D, D.al & (D.F < 690) & (D.C < th(180.2)); return V, M


def hombrera():
    """Hombro de cuero cosido sobre dos vuelos de hojas."""
    V, M = {}, {}; cx = 480
    for n, fila, an, k, col, sem in (('c', 560, 420, 6, SALVIA * .85, 65), ('q', 420, 405, 5, SALVIA * 1.2, 66), ('a', 260, 380, 1, None, 67)):
        D = Lienzo(960, 640, sem)
        if col is None: P = D.poli(espejar([(0, 0), (an, 0)] + bez((an, 0), (an + 10, fila * .5), (an - 40, fila * .80), (an * .55, fila * .86)) + [(0, fila)], cx)); D.cuero_(P, 0, 12, 8, 1.5, 14, 9); D.media_luna(cx, 150, 62, P); [D.voluta(cx + s * 110, 130, 90 - s * 78, 330, -s, 8, donde=1.0 * (dentro(P) > 26)) for s in (1, -1)]
        else:
            P = D.poli([(cx - an, 0), (cx + an, 0), (cx + an, fila * .62), (cx, fila * .78), (cx - an, fila * .62)]); D.pano(P, col, 0, 6, 3, damasco=26)
            for i in sorted(range(k), key=lambda i: -abs(i - (k - 1) / 2)): x = cx - an + 2 * an * (i + .5) / k; y1 = fila * (1 - .18 * ((x - cx) / an)**2); w = an / k * 1.16; m = D.poli(espejar([(0, 0), (w * .8, 0), (w, y1 * .62)] + bez((w, y1 * .62), (w, y1 * .84), (w * .35, y1 * .96), (0, y1 * 1.03)), x)); D.pano(m, col * (.86 + .28 * D.g.random()), 6, 10, 8, damasco=26); D.ribete(m, 7, 4); D.trazo([(x, 0), (x, y1 * .98)], [4, 1.4], 4, m, HILO * .6, 'tela'); [D.trazo([(x, y1 - d), (x + s * w * .7, y1 - d - 34)], [2.4, .8], 2, m, HILO * .55, 'tela') for d in range(40, int(y1), 46) for s in (1, -1)]; P = np.maximum(P, m)
        V[n], M[n] = D, P > .5
    return V, M


def faja():
    """Cinturón de cuero con bolsas, manojos de hierbas y hebilla de madera."""
    V, M = {}, {}
    for v in 'fb':
        D = Lienzo(1280, 420, 71); D.banda([(-40, 106), (1320, 106)], 96, 1.25, None, None, 0); [D.trazo([(0, y), (1280, y)], 4, 4, None, HILO * .7, 'tela') for y in (70, 142)]
        for x in ((250, 1010) if v == 'f' else (300, 640, 980)): bolsa(D, x, 196, 150, 190)
        for x in ((410, 860) if v == 'f' else (470, 820)):
            for i in range(9): D.hoja(x + 9 * (i - 4), 150 - 3 * abs(i - 4), 90 + 9 * (i - 4) * -1, 130, HOJA * (1.0 if i % 2 else 1.35), None, 10 + i % 3)
            D.trazo([(x - 30, 156), (x + 30, 156)], 8, 9, None, HILO * .8, 'tela')
        V[v], M[v] = D, ndi.binary_opening(D.al & (D.F < 305), iterations=2)
    D = Lienzo(1280, 420, 72); c = 210; m = D.poli([(c + 176 * np.cos(t), c + 176 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 81)[:-1]]); D.corteza(m, 0, 24, 14); r = np.hypot(D.C - c, D.F - c); D.col *= (1 + .16 * np.sin(r / 5))[..., None]; q = 1.0 * (r < 124); D.cuero_(q, 4, 10, 6, 1.3, 10, 0); D.media_luna(c, c + 26, 84, q); V['m'], M['m'] = D, m > .5; return V, M


def falda():
    """Mandil de cuero con bolsillos sobre la falda de lana."""
    V, M = B.falda(); H = V['d']; cx = 260; K = H.poli(espejar([(0, 0), (150, 0)] + bez((150, 0), (158, 300), (180, 540), (190, 720)) + bez((190, 720), (180, 800), (90, 840), (0, 850)), cx)); H.al[:, :500] = False; H.col[:, :500] = H.base[:, :500]; H.h[:, :500] = 0; H.cuero_(K, 0, 9, 5, 1.35, 16, 10)
    for x, y, w, h in ((cx - 66, 330, 104, 130), (cx + 66, 330, 104, 130), (cx, 560, 190, 150)):
        q = H.poli([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h * .36), (x + w * .3, y + h / 2), (x - w * .3, y + h / 2), (x - w / 2, y + h * .36)]); [H.hoja(x + d, y - h / 2 + 20, -90 + d * .8, 84, HOJA * (1 + .3 * (d > 0)), K, 6) for d in (-26, -8, 12, 28)]; H.cuero_(q, 9, 9, 7, 1.1, 10, 6)
    H.media_luna(cx, 566, 46, K); H.media_luna(cx, 130, 60, K); M['d'] = (K > .5) & (H.C < 500); return V, M


def tiara():
    """Capucha de lana con la orilla de cuero y un broche de hojas en la frente."""
    V, M = {}, {}; cx = 550; D = Lienzo(1100, 520, 112); P = D.poli([(24, 0), (1076, 0), (1076, 516), (24, 516)]); D.pano(P, SALVIA * 1.1, 0, 4, 2, damasco=26, contra=1.2)
    a = np.abs(D.C - cx) / 526; k = suave(50, 130, D.F) * suave(.10, .5, a); o = np.sin(D.F / 30 + 6 * a + 1.2 * np.sin(5 * a)) * k; D.h += 7 * o; D.col *= (1.0 + .24 * o)[..., None]
    b = D.poli([(-10, -10), (1110, -10), (1110, 44), (-10, 44)]) * P; D.cuero_(b, 5, 7, 5, 1.4, 8, 6); D.trazo([(cx, 60), (cx, 500)], 3.5, 4, P, TIERRA, 'tela'); D.pespunte(1.0 * (np.abs(D.C - cx) < 17) * P, 4, 12, 7, 1.0 * (D.F > 60)); [D.voluta(cx + s * 300, 100, 90 + s * 8, 420, s, 8, donde=1.0 * (D.F > 56)) for s in (1, -1)]; V['k'], M['k'] = D, P > .5
    E = Lienzo(420, 420, 113); E.media_luna(210, 230, 128); V['m'], M['m'] = E, ndi.binary_opening(E.al, iterations=1); return V, M


def baculo():
    """Cabeza del cayado: tres raíces que suben y se cierran alrededor del cristal, con hojas vivas."""
    D = Lienzo(1100, 1100, 81); cx = 550; T_ = np.zeros((1100, 1100))
    def raiz(P, w0, w1, nivel):
        nonlocal T_
        P = np.array(P, float); w = np.linspace(w0, w1, len(P)) * (1 + .10 * np.sin(np.arange(len(P)) * .7)); n = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); m = D.poli(np.concatenate([P + n * w[:, None], (P - n * w[:, None])[::-1]]).tolist()); D.corteza(m, nivel, w0 * .8, w0 * .5); T_ = np.maximum(T_, m); return P
    for s, q in ((1, 1.0), (-1, .92)):
        A = raiz(bez((cx - s * 6, 1050), (cx + s * 60, 880), (cx + s * 330 * q, 800), (cx + s * 300 * q, 560), 40) + bez((cx + s * 300 * q, 560), (cx + s * 280 * q, 380), (cx + s * 120, 330), (cx + s * 40, 250), 40)[1:] + bez((cx + s * 40, 250), (cx - s * 10, 200), (cx + s * 40, 150), (cx + s * 90 * q, 190), 24)[1:], 50, 9, 0 if s > 0 else 14)
        raiz(bez(tuple(A[26]), (cx + s * 380 * q, 640), (cx + s * 420 * q, 560), (cx + s * 400 * q, 470), 24), 24, 4, 6); raiz(bez(tuple(A[52]), (cx + s * 250 * q, 330), (cx + s * 260 * q, 260), (cx + s * 230 * q, 210), 20), 17, 3, 6)
        for x, y, g, l in ((cx + s * 400 * q, 480, -90 + s * 20, 110), (cx + s * 392 * q, 520, -90 + s * 70, 90), (cx + s * 230 * q, 220, -90 + s * 14, 104), (cx + s * 238 * q, 250, -90 + s * 66, 84), (cx + s * 300 * q, 600, 90 - s * 60, 96), (cx + s * 90 * q, 180, -90 + s * 40, 84)): T_ = np.maximum(T_, D.hoja(x, y, g, l, HOJA * 1.5, None, 10))
    raiz(bez((cx, 1060), (cx - 20, 940), (cx + 16, 840), (cx, 740), 30), 56, 26, 22); D.banda([(cx - 70, 960), (cx, 976), (cx + 70, 960)], 44, 1.4, None, None, 14); T_ = np.maximum(T_, D.al * (D.F > 930)); m = T_ > .5; lab, n = ndi.label(m); m = lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))); return {'c': D}, {'c': m}


TODAS = {**B.TODAS, 'tunica': tunica, 'esclavina': esclavina, 'hombrera': hombrera, 'faja': faja, 'falda': falda, 'tiara': tiara, 'baculo': baculo}


def palo(T, R): formas.madera(T, R, MADERA)


def rampas(T):
    T.ORO_R = [(0, '#150703'), (.3, '#42200f'), (.58, '#7a4224'), (.8, '#b06d42'), (.94, '#dba379'), (1, '#f6d6b4')]                       # cobre
    T.CUERO_R = [(0, '#080403'), (.35, '#1e110a'), (.65, '#442a19'), (.88, '#79512f'), (1, '#bd9468')]
    T.GEMA_R = [(0, '#021a0c'), (.5, '#0d6a36'), (.85, '#36c877'), (1, '#c8ffdc')]


def _capucha(k):
    from enrollar import N, cuerpo, hueso, malla_cuerpo
    T, M, H = k.T, k.M, k.H; T.unidad = u = .0005; T.colocar('k', 8, 8, 1.84, (0, 0, 1100, 518)); T.colocar('m', 8, 980, 1.6, (0, 0, 420, 420)); TEL = k.r4(800, 980, 1100, 400); k.damasco(TEL, SALVIA * .5, 26, 1.2)
    base = formas.tela_capucha(u)
    def tela(c, f, h):                              # por la nuca se abre un poco para caer por fuera del cuello
        P = base(c, f, h); n = np.stack([P[..., 0], P[..., 1] - .02], -1); l = np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6); w = suave(1.885, 1.795, P[..., 2]) * suave(-.02, .05, P[..., 1]); P[..., :2] += n / np.maximum(l, .02) * (.027 * w)[..., None]; P[..., 0] -= np.sign(c - 550) * .0012 * np.clip((f - 497) / 12, 0, 1.2); return P       # las dos mitades se montan en la costura
    T.mapas['k'] = tela; k.cara('k', 'k', M['k'], 5200, canto=6); uv = lambda c, f: ((TEL[0] + 4 + c / 1100 * (TEL[2] - 8)) / T.TAM, 1 - (TEL[1] + 4 + f / 520 * (TEL[3] - 8)) / T.TAM); T.anadir('dentro', lambda p: T.lamina('k', ndi.binary_erosion(M['k'], iterations=3), H['k'] * 0 - 20, uv, p, True), 1500)
    x, a, y = formas.punto_capucha(np.array([0.]), np.array([0.])); e = .00019; P0 = np.array([0, float(a[0]) - .004, float(y[0]) - .006]); T.mapas['m'] = lambda c, f, h: P0 + np.stack([(c - 210) * e, -(.004 + h * e * .8) + .9 * ((c - 210) * e)**2 / .1 * .6, (210 - f) * e], -1); k.cara('m', 'm', M['m'], 1500, canto=16)
    cr = cuerpo(dict(y=N['craneo']['y'], r=N['craneo']['r'])); T.montar('Capucha_Mago' + SUF, k.igual, distancia_ao=.07, cuerpo=malla_cuerpo(cr, 1.69, 1.99), px=u * 2.2); T.pintar(tinta=k.TINTAS); A = hueso('Head'); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})


FORMAS = {'tiara': _capucha}
