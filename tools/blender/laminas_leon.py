"""Los dibujos de las piezas del león que no tienen hoja propia. Cada función devuelve {vista: Dibujo}, más las máscaras de las placas."""
import os

import numpy as np
from scipy import ndimage as ndi

from dibujo import ORO, Dibujo, Hoja, bez, espejar
from hoja_placas import INK, suave

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'referencias')
_h = {}


def hoja(n):
    if n not in _h: _h[n] = Hoja(os.path.join(REF, n + '_leon'))
    return _h[n]


def leon_peto():
    """El león limpio del peto: (hoja, máscara, centro)."""
    p = hoja('peto'); return p, p.leon((172, 404, 200, 448)), 288.0, 322.0


def laminas_peto(n=3):
    """Las láminas en punta del vientre: hoja y máscara de las n primeras."""
    p = hoja('peto'); V = p.V; F, C = np.mgrid[0:V['al'].shape[0], 0:V['al'].shape[1]]; lab, _ = ndi.label(V['oro']); fuera = []
    for caja in ((132, 441, 570, 671), (147, 426, 632, 741), (163, 411, 699, 811))[:n]:
        for i, q in enumerate(ndi.find_objects(lab)):
            if max(abs(q[1].start - caja[0]), abs(q[1].stop - caja[1]), abs(q[0].start - caja[2]), abs(q[0].stop - caja[3])) <= 4: g = lab == i + 1
        e = np.where(g.any(0), F.shape[0] - 1 - np.argmax(g[::-1], 0), -1) + INK; fuera.append(V['al'] & (F <= e[None]) & (C >= caja[0] - INK) & (C <= caja[1] + INK) & (F >= 560))
    return p, np.any(fuera, 0)


def cuerno_muslera():
    from PIL import Image, ImageDraw
    p = hoja('muslera'); im = Image.new('L', p.V['al'].shape[::-1]); ImageDraw.Draw(im).polygon(
        [(318, 262), (300, 236), (395, 199), (440, 168), (500, 118), (528, 80), (546, 15), (562, 55), (560, 115), (545, 165), (508, 226), (482, 222), (462, 246),
         (520, 236), (575, 185), (572, 220), (545, 265), (512, 296), (484, 296), (505, 300), (545, 294), (522, 330), (482, 347), (455, 340), (425, 345), (402, 352), (404, 330), (394, 300), (372, 276), (345, 270)], fill=255)
    m = np.asarray(im) > 0; m = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_dilation(p.V['oro'] & m, iterations=4)) & p.V['al'] & ndi.binary_dilation(m, iterations=3), iterations=2)
    lab, n = ndi.label(m); return p, lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))


def par_volutas(D, cx, y, dx, ang, largo, giro, w, donde=None, hojas=()):
    """Dos volutas simétricas; ang y giro son los de la derecha."""
    for s in (1, -1):
        P = D.voluta(cx + s * dx, y, ang if s > 0 else 180 - ang, largo, s * giro, w, donde=donde)
        for i, l, q in hojas: D.hojas(P, i, s * l, q, w * .7, donde)


# ------------------------------------------------------------------ escarcelas: media cintura desenrollada (0° delante, 180° detrás)
def escarcela():
    D = Dibujo(1280, 420, 3); g = 1256 / 180; M = {}; lam, m = laminas_peto(3)
    for nom, th, n in (('delante', 37, 3), ('lado', 90, 2), ('detras', 143, 3)):
        cx = th * g; mm = laminas_peto(n)[1]; E = Dibujo(1280, 420, 3 + n)
        k = E.estampa(lam, mm, 287, 600, cx, 134, 1.0, nivel=0)
        P = E.poli(espejar([(0, 0), (150, 0), (163, 128)] + bez((163, 128), (110, 126), (70, 146), (34, 150)) + [(22, 134), (0, 184)], cx))
        E.placa(P, 12); E.ribete(P, 13, 6, E.F > 12); E.joya(cx, 118, 13, 20, 7)
        par_volutas(E, cx, 128, 26, -38, 150, -300, 5.5, P, ((.30, 1, 26), (.52, -1, 22)))
        for s in (1, -1): E.remache(cx + s * 140, 52, 5)
        z = (P > .5) | (k > .5)
        for q in ('col', 'h', 'al', 'oro', 'gema', 'cuero'): A = getattr(D, q); A[z] = getattr(E, q)[z]
        M[nom] = z
    return {'e': D}, M


# ------------------------------------------------------------------ cinturón: media vuelta por delante, media por detrás y la hebilla
def cinturon():
    V, M = {}, {}
    for v in 'fb':
        D = Dibujo(1280, 420, 7 if v == 'f' else 8); B = D.poli([(0, 20), (1280, 20), (1280, 140), (0, 140)]); D.placa(B, 0, capa='cuero', col=np.array([.30, .17, .11])); D.ribete(B, 13, 6, (D.C > 0))
        for x in range(0, 1281, 160):
            if v == 'f' and x == 640: continue
            P = D.poli(espejar([(0, 32), (38, 32), (54, 80), (38, 128), (0, 128)], x)); D.placa(P, 8, 5); D.ribete(P, 7, 4); D.joya(x, 80, 11, 17, 6)
            for s in (1, -1): D.remache(x + s * 68, 56, 4); D.remache(x + s * 68, 104, 4)
        V[v], M[v] = D, B > .5
    D = Dibujo(1280, 420, 9); c = (210, 210); a = np.linspace(0, 2 * np.pi, 97)[:-1]; pico = lambda r0, r1, n=8: [(c[0] + r * np.sin(t), c[1] - r * np.cos(t)) for t in a for r in [r0 + (r1 - r0) * max(0, 1 - abs(((t * n / 2 / np.pi + .5) % 1) - .5) * 5)]]
    E = D.poli(pico(150, 200, 4)); D.placa(E, 0, 6, 4, 'oro', ORO * .92); d = D.poli([(c[0] + 146 * np.sin(t), c[1] - 146 * np.cos(t)) for t in a]); D.placa(d, 10); D.ribete(d, 20, 9)
    for t in np.arange(8) * np.pi / 4 + np.pi / 8: D.remache(c[0] + 136 * np.sin(t), c[1] - 136 * np.cos(t), 5)
    p, m, ox, oy = leon_peto(); D.estampa(p, m, ox, oy, 210, 208, 1.16, realce=1.1); V['m'] = D; M['m'] = D.al.copy(); return V, M


# ------------------------------------------------------------------ rodillera
def rodillera():
    D = Dibujo(900, 760, 11); cx, M = 330, {}
    S = D.poli(espejar([(0, 40), (120, 76), (205, 84), (222, 260), (0, 300)], cx)); D.placa(S, 0); D.ribete(S, 13, 6, D.F < 240); D.runas([(cx - 165, 118), (cx - 90, 108), (cx - 14, 84)], 22); D.runas([(cx + 14, 84), (cx + 90, 108), (cx + 165, 118)], 22)
    for y1, w1, w0 in ((690, 150, 168), (612, 172, 190)):     # láminas de abajo, en punta
        L = D.poli(espejar([(0, 470), (w0, 470), (w1, y1 - 70)] + bez((w1, y1 - 70), (w1 * .7, y1 - 66), (w1 * .45, y1 - 40), (36, y1 - 34)) + [(24, y1 - 48), (0, y1)], cx)); D.placa(L, -2 if y1 > 650 else 4); D.ribete(L, 13, 6, D.F > 520)
        for s in (1, -1): D.remache(cx + s * (w1 - 26), y1 - 100, 5)
    D.grieta(cx - 70, 560, 14, 26); D.grieta(cx + 60, 636, 16, -20)
    K = D.poli(espejar([(0, 150)] + bez((0, 150), (40, 196), (110, 196), (150, 178)) + bez((150, 178), (206, 220), (262, 250), (292, 300)) + bez((292, 300), (276, 380), (240, 420), (188, 440)) + bez((188, 440), (110, 448), (50, 470), (0, 540)), cx))
    D.placa(K, 14, 12, 6); D.ribete(K, 16, 8); D.h += np.where(K > .5, 9 * suave(26, 0, np.abs(D.C - cx)), 0); D.trazo([(cx, 214), (cx, 262)], [1, 3.5], 3); D.trazo([(cx, 404), (cx, 486)], [3.5, 1], 3)
    par_volutas(D, cx, 352, 34, -30, 260, -330, 7, K, ((.22, 1, 40), (.42, -1, 34), (.62, 1, 22))); par_volutas(D, cx, 372, 150, -20, 190, -300, 6, K, ((.3, 1, 30), (.5, -1, 22))); par_volutas(D, cx, 360, 28, 50, 170, 300, 6, K, ((.35, -1, 26),)); D.joya(cx, 334, 26, 42, 11)
    M['copa'] = D.al.copy(); A = Dibujo(900, 760, 12); p, c = cuerno_muslera(); A.estampa(p, c, 318, 262, 60, 420, 1.0); M['ala'] = A.al.copy(); return {'f': D, 'a': A}, M


# ------------------------------------------------------------------ greba (delante, detrás) y escarpe (empeine y talón)
def bota():
    M = {}; D = Dibujo(900, 900, 21); cx = 230
    G = D.poli(espejar([(0, 22), (70, 48), (196, 66), (200, 300)] + bez((200, 300), (196, 520), (170, 640), (168, 760)) + [(182, 872), (120, 858), (0, 812)], cx)); D.placa(G, 0, 10, 5); D.h += np.where(G > .5, 10 * suave(30, 0, np.abs(D.C - cx)), 0)
    B = D.poli(espejar([(0, 22), (70, 48), (196, 66), (198, 150), (90, 146), (0, 200)], cx)); D.placa(B, 9 + 6 * suave(30, 0, np.abs(D.C - cx))); D.ribete(B, 13, 6); D.ribete(G, 13, 6, 1.0 * ((B < .5) & (D.F > 150)))
    D.runas([(cx - 172, 106), (cx - 92, 104), (cx - 20, 124)], 24); D.runas([(cx + 20, 124), (cx + 92, 104), (cx + 172, 106)], 24)
    for s in (1, -1):                              # nervios de oro que bajan por la espinilla
        D.trazo(bez((cx + s * 168, 190), (cx + s * 150, 400), (cx + s * 60, 430), (cx + s * 74, 800), 40), np.interp(np.linspace(0, 1, 40), [0, .5, 1], [6, 4.5, 3]), 4.5, G)
        for y in (560, 660, 760): D.remache(cx + s * 128, y, 5)
    par_volutas(D, cx, 330, 28, -34, 210, -320, 6.5, G, ((.25, 1, 34), (.45, -1, 28))); par_volutas(D, cx, 346, 24, 62, 190, 280, 6, G, ((.4, -1, 26),)); D.joya(cx, 312, 22, 38, 10)
    p = [(cx, 440), (cx, 520), (cx, 680)]; D.trazo(p, [4.5, 3, 1], 4, G); D.grieta(cx + 50, 600, 12, 34); D.grieta(cx - 40, 700, -10, 26); M['f'] = G > .5
    E = Dibujo(900, 900, 22); H = E.poli(espejar([(0, 60), (196, 66), (204, 300)] + bez((204, 300), (200, 520), (176, 640), (172, 760)) + [(184, 872), (0, 880)], cx)); E.placa(H, 0, 10, 5); E.ribete(H, 13, 6, 1.0 * ((E.F < 100) | (E.F > 820))); E.trazo([(cx, 84), (cx, 860)], 2.6, 3)
    for y in (190, 420, 690): E.correa(cx - 230, cx + 230, y, 40, cx + (40 if y != 420 else -60), H)
    M['b'] = H > .5
    # escarpe: columnas = de la suela de fuera a la de dentro; filas = del tobillo a la punta
    S = Dibujo(900, 900, 23); c = 660; W = 226
    borde = lambda y, p: bez((W, y - 16), (W * .6, y - 14), (W * .34, y), (26, y + p * .45)) + [(16, y + p * .2), (0, y + p)]
    T_ = S.poli(espejar([(0, 330), (W, 330), (W, 640), (0, 640)], c)); S.placa(T_, -4, 6); S.ribete(T_, 14, 6, 1.0 * (np.abs(S.C - c) > W - 20)); S.h += np.where(T_ > .5, 9 * suave(30, 0, np.abs(S.C - c)), 0); par_volutas(S, c, 556, 20, -30, 170, -300, 5.5, T_, ((.35, 1, 26),)); S.trazo([(c, 470), (c, 636)], [2, 4.5], 4)
    for j, y in enumerate((392, 326, 260, 194, 128)):
        L = S.poli(espejar([(0, 20), (W, 20)] + borde(y, 34), c)); S.placa(L, 2 + 2.2 * j); S.ribete(L, 11, 5.5, S.F > y - 40)
        for s in (1, -1): S.remache(c + s * (W - 34), y - 34, 4.5)
    M['e'] = S.al.copy(); H = Dibujo(900, 900, 24); hx = 660; Q = H.poli(espejar([(0, 40), (70, 60)] + bez((70, 60), (150, 90), (190, 150), (236, 180)) + [(236, 300), (0, 300)], hx)); H.placa(Q, 0, 8, 4); H.ribete(Q, 13, 6); par_volutas(H, hx, 190, 22, -40, 170, -310, 6, Q, ((.3, 1, 28),)); H.joya(hx, 176, 15, 26, 8); M['t'] = Q > .5
    return {'f': D, 'b': E, 'e': S, 't': H}, M


# ------------------------------------------------------------------ corona
def corona():
    V, M = {}, {}
    for v in 'fb':
        D = Dibujo(1100, 420, 31 if v == 'f' else 32); cx, y0, y1 = 550, 300, 386; picos = [(0, 285 if v == 'f' else 120, 62), (190, 96, 40), (340, 130, 44), (500, 88, 38)]; pt = []
        for x, a, w in picos:
            if x: pt += bez((x - w * 1.3, y0), (x - w * .5, y0 - 4), (x - w * .26, y0 - a * .45), (x, y0 - a), 14)
            pt += bez((x, y0 - a), (x + w * .26, y0 - a * .45), (x + w * .5, y0 - 4), (x + w * 1.3, y0), 14)
        C = D.poli(espejar(pt + [(551, y0), (551, y1)] + bez((551, y1), (300, y1), (120, y1 + 4), (0, y1 + 26)), cx)); D.placa(C, 0, 6, 4, 'oro', ORO * .86); d = D.poli(espejar([(0, y0 + 26), (551, y0 + 26), (551, y1 - 16)] + bez((551, y1 - 16), (300, y1 - 16), (120, y1 - 12), (0, y1 + 8)), cx))
        D.placa(d, -3, 4, 2); D.ribete(C, 9, 5, 1.0 * (np.abs(D.C - cx) < 540)); D.trazo([(0, y0 + 20), (1100, y0 + 20)], 4.5, 5)
        for s in (1, -1):
            [D.runas([(cx + s * a, y0 + 46), (cx + s * b, y0 + 46)][::s], 22, w=1.9) for a, b in ((52, 160), (220, 310), (370, 470))]
            for x, a, w in picos[1:]: D.trazo([(cx + s * x, y0 - a * .8), (cx + s * x, y0 + 4)], [1, 5], 5); D.joya(cx + s * x, y0 + 36, 13, 20, 7)
        if v == 'f': D.trazo([(cx, y0 - 262), (cx, y0 - 110)], [1, 7], 7); par_volutas(D, cx, y0 - 26, 30, -66, 130, -200, 5, C); D.joya(cx, y0 - 22, 27, 50, 12)
        else: D.trazo([(cx, y0 - 96), (cx, y0)], [1, 6], 6); D.joya(cx, y0 + 34, 15, 23, 8)
        V[v], M[v] = D, C > .5
    return V, M


# ------------------------------------------------------------------ escudo (delante y detrás) y espada (hoja y empuñadura)
def escudo():
    D = Dibujo(620, 860, 41); cx = 310; per = [(0, 30)] + bez((0, 30), (60, 66), (150, 74), (214, 40)) + [(262, 74)] + bez((262, 74), (250, 130), (272, 210), (274, 320)) + bez((274, 320), (274, 520), (180, 690), (0, 830)); E = D.poli(espejar(per, cx)); D.placa(E, 0, 10, 5); D.ribete(E, 26, 10)
    d = ndi.distance_transform_edt(E > .5); campo = 1.0 * (d > 27); p = hoja('peto'); D.h += np.where(d > 27, 5 * suave(16, 0, np.abs(D.C - cx)), 0)
    o = p.V['oro'] | p.V['gema']; F, C = np.mgrid[0:o.shape[0], 0:o.shape[1]]; lab, _ = ndi.label(o); z = np.zeros(o.shape, bool)
    for i, q in enumerate(ndi.find_objects(lab)):                # volutas, punta y gema del pecho, sin las tiras de los hombros
        if q[0].start >= 155 and q[0].stop <= 520 and (lab[q] == i + 1).sum() > 420: z |= lab == i + 1
    a, m, ox, oy = leon_peto(); z &= ~ndi.binary_erosion(m, iterations=2); z = ndi.binary_dilation(z, iterations=2) & (p.V['al']); z &= (F < 470) | (C > 60) & (C < 518); D.estampa(p, z & (np.abs(C - 288) < 214), 288, 322, cx, 316, 1.10, realce=1.0); D.ribete(E, 26, 10)
    D.estampa(a, m, ox, oy, cx, 306, 1.42, realce=1.25, nivel=7)
    b = D.poli(espejar([(0, 664), (44, 600), (90, 590), (0, 770)], cx)); D.placa(b * campo, 6); D.ribete(b * campo, 9, 5); par_volutas(D, cx, 612, 34, -20, 190, 300, 6, campo, ((.3, -1, 28),)); D.joya(cx, 668, 17, 28, 8)
    for s in (1, -1):
        D.runas([(cx + s * 44, 122), (cx + s * 196, 112)][::s], 24, w=2)
        for y in (120, 200, 290, 380, 470, 560, 650): x = np.nonzero(E[y] > .5)[0]; D.remache((x[0] + 13) if s < 0 else (x[-1] - 13), y, 5)
    B = Dibujo(620, 860, 42); B.placa(E, 0, 10, 4, 'cuero', np.array([.17, .10, .07])); B.ribete(E, 22, 7)
    for y in (260, 470): B.correa(cx - 250, cx + 250, y, 46, None, 1.0 * (d > 22))
    for s in (1, -1):
        for y in (180, 340, 560): B.remache(cx + s * 120, y, 7)
    return {'f': D, 'b': B}, {'f': E > .5, 'b': E > .5}


def espada():
    """Hoja a 0,5 mm por píxel (fila 0 = punta) y guarda con pomo a 0,25 mm por píxel."""
    H = Dibujo(1100, 1560, 51); cx = 60; W = lambda y: np.interp(y, [0, 60, 150, 900, 1480, 1540], [0, 22, 37, 41, 47, 50]); y = np.linspace(6, 1540, 80); E = H.poli(espejar([(W(q - 6), q) for q in y], cx)); d = ndi.distance_transform_edt(E > .5); X = np.abs(H.C - cx)
    H.placa(E, 0, 1, 0, 'plata', np.array([.42, .45, .50])); w = np.maximum(W(H.F), 1); H.h = np.where(E > .5, 1 + 11 * np.clip(d / (w * .8), 0, 1), 0)
    can = suave(17, 13, X) * suave(300, 380, H.F); H.h -= 5 * can; H._capa(can * (E > .5), H.base, plata=.15); H._entintar(np.where((H.F > 330) & (E > .5), X - 15, 0), 2, .7); H.runas([(cx, 1420), (cx, 420)], 20, 1.35, 1.8)
    for s in (1, -1): H.trazo(bez((cx + s * 44, 1540), (cx + s * 40, 1430), (cx + s * 22, 1400), (cx + s * 20, 1270)), np.linspace(5, 1, 20), 3.5, E)
    H.joya(cx, 1486, 13, 26, 6); G = Dibujo(1100, 1560, 52); c = 560                       # guarda: alas que suben hacia la hoja
    A = G.poli(espejar([(0, 250)] + bez((60, 262), (180, 262), (330, 220), (470, 96)) + bez((470, 96), (456, 220), (400, 300), (330, 336)) + bez((330, 336), (350, 352), (372, 352), (398, 344)) + bez((398, 344), (330, 420), (190, 430), (70, 410)) + [(0, 440)], c)); G.placa(A, 6, 14, 10, 'oro', ORO * .9); G.ribete(A, 13, 7)
    par_volutas(G, c, 352, 120, -8, 300, -300, 8, A, ((.2, 1, 40), (.4, -1, 34))); p, m, ox, oy = leon_peto(); G.estampa(p, m, ox, oy, c, 322, 1.06, realce=1.25, nivel=20)
    a = np.linspace(0, 2 * np.pi, 9)[:-1]; P = G.poli([(c + 104 * np.sin(t), 1220 - 104 * np.cos(t)) for t in a]); G.placa(P, 10, 34, 12, 'oro', ORO * .9); G.ribete(P, 16, 6); G.joya(c, 1220, 42, 62, 14)
    return {'h': H, 'g': G}, {'h': E > .5, 'g': (G.al & (G.F < 800)), 'pomo': (P > .5)}


TODAS = dict(escarcela=escarcela, cinturon=cinturon, rodillera=rodillera, bota=bota, corona=corona, escudo=escudo, espada=espada)
