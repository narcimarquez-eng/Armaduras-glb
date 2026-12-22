"""Los dibujos del conjunto de arquero (★ Guardián del Alba): esmalte marfil, oro labrado, zafiros y tela azul noche.

Salen de una hoja de diseño (referencias/arquero): las placas que en ella se ven enteras se calcan (calco.py) y las que tapa el
pelo o un brazo se dibujan siguiendo sus medidas. Las coordenadas «de hoja» son píxeles de esa imagen; un píxel son 2,03 mm.
"""
import numpy as np
from scipy import ndimage as ndi

from calco import AZUL, NEGRO, PARDO, Calco
from dibujo import ORO, dentro
from hoja_placas import suave


def curva(*tramos, n=14):
    """Contorno por tramos: dentro de cada uno la línea es suave (Catmull-Rom); entre uno y otro hace esquina."""
    R = []
    for T in tramos:
        P = np.array(T, float)
        if len(P) < 3: R += P.tolist(); continue
        Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]); t = np.linspace(0, 1, n, endpoint=False)[:, None]
        for a, b, c, d in zip(Q[:-3], Q[1:-2], Q[2:-1], Q[3:]): R += (.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)).tolist()
        R.append(P[-1].tolist())
    return R


def simetrica(cx, *tramos):
    """Contorno simétrico a partir de su mitad derecha, de arriba abajo, en (dx, y)."""
    P = curva(*tramos); return [(cx + x, y) for x, y in P] + [(cx - x, y) for x, y in P[::-1]]


def acolchado(d, m, paso=62, nivel=0.0):
    """Tela azul pespunteada en rombos."""
    d.pano(m, AZUL, nivel, 5, 3); a, b = (d.C + d.F * .82) / paso, (d.C - d.F * .82) / paso; e = np.minimum(np.abs(a - np.round(a)), np.abs(b - np.round(b))) * paso; p = suave(0, paso * .30, e); z = m > .5
    d.h += np.where(z, 5 * p, 0); d.col = np.where(z[..., None], d.col * (.50 + .62 * p)[..., None], d.col)


def canto(d, m, w=4):
    """El borde de lo que se ve por los dos lados va dorado, sin la línea de tinta (en el canto saldría una franja negra)."""
    q = (dentro(m) < w) & (np.asarray(m) > .5); d.oro[q] = 1; d.col[q] = ORO * .85; q = (ndi.distance_transform_edt(np.asarray(m) < .5) < 6) & (np.asarray(m) < .5); d.oro[q] = 1; d.col[q] = ORO * .85
    z = np.asarray(m) > .5; d.h = np.where(z, 1.5 + np.clip(d.h - np.percentile(d.h[z], 3), 0, None) * np.sqrt(np.clip(dentro(m) / 9, 0, 1)), 0)      # todo por encima de cero: las dos caras no se cruzan


def filete(d, P, w=5.0, donde=None, alto=4.0): d.trazo(P, w, alto, donde)
def ambos(cx, P): return [[(cx + q * x, y) for x, y in P] for q in (1, -1)]


def hombrera():
    """Placa grande («a»), dos láminas («l»), cresta que protege el cuello («c») y ala con su broche («w»)."""
    K = 4.0; X = 300; d = Calco(600, 460); y = lambda v: (v - 181) * K + 6; h = lambda T: [(x * K, y(v)) for x, v in T]
    m = d.poli(simetrica(X, h([(0, 183), (22, 189), (42, 206), (56, 229)]), h([(56, 229), (65, 236), (69, 252), (64, 272)]), h([(64, 272), (58, 263), (50, 259), (42, 263), (38, 277)]), h([(38, 277), (0, 291)])))
    d.calco(m, (1161.5, 183), (X, y(183)), K, lado=1, bisel=10, caida=6); d.ribete(m, 13, 5); d.h += 9 * np.clip(1 - np.abs(d.C - X) / 60, 0, 1) * (m > .5)
    l = Calco(420, 300); M = np.zeros((l.AL, l.AN))
    for i, (a, b, w0, w1, rx, ry) in enumerate(((268, 338, 36, 33, 26, 316), (246, 314, 38.5, 38, 31, 293))):
        z = lambda v: (v - 244) * 3.0; q = l.poli(simetrica(210, [(0, z(a) + 8), (w0 * 4.4, z(a) - 10)], [(w1 * 4.4, z(b - 15)), (0, z(b))])); l.placa(q, 9.0 * i, 9, 5); l.ribete(q, 13, 5)
        for s in (1, -1): l.remache(210 + s * rx * 4.4, z(ry), 7)
        M = np.maximum(M, q)
    c = Calco(560, 170); q = c.poli(simetrica(280, [(0, 6), (90, 44), (190, 110), (262, 160)], [(248, 166), (0, 150)])); c.placa(q, 0, 12, 6, 'oro', ORO * .92); c.ribete(q, 12, 5); c.trazo([(280, 12), (280, 148)], 3, 6, q)
    for s in (1, -1): c.trazo([(280 + s * x, v) for x, v in curva([(12, 140), (70, 92), (140, 106), (214, 142)])], 3.4, 3, q)
    w, mw = ala_hombro(); return dict(a=d, l=l, c=c, w=w), dict(a=m > .5, l=M > .5, c=q > .5, w=mw)


def ala_hombro():
    """Ala de la hombrera izquierda, calcada del frente de la hoja."""
    K = 5.0; x0, y0 = 472, 128; d = Calco(int(122 * K), int(148 * K)); f = lambda P: [((x - x0) * K, (v - y0) * K) for x, v in P]
    m = d.poli(f(curva([(476, 237), (492, 233), (500, 222), (512, 205), (534, 187), (556, 168), (570, 150), (580, 133)], [(580, 133), (581, 152), (575, 172)], [(575, 172), (587, 167), (584, 184), (572, 202)], [(572, 202), (582, 200), (574, 216), (560, 226)], [(560, 226), (566, 229), (552, 240), (534, 247), (514, 246)], [(514, 246), (509, 258), (497, 273)], [(497, 273), (486, 262), (479, 250), (476, 237)])))
    d.calco(m, (x0, y0), (0, 0), K, bisel=9, caida=6, oro=4, solo=('oro', 'gema')); z = m > .5; d.ribete(m, 8, 4); canto(d, z); o = z & (d.gema < .5); d.oro[o] = 1; e = np.array(ORO) * (.55 + .45 * np.clip(d.col[o].mean(-1, keepdims=True) / .55, 0, 1)); d.col[o] = np.where((np.abs(d.col[o] - d.base[o]).sum(-1, keepdims=True) < .02), e, d.col[o]); return d, z


def brazal():
    """Placa de fuera («p»), manga de esmalte con correas («g») y dorso de la mano («n»)."""
    K = 4.6; X = 190; d = Calco(380, 730); h = lambda T: [(x * K, 10 + t * K) for x, t in T]
    m = d.poli(simetrica(X, h([(0, 0), (15, 13), (27, 30), (31, 46), (29, 64)]), h([(29, 64), (26, 90), (25, 118), (27, 134)]), h([(27, 134), (0, 153)]))); d.calco(m, (1160.5, 366), (X, 10), K, giro=-17.2, lado=-1, bisel=10, caida=6); d.ribete(m, 15, 5); d.h += 8 * np.clip(1 - np.abs(d.C - X) / 50, 0, 1) * (m > .5)
    g = Calco(1100, 560); q = g.poli([(0, 26), (550, 4), (1100, 26), (1100, 530), (550, 552), (0, 530)]); g.placa(q, 0, 8, 4); g.ribete(q, 15, 5)
    for y in (170, 370): g.banda([(-10, y), (300, y + 6), (550, y + 8), (800, y + 6), (1110, y)], 44, 1.0, .12); g.banda([(800, y + 6), (1110, y)], 44, 1.0, .55)
    for s in (1, -1): filete(g, [(550 + s * x, y) for x, y in curva([(330, 26), (360, 200), (330, 380), (350, 540)])], 4, q)
    n = Calco(560, 300); w = n.poli(simetrica(280, [(0, 26), (170, 4), (196, 60)], [(196, 60), (190, 170), (150, 236)], [(150, 236), (0, 284)])); n.placa(w, 0, 10, 6); n.ribete(w, 15, 5); n.h += 9 * np.clip(1 - np.abs(n.C - 280) / 60, 0, 1) * (w > .5); n.trazo([(280, 34), (280, 262)], 1.4, -2, w, NEGRO * 3, 'tela', .4); n.remache(160, 60, 8); n.remache(400, 60, 8)
    return dict(p=d, g=g, n=n), dict(p=m > .5, g=q > .5, n=w > .5)


def cinturon():
    """Correas cruzadas («f» delante, «b» detrás), lóbulo de cada cadera («s»), medallón («m») y broche de la espalda («r»)."""
    D, M = {}, {}
    for k in 'fb':
        d = Calco(1280, 400); m = d.poli([(0, 96), (320, 84), (640, 92), (960, 84), (1280, 96), (1280, 232), (960, 214), (640, 206), (320, 214), (0, 232)]); d.cuero_(m, 0, 9, 6, 1.0, 14); d.col = np.where((m > .5)[..., None] & (d.cuero > .5)[..., None], d.col * 1.0, d.col)
        if k == 'b':
            for s in (1, -1):
                for x in (210, 300, 390): d.trazo([(640 + s * x, 108), (640 + s * (x + 34), 150), (640 + s * x, 194)], 3, -3, m, PARDO * .5, 'cuero', .5)
        else:
            for s in (1, -1): q = d.banda([(640 + s * x, y) for x, y in ((40, 250), (200, 268), (420, 236), (660, 150))], 74, 1.05, None, nivel=8); m = np.maximum(m, q)
        D[k], M[k] = d, m > .5
    K = 4.6; s = Calco(520, 260); z = s.poli(simetrica(260, [(0, 6), (90, 22), (180, 68), (236, 120)], [(236, 120), (246, 150), (214, 226)], [(214, 226), (100, 196), (0, 188)])); s.placa(z, 0, 10, 6); s.ribete(z, 16, 5)
    for q in (1, -1): s.trazo([(260 + q * x, y) for x, y in curva([(30, 158), (110, 152), (196, 166)])], 4, 3, z); s.voluta(260 + q * 150, 156, 90 - q * 90, 70, -q * 300, 5, donde=z)
    D['s'], M['s'] = s, z > .5; d = Calco(400, 420); f = lambda T: [(x * 4.9, (y - 407) * 4.9 + 6) for x, y in T]
    m = d.poli(simetrica(200, f([(0, 409), (17, 424)]), f([(17, 424), (31, 418), (29, 428)]), f([(29, 428), (37, 433), (37, 442), (28, 458)]), f([(28, 458), (26, 466), (15, 477), (0, 489)]))); d.calco(m, (414.6, 407), (200, 6), 4.9, lado=-1, bisel=12, caida=8, oro=6); z = m > .5; o = z & (d.gema < .5) & (d.oro < .5); d.oro[o] = 1; d.col[o] = ORO * .75; d.h += 16 * np.clip(1 - np.hypot(d.C - 200, d.F - 175) / 210, 0, 1) * z; D['m'], M['m'] = d, z
    r = Calco(400, 260); f = lambda T: [(x * 4.6, (y - 402) * 4.6 + 4) for x, y in T]; m = r.poli(simetrica(200, f([(0, 404), (17, 411)]), f([(17, 411), (30, 409), (38, 416)]), f([(38, 416), (18, 434), (0, 453)]))); r.placa(m, 0, 12, 7, 'oro', ORO); r.ribete(m, 13, 5); r.h += 14 * np.clip(1 - np.abs(r.C - 200) / 70, 0, 1) * (m > .5)
    for q in (1, -1):
        for a in (.35, .62, .85): r.trazo([(200 + q * x, y) for x, y in curva([(6, 214), (60 * a, 120), (150 * a, 50)])], [2.5, 4, 1], 4, m)
    D['r'], M['r'] = r, m > .5; return D, M


def falda():
    """Paño delantero («d»), dos paños de la cola («b»), faldilla acolchada («q»), y de esmalte: escarcelas («p», «t»), puntas delanteras («j») y guardarriñón («z»)."""
    D, M = {}, {}; Kx, Ky = 4.6, 3.0; K = (Kx, Ky)
    d = Calco(400, 860); m = d.poli([(200 - 40 * Kx, 6), (200 + 40 * Kx, 6), (200 + 40.5 * Kx, 704), (200, 848), (200 - 40.5 * Kx, 704)]); d.pano(m, AZUL, 0, 5, 3); f = lambda T: [(x * Kx, (y - 476) * Ky + 6) for x, y in T]
    n = m * (np.abs(d.C - 200) < 36 * Kx) * ((d.F > (650 - 476) * Ky) | (np.abs(d.C - 200) < 13 * Kx) & (d.F > (535 - 476) * Ky)); [d.trazo(q, 4.6, 3, m) for q in ambos(200, curva(f([(30, 480), (27, 530), (21, 590), (20.5, 630), (25, 655)])))] ; d.calco(n, (414.6, 476), (200, 6), K, lado=-1, placa=False, solo=('oro',), oro=3, relieve=.5); d.ribete(m, 26, 5)
    d.trazo([(200, 10), (200, 180)], [7, 3], 3, m); [d.trazo([(200 + s * x, y) for x, y in ((92, 30), (60, 120), (0, 196))], 4, 3, m) for s in (1, -1)]; D['d'], M['d'] = d, m > .5
    b = Calco(330, 860); g = lambda P: [((x - 1722) * 4.9 + 14, (y - 486) * 3.2 + 6) for x, y in P]; m = b.poli(g([(1722, 486), (1770, 486), (1785, 684), (1735, 743)])); b.pano(m, AZUL, 0, 5, 3); [b.trazo(P, 4.6, 3, m) for P in (g([(1761, 488), (1765, 603)]), curva(g([(1765, 603), (1754, 616), (1744, 632), (1738, 648)])))]; b.calco(m * (b.F > (640 - 486) * 3.2), (1722, 486), (14, 6), (4.9, 3.2), placa=False, solo=('oro',), oro=3, relieve=.5); b.ribete(m, 24, 5); D['b'], M['b'] = b, m > .5
    q = Calco(1180, 420); m = q.poli([(0, 0), (1180, 0), (1180, 330), (1010, 400), (820, 318), (590, 296), (360, 318), (170, 400), (0, 330)]); acolchado(q, m, 92); q.ribete(m, 24, 5, donde=q.F > 60); D['q'], M['q'] = q, m > .5
    K = 4.2; X = 280; p = Calco(560, 470); f = lambda T, y0: [(x * K, (y - y0) * K + 6) for x, y in T]
    m = p.poli(simetrica(X, f([(0, 414), (20, 419), (40, 431), (56, 446)], 412), f([(56, 446), (62, 460), (57, 486)], 412), f([(57, 486), (50, 478), (38, 478), (20, 493), (0, 517)], 412))); p.calco(m, (3533, 414), (X, 14), K, giro=-1.7, lado=1, bisel=10, caida=6); p.ribete(m, 15, 5); p.h += 8 * np.clip(1 - np.abs(p.C - X) / 50, 0, 1) * (m > .5); D['p'], M['p'] = p, m > .5
    t = Calco(560, 480); m = t.poli(simetrica(X, f([(0, 476), (55, 476)], 476), f([(56, 523), (40, 551), (22, 570), (0, 587)], 476))); n = m * (t.F > 40); t.placa(m, 0, 10, 6); t.calco(n, (3535, 476), (X, 6), K, giro=-1.7, lado=1, bisel=10, caida=6, solo=('oro',)); t.ribete(m, 16, 5); t.h += 7 * np.clip(1 - np.abs(t.C - X) / 50, 0, 1) * (m > .5); D['t'], M['t'] = t, m > .5
    j = Calco(200, 230); m = j.poli([(8, 6), (150, 6), (190, 30), (118, 222), (8, 70)][:0] or [(16, 6), (182, 6), (150, 222), (16, 96)]); j.placa(m, 0, 9, 5); j.ribete(m, 14, 5); j.voluta(76, 60, 40, 150, 300, 5, donde=m); D['j'], M['j'] = j, m > .5
    z = Calco(500, 400); f = lambda T: [(x * 4.9, (y - 440) * 4.6 + 4) for x, y in T]; m = z.poli(simetrica(250, f([(0, 440), (39, 440)]), f([(39, 440), (36, 452), (42, 464)]), f([(42, 464), (39, 474), (46, 489)]), f([(46, 489), (0, 523)]))); z.placa(m, 0, 10, 6); z.ribete(m, 16, 5)
    for a in ambos(250, f([(43, 466), (0, 493)])): z.trazo(a, 6, 4, m)
    for a in ambos(250, f([(24, 440), (0, 471)])) + ambos(250, curva(f([(22, 478), (16, 490), (15, 506)]))) + ambos(250, curva(f([(30, 442), (26, 452), (30, 462)]))): z.trazo(a, 1.6, -2, m, NEGRO * 4, 'tela', .4)
    D['z'], M['z'] = z, m > .5; return D, M


def muslera():
    """Quijote: por fuera (centro) el arco con su punta labrada; delante, la orla que sube a la ingle."""
    d = Calco(1100, 660); m = d.poli([(0, 150), *curva([(0, 150), (200, 210), (330, 120), (450, 30), (550, 10), (680, 40), (840, 130), (960, 150), (1100, 150)]), (1100, 640), (0, 640)]); d.placa(m, 0, 8, 4); d.ribete(m, 16, 5)
    for P in (curva([(230, 640), (250, 440), (330, 280), (440, 170), (550, 120), (660, 150), (800, 250), (930, 330), (1100, 400)]), curva([(0, 330), (90, 380), (180, 480), (230, 640)])): d.trazo(P, 8, 5, m)
    n = d.poli([(480, 150), (620, 150), (550, 300)]) * m; d.placa(n, 5, 8, 4); d.ribete(n, 13, 5); d.trazo([(550, 172), (550, 250)], [2, 7, 2][:2], 4, n); [d.trazo([(550, 200), (550 + s * 28, 186)], [4, 1], 3, n) for s in (1, -1)]; d.trazo([(550, 310), (546, 470), (556, 630)], 1.6, -2.5, m, NEGRO * 4, 'tela', .4)
    for s in (1, -1): P = d.voluta(825 + s * 14, 400, 90 - s * 62, 150, -s * 320, 7, donde=m); d.hojas(P, .35, s, 40, 4, m); d.voluta(825 + s * 10, 470, 90 - s * 40, 110, s * 300, 6, donde=m)
    q = d.poli([(825, 330), (852, 400), (825, 560), (798, 400)]) * m; d.placa(q, 6, 9, 5, 'oro', ORO); d.trazo([(825, 560), (825, 632)], [5, 1.5], 4, m)
    for i in range(16): t = i / 15; x, y = 262 + 200 * t, 196 - 118 * t + 6 * np.sin(i * 2); d.voluta(x, y + 34, -40 + 90 * (i % 2), 34, 260 * (1 if i % 2 else -1), 2.6, 2.5, donde=m)
    return dict(m=d), dict(m=m > .5)


def bota():
    """Espinillera («f»), pantorrilla con correas («b»), rodillera («r») con su ala («w»), pie («e») y talón («t»)."""
    D, M = {}, {}; X = 230; f = Calco(460, 860); y = lambda v: (v - 768) * 4.4 + 6
    m = f.poli(simetrica(X, [(0, 6), (120, 6)], curva([(120, 6), (176, 26), (204, 90), (212, 200)]), [(212, 200), (206, 420), (200, 620)], [(212, y(945)), (190, y(955))], curva([(190, y(955)), (90, y(934)), (0, y(925))]))); f.placa(m, 0, 9, 5); q = f.poli([(X - 96, 24), (X + 96, 24), (X + 30, 150), (X + 20, 250), (X, 400), (X - 20, 250), (X - 30, 150)]); f.placa(q, 6, 12, 6, 'oro', ORO); q2 = f.poli([(X - 60, 24), (X + 60, 24), (X, 112)]); f.placa(q2, 12, 10, 5, 'oro', ORO * .9); f.trazo([(X, 130), (X, 380)], [4, 1], 5, q)
    for s_ in (1, -1): P = f.voluta(X + s_ * 34, 160, 90 - s_ * 74, 170, -s_ * 330, 6, donde=m); f.hojas(P, .4, s_, 36, 4, m); f.voluta(X + s_ * 24, 236, 90 - s_ * 40, 150, -s_ * 300, 5, donde=m)
    [f.trazo(q, 6, 4, m) for q in ambos(X, curva([(196, y(796)), (150, y(812)), (104, y(840)), (82, y(870)), (78, y(900)), (92, y(932))]))]; f.ribete(m, 16, 5); f.h += 9 * np.clip(1 - np.abs(f.C - X) / 50, 0, 1) * (m > .5); f.trazo([(X, y(868)), (X, y(918))], 1.6, -2, m, NEGRO * 4, 'tela', .4); D['f'], M['f'] = f, m > .5
    b = Calco(460, 860); m = b.poli([(14, 40), (446, 40), (446, 800), (230, 846), (14, 800)]); b.placa(m, 0, 8, 4); b.ribete(m, 14, 5); q = b.poli([(14, 40), (446, 40), (446, 100), (230, 150), (14, 100)]); b.placa(q, 5, 9, 5, 'oro', ORO * .95); b.ribete(q, 10, 4); [b.voluta(230 + s * 60, 100, 90 - s * 90 - s * 10, 120, -s * 300, 4, donde=q) for s in (1, -1)]
    for v in (320, 640): b.banda([(4, v), (230, v + 8), (456, v)], 56, 1.0, .28)
    D['b'], M['b'] = b, m > .5; K = 5.0; r = Calco(330, 670); X = 165; g = lambda T: [(x * K, (v - 672) * K + 6) for x, v in T]
    m = r.poli(simetrica(X, g([(0, 674), (26, 702)]), g([(26, 702), (28, 712), (24, 728), (25, 746), (28, 766)]), g([(28, 766), (0, 803)]))); r.calco(m, (354, 672), (X, 6), K, giro=1.6, lado=-1, bisel=12, caida=8); r.ribete(m, 13, 5); r.h += 12 * np.clip(1 - np.abs(r.C - X) / 60, 0, 1) * (m > .5); D['r'], M['r'] = r, m > .5
    w = Calco(330, 520); g = lambda P: [((x - 866) * 5.2, (v - 672) * 5.2 + 4) for x, v in P]; m = w.poli(g(curva([(868, 733), (869, 722), (876, 716), (880, 706), (892, 694), (911, 676)], [(911, 676), (912, 692), (909, 710)], [(909, 710), (912, 716), (907, 730)], [(907, 730), (912, 745), (923, 767)], [(923, 767), (904, 759), (888, 750), (876, 748), (869, 742), (868, 733)]))); w.placa(m, 0, 8, 5); w.ribete(m, 12, 5); K_ = np.array(g([(880, 734)])[0])
    for P in ([(884, 728), (894, 708), (908, 684)], [(886, 730), (898, 718), (909, 704)], [(888, 734), (900, 729), (907, 727)], [(887, 739), (902, 745), (918, 762)]): w.trazo(g(curva(P)), [7, 4, 1.5], 4, m)
    q = (np.hypot(w.C - K_[0], w.F - K_[1]) < 46) * m; w.placa(q, 8, 12, 5, 'oro', ORO); w.ribete(q, 9, 5); w.remache(*K_, 14); D['w'], M['w'] = w, m > .5
    e = Calco(1320, 660); X = 660; m = e.poli([(428, 14), (892, 14), (892, 648), (428, 648)]); e.placa(m, 0, 8, 3)                                                # pie: filas hacia la punta
    for i, (a, b_) in enumerate(((330, 660), (215, 372), (110, 252), (10, 150))):
        q = e.poli([(424, a), (896, a), (896, b_ - 34), *curva([(896, b_ - 34), (760, b_ - 8), (660, b_ + 14), (560, b_ - 8), (424, b_ - 34)])]) * m; e.placa(q, 5.0 * i, 9, 5); e.ribete(q, 14, 5, donde=(e.F > b_ - 60) * (i > 0) * 1.0) if i else None; [e.remache(X + s * 196, b_ - 62, 7) for s in (1, -1)] if i else None
    q = e.poli([(424, 520), *curva([(424, 520), (560, 500), (660, 440), (760, 500), (896, 520)]), (896, 660), (424, 660)]) * m; e.placa(q, 7, 9, 5, 'oro', ORO); e.ribete(q, 9, 4); e.trazo([(X, 380), (X, 640)], 5, 6, m); q = m * (np.abs(e.C - X) > 206); e.placa(q, 7, 6, 3, 'oro', ORO * .9); e.h += 7 * np.clip(1 - np.abs(e.C - X) / 70, 0, 1) * (m > .5); D['e'], M['e'] = e, m > .5
    t = Calco(1320, 330); m = t.poli([(418, 40), (660, 34), (902, 40), (902, 304), (418, 304)]); t.placa(m, 0, 8, 4); t.ribete(m, 14, 5); [t.voluta(660 + s_ * 60, 150, 90 - s_ * 80, 150, -s_ * 330, 6, donde=m) for s_ in (1, -1)]; q = t.poli([(418, 250), (902, 250), (902, 304), (418, 304)]); t.placa(q, 6, 7, 4, 'oro', ORO * .9); D['t'], M['t'] = t, m > .5; return D, M


def peto():
    """Delante («f») y detrás («b»). Columnas: 4,9 px por grado; filas: 0,5 mm."""
    X0 = 480; yy = lambda v: 44 + (v - 215) * 4.02; xx = lambda x: np.sign(x) * (4.3 * abs(x) + .0081 * x * x); p = lambda T: [(xx(x), yy(y)) for x, y in T]; D, M = {}, {}; LIN = dict(col=NEGRO * 4, capa='tela', tinta=.4)
    todo = lambda d: d.poli([(4, 0), (956, 0), (956, 1008), (4, 1008)])
    def base(d):
        m = todo(d); acolchado(d, m, 88); return m
    d = Calco(960, 1010); m = base(d); par = lambda P, w, a, z, c=True: [d.trazo(q, w, a, z) for q in ambos(X0, curva(p(P)) if c else p(P))]
    v = d.poli(simetrica(X0, p([(0, 296), (50, 296)]), curva(p([(50, 296), (57, 340), (58, 352), (52, 380), (50, 430)])), p([(50, 430), (0, 430)]))); d.placa(v, 5, 9, 5); d.ribete(v, 16, 5)      # vientre
    par([(41, 350), (34, 366), (31, 392), (30, 430)], 5, 4, v); par([(21, 345), (24, 370), (19, 400), (19, 430)], 2.2, 2, v); d.trazo([(X0, yy(385)), (X0, yy(430))], 1.6, -2, v, **LIN)
    q = d.poli(simetrica(X0, p([(0, 296), (56, 296)]), curva(p([(56, 330), (44, 350), (30, 355), (14, 366), (0, 384)])))); d.placa(q, 12, 9, 5); d.ribete(q, 16, 5, donde=d.F > yy(318)); d.trazo([(X0, yy(352)), (X0, yy(378))], 1.6, -2, q, **LIN)
    t = d.poli(simetrica(X0, p([(0, 206), (70, 206)]), curva(p([(70, 206), (74, 240), (80, 268), (90, 300)])), p([(90, 300), (88, 356)]), p([(88, 356), (77, 360)]), curva(p([(77, 360), (60, 344), (46, 328), (28, 315), (0, 318)])))); d.placa(t, 22, 12, 8); d.ribete(t, 17, 6)   # pecho
    d.h += np.where(t > .5, 16 * np.exp(-((np.abs(d.C - X0) - 190) / 105.)**2 - ((d.F - yy(287)) / 95.)**2), 0)
    par([(72, 262), (66, 284), (46, 296), (28, 312)], 4.2, 4, t); par([(80, 296), (70, 306), (52, 314), (36, 310), (24, 316)], 3.2, 3, t); par([(80, 300), (68, 320), (60, 322), (55, 336)], 5, 4, t); par([(38, 238), (28, 243), (20, 256)], 2.4, 2, t)
    n = d.poli(simetrica(X0, p([(0, 212), (37, 229), (22, 238), (19, 262)]), p([(19, 262), (12, 292), (12, 306), (30, 320)]), p([(30, 320), (12, 335), (0, 352)]))); d.calco(n, (414.6, 212), (X0, yy(212)), (4.3, 4.06), lado=-1, nivel=40, bisel=12, caida=9, oro=6); z = (n > .5) & (d.gema < .5) & (d.oro < .5); d.oro[z] = 1; d.col[z] = ORO * .7      # emblema
    d.h += np.where(n > .5, 14 * np.clip(1 - np.abs(d.C - X0) / 80, 0, 1), 0)
    for s in (1, -1):                              # plumas que salen de la gema
        for i, (a, b_, c_, w) in enumerate((((10, 306), (26, 285), (40, 283), 9), ((8, 296), (32, 278), (54, 270), 10), ((8, 288), (36, 266), (58, 255), 11), ((10, 278), (36, 256), (62, 240), 11))):
            P = np.array(curva(p([a, b_, c_]))); P[:, 0] = X0 + s * P[:, 0]; u = np.linspace(0, 1, len(P)); W = w * np.sin(np.pi * np.clip(.18 + .82 * u, 0, 1))**.7 * 1.35 + .5; N = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); f = d.poli(np.concatenate([P + N * W[:, None], (P - N * W[:, None])[::-1]]).tolist()) * (1 - (n > .5)); d.placa(f, 32 + 3 * i, 8, 7, 'oro', ORO * .92); d.trazo(P[2:-3], np.linspace(2.4, .8, len(P) - 5), 3, f)
            for k in range(3, 11, 2): j = int(k / 12 * len(P)); d.trazo([P[j], P[j] + (P[min(j + 6, len(P) - 1)] - P[j]) + N[j] * W[j] * .9 * s], [1.6, .6], -2, f, ORO * .4, 'oro', 0)
    D['f'], M['f'] = d, m > .5
    d = Calco(960, 1010); m = base(d)
    v = d.poli(simetrica(X0, p([(0, 296), (56, 296)]), curva(p([(56, 330), (46, 362), (38, 385), (36, 430)])), p([(36, 430), (0, 430)]))); d.placa(v, 5, 9, 5); d.ribete(v, 16, 5); par([(37, 340), (25, 366), (19, 390), (18, 430)], 5, 4, v); d.trazo([(X0, yy(372)), (X0, yy(430))], 1.6, -2, v, **LIN)
    q = d.poli(simetrica(X0, p([(0, 296), (44, 296)]), curva(p([(44, 334), (24, 342), (12, 352), (0, 372)])))); d.placa(q, 12, 9, 5); d.ribete(q, 15, 5, donde=d.F > yy(312))
    t = d.poli(simetrica(X0, p([(0, 206), (72, 206)]), curva(p([(72, 206), (74, 240), (80, 280), (88, 320)])), p([(88, 320), (75, 360)]), curva(p([(75, 360), (56, 346), (36, 330), (16, 320), (0, 318)])))); d.placa(t, 22, 12, 8); d.ribete(t, 17, 6); par([(74, 292), (58, 306), (44, 332)], 5, 4, t); par([(66, 208), (46, 240), (18, 284), (5, 316)], 5, 4, t); par([(74, 236), (58, 270), (34, 296), (8, 314)], 3.2, 3, t); d.trazo([(X0, yy(228)), (X0, yy(306))], 5, 7, t)
    d.placa(d.poli([(X0, yy(246)), (X0 + 44, yy(271)), (X0, yy(306)), (X0 - 44, yy(271))]), 26, 14, 5, 'oro', ORO); d.joya(X0, yy(272), 20, 42, 3)
    D['b'], M['b'] = d, m > .5; return D, M


def gola():
    """Cuello de tela abierto en pico y gola de esmalte que tapa los hombros (550 = delante; los bordes se juntan detrás)."""
    d = Calco(1100, 460); m = d.poli([(0, 4), (440, 4), *curva([(440, 4), (512, 70), (550, 168)]), *curva([(550, 168), (588, 70), (660, 4)]), (1100, 4), (1100, 456), (0, 456)]); d.pano(m, AZUL, 0, 6, 3); d.ribete(m, 15, 5, donde=d.F < 200)
    P = curva([(-10, 176), (150, 160), (330, 150), (460, 176), (550, 236)], [(550, 236), (640, 176), (770, 150), (950, 160), (1110, 176)]); q = d.poli(P + [(1110, 456), (-10, 456)]) * m; d.placa(q, 7, 9, 5); d.trazo(P, 8, 6, m)
    d.trazo([(-10, 440), (1110, 440)], 9, 6, m)
    for s in (1, -1):
        d.trazo([(550 + s * x, y) for x, y in curva([(20, 420), (120, 330), (250, 296), (420, 330), (560, 420)])], 6, 5, q); d.voluta(550 + s * 60, 72, 90 + s * 20, 120, s * 330, 3.4, donde=m)
        P = d.voluta(550 + s * 250, 300, 90 - s * 70, 210, s * 320, 8, donde=q); d.hojas(P, .3, -s, 56, 5, q); d.voluta(550 + s * 250, 300, 90 + s * 70, 190, -s * 320, 8, donde=q)
    return dict(g=d), dict(g=m > .5)


def tiara():
    """Joya de la frente: zafiro entre hojas."""
    d = Calco(420, 220); m = np.zeros((d.AL, d.AN))
    for s in (1, -1):
        for i, (a, l, w) in enumerate(((8, 170, 13), (-16, 140, 13), (30, 120, 11))): m = np.maximum(m, d.filo((np.array([210., 118.]) + np.stack([s * np.linspace(0, l, 24) * np.cos(np.radians(a - 18 * np.linspace(0, 1, 24))), np.linspace(0, l, 24) * np.sin(np.radians(a - 18 * np.linspace(0, 1, 24)))], 1)), w * np.sin(np.pi * np.clip(.12 + .88 * np.linspace(0, 1, 24), 0, 1))**.8 + .6, 4 + 3 * i, 7))
    d.oro[m > .5] = 1; q = d.poli([(210, 18), (258, 112), (210, 214), (162, 112)]); d.placa(q, 14, 9, 5, 'oro', ORO); d.joya(210, 112, 26, 62, 8); return dict(m=d), dict(m=np.maximum(m, q) > .5)


def arco():
    """Pala con sus alas («a»), calcada; la otra es su reflejo. Origen: centro del puño en (108, 499.5) de la hoja."""
    K = 4.0; d = Calco(740, 1330); f = lambda P: [((x - 30) * K, (y - 112) * K) for x, y in P]; from calco import hoja; W = hoja(); q = W['al'][112:445, 30:215].copy(); q[:, 153:] &= (np.arange(112, 445)[:, None] < 250) & (np.arange(112, 445)[:, None] > 0); q = ndi.binary_opening(np.pad(q, 2), iterations=2)[2:-2, 2:-2] | (q & ndi.binary_dilation(ndi.binary_opening(q, iterations=2), iterations=2)); lab, n = ndi.label(q); q = lab == 1 + int(np.argmax(ndi.sum(q, lab, range(1, n + 1))))
    a = ndi.map_coordinates(ndi.gaussian_filter(q * 1.0, 1.0), [(d.F + .5) / K - .5, (d.C + .5) / K - .5], order=3) > .5; d.calco(a * 1.0, (30, 112), (0, 0), K, bisel=16, caida=14, oro=5, cambia={3: 1, 4: 1, 5: 1}); d.ribete(a * 1.0, 7, 4); canto(d, a); return dict(a=d), dict(a=a)


def carcaj():
    """Vaina («v») y emplumado de las flechas («p»)."""
    K = 4.4; X = 180; d = Calco(400, 1360); f = lambda T: [((x - 630) * K + 14, (y - 374) * K + 6) for x, y in T]
    m = d.poli(f(curva([(630, 376), (645, 384), (660, 402), (670, 420)], [(670, 420), (682, 412), (695, 407), (710, 408)], [(710, 408), (706, 440), (700, 520), (692, 620)], [(692, 620), (692, 640), (690, 677)], [(690, 677), (668, 665), (645, 646), (638, 628)], [(638, 628), (644, 590), (643, 500), (640, 445), (634, 410), (630, 376)]))); d.calco(m, (630, 374), (14, 6), K, bisel=12, caida=7); d.ribete(m, 17, 5)
    p = Calco(160, 330); q = p.poli(curva([(78, 60), (40, 30), (6, 4)], [(6, 4), (14, 90), (34, 200), (78, 300)]) + [(82, 300)] + curva([(82, 300), (126, 200), (146, 90), (154, 4)], [(154, 4), (120, 30), (82, 60)])); p.placa(q, 0, 6, 2, 'tela', np.array([.52, .55, .60]) * np.ones((p.AL, p.AN, 1)))
    for s in (1, -1):
        for y in range(40, 300, 13): p.trazo([(80 + s * 4, y + 34), (80 + s * 76, y - 26)], 1.0, 1.5, q, np.array([.36, .38, .43]), 'tela', 0)
    p.trazo([(80, 40), (80, 326)], 4, 5, None, PARDO * 1.2, 'cuero'); q = np.maximum(q, p.poli([(75, 40), (85, 40), (85, 326), (75, 326)])); return dict(v=d, p=p), dict(v=m > .5, p=q > .5)


TODAS = dict(peto=peto, hombrera=hombrera, brazal=brazal, cinturon=cinturon, falda=falda, muslera=muslera, bota=bota, arco=arco, carcaj=carcaj, tiara=tiara, gola=gola)
