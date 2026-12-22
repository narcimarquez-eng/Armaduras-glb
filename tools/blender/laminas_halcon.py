"""Los dibujos del conjunto de explorador (★ Halcón Dorado): acero, oro viejo, cuero marrón, paño azul noche, grana y crema, zafiros y rubíes.

Siguen la hoja de diseño referencias/halcon/cuerpo.webp. Las coordenadas «de hoja» del peto son píxeles del busto de esa hoja
ampliado 4,4 veces desde (80, 140), con el eje del cuerpo en x = 772.
"""
import numpy as np
from scipy import ndimage as ndi

from calco import PARDO
from dibujo import ORO, dentro
from hoja_placas import suave
from laminas_arquero import acolchado, ambos, canto, curva, simetrica
from laminas_orco import CARMIN, ZAFIRO, Hierro, remate
from laminas_orco import cinturon as cinturon_orco

NOCHE, GRANA, CREMA = (np.array(c) for c in ((.026, .034, .058), (.108, .010, .014), (.33, .285, .205)))
azul = lambda d: ZAFIRO * np.array([.55, .55, .95])


def colcha(d, m, paso=70, nivel=0.0):
    """Cuero marrón acolchado en rombos."""
    d.cuero_(m, nivel, 5, 3, 1.35, 0); a, b = (d.C + d.F * .82) / paso, (d.C - d.F * .82) / paso; e = np.minimum(np.abs(a - np.round(a)), np.abs(b - np.round(b))) * paso; p = suave(0, paso * .30, e); z = m > .5
    d.h += np.where(z, 7 * p, 0); d.col = np.where(z[..., None], d.col * (.40 + .72 * p)[..., None], d.col)


def pliegues(d, m, alto=3.5, paso=30, desde=0): d.h += np.where(m > .5, alto * np.sin(d.C / paso + .6 * np.sin(d.F / 120)) * suave(desde, desde + 260, d.F), 0)


def repujar(d, P, w=2.6, donde=None):
    """Dibujo repujado en el propio cuero, con un toque de oro gastado."""
    d.trazo(P, w, 2.6, donde, ORO * .62, 'oro', .75)


def _recorre(P, n):
    """n puntos repartidos a lo largo de una línea, con su dirección y su normal."""
    P = np.asarray(P, float); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); u = np.linspace(0, L[-1], n); e = lambda v: np.stack([np.interp(v, L, P[:, k]) for k in (0, 1)], 1); Q = e(u); T = e(np.minimum(u + 3, L[-1])) - e(np.maximum(u - 3, 0)); T /= np.maximum(np.hypot(*T.T)[:, None], 1e-6); return Q, T, np.stack([-T[:, 1], T[:, 0]], 1), L[-1]


def cenefa(d, P, n, r, w=3.0, donde=None):
    """Tallo que serpentea dentro de una banda, con un roleo en cada seno. n: senos; r: medio ancho útil de la banda."""
    Q, T, N, L = _recorre(P, 24 * n + 1); t = np.linspace(0, n, 24 * n + 1); d.trazo(Q + N * (r * .62 * np.sin(np.pi * t))[:, None], w * .8, 3, donde)
    C, T, N, _ = _recorre(P, 2 * n + 1)
    for i in range(n):
        q = 1 if i % 2 == 0 else -1; p = C[2 * i + 1] - T[2 * i + 1] * L / n * .34 - N[2 * i + 1] * q * r * .10; g = np.degrees(np.arctan2(T[2 * i + 1][1], T[2 * i + 1][0])); d.voluta(p[0], p[1], g - q * 25, min(L / n * 1.15, r * 3.4), q * 330, w, 3.5, donde=donde)


def rama(d, P, n, r, w=5.0, donde=None, lado=1):
    """Rama de acanto: un tallo que se afina con roleos a uno y otro lado, cada vez más pequeños."""
    P = curva(P); d.trazo(P, np.linspace(w, w * .35, len(P)), 4, donde); C, T, _, _ = _recorre(P, 2 * n + 1)
    for i in range(n):
        k = 1 - .45 * i / max(n - 1, 1); q = lado * (1 if i % 2 == 0 else -1); a = np.degrees(np.arctan2(T[2 * i + 1][1], T[2 * i + 1][0])); V = d.voluta(*C[2 * i + 1], a - q * 30, r * 5.2 * k, q * 330, w * .85 * k + .8, 4, donde=donde); d.hojas(V, .32, -q, r * 1.5 * k, w * .7 * k, donde)
    a = np.degrees(np.arctan2(T[-1][1], T[-1][0])); d.voluta(*C[-1], a, r * 2.6, lado * 300, w * .5, 3, donde=donde)


def ala(d, plumas, cobertoras, fuera=None, nivel=20, K=1.0, lado=1, borde=None):
    """Ala por filas: plumas largas debajo y cobertoras encima; cada una es (raíz, codo, punta, ancho) en píxeles del dibujo."""
    m = np.zeros((d.AL, d.AN))
    for j, F in enumerate((plumas, cobertoras)):
        for i, (a, b, c, w) in enumerate(F): m = np.maximum(m, d.pluma(curva([a, b, c]), w * K, nivel + 14 * j + 2.0 * i, fuera, lado, .92 if j else .84))
    if borde is not None: d.trazo(curva(borde), np.interp(np.linspace(0, 1, 30), [0, .3, 1], [5, 9, 3]) * K, 9, None if fuera is None else 1 - fuera)
    return m


# ---------------------------------------------------------------------------- peto y cuello
def _cx(x): a = np.clip(np.abs(x) / 452., 0, 1); return np.sign(x) * 4.9 * np.degrees(np.arctan2(a, .70 * np.sqrt(np.maximum(1 - a * a, 1e-6))))
def _fy(y): return 25 + (y - 370) * .936


def _aguila(d, X0):
    """Águila de alas abiertas con el zafiro en el pecho; devuelve su silueta."""
    f = lambda T, s=1: [(X0 + s * _cx(x), _fy(y)) for x, y in T]
    c = d.poli(simetrica(X0, *[[(q[0] - X0, q[1]) for q in f(t)] for t in ([(0, 505), (16, 520), (26, 528)], [(26, 528), (54, 522), (72, 540)], [(72, 540), (46, 556), (40, 590)], [(40, 590), (58, 640), (50, 700)], [(50, 700), (60, 716), (52, 734), (40, 742)], [(40, 742), (0, 760)])]))
    largas = [((112, 552), (210, 540), (326, 492)), ((116, 572), (220, 572), (330, 566)), ((114, 594), (215, 604), (318, 614)), ((110, 614), (200, 634), (300, 654)), ((104, 634), (180, 662), (272, 690)), ((96, 650), (160, 684), (236, 716)), ((86, 664), (134, 702), (194, 736)), ((74, 676), (108, 716), (152, 748)), ((62, 686), (84, 724), (108, 752))]
    cobi = [((96, 556), (150, 548), (206, 536)), ((98, 578), (154, 578), (212, 580)), ((94, 600), (148, 610), (200, 622)), ((88, 622), (134, 642), (180, 660)), ((78, 642), (112, 668), (148, 692)), ((66, 660), (90, 688), (116, 716))]
    for s in (1, -1): ala(d, [(*f(t, s), 13.5) for t in largas], [(*f(t, s), 11.5) for t in cobi], c, 46, 1.0, s, f([(44, 632), (78, 606), (98, 566), (112, 534), (170, 528)], s))
    for i, (x0, y0, x1, y1, x2, y2, w) in enumerate(((44, 724, 78, 770, 62, 838, 11), (32, 730, 54, 790, 40, 862, 13), (18, 736, 28, 800, 20, 884, 14))):
        for s in (1, -1): c = np.maximum(c, d.pluma(curva(f([(x0, y0), (x1, y1), (x2, y2)], s)), w, 62 + 4 * i, None, s, .9))
    c = np.maximum(c, d.pluma(curva(f([(0, 720), (0, 820), (0, 918)])), 17, 78, None, 1, .95)); cu = d.poli(simetrica(X0, *[[(q[0] - X0, q[1]) for q in f(t)] for t in ([(0, 505), (16, 520), (26, 528)], [(26, 528), (54, 522), (72, 540)], [(72, 540), (46, 556), (40, 590)], [(40, 590), (58, 640), (50, 700)], [(50, 700), (60, 716), (52, 734), (40, 742)], [(40, 742), (0, 760)])])); d.dorada(cu, 88, 14, 10, 0, .95); d.ribete(cu, 4, 3)
    for s in (1, -1):
        for x, y, a, l, g, w in ((36, 716, 10, 150, 330, 7), (44, 736, 60, 130, 320, 6), (12, 536, -30, 60, 200, 4)): p = f([(x, y)], s)[0]; d.voluta(*p, a if s > 0 else 180 - a, l, s * g, w, 6)
    for x, y in ((0, 520), (0, 738)): d.remache(X0, _fy(y), 6)
    y = _fy(652); d.cabujon(X0, y, 27, 50, azul(d), 10, nivel=94); return np.maximum(c, cu)


def peto():
    """Delante («f») y detrás («b»). Columnas: 4,9 px por grado; filas: 0,5 mm."""
    X0 = 480; p = lambda T: [(_cx(x), _fy(y)) for x, y in T]; D, M = {}, {}; todo = [(4, 0), (956, 0), (956, 1008), (4, 1008)]
    par = lambda d, P, w, a, z=None: [d.trazo(q, w, a, z) for q in ambos(X0, curva(p(P)))]
    def bandas(d, m, P, Q):                        # tira de roleos entre dos líneas
        for s in (1, -1):
            q = d.poli([(X0 + s * x, y) for x, y in p(P)] + [(X0 + s * x, y) for x, y in p(Q)[::-1]]) * m; d.placa(q, 24, 4, 2, 'oro', ORO * .26); d.ribete(q, 7, 5); A, B = np.array(p(P)), np.array(p(Q)); C = [(X0 + s * x, y) for x, y in (A + B) / 2]; cenefa(d, C, max(2, int(round((B[1, 1] - B[0, 1]) / 62))), 24, 4.6, q * (dentro(q) > 6))
    d = Hierro(960, 1010, 61); m = d.poli(todo); colcha(d, m, 92)
    v = d.poli(simetrica(X0, p([(0, 1000), (262, 1000)]), p([(262, 1080), (224, 1400)]), p([(224, 1400), (0, 1400)]))); d.chapa(v, 8, 9, 5, 12); d.arista(X0, 12, 90, v); bandas(d, v, [(240, 1080), (206, 1400)], [(168, 1100), (150, 1400)])
    q = d.poli(simetrica(X0, p([(0, 880), (268, 880), (276, 960)]), p([(276, 960), (256, 1084)]), curva(p([(256, 1084), (190, 1092), (120, 1118), (54, 1156), (0, 1206)])))); d.chapa(q, 22, 12, 7, 13); d.arista(X0, 14, 100, q); bandas(d, q, [(262, 960), (240, 1078)], [(190, 960), (166, 1084)])
    q = d.poli(simetrica(X0, p([(0, 800), (300, 800), (300, 900), (214, 936)]), curva(p([(214, 936), (160, 944), (100, 966), (48, 1008), (0, 1062)])))); d.chapa(q, 36, 12, 7, 13); d.arista(X0, 14, 100, q); par(d, [(170, 930), (150, 900), (136, 912)], [2, 4, 5], 4, q); par(d, [(150, 936), (118, 926), (112, 944)], [2, 4, 4], 4, q)
    t = d.poli(simetrica(X0, p([(0, 260), (330, 260)]), curva(p([(330, 260), (388, 480), (404, 620), (420, 760), (446, 880)])), p([(446, 880), (450, 1010)]), curva(p([(450, 1010), (300, 930), (190, 878), (90, 840), (0, 850)])))); n0 = 44 + 12 * np.exp(-((np.abs(d.C - X0) - 200) / 150.)**2 - ((d.F - _fy(660)) / 150.)**2); d.chapa(t, n0, 12, 8)
    e = dentro(t); lat = (np.abs(d.C - X0) > 200) * (d.F < _fy(960)); d.ribete(t, 17, 8, donde=lat * 1.0); d.trazo_dentro(t, 25, lat * 1.0)
    k = d.poli(simetrica(X0, p([(0, 200), (330, 200)]), curva(p([(330, 200), (372, 480), (382, 600), (396, 690)])), curva(p([(396, 690), (330, 744), (240, 768), (140, 766), (60, 748), (0, 730)])))); d.placa(k, n0 + 9, 40, 12); b = suave(40, 30, dentro(k)) * suave(_fy(640), _fy(720), d.F) * (k > .5); d.col *= (1 - .30 * b)[..., None]      # pectoral con bisel
    par(d, [(408, 716), (352, 762), (290, 800), (222, 838)], 6, 6, t); par(d, [(344, 768), (322, 820), (308, 884)], 5, 5, t); z = d.poli([(X0 + x, y) for x, y in p([(290, 806), (338, 772), (306, 880), (232, 842)])])
    for s in (1, -1):
        for x, y, a, l, g in ((300, 830, 120, 70, 300), (268, 836, 20, 60, -300)): d.voluta(X0 + s * _cx(x), _fy(y), a if s > 0 else 180 - a, l, s * g, 3.4, 4, donde=t)
        for x, y in ((384, 700), (338, 742), (276, 786)): d.remache(X0 + s * _cx(x), _fy(y), 6.5)
        for x, y in ((420, 940),): d.remache(X0 + s * _cx(x), _fy(y), 7)
    for s in (1, -1): d.banda([(X0 + s * x, y) for x, y in curva(p([(58, 772), (160, 830), (300, 922), (400, 1000), (452, 1046)]))], 66, 1.75, .10, nivel=8)
    _aguila(d, X0); D['f'], M['f'] = d, m > .5
    d = Hierro(960, 1010, 62); m = d.poli(todo); colcha(d, m, 92)                                                                                # espalda
    v = d.poli(simetrica(X0, p([(0, 1000), (232, 1000), (190, 1400), (0, 1400)]))); d.chapa(v, 8, 9, 5, 12); d.arista(X0, 10, 90, v); bandas(d, v, [(222, 1000), (178, 1400)], [(160, 1000), (122, 1400)])
    for i, y in enumerate((1150, 1060)): q = d.poli(simetrica(X0, p([(0, 900), (170 - 8 * i, 900), (170 - 8 * i, y - 70), (0, y)]))); d.chapa(q, 14 + 8 * i, 10, 6, 0, gasto=.7); d.arista(X0, 10, 90, q)
    t = d.poli(simetrica(X0, p([(0, 260), (330, 260)]), curva(p([(330, 260), (388, 480), (404, 640), (420, 760), (446, 880)])), p([(446, 880), (450, 1010)]), curva(p([(450, 1010), (320, 960), (180, 920), (90, 950), (0, 1034)])))); n0 = 30 + 18 * np.exp(-((np.abs(d.C - X0) - 190) / 120.)**2 - ((d.F - _fy(660)) / 150.)**2); d.chapa(t, n0, 14, 9); d.ribete(t, 16, 7); d.trazo_dentro(t, 24)
    c = d.poli(simetrica(X0, p([(0, 800), (120, 836)]), curva(p([(120, 836), (140, 880), (134, 930)])), curva(p([(134, 930), (70, 960), (0, 1034)])))) * t; d.placa(c, 46, 6, 3, 'oro', ORO * .28); d.ribete(c, 12, 5); d.trazo([(X0, _fy(820)), (X0, _fy(1010))], [3, 7, 2], 6, c)
    for s in (1, -1): d.voluta(X0 + s * 6, _fy(1000), -90 + s * 16, 130, s * 320, 5.5, 5, donde=c); d.voluta(X0 + s * 8, _fy(930), -90 + s * 40, 110, s * 300, 5, 5, donde=c); d.voluta(X0 + s * 70, _fy(930), -100 if s > 0 else -80, 80, s * 280, 4, 4, donde=c)
    y = d.poli(simetrica(X0, p([(0, 260), (372, 260)]), curva(p([(372, 260), (372, 360), (270, 500), (150, 640), (56, 742)])), p([(56, 742), (0, 790)]))) ; d.cuero_(y, 50, 9, 6, 1.5, 22, 11); q = d.poli(simetrica(X0, p([(0, 200), (150, 200), (150, 360), (0, 610)]))) * 1.0; d.chapa(q, 58, 12, 7, 11)      # canesú de cuero
    for s in (1, -1): d.banda([(X0 + s * x, y) for x, y in curva(p([(20, 750), (160, 838), (300, 930), (400, 1000), (452, 1046)]))], 66, 1.75, None, nivel=10)
    q = d.poli([(X0 + _cx(x), _fy(y)) for x, y in ((0, 660), (74, 742), (0, 824), (-74, 742))]); d.dorada(q, 74, 12, 8, 10); cz = _fy(742)
    for s in (1, -1):
        for g in (30, 150): d.voluta(X0 + s * 5, cz + (18 if g > 90 else -18), (g if s > 0 else 180 - g), 60, s * (300 if g > 90 else -300), 3.6, 4, donde=q)
    d.remache(X0, cz, 9); D['b'], M['b'] = d, m > .5; return D, M


def gola():
    """Cuello de paño azul abierto en pico, chapa labrada bajo él y hombros de cuero (550 = delante; los bordes se juntan detrás)."""
    d = Hierro(1100, 460, 63); m = d.poli([(0, 4), (452, 4), *curva([(452, 4), (478, 70), (522, 120), (550, 236)]), *curva([(550, 236), (578, 120), (622, 70), (648, 4)]), (1100, 4), (1100, 456), (0, 456)]); d.pano(m, NOCHE, 0, 6, 3); d.ribete(m, 13, 6, donde=(d.F < 236) * 1.0)
    P = curva([(-10, 190), (170, 184), (330, 192), (450, 222), (550, 246)], [(550, 246), (650, 222), (770, 192), (930, 184), (1110, 190)]); q = d.poli(P + [(1110, 456), (-10, 456)]) * m; d.chapa(q, 8, 9, 5)
    for s in (1, -1):                              # hombros de cuero
        w = d.poli([(550 + s * x, y) for x, y in ((186, 180), (560, 180), (560, 460), (236, 460))]) * q; d.cuero_(w, 16, 9, 5, 1.5, 22, 11); w2 = w * (dentro(w) > 26)
        rama(d, [(550 + s * 262, 424), (550 + s * 330, 330), (550 + s * 420, 300), (550 + s * 520, 300)], 5, 24, 3.6, w2, s)
    c = (np.abs(d.C - 550) < 214) * q; y0 = 292; m2 = np.array(ORO) * .24
    k = d.poli(simetrica(550, curva([(0, 268), (90, 262), (200, 250)]), curva([(200, 250), (206, 330), (170, 372)]), curva([(170, 372), (110, 366), (60, 390), (0, 452)]))) * q; d.placa(k, 12, 5, 3, 'oro', m2); d.ribete(k, 9, 5)
    for s in (1, -1):
        for x, y, a, l, g, w in ((8, 430, -80, 150, 330, 6.5), (16, 380, -60, 170, 330, 7), (60, 350, -30, 160, 330, 6.5), (110, 330, -20, 150, -330, 6), (150, 330, -20, 110, 320, 5), (30, 300, 0, 120, -300, 5)): X = d.voluta(550 + s * x, y, a if s > 0 else 180 - a, l, s * g, w, 5, donde=k); d.hojas(X, .35, -s, 34, 4, k)
    d.trazo(P, 9, 8, m); d.trazo([(550, 262), (550, 446)], [6, 3], 6, k); d.trazo([(-10, 448), (1110, 448)], 7, 5, m * (np.abs(d.C - 550) > 236)); return dict(g=d), dict(g=(m > .5) & ((np.abs(d.C - 550) > 232) | (k > .5) | (d.F < 262)))


# ---------------------------------------------------------------------------- hombreras
def hombrera():
    """Izquierda: cúpula de acero («a»), guarda («c»), ala («w») y broche de zafiro («o»). Derecha: dos capas de cuero («k», «j»), banda («v») y roseta («r»). En las dos, dos láminas («l»)."""
    X = 310; d = Hierro(620, 560, 64); D, M = {}, {}
    m = d.poli(simetrica(X, [(0, 4), (304, 4)], [(304, 4), (306, 300)], curva([(306, 300), (300, 470), (282, 548), (258, 520), (236, 440), (214, 430)]), curva([(214, 430), (206, 480), (190, 522)]), curva([(190, 522), (96, 534), (0, 540)]))); d.chapa(m, 0, 14, 8); z = suave(300, 460, d.F); d.moldura(m, 10 + 34 * z, None, 10); d.trazo_dentro(m, 52, (d.F > 420) * 1.0); d.trazo_dentro(m, 24, (d.F > 380) * 1.0); d.h += 10 * suave(46, 4, dentro(m)) * z * (m > .5)
    for s in (1, -1): P = d.voluta(X + s * 176, 442, 90 + s * 100, 140, s * 330, 6, donde=m); d.hojas(P, .35, -s, 36, 4, m); d.voluta(X + s * 100, 456, 90 - s * 100, 110, -s * 310, 5, donde=m); d.voluta(X + s * 170, 470, 90 + s * 70, 80, -s * 300, 4, donde=m)
    e = remate(d, X, 300, 1.9, nivel=30)
    for s in (1, -1): ala(d, [((X + s * 30, 322), (X + s * 66, 330), (X + s * x, y), 12) for x, y in ((122, 322), (116, 346), (100, 364), (78, 374))], [], e, 14, 1.0, s)
    d.cabujon(X, 282, 19, 27, azul(d), 9); D['a'], M['a'] = d, m > .5
    c = Hierro(760, 190, 65); q = c.poli(simetrica(380, curva([(0, 6), (120, 18), (240, 56), (330, 112), (368, 158)]), [(368, 186), (0, 186)])); c.dorada(q, 0, 16, 8); c.ribete(q, 15, 7); c.trazo_dentro(q, 26); c.trazo([(20, 138), (740, 138)], 8, 6, q); c.trazo([(20, 172), (740, 172)], 6, 5, q); D['c'], M['c'] = c, q > .5
    o = Hierro(240, 240, 66); r = np.hypot(o.C - 120, o.F - 120); f = lambda R: np.clip(R - r + .5, 0, 1); q = f(116); o.dorada(q, 0, 12, 8); o.ribete(q, 13, 7); k = f(96); o.placa(k, -2, 6, 3, 'plata', np.array([.34, .35, .38]) * np.ones((240, 240, 1)))
    for i in range(12): t = np.radians(30 * i); o.cabujon(120 + 72 * np.cos(t), 120 + 72 * np.sin(t), 8, 8, np.array([.75, .78, .85]), 4, 2); o.gema[(np.hypot(o.C - 120 - 72 * np.cos(t), o.F - 120 - 72 * np.sin(t)) < 9)] = 0; o.plata[(np.hypot(o.C - 120 - 72 * np.cos(t), o.F - 120 - 72 * np.sin(t)) < 9)] = 1
    for i in range(12): t = np.radians(30 * i + 15); o.voluta(120 + 50 * np.cos(t), 120 + 50 * np.sin(t), 30 * i + 40, 34, 280, 2.8, 3, donde=k)
    o.cabujon(120, 120, 25, 30, azul(o), 11, 8); D['o'], M['o'] = o, q > .5
    l = Hierro(420, 300, 67); W = np.zeros((l.AL, l.AN))
    for i, (a, b, w) in enumerate(((132, 292, 168), (6, 166, 176))):
        q = l.poli(simetrica(210, [(0, a), (w, a)], [(w - 4, b - 34), (w - 14, b - 20)], curva([(w - 14, b - 20), (90, b - 16), (0, b)]))); l.chapa(q, 11.0 * i, 10, 6, 13, 6); l.arista(210, 11, 60, q); [l.remache(210 + s * (w - 34), b - 62, 7) for s in (1, -1)]; W = np.maximum(W, q)
    D['l'], M['l'] = l, W > .5; w, mw = ala_hombro(); D['w'], M['w'] = w, mw
    k = Hierro(620, 560, 68); m = k.poli(simetrica(X, [(0, 4), (304, 4)], [(304, 4), (300, 300)], curva([(300, 300), (280, 470), (236, 506)]), curva([(236, 506), (120, 524), (0, 548)]))); k.cuero_(m, 0, 12, 7, 1.7, 0, 0); q = m * (dentro(m) > 26); k._entintar(np.where(m > .5, np.abs(dentro(m) - 24) + .4, 0), 2.6, .7); k.pespunte(m, 15)      # cuero de abajo, con cenefa repujada
    for s in (1, -1): rama(k, [(X + s * 8, 500), (X + s * 110, 474), (X + s * 214, 446), (X + s * 262, 300)], 7, 20, 3.6, q, s)
    k.arista(X, 8, 80, m); D['k'], M['k'] = k, m > .5
    j = Hierro(620, 420, 69); m = j.poli(simetrica(X, [(0, 4), (304, 4)], [(304, 4), (292, 210)], curva([(292, 210), (200, 262), (110, 300), (0, 326)]))); j.cuero_(m, 0, 12, 8, 1.85, 0, 0); q = m * (dentro(m) > 22); j._entintar(np.where(m > .5, np.abs(dentro(m) - 20) + .4, 0), 2.6, .7); j.pespunte(m, 12)      # cuero de arriba
    for s in (1, -1):
        rama(j, [(X + s * 8, 280), (X + s * 90, 240), (X + s * 190, 196), (X + s * 256, 90)], 6, 21, 3.8, q, s)
    j.arista(X, 8, 70, m); D['j'], M['j'] = j, m > .5
    v = Hierro(760, 120, 70); q = v.poli([(4, 8), (756, 8), (756, 112), (4, 112)]); v.dorada(q, 0, 10, 6); v.labrado(q, 18); v.ribete(q, 15, 7); cenefa(v, [(20, 60), (740, 60)], 13, 32, 5, q * (dentro(q) > 18)); D['v'], M['v'] = v, q > .5
    o = Hierro(240, 240, 71); q = f(116); o.dorada(q, 0, 12, 8); o.ribete(q, 13, 6); k = f(96); o.placa(k, -2, 6, 3, 'oro', ORO * .34); o.ribete(f(56), 6, 4)
    for i in range(14): t = np.radians(360 / 14 * i); o.pluma([(120 + u * np.cos(t), 120 + u * np.sin(t)) for u in np.linspace(58, 94, 8)], 8, 4)
    for i in range(6): t = np.radians(60 * i); o.voluta(120 + 26 * np.cos(t), 120 + 26 * np.sin(t), 60 * i + 30, 48, 300, 3.6, 4, donde=f(50))
    o.dorada(f(17), 16, 14, 8); D['r'], M['r'] = o, q > .5; return D, M


def ala_hombro():
    """Ala suelta de la hombrera izquierda; se ve por las dos caras. El broche queda en (90, 650)."""
    d = Hierro(640, 760, 72); f = lambda T: [(90 + (x - 1190) * 1.2, 650 + (y - 530) * 1.2) for x, y in T]; nul = None
    largas = [((1262, 330), (1440, 170), (1566, 4)), ((1280, 350), (1470, 220), (1602, 84)), ((1284, 376), (1480, 290), (1608, 196)), ((1282, 400), (1470, 350), (1580, 288)), ((1276, 424), (1430, 394), (1536, 344)), ((1266, 446), (1390, 432), (1480, 398)), ((1256, 466), (1340, 466), (1420, 446)), ((1246, 484), (1310, 494), (1372, 488))]
    medias = [((1262, 320), (1370, 226), (1424, 150)), ((1272, 344), (1390, 270), (1462, 206)), ((1276, 368), (1384, 320), (1456, 280)), ((1274, 392), (1370, 362), (1432, 340)), ((1268, 414), (1348, 400), (1402, 388)), ((1258, 436), (1320, 434), (1366, 430)), ((1250, 456), (1296, 464), (1334, 470))]
    cortas = [((1258, 316), (1320, 250), (1356, 196)), ((1264, 340), (1326, 292), (1366, 256)), ((1264, 364), (1322, 334), (1356, 316)), ((1260, 388), (1310, 374), (1340, 368)), ((1254, 412), (1296, 410), (1322, 410)), ((1246, 436), (1278, 442), (1300, 448))]
    m = np.zeros((d.AL, d.AN))
    for j, (F, w) in enumerate(((largas, 27), (medias, 22), (cortas, 17))):
        for i, T in enumerate(F): m = np.maximum(m, d.pluma(curva(f(T)), w * (1 - .035 * i), 8 + 14 * j + 2.0 * i, nul, -1, (.80, .88, .95)[j]))
    b = curva(f([(1196, 520), (1236, 470), (1254, 420), (1252, 350), (1284, 288), (1344, 232), (1362, 196)])); d.trazo(b, np.interp(np.linspace(0, 1, 40), [0, .35, .8, 1], [24, 17, 12, 4]), 16); q, dd, _ = d._sdf(b, np.interp(np.linspace(0, 1, len(b)), [0, .35, .8, 1], [24, 17, 12, 4])); m[q] = np.maximum(m[q], np.clip(.5 - dd, 0, 1)); m = ndi.binary_closing(np.pad(m > .5, 9), iterations=3)[9:-9, 9:-9]; o = m & (d.oro < .5); d.oro[o] = 1; d.col[o] = ORO * .4; d.al |= m; canto(d, m); return d, m


# ---------------------------------------------------------------------------- brazales
def brazal():
    """Placa de fuera («p»), manga de cuero con correas («g») y placa de la muñeca («n»)."""
    X = 200; d = Hierro(400, 760, 73); m = d.poli(simetrica(X, curva([(0, 6), (70, 30), (134, 92), (166, 150)]), curva([(166, 150), (178, 260), (160, 380), (128, 500), (124, 640), (134, 712)]), [(134, 712), (120, 740), (0, 752)])); d.chapa(m, 0, 12, 7); d.moldura(m, 15 + 24 * suave(330, 120, d.F), None, 8); d.trazo_dentro(m, 52, (d.F < 200) * 1.0); d.arista(X, 10, 60, m)
    B = np.array([X, 560.])                        # palmeta: hojas que brotan de un tallo
    for i, (dx, y, w) in enumerate(((122, 340, 15), (122, 262, 16), (92, 200, 16), (52, 152, 16), (0, 104, 18))):
        for s in ((1, -1) if dx else (1,)): P = curva([(X + s * 5, 540 - 22 * i), (X + s * (12 + dx * .28), 400 - 16 * i), (X + s * dx, y)]); f = d.pluma(P, w, 6 + 3 * i, None, s, .93)
    for s in (1, -1):
        d.voluta(X + s * 12, 420, -90 + s * 50, 160, s * 330, 7, 6, donde=m); d.voluta(X + s * 10, 470, -90 + s * 44, 130, s * 330, 6, 5, donde=m); d.filete([(X + s * x, y) for x, y in curva([(120, 360), (96, 430), (70, 500), (80, 590)])], [6, 5, 2], m); d.filete([(X + s * x, y) for x, y in curva([(96, 420), (56, 520), (54, 600), (92, 664)])], [2, 5, 6], m)
    d.trazo([(X, 300), (X, 600)], [4, 11, 7], 9, m)
    for i in range(4): t = np.radians(90 * i); d.pluma([(X + u * np.cos(t), 648 + u * np.sin(t)) for u in np.linspace(6, 52, 8)], 10, 16)
    for s in (1, -1): d.voluta(X + s * 10, 640, -90 + s * 70, 60, s * 300, 3.6, 4, donde=m); d.voluta(X + s * 10, 656, 90 - s * 70, 60, -s * 300, 3.6, 4, donde=m)
    d.cabujon(X, 648, 16, 19, CARMIN, 7, 20); D, M = dict(p=d), dict(p=m > .5)
    g = Hierro(1100, 560, 74); q = g.poli([(0, 20), (550, 4), (1100, 20), (1100, 540), (550, 554), (0, 540)]); g.cuero_(q, 0, 8, 4, 1.45, 28, 0); g.ribete(q, 14, 5, donde=(g.F < 280) * 1.0); b = g.poli([(0, 20), (550, 4), (1100, 20), (1100, 92), (0, 92)]) * q; g.cuero_(b, 5, 6, 4, 1.65, 0, 0); g.ribete(b, 11, 5)
    for v in (170, 430): g.banda([(-10, v), (300, v + 6), (550, v + 8), (800, v + 6), (1110, v)], 60, 1.8, .12, remaches=0); g.banda([(800, v + 6), (1110, v)], 60, 1.8, .55)
    D['g'], M['g'] = g, g.al.copy()
    n = Hierro(400, 300, 75); q = n.poli(simetrica(200, [(0, 6), (120, 6)], [(120, 6), (146, 150), (140, 214)], [(140, 214), (0, 288)])); n.chapa(q, 0, 11, 6, 17, 7); n.arista(200, 12, 70, q); n.remache(200, 60, 8); D['n'], M['n'] = n, q > .5; return D, M


# ---------------------------------------------------------------------------- cintura
def cinturon():
    """Fajín grana («s»), cinto de cuero («f» delante, «b» detrás), correas cruzadas («x», «y») y hebilla del león («m»)."""
    D0, M0 = cinturon_orco(); D, M = dict(m=D0['m']), dict(m=M0['m'])
    s = Hierro(1280, 420, 76); m = s.poli([(0, 40), (640, 34), (1280, 40), (1280, 384), (640, 392), (0, 384)]); s.pano(m, GRANA, 0, 14, 8); g = s.F + 26 * np.sin(s.C / 210) + 14 * np.sin(s.C / 90 + 2)
    pl = .5 + .5 * np.sin(g / 13.5 + 1.2 * np.sin(s.C / 260)); s.h += np.where(m > .5, 9 * pl + 4 * np.sin(g / 31), 0); s.col = np.where((m > .5)[..., None], s.col * (.55 + .75 * pl)[..., None], s.col); D['s'], M['s'] = s, m > .5
    for k in 'fb':
        d = Hierro(1280, 240, 77); m = d.poli([(0, 40), (640, 34), (1280, 40), (1280, 206), (640, 210), (0, 206)]); d.cuero_(m, 0, 9, 6, 1.7, 26, 0); d.ribete(m, 9, 4); d.trazo_dentro(m, 18)
        for x in ((286, 520) if k == 'f' else (0, 210, 420, 600)):
            for q in ((1, -1) if x else (1,)):
                c = 640 + q * x; t = np.linspace(0, 2 * np.pi, 49)[:-1]; R = 40 + 24 * np.abs(np.cos(2 * t))**3 * np.where(np.abs(np.cos(t)) > .7, 1.1, .7); r = d.poli(np.stack([c + R * np.cos(t), 122 + R * np.sin(t)], 1).tolist()); d.dorada(r, 12, 8, 6, 7); [d.voluta(c + 24 * np.cos(a), 122 + 24 * np.sin(a), np.degrees(a) + 30, 40, 300, 2.8, 3, donde=r) for a in np.radians([45, 135, 225, 315])]; d.cabujon(c, 122, 14, 14, azul(d), 6)
            if x and k == 'f': [d.remache(640 + q * (x + 118), 122, 5) for q in (1, -1)]
        D[k], M[k] = d, m > .5
    for k, y in (('x', 0), ('y', 1)):
        d = Hierro(1280, 130, 78 + y); m = d.poli([(0, 18), (1280, 18), (1280, 112), (0, 112)]); d.cuero_(m, 0, 9, 6, 1.75, 16, 0); [d.trazo([(x, 65), (x + .1, 65)], 6 if x % 3 else 8, 4) for x in range(60, 1240, 118) if k == 'x' or abs(x - 780) > 160]
        if k == 'y': d.banda([(560, 65), (1000, 65)], 96, 1.8, .5, nivel=4)
        D[k], M[k] = d, m > .5
    return D, M


def orla_oro(d, m, w=20):
    """Galón de oro tejido."""
    e = dentro(m) - .5; k = suave(w + 1, w - 1, e) * (m > .5); hilo = .80 + .20 * np.sin(d.C * .9) * np.sin(d.F * .9); d._capa(k, ORO * .82 * hilo[..., None], oro=1.0); d.h += 4 * np.sin(np.pi * np.clip(e / w, 0, 1)) * k; d._entintar(np.where(m > .5, np.abs(e - w) + .4, 0), 2.2, .6); d.ribete(m, 5, 3)


def orla_grana(d, m, ancho=62):
    """Franja grana con cadena de roleos de oro entre dos galones."""
    e = dentro(m) - .5; k = suave(8, 10, e) * suave(ancho, ancho - 2, e) * (m > .5); d._capa(k, GRANA * np.ones((d.AL, d.AN, 1)), tela=1.0); d.h += 1.2 * k; d.ribete(m, 10, 4)
    f = suave(4.5, 3.5, np.abs(e - ancho)) * (m > .5); d._capa(f, ORO * .9, oro=1.0); d.h += 2.6 * f


def falda():
    """Paños de tela: dos grana delante («d», el derecho; el otro es su reflejo), los crema de las caderas («h») y los dos de atrás («b», uno); y en cada muslo, chapa («p») y calza («q»)."""
    D, M = {}, {}; d = Hierro(330, 720, 80); m = d.poli([(10, 4), (300, 4), (322, 560), (90, 712)]); d.pano(m, GRANA, 0, 5, 3); pliegues(d, m, 4, 22); orla_oro(d, m, 22); q = m * (dentro(m) > 26)      # grana
    rama(d, [(112, 660), (190, 600), (262, 520), (272, 330)], 6, 27, 5.4, q, -1); rama(d, [(118, 650), (108, 560), (104, 470)], 3, 20, 4.4, q, 1)
    D['d'], M['d'] = d, m > .5
    h = Hierro(300, 520, 81); m = h.poli([(10, 4), (280, 4), (290, 400), (40, 512), (14, 460)]); h.pano(m, CREMA, 0, 5, 3); pliegues(h, m, 4, 26); orla_oro(h, m, 18); q = m * (dentro(m) > 22)
    rama(h, [(62, 470), (150, 424), (240, 370), (248, 230)], 6, 22, 4.8, q, -1); rama(h, [(60, 462), (56, 390), (62, 320)], 3, 17, 4, q, 1)
    D['h'], M['h'] = h, m > .5
    b = Hierro(560, 900, 82); m = b.poli([(8, 4), (430, 4), (548, 640), (300, 780), (30, 892), (8, 400)]); b.pano(m, CREMA, 0, 5, 3); b.h += np.where(m > .5, 5 * np.sin((b.C - 8) / (26 + 6 * b.F / 900)) * suave(0, 300, b.F), 0); e = b.poli([(-60, 4), (430, 4), (560, 0), (560, 900), (-60, 900)]); orla_grana(b, m * 1.0)
    L = np.array([(8, 60), (8, 400), (30, 892), (300, 780), (548, 640), (506, 410)], float); dm = dentro(m)      # cadena de roleos en la franja
    for P, n in (([(43, 70), (43, 400), (62, 842)], 13), ([(62, 842), (292, 746), (512, 622)], 8), ([(512, 622), (456, 330), (402, 40)], 10)): cenefa(b, P, n, 22, 4.2, m * (dm > 12) * (dm < 58))
    q = m * (dm > 72); rama(b, [(100, 770), (200, 700), (270, 600), (260, 470), (200, 380)], 7, 38, 6.6, q, 1); rama(b, [(110, 740), (104, 640), (116, 520), (104, 420)], 5, 26, 5, q, -1); rama(b, [(440, 590), (360, 640), (310, 700)], 3, 30, 5.6, q, -1); rama(b, [(446, 580), (420, 480), (380, 380), (384, 290)], 5, 28, 5.2, q, 1)
    D['b'], M['b'] = b, m > .5
    p = Hierro(600, 420, 83); m = p.poli(simetrica(300, [(0, 4), (232, 4)], [(232, 4), (276, 300), (250, 356)], curva([(250, 356), (130, 384), (0, 408)]))); p.chapa(m, 0, 13, 8, 0, gasto=.8); p.trazo_dentro(m, 20); p.arista(300, 10, 80, m); q = m * (dentro(m) > 24)
    for s in (1, -1):
        rama(p, [(300 + s * 60, 352), (300 + s * 170, 326), (300 + s * 236, 280), (300 + s * 214, 120), (300 + s * 204, 40)], 8, 24, 5, q, -s)
    D['p'], M['p'] = p, m > .5; return D, M


def muslera():
    """Calza de paño azul noche con costuras y correa de cuero sobre la rodilla."""
    d = Hierro(1100, 660, 84); m = d.poli([(0, 4), (1100, 4), (1100, 650), (0, 650)]); d.pano(m, NOCHE * .8, 0, 4, 2); g = ndi.gaussian_filter(d.g.random((660, 1100)), (9, 40)); g = (g - g.mean()) / g.std(); d.h += 3.2 * g; d.col *= (1 + .10 * g)[..., None]
    for x in (300, 860): d.trazo([(x, 4), (x, 650)], 2.0, -2.4, m, NOCHE * .4, 'tela', .6); [d.trazo([(x + k * 9, y), (x + k * 9, y + 9)], 1.3, 1.4, m, PARDO * .9, 'tela', .3) for y in range(12, 640, 17) for k in (1, -1)]
    d.banda([(-10, 584), (1110, 584)], 54, 1.7, .62, nivel=7); return dict(m=d), dict(m=m > .5)


def bota():
    """Espinillera («f»), caña de cuero con correas («b»), rodillera («r») y sus dos picos («v»), pie («e») y talón («t»)."""
    D, M = {}, {}; X = 230; f = Hierro(460, 860, 85); m = f.poli(simetrica(X, [(0, 6), (190, 6)], curva([(190, 6), (212, 200), (206, 420), (196, 600), (206, 760), (212, 820)]), curva([(212, 820), (120, 818), (0, 772)]))); f.chapa(m, 0, 11, 6, 16, 7); f.arista(X, 12, 110, m); q = m * (dentro(m) > 22)
    for s in (1, -1):
        L = curva([(150, 250), (176, 360), (146, 500), (110, 620), (150, 730)]); f.filete([(X + s * x, y) for x, y in L], np.interp(np.linspace(0, 1, 30), [0, .5, 1], [3, 7, 3]), q)
        for x, y, a, l, g, w in ((150, 262, -80, 130, -330, 6), (170, 330, 200, 120, 320, 5), (164, 420, -60, 110, -320, 5), (150, 500, 210, 130, 330, 6), (122, 580, -40, 110, -320, 5), (112, 640, 190, 110, 320, 5), (140, 720, 170, 110, 330, 5)): P = f.voluta(X + s * x, y, a if s > 0 else 180 - a, l, s * g, w, 5, donde=q); f.hojas(P, .3, s * np.sign(g), 34, 5, q)
    D['f'], M['f'] = f, m > .5
    b = Hierro(460, 860, 86); m = b.poli([(0, 40), (460, 40), (460, 806), (0, 806)]); b.cuero_(m, 0, 8, 4, 1.35, 0, 0); q = b.poli([(0, 40), (460, 40), (460, 92), (0, 92)]); b.cuero_(q, 5, 7, 4, 1.6, 12, 0); b.trazo([(230, 92), (230, 806)], 2, -2.5, m, PARDO * .3, 'cuero', .5); [b.trazo([(230 + k * 10, y), (230 + k * 10, y + 9)], 1.4, 1.5, m, PARDO * 1.6, 'cuero', .3) for y in range(100, 800, 18) for k in (1, -1)]
    for v in (300, 640): b.banda([(-6, v), (230, v + 8), (466, v)], 58, 1.8, .84)
    q = b.poli([(0, 746), (460, 746), (460, 806), (0, 806)]); b.chapa(q, 8, 9, 5, 11); D['b'], M['b'] = b, m > .5
    r = Hierro(400, 560, 87); X = 200; m = r.poli(simetrica(X, [(0, 6), (152, 104)], [(152, 104), (168, 170), (140, 380)], [(140, 380), (0, 470)])); r.chapa(m, 10, 12, 7); r.moldura(m, 17 + 34 * suave(210, 130, r.F), None, 9); r.arista(X, 12, 80, m); q = m * (r.F < 150) * (dentro(m) > 10) * (dentro(m) < 44)
    for s in (1, -1): cenefa(r, [(X + s * 12, 37), (X + s * 140, 124)], 4, 15, 3.6, q)
    e = remate(r, X, 288, 1.75, nivel=22)      # flor de lis
    for s in (1, -1):
        for x, y, a, l, g, w in ((10, 330, -40, 210, 330, 8), (12, 300, -60, 180, -320, 7), (10, 356, 20, 150, 320, 6)): P = r.voluta(X + s * x, y, a if s > 0 else 180 - a, l, s * g, w, 6, donde=m); r.hojas(P, .3, -s * np.sign(g), 36, 5, m)
    r.pluma([(X, v) for v in np.linspace(330, 170, 12)], 17, 34); r.pluma([(X, v) for v in np.linspace(330, 430, 10)], 13, 34); D['r'], M['r'] = r, m > .5
    v = Hierro(400, 420, 88); T = np.zeros((420, 400))
    q = v.poli(simetrica(X, [(0, 104), (158, 6)], [(158, 6), (170, 150)], [(170, 150), (0, 408)])); v.dorada(q, 0, 12, 7, 0, .6); v.labrado(q, 22); v.ribete(q, 16, 7); z = q * (dentro(q) > 20)
    for s in (1, -1):
        for x, y, a, l, g, w in ((12, 330, -70, 150, 330, 6), (30, 290, -50, 150, -330, 6), (76, 236, -60, 150, 330, 6), (110, 200, -70, 130, -330, 5.5)): v.voluta(X + s * x, y, a if s > 0 else 180 - a, l, s * g, w, 5, donde=z)
    T = np.maximum(T, q); q = v.poli(simetrica(X, [(0, 40), (150, 4)], [(150, 4), (166, 70), (0, 214)][0:2], [(166, 70), (0, 214)])); v.dorada(q, 14, 14, 8, 10, .95); T = np.maximum(T, q); D['v'], M['v'] = v, T > .5
    X = 660; e = Hierro(1320, 660, 89); m = e.poli([(428, 14), (892, 14), (892, 648), (428, 648)]); e.cuero_(m, 0, 8, 3, 1.35, 0, 0)                      # pie: filas hacia la punta
    q = e.poli([(424, 330), *curva([(424, 330), (560, 356), (660, 420), (760, 356), (896, 330)]), (896, 660), (424, 660)]) * m; e.chapa(q, 8, 12, 7, 0, gasto=.8); e.trazo_dentro(q, 16); e.arista(X, 12, 90, q); e.trazo([(660, 420), (660, 640)], 2, -2, q, np.array([.1, .1, .1]), None, .4)
    e.banda([(420, 262), (660, 276), (900, 262)], 46, 1.7, None, nivel=8)
    q = e.poli([(520, 10), (800, 10), (830, 190), (660, 246), (490, 190)]) * m; e.chapa(q, 14, 11, 6, 12); e.arista(X, 10, 70, q); [e.remache(X + s * 128, 160, 7) for s in (1, -1)]; D['e'], M['e'] = e, m > .5
    t = Hierro(1320, 330, 90); m = t.poli([(418, 40), (660, 34), (902, 40), (902, 304), (418, 304)]); t.cuero_(m, 0, 8, 4, 1.4, 0, 0); q = t.poli([(500, 60), *curva([(500, 60), (580, 40), (660, 36), (740, 40), (820, 60)]), (860, 304), (460, 304)]) * m; t.chapa(q, 8, 11, 7, 0, gasto=.8); t.trazo_dentro(q, 14); D['t'], M['t'] = t, m > .5; return D, M


# ---------------------------------------------------------------------------- arco y carcaj
def arco():
    """Pala con sus alas («a»); la de abajo es su reflejo. Siete píxeles del dibujo son uno de la hoja ampliada (310 px de ancho, 1640 de alto)."""
    K = 1.62; d = Hierro(520, 1330, 91); f = lambda T: [(x * K, y * K) for x, y in T]
    L = np.array(curva([(80, 8), (48, 70), (32, 140), (44, 200), (74, 260), (106, 318), (160, 400), (192, 474), (208, 560), (206, 660), (198, 760), (192, 822)])); u = np.array(L); w = np.interp(u[:, 1], [8, 60, 100, 180, 260, 320, 400, 480, 560, 700, 822], [1.5, 11, 13, 11, 11, 13, 17, 20, 21, 21, 21])
    N = np.stack([-np.gradient(u[:, 1]), np.gradient(u[:, 0])], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); pala = lambda a, b: d.poli(f(np.concatenate([(u + N * w[:, None])[(u[:, 1] >= a) & (u[:, 1] <= b)], (u - N * w[:, None])[(u[:, 1] >= a) & (u[:, 1] <= b)][::-1]]).tolist()))
    m = pala(0, 830); d.placa(m, 0, 16, 14, 'cuero', np.array([.40, .33, .29]) * (.8 + .4 * ndi.gaussian_filter1d(d.g.random((1330, 520)), 40, axis=0)[..., None] * 1.0)); q = pala(0, 262); d.placa(q, 3, 16, 14, 'plata', np.array([.40, .41, .43]) * (d.base / d.base.mean()))
    q = pala(258, 312); d.placa(q, 5, 14, 11, 'tela', NOCHE * np.array([1.2, 1.7, 3.4]) * np.ones((1330, 520, 1))); [d.trazo(f([(60, y), (120, y - 22)]), 1.4, 2, q, NOCHE, 'tela', .4) for y in range(262, 330, 9)]
    for a, b in ((246, 262), (306, 322), (724, 742)): q = pala(a, b); q = ndi.grey_dilation(q, size=(3, 13)); d.dorada(q, 9, 9, 8, 0); m = np.maximum(m, q)
    q = pala(52, 176) * (d.C < 1e9); g = d.poli(f(curva([(30, 176), (18, 140), (26, 92), (48, 60)], [(48, 60), (72, 74), (52, 96)], [(52, 96), (50, 130), (34, 176)]))); d.dorada(g, 8, 11, 9, 4); m = np.maximum(m, g); [d.voluta(*f([(x, y)])[0], a, 60, g_, 4, 4, donde=g) for x, y, a, g_ in ((34, 150, -80, 300), (40, 110, -70, -300), (50, 84, -30, 300))]
    q = pala(640, 726); d.placa(q, 6, 14, 10, 'cuero', np.array([.34, .28, .24]) * np.ones((1330, 520, 1))); cenefa(d, f([(204, 650), (202, 716)]), 3, 20, 4, q); g = d.poli(f(curva([(182, 514), (206, 560), (214, 620), (220, 690)], [(220, 690), (194, 664), (174, 634)], [(174, 634), (188, 600), (192, 560), (182, 514)]))); d.placa(g, 8, 9, 7, 'tela', NOCHE * np.array([1.2, 1.7, 3.4]) * np.ones((1330, 520, 1))); d.ribete(g, 6, 5); m = np.maximum(m, g)
    A = np.zeros_like(m)                           # ala: plumas de la punta a la raíz
    for i, (a, b, c, w_) in enumerate((((262, 700), (222, 580), (226, 452), 10), ((268, 706), (240, 590), (246, 506), 10), ((274, 710), (254, 610), (262, 548), 10), ((280, 714), (266, 640), (274, 590), 10), ((288, 720), (278, 666), (280, 626), 9), ((296, 728), (222, 690), (196, 622), 10), ((290, 726), (240, 650), (208, 566), 10))): A = np.maximum(A, d.pluma(curva(f([a, b, c])), w_ * K, 14 + 2.4 * i, None, 1, .9))
    q = d.poli(f(curva([(174, 640), (216, 676), (256, 712), (300, 730)], [(300, 730), (284, 694), (280, 650)], [(280, 650), (262, 640), (240, 600), (222, 610)], [(222, 610), (222, 650), (204, 650), (174, 640)]))); d.dorada(q, 30, 10, 8, 6); A = np.maximum(A, q)
    for P in ([(222, 624), (240, 668), (284, 712)], [(236, 614), (252, 656), (288, 704)], [(250, 622), (264, 656), (286, 690)]): d.filete(f(curva(P)), [3, 6, 2], A)
    d.cabujon(*f([(268, 640)])[0], 13 * K * .8, 24 * K * .8, azul(d), 8, 36); m = np.maximum(np.maximum(m, A), (d.gema > .5) * 1.0); m = ndi.binary_closing(np.pad(m > .5, 9), iterations=2)[9:-9, 9:-9]; o = m & ~(d.al); d.oro[o] = 1; d.col[o] = ORO * .5
    s = np.asarray(m) > .5; e = dentro(s * 1.0); d.h = np.where(s, 2 + np.clip(d.h - np.percentile(d.h[s], 3), 0, None) * np.sqrt(np.clip(e / 9, 0, 1)) + 13 * np.sqrt(np.clip(e / 30, 0, 1)), 0); d.al |= s; return dict(a=d), dict(a=s)


def carcaj():
    """Vaina de cuero con herrajes de oro («v») y emplumado de las flechas («p»)."""
    K = 1.0; d = Hierro(400, 1360, 92); f = lambda T: [((x - 372) * 1.16 + 14, (y - 436) * 1.14 + 6) for x, y in T]
    m = d.poli(f(curva([(374, 440), (440, 470), (520, 530), (600, 560), (686, 566)], [(686, 566), (664, 800), (650, 1100), (640, 1604)], [(640, 1604), (560, 1590), (470, 1540), (404, 1484)], [(404, 1484), (410, 1300), (404, 900), (374, 440)]))); d.cuero_(m, 0, 14, 8, 1.25, 0, 0)
    def herraje(P, oro=.26): q = d.poli(f(P)) * m; d.placa(q, 7, 7, 4, 'cuero', np.array([.24, .19, .15]) * np.ones((1360, 400, 1))); d.ribete(q, 13, 7); return q * (dentro(q) > 11)
    a = herraje(curva([(360, 430), (440, 470), (520, 530), (600, 560), (700, 566)], [(700, 566), (640, 640), (580, 740), (500, 790), (380, 800)], [(380, 800), (380, 620)], [(380, 620), (460, 640), (510, 690)], [(510, 690), (560, 620), (600, 580)], [(600, 580), (500, 540), (370, 460)])[:0] or curva([(360, 430), (440, 470), (520, 530), (600, 560), (700, 566)], [(700, 566), (690, 716)], [(690, 716), (600, 740), (540, 760), (480, 720), (370, 620)]))
    b = herraje(curva([(370, 1364), (480, 1430), (560, 1462), (660, 1474)], [(660, 1474), (660, 1620)], [(660, 1620), (560, 1596), (470, 1546), (380, 1480)]))
    rama(d, f([(396, 600), (420, 540), (500, 610), (600, 660), (660, 600)]), 6, 26, 6, a, 1); rama(d, f([(560, 720), (600, 700), (670, 690)]), 2, 20, 5, a, -1)
    cenefa(d, f([(420, 1440), (500, 1500), (560, 1530), (632, 1548)]), 5, 38, 6, b); q0 = m * (1 - (a > 0)) * (1 - (b > 0))
    d.banda(f([(380, 800), (480, 860), (560, 930), (680, 960)]), 34, 1.6, None, nivel=6)
    for P, w in ((curva([(690, 716), (600, 740), (500, 800), (424, 800)]), 7), (curva([(424, 800), (460, 900), (560, 960), (610, 920)]), 5), (curva([(560, 760), (610, 830), (600, 900), (540, 960), (460, 960), (440, 1040), (500, 1130), (520, 1200), (500, 1290), (460, 1330)]), 6), (curva([(540, 960), (610, 960), (620, 1040), (560, 1130), (540, 1200), (560, 1290), (600, 1330)]), 6), (curva([(530, 1000), (532, 1100), (528, 1220)]), 4)): d.trazo(f(P), w, 5, m * (1 - (b > 0)))
    for x, y, an, l, g, w in ((470, 830, -60, 150, 330, 6), (540, 850, -40, 150, -330, 6), (580, 850, 120, 130, 320, 5), (490, 990, 10, 120, 330, 6), (570, 990, 170, 120, -330, 6), (470, 1310, -120, 110, -320, 6), (590, 1310, -60, 110, 320, 6), (540, 1400, -100, 110, 300, 4), (520, 1150, -60, 80, 300, 4), (500, 900, 60, 120, -300, 5)): d.voluta(*f([(x, y)])[0], an, l, g, w, 5, donde=q0)
    d.ribete(m, 11, 5, donde=((dentro(m) < 12) & ((d.F < 200) | (d.F > 1140))) * 1.0); D, M = dict(v=d), dict(v=m > .5)
    p = Hierro(160, 330, 93); q = p.poli([(78, 70), (6, 4), (14, 210), (78, 300), (82, 300), (146, 210), (154, 4), (82, 70)]); c = np.where((p.F - np.abs(p.C - 80) * -.9 < 150)[..., None], GRANA * 1.25, CREMA * 1.05); p.placa(q, 0, 6, 2, 'tela', c)
    for s in (1, -1): [p.trazo([(80 + s * 4, y + 60), (80 + s * 76, y - 6)], 1.0, 1.5, q, PARDO * .6, 'tela', 0) for y in range(20, 300, 12)]
    p.trazo([(80, 40), (80, 326)], 4, 5, None, PARDO * 1.2, 'cuero'); q = np.maximum(q, p.poli([(75, 40), (85, 40), (85, 326), (75, 326)])); D['p'], M['p'] = p, q > .5; return D, M


TODAS = dict(peto=peto, hombrera=hombrera, brazal=brazal, cinturon=cinturon, falda=falda, muslera=muslera, bota=bota, arco=arco, carcaj=carcaj, gola=gola)

if __name__ == '__main__':                         # python laminas_halcon.py pieza carpeta: vista previa de los dibujos
    import sys
    from dibujo import ver
    for n in sys.argv[1].split(','):
        D, M = TODAS[n]()
        for k, d in D.items(): d.al = d.al & M[k]; ver(d, f'{sys.argv[2]}/{n}_{k}.png')
