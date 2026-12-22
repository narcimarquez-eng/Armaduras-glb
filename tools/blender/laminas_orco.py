"""Los dibujos del conjunto de orco (★ Campeón de Hierro): acero gastado, oro labrado, cota de malla, cuero, lino crudo y gemas.

Siguen la hoja de diseño referencias/orco/cuerpo.webp. Las coordenadas «de hoja» son píxeles de esa hoja ampliada (figura de 1767
píxeles de alto, eje del frente en x = 485); un píxel son unos 1,04 mm.
"""
import numpy as np
from scipy import ndimage as ndi

from calco import Calco
from dibujo import ORO, Dibujo, dentro
from hoja_placas import suave
from laminas_arquero import ambos, canto, curva, simetrica

LINO, GRANA, AZUL, CARBON, PARDO = (np.array(c) for c in ((.27, .235, .180), (.110, .010, .011), (.030, .060, .20), (.040, .043, .052), (.23, .115, .060)))
HIERRO = np.array([.40, .41, .43])


class Hierro(Calco):
    """Dibujo cuya chapa base es acero gastado."""

    def __init__(s, an, al, semilla=1):
        super().__init__(an, al, semilla); g = s.g; b = lambda k, kx=1: ndi.zoom(g.random((al // k + 3, an // (k * kx) + 3)), (k, k * kx), order=1)[:al, :an]
        s.base = HIERRO * (.74 + .26 * b(70) + .20 * b(22) + .10 * b(5, 5) + .07 * g.random((al, an)))[..., None]; s.col = s.base.copy()

    def oscura(s, m, k=.6): s.col = np.where((m > .5)[..., None] & (s.oro < .5)[..., None], s.col * k, s.col)

    def chapa(s, m, nivel=0.0, bisel=9, caida=5, rib=0, alto=5, donde=None, gasto=.35):
        """Plancha con el canto pulido por el uso y, si se pide, ribete de oro."""
        s.placa(m, nivel, bisel, caida); d = dentro(m) - rib; s.col *= (1 + gasto * suave(9, 1, d) * (d > 0) * (m > .5))[..., None]
        if rib: s.ribete(m, rib, alto, donde); s.trazo_dentro(m, rib + 7, donde)

    def trazo_dentro(s, m, a, donde=None):
        """Línea grabada paralela al borde."""
        d = dentro(m); z = (d > 0) * (1 if donde is None else donde); k = suave(1.8, .6, np.abs(d - a)) * z; s.col *= (1 - .55 * k)[..., None]; s.h -= 1.5 * k

    def dorada(s, m, nivel=0.0, bisel=9, caida=5, rib=0, tono=.92):
        s.placa(m, nivel, bisel, caida, 'oro', ORO * tono)
        if rib: s.ribete(m, rib, 4)

    def grabar(s, P, w=1.7, donde=None, oro=False): s.trazo(P, w, -2.2, donde, ORO * .30 if oro else HIERRO * .30, 'oro' if oro else None, 0)
    def filete(s, P, w=4.5, donde=None, alto=4.0): s.trazo(P, w, alto, donde)

    def arista(s, x, alto=8, ancho=60, donde=None): s.h += alto * np.clip(1 - np.abs(s.C - x) / ancho, 0, 1) * (1 if donde is None else donde > .5)

    def labrado(s, m, borde=9):
        """Fondo hundido y oscuro dentro de una banda de oro, listo para llevar roleos."""
        d = dentro(m); k = suave(borde - 1, borde + 1.5, d) * (m > .5); s.col = s.col * (1 - k)[..., None] + ORO * .30 * k[..., None]; s.h -= 3.5 * k

    def roleos(s, P, n, r=16, w=3.0, donde=None):
        """Cadena de volutas alternas a lo largo de una línea."""
        P = np.asarray(P, float); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); e = lambda u: np.array([np.interp(u * L[-1], L, P[:, k]) for k in (0, 1)])
        for i in range(n):
            a, b = e(i / n), e((i + 1) / n); v = b - a; g = np.degrees(np.arctan2(v[1], v[0])); q = 1 if i % 2 else -1; nrm = np.array([-v[1], v[0]]) / max(np.hypot(*v), 1e-6)
            p = a + nrm * q * r * .55; s.voluta(p[0], p[1], g - q * 15, np.hypot(*v) * 1.55, -q * 330, w, 3, donde=donde)

    def cabujon(s, x, y, rx, ry, col, marco=7, nivel=None):
        """Piedra redonda pulida con su engaste."""
        e = np.hypot((s.C - x) / rx, (s.F - y) / ry); f = np.hypot((s.C - x) / (rx + marco), (s.F - y) / (ry + marco)); m = np.clip((1 - f) * min(rx, ry) + .5, 0, 1)
        n = (s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))] if nivel is None else nivel) + 3; s.dorada(m, n, marco, 4); q = np.clip((1 - e) * min(rx, ry) + .5, 0, 1); b = q > .5
        luz = .75 + .55 * np.exp(-(((s.C - x) / rx + .35)**2 + ((s.F - y) / ry + .38)**2) / .10); s._capa(q, np.asarray(col) * luz[..., None], gema=1.0); s.h += np.where(b, .55 * min(rx, ry) * np.sqrt(np.clip(1 - e * e, 0, 1)), 0); s._entintar(np.where(b, dentro(q) - .5, 0), 1.6, .7)

    def pluma(s, P, w, nivel, fuera=None, lado=1, tono=.92):
        """Pluma de oro: hoja que sigue la línea P (de la raíz a la punta) con su raquis y sus barbas."""
        P = np.asarray(P, float); u = np.linspace(0, 1, len(P)); W = w * np.sin(np.pi * np.clip(.16 + .84 * u, 0, 1))**.65 * 1.3 + .5; N = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
        f = s.poli(np.concatenate([P + N * W[:, None], (P - N * W[:, None])[::-1]]).tolist())
        if fuera is not None: f = f * (1 - fuera)
        s.dorada(f, nivel, max(w * .7, 4), 6, 0, tono); s.trazo(P[1:-2], np.linspace(max(w * .22, 1.2), .7, len(P) - 3), 2.5, f)
        for k in range(2, 11): j = int(k / 12 * len(P)); s.trazo([P[j], P[j] + (P[min(j + 5, len(P) - 1)] - P[j]) * .9 + N[j] * W[j] * .9 * lado], [1.2, .5], -1.6, f, ORO * .35, 'oro', 0)
        return f

    def cota(s, m, paso=17, nivel=0.0):
        """Cota de malla: filas de anillas que se pisan."""
        g = s.g; alt = np.zeros_like(s.C); ky = .56; r0, ga = .60 * paso, .135 * paso
        for p in (0, 1):                           # cada anilla pasa por dentro de las de la fila siguiente
            v = s.F / (paso * ky) + p; f = 2 * np.round(v / 2) - p; dy = s.F - f * paso * ky; u = s.C / paso - .5 * p; dx = (u - np.round(u)) * paso
            d = np.hypot(dx, dy * 1.12) - r0 * .82; a = np.sqrt(np.clip(1 - (d / ga)**2, 0, 1)); sube = .80 + .20 * np.sin(2 * np.arctan2(dy, dx) + np.pi * p); alt = np.maximum(alt, a * sube)
        s.placa(m, nivel, 3, 2, 'malla', (.012 + .30 * alt**1.8)[..., None] * np.array([.95, .97, 1.0])); s.h += np.where(m > .5, 4.0 * alt, 0)

    def moldura(s, m, w=20, donde=None, alto=6):
        """Ribete ancho; w puede cambiar de un sitio a otro."""
        Dibujo.ribete(s, m, w, alto, donde) if np.ndim(w) else s.ribete(m, w, alto, donde); d = dentro(m) - w; z = (d > 0) * (1 if donde is None else donde); s._entintar(np.where(z > .5, d, 0), 3, .5)


def alas(d, cx, cy, plumas, K=1.0, nivel=20, fuera=None):
    """Alas simétricas: plumas = [(raíz, codo, punta, ancho)] en (dx, dy) hacia un lado; la última queda encima."""
    m = np.zeros((d.AL, d.AN))
    for q in (1, -1):
        for i, (a, b, c, w) in enumerate(plumas): m = np.maximum(m, d.pluma([(cx + q * x * K, cy + y * K) for x, y in curva([a, b, c])], w * K, nivel + 2.2 * i, fuera, q))
    return m


def remate(d, cx, cy, K, tono=.95, nivel=30):
    """Cuerpo central de los emblemas: corona de hojas arriba y colgante abajo."""
    m = d.poli([(cx + x * K, cy + y * K) for x, y in simetrica(0, [(0, -58), (9, -46), (20, -48)], [(20, -48), (24, -34), (34, -30), (30, -14)], [(30, -14), (24, -4), (26, 12), (17, 26)], [(17, 26), (19, 38), (9, 48), (0, 64)])]); d.dorada(m, nivel, 10 * K**.5, 9, 0, tono); d.ribete(m, 5 * K**.5, 3)
    for q in (1, -1):
        d.voluta(cx + q * 8 * K, cy - 22 * K, -90 + q * 30, 34 * K, q * 320, 3.2 * K, 4, donde=m); d.voluta(cx + q * 5 * K, cy + 24 * K, 90 - q * 30, 30 * K, -q * 300, 2.8 * K, 4, donde=m)
    d.remache(cx, cy - 40 * K, 5 * K); d.remache(cx, cy + 46 * K, 4 * K); return m


def peto():
    """Delante («f») y detrás («b»). Columnas: 4,9 px por grado; filas: 0,5 mm."""
    X0 = 480; yy = lambda v: (v - 384) * 2.08; xx = lambda x: np.sign(x) * (1.90 * abs(x) + .0015 * x * x); p = lambda T: [(xx(x), yy(y)) for x, y in T]; D, M = {}, {}
    def base(d): m = d.poli([(4, 0), (956, 0), (956, 1008), (4, 1008)]); d.cota(m); return m
    par = lambda d, P, w, a, z=None: [d.trazo(q, w, a, z) for q in ambos(X0, curva(p(P)))]; gra = lambda d, P, z=None, w=1.7: [d.grabar(q, w, z) for q in ambos(X0, curva(p(P)))]
    d = Hierro(960, 1010, 31); m = base(d)
    v = d.poli(simetrica(X0, p([(0, 600), (124, 600)]), curva(p([(124, 690), (110, 730), (98, 775), (96, 870)])), p([(96, 870), (0, 870)]))); d.chapa(v, 8, 9, 5, 15)                       # vientre
    par(d, [(106, 690), (88, 735), (76, 775), (72, 870)], 4, 3.5, v); gra(d, [(40, 770), (46, 800), (44, 870)], v); d.arista(X0, 9, 80, v)
    q = d.poli(simetrica(X0, p([(0, 600), (116, 600), (112, 690)]), curva(p([(112, 690), (100, 722), (84, 748), (64, 737), (47, 722), (24, 736), (0, 762)])))); d.chapa(q, 17, 12, 7, 15); d.arista(X0, 12, 95, q); gra(d, [(60, 640), (58, 690), (50, 712)], q)
    t = d.poli(simetrica(X0, p([(0, 370), (205, 370)]), curva(p([(205, 370), (190, 450), (189, 530), (206, 610), (209, 722)])), curva(p([(208, 722), (178, 716), (140, 690), (98, 658), (54, 641), (28, 662), (0, 694)])))); d.chapa(t, 30, 14, 9); d.moldura(t, 24); d.trazo_dentro(t, 34); gra(d, [(150, 640), (168, 668), (176, 700)], t); gra(d, [(60, 620), (66, 634), (62, 645)], t)
    k = d.poli(simetrica(X0, p([(0, 384), (182, 384)]), curva(p([(182, 384), (173, 450), (173, 520), (184, 572)])), curva(p([(184, 572), (178, 598), (160, 612), (110, 626), (62, 618), (26, 600), (0, 590)])))); n0 = 30 + 13 * np.exp(-((np.abs(d.C - X0) - 200) / 150.)**2 - ((d.F - yy(520)) / 170.)**2); d.placa(k, n0 + 10, 46, 13)          # pectorales con su bisel ancho
    b = suave(50, 40, dentro(k)) * suave(yy(500), yy(570), d.F) * (k > .5); d.col *= (1 - .26 * b)[..., None]; d._entintar(np.where((k > .5) & (d.F > yy(565)), np.abs(dentro(k) - 50) + .6, 0), 2.2, .6)
    gra(d, [(100, 505), (128, 540), (142, 570)], k, 2); gra(d, [(150, 400), (172, 470), (180, 560)], k)
    e = remate(d, X0, yy(528), 2.05, nivel=74)
    P = [((8 + 2 * i, 62 - 7.5 * i), (17 + 8 * i, 97 - 12.9 * i), (22 + 14 * i, 122 - 18.6 * i), 7.6 + .45 * i) for i in range(8)]
    z = d.poli([(X0 + x * 1, yy(528) + y) for x, y in simetrica(0, [(0, 60), (30, 74)], [(30, 74), (24, 150), (0, 236)])]) * (1 - e); d.dorada(z, 60, 10, 8, 5); d.trazo([(X0, yy(590)), (X0, yy(634))], [6, 1.5], 5, z)
    alas(d, X0, yy(492), P, 2.0, 52, e); d.joya(X0, yy(530), 22, 46, 8); D['f'], M['f'] = d, m > .5
    d = Hierro(960, 1010, 32); m = base(d)                                                                                                                                    # espalda
    v = d.poli(simetrica(X0, p([(0, 600), (116, 600)]), curva(p([(116, 700), (98, 735), (84, 770), (80, 870)])), p([(80, 870), (0, 870)]))); d.chapa(v, 8, 9, 5, 14); par(d, [(92, 700), (76, 740), (66, 780), (62, 870)], 3.4, 3, v); d.arista(X0, 8, 80, v)
    for i, y in enumerate((772, 716)): q = d.poli(simetrica(X0, p([(0, 600), (82 - 4 * i, 600)]), p([(82 - 4 * i, y + 28), (0, y)]))); d.chapa(q, 12 + 7 * i, 10, 6, 0, gasto=.6); d.arista(X0, 9, 80, q)
    t = d.poli(simetrica(X0, p([(0, 370), (205, 370)]), curva(p([(205, 370), (190, 450), (189, 540), (206, 620), (209, 728)])), curva(p([(208, 728), (170, 722), (110, 690), (56, 658), (0, 646)])))); n0 = 30 + 20 * np.exp(-((np.abs(d.C - X0) - 190) / 120.)**2 - ((d.F - yy(500)) / 150.)**2); d.placa(t, n0, 18, 11); d.moldura(t, 24)
    gra(d, [(0, 400), (0, 560)], t); gra(d, [(100, 470), (130, 540), (140, 600)], t); par(d, [(158, 590), (128, 630), (118, 668)], 4, 3.5, t); gra(d, [(150, 590), (122, 624), (110, 660)], t)
    c = d.poli(simetrica(X0, curva(p([(0, 566), (22, 612), (60, 650), (118, 688)])), curva(p([(118, 688), (60, 660), (0, 650)])))) * t; d.dorada(c, 48, 9, 5, 9); d.labrado(c, 12)
    for s in (1, -1): d.voluta(X0 + s * 6, yy(646), -90 + s * 14, 96, s * 300, 4.5, 4, donde=c); d.voluta(X0 + s * 40, yy(650), -50 if s > 0 else 230, 80, s * 280, 4, 4, donde=c); d.voluta(X0 + s * 100, yy(664), -20 if s > 0 else 200, 60, s * 260, 3, 3, donde=c)
    d.trazo([(X0, yy(580)), (X0, yy(644))], [2, 5], 5, c); D['b'], M['b'] = d, m > .5; return D, M


def gola():
    """Cuello de acero grabado, abierto en pico, y hombros de chapa lisa (550 = delante; los bordes se juntan detrás)."""
    d = Hierro(1100, 460, 33); m = d.poli([(0, 4), (420, 4), *curva([(420, 4), (490, 30), (550, 74)]), *curva([(550, 74), (610, 30), (680, 4)]), (1100, 4), (1100, 456), (0, 456)]); d.placa(m, 0, 8, 4)
    P = curva([(-10, 222), (170, 214), (330, 230), (450, 270), (550, 330)], [(550, 330), (650, 270), (770, 230), (930, 214), (1110, 222)]); q = d.poli([(-10, -10), (1110, -10)] + P[::-1]) * m; d.chapa(q, 10, 9, 5); d.ribete(m, 14, 5, donde=d.F < 200); d.filete(P, 9, m, 7); d.trazo_dentro(q, 24); d.trazo([(-10, 446), (1110, 446)], 9, 6, m); d.arista(550, 10, 60, q)
    for s in (1, -1):                              # roleos grabados del cuello
        for x, y, a, l, g in ((34, 200, -70, 150, 300), (120, 160, 60, 130, -320), (190, 110, 20, 130, 300), (300, 150, -10, 150, -300), (420, 110, 30, 140, 300)): t = np.linspace(0, 1, 60); w = np.radians(a + g * (.25 * t + .75 * t**2.6)); Q = np.stack([550 + s * (x + np.cumsum(np.cos(w)) * l / 60), y + np.cumsum(np.sin(w)) * l / 60], 1); d.grabar(Q, np.linspace(2.6, 1.0, 60), q)
    return dict(g=d), dict(g=m > .5)


CARMIN, ZAFIRO = np.array([.62, .03, .04]), np.array([.10, .28, .80])


def hombrera():
    """Cúpula («a»), guarda del cuello («c»), tres láminas («l») y roseta («o»)."""
    X = 310; d = Hierro(620, 560, 34)
    m = d.poli(simetrica(X, [(0, 4), (304, 4)], [(304, 4), (306, 280), (302, 500)], curva([(302, 500), (274, 532), (240, 520), (216, 462)]), curva([(216, 462), (204, 500), (184, 532)]), curva([(184, 532), (96, 546), (0, 552)]))); d.chapa(m, 0, 14, 8); z = suave(330, 480, d.F); d.moldura(m, 12 + 20 * z, None, 9); d.trazo_dentro(m, 44, (d.F > 440) * 1.0); d.h += 9 * suave(44, 4, dentro(m)) * z * (m > .5)
    for s in (1, -1):                              # roleos junto al reborde
        P = d.voluta(X + s * 196, 440, 90 + s * 100, 130, s * 330, 5, donde=m); d.hojas(P, .35, -s, 34, 3.5, m); d.voluta(X + s * 190, 470, 90 + s * 70, 90, -s * 300, 4, donde=m)
        c = np.hypot(d.C - X - s * 262, d.F - 420); [d.grabar([(X + s * 262 + r * np.cos(t), 420 + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 50)], 1.7, m) for r in (34, 26)]; [d.voluta(X + s * 262, 420, a, 34, 300, 2.2, 2, donde=m) for a in range(0, 360, 90)]
    e = remate(d, X, 292, 1.95, nivel=34); alas(d, X, 268, [((12, 28), (34, 40), (44, 60), 9), ((12, 20), (44, 34), (64, 50), 10), ((12, 12), (54, 24), (84, 36), 10), ((12, 4), (60, 12), (101, 18), 11), ((12, -6), (62, -2), (110, -4), 11), ((12, -14), (58, -18), (112, -26), 12)], 1.72, 14, e); d.cabujon(X, 268, 15, 21, CARMIN, 7)
    c = Hierro(760, 170, 35); q = c.poli(simetrica(380, curva([(0, 8), (120, 22), (240, 62), (330, 116), (366, 158)]), [(366, 160), (0, 164)])); c.dorada(q, 0, 14, 7); c.ribete(q, 17, 6); c.trazo_dentro(q, 30); c.trazo([(20, 146), (740, 146)], 7, 5, q)
    l = Hierro(420, 420, 36); M = np.zeros((l.AL, l.AN))
    for i, (a, b, w) in enumerate(((246, 402, 176), (132, 284, 182), (6, 166, 186))):
        q = l.poli(simetrica(210, [(0, a), (w, a)], [(w - 4, b - 34), (w - 14, b - 20)], curva([(w - 14, b - 20), (90, b - 16), (0, b)]))); l.chapa(q, 11.0 * i, 10, 6, 12); l.arista(210, 8, 46, q); [l.remache(210 + s * (w - 32), b - 62, 6) for s in (1, -1)]; M = np.maximum(M, q)
    o = Hierro(240, 240, 37); r = np.hypot(o.C - 120, o.F - 120); f = lambda R: np.clip(R - r + .5, 0, 1); q = f(116); o.dorada(q, 0, 12, 8); o.ribete(q, 15, 6); k = f(94); o.placa(k, -2, 6, 3, 'oro', ORO * .34)
    for i in range(8): t = np.radians(45 * i); o.voluta(120 + 34 * np.cos(t), 120 + 34 * np.sin(t), 45 * i + 20, 74, 300, 4.5, 5, donde=k)
    for i in range(8): t = np.radians(45 * i + 22); o.pluma([(120 + u * np.cos(t), 120 + u * np.sin(t)) for u in np.linspace(14, 58, 8)], 9, 6)
    o.dorada(f(22), 16, 16, 9); o.ribete(f(22), 5, 3); return dict(a=d, c=c, l=l, o=o), dict(a=m > .5, c=c.al, l=M > .5, o=q > .5)


def flor(d, x, y, K, donde, nivel=16):
    """Loto de llamas con su piedra roja."""
    for i, (g, l, w) in enumerate(((84, 34, 7), (62, 44, 8), (40, 52, 9), (20, 60, 9), (0, 68, 11))):
        for q in ((1, -1) if g else (1,)):
            t = np.linspace(0, 1, 14); a = np.radians(-90 + q * (g + 22 * np.sin(np.pi * t) * (g > 0))); r = 10 + l * t; d.pluma(np.stack([x + K * r * np.cos(a), y + 8 * K + K * r * np.sin(a)], 1), w * K * .8, nivel + 2 * i, None, q)
    d.cabujon(x, y, 13 * K * .8, 17 * K * .8, CARMIN, 6)


def brazal():
    """Placa de fuera («p»), manga de acero con correas («g») y dorso de la mano («n»)."""
    X = 200; d = Hierro(400, 760, 38); K = 2.45; h = lambda T: [(x * K, 6 + (y - 700) * K) for x, y in T]
    m = d.poli(simetrica(X, h([(0, 700), (30, 724), (62, 768)]), curva(h([(62, 768), (74, 806), (70, 840), (56, 880), (50, 930), (52, 972)])), h([(52, 972), (46, 984), (0, 1000)]))); d.chapa(m, 0, 12, 7); d.moldura(m, 17 + 22 * suave(420, 170, d.F), None, 8); d.arista(X, 9, 54, m)
    y = lambda v: 6 + (v - 700) * K; flor(d, X, y(812), 2.0, m)
    for s in (1, -1):
        P = [(X + s * x * K, y(v)) for x, v in curva([(4, 838), (22, 848), (36, 830), (48, 806)])]; d.filete(P, np.linspace(6, 1.5, len(P)), m); P = [(X + s * x * K, y(v)) for x, v in curva([(4, 846), (16, 868), (20, 900), (6, 940)])]; d.filete(P, np.linspace(6, 1.5, len(P)), m); d.voluta(X + s * 22 * K, y(862), 90 - s * 60, 90, -s * 300, 4, donde=m)
        d.grabar([(X + s * x * K, y(v)) for x, v in curva([(48, 850), (36, 890), (34, 930), (38, 975)])], 1.8, m)
    d.trazo([(X, y(842)), (X, y(925))], [7, 1.5], 5, m)
    g = Hierro(1100, 560, 39); q = g.poli([(0, 26), (550, 4), (1100, 26), (1100, 530), (550, 552), (0, 530)]); g.chapa(q, 0, 8, 4, 16)
    for v in (150, 390): g.banda([(-10, v), (300, v + 6), (550, v + 8), (800, v + 6), (1110, v)], 62, 1.5, .12, remaches=0); g.banda([(800, v + 6), (1110, v)], 62, 1.5, .55)
    for s in (1, -1): g.filete([(550 + s * x, v) for x, v in curva([(330, 26), (360, 200), (330, 380), (350, 540)])], 5, q)
    n = Hierro(560, 380, 40); M = np.zeros((n.AL, n.AN))                                                                                          # puño, dorso y nudillos
    w = n.poli(simetrica(280, [(0, 90), (176, 90)], [(176, 90), (184, 250), (176, 300)], [(176, 300), (0, 306)])); n.chapa(w, 0, 12, 6); n.arista(280, 6, 90, w); M = np.maximum(M, w); [n.grabar([(280 + s * 62, 120), (280 + s * 76, 230)], 1.8, w) for s in (1, -1)]
    for i, (a, b, e) in enumerate(((70, 184, 178), (6, 112, 176))): q = n.poli(simetrica(280, [(0, a), (e, a)], [(e + 6, b - 30), (0, b)])); n.chapa(q, 8 + 8 * i, 10, 6, 15); n.arista(280, 8, 60, q); M = np.maximum(M, q)
    for i in range(4): c = 280 + (i - 1.5) * 86; e = np.hypot((n.C - c) / 41, (n.F - 312) / 46); q = np.clip((1 - e) * 40 + .5, 0, 1); n.chapa(q, 6, 26, 16, 0, gasto=.8); n.h += 14 * np.sqrt(np.clip(1 - e * e, 0, 1)); M = np.maximum(M, q)
    return dict(p=d, g=g, n=n), dict(p=m > .5, g=g.al.copy(), n=M > .5)



def cinturon():
    """Cinto de cuero («f» delante, «b» detrás), hebilla del león («m»), correa en pico («v») y guardarriñones («z»)."""
    from laminas_leon import leon_peto
    D, M = {}, {}
    for k in 'fb':
        d = Hierro(1280, 240, 41); m = d.poli([(0, 40), (640, 34), (1280, 40), (1280, 206), (640, 210), (0, 206)]); d.cuero_(m, 0, 9, 6, 1.55, 24, 13); xs = (300, 520) if k == 'f' else (0, 210, 420, 600)
        for x in xs:
            for s in ((1, -1) if x else (1,)):
                c = 640 + s * x; r = d.poli([(c + u * 46, 122 + v * 46) for u, v in [(np.cos(t) * (1.0 if i % 2 == 0 else .62), np.sin(t) * (1.0 if i % 2 == 0 else .62)) for i, t in enumerate(np.linspace(0, 2 * np.pi, 9)[:-1])]]); d.dorada(r, 12, 8, 6, 5); d.cabujon(c, 122, 15, 15, ZAFIRO, 6)
        D[k], M[k] = d, m > .5
    d = Hierro(480, 480, 42); r = np.hypot(d.C - 240, d.F - 240); f = lambda R: np.clip(R - r + .5, 0, 1); m = f(232); d.dorada(m, 0, 20, 14); d.ribete(m, 15, 7); k = f(208); d.placa(k, 4, 7, 4, 'oro', ORO * .40)
    for i in range(26):                            # corona de laurel
        t = np.radians(90 + (i // 2 + .5) * 13.2 * (1 if i % 2 else -1)); g = (1 if i % 2 else -1) * .55; a = np.array([240 + 186 * np.cos(t), 240 + 186 * np.sin(t)]); v = np.array([-np.sin(t), np.cos(t)]) * np.sign(g); d.pluma([a + v * u + np.array([np.cos(t), np.sin(t)]) * .004 * u * u for u in np.linspace(-6, 34, 8)], 9, 8, None, 1)
    d.ribete(f(166), 9, 6); d.placa(f(157), 6, 40, 4, 'oro', ORO * .5); d.h += 26 * np.sqrt(np.clip(1 - (r / 236)**2, 0, 1)) * (m > .5); p, q, ox, oy = leon_peto(); d.estampa(p, q, ox, oy, 240, 246, 1.42, realce=1.5, nivel=30); d.oro[(d.al) & (r < 157)] = 1; d.gema[:] = 0; D['m'], M['m'] = d, m > .5
    d = Hierro(560, 300, 43); P = [(16, 28), (280, 214), (544, 28)]; m = d.poli([(4, 4), (280, 172), (556, 4), (556, 96), (280, 290), (4, 96)]); d.cuero_(m, 0, 9, 6, 1.45, 0, 11)
    for s in (1, -1):
        for u in (.25, .5, .75): x, y = 280 + s * 268 * (1 - u), 50 + 178 * u; d.voluta(x, y, 90 - s * 60, 46, -s * 320, 3.6, 4, donde=m); d.voluta(x, y, -90 - s * 60, 40, -s * 300, 3.2, 4, donde=m)
    q = d.poli([(280, 188), (302, 232), (280, 276), (258, 232)]); d.dorada(q, 8, 9, 5, 4); D['v'], M['v'] = d, m > .5
    d = Hierro(520, 420, 44); M0 = np.zeros((d.AL, d.AN))
    for i, (a, b) in enumerate(((160, 392), (6, 240))):
        q = d.poli(simetrica(260, [(0, a), (242, a)], [(242, a), (240, b - 104), (226, b - 92)], [(226, b - 92), (0, b)])); d.chapa(q, 12 * i, 11, 7, 16); d.arista(260, 14, 90, q); M0 = np.maximum(M0, q)
        q = q * (dentro(q) > 18)
        for s in (1, -1): d.voluta(260 + s * 170, b - 128, 90 + s * 150, 120, s * 320, 4.6, donde=q); d.voluta(260 + s * 176, b - 116, 90 + s * 60, 90, -s * 320, 4, donde=q)
    D['z'], M['z'] = d, M0 > .5; return D, M


def orla(d, m):
    """Orla del paño: cordón de oro, banda grana y filete."""
    e = dentro(m) - .5; k = suave(8, 10, e) * suave(34, 32, e) * (m > .5); hilo = .92 + .08 * np.sin(d.C * 2.1) * np.sin(d.F * 2.1); d._capa(k, GRANA * hilo[..., None], tela=1.0); d.h += 1.0 * k
    f = suave(3, 2, np.abs(e - 36)) * (m > .5); d._capa(f, ORO, oro=1.0); d.h += 2 * f; d.ribete(m, 10, 4)


def falda():
    """Paño delantero («d») y trasero («b»), faldar de malla («q») y tres láminas por cadera («p», «t», «k»)."""
    D, M = {}, {}; d = Hierro(400, 900, 45); m = d.poli([(12, 4), (388, 4), (394, 776), (200, 892), (6, 776)]); d.pano(m, LINO, 0, 5, 3); d.h += np.where(m > .5, 3.5 * np.sin(d.C / 26 + .6 * np.sin(d.F / 120)) * suave(0, 300, d.F), 0); orla(d, m)
    q = d.poli([(200, 700), (238, 790), (300, 806), (200, 866), (100, 806), (162, 790)]) * m; d._capa(q, GRANA * np.ones((900, 400, 1)), tela=1.0)
    for s in (1, -1): d.voluta(200 + s * 10, 850, -90 + s * 24, 130, s * 330, 5.5, donde=m); d.voluta(200 + s * 26, 834, -90 + s * 66, 130, s * 320, 5, donde=m); d.voluta(200 + s * 80, 806, -90 + s * 50, 110, -s * 300, 4.4, donde=m); d.voluta(200 + s * 146, 770, -92, 130, -s * 300, 4.6, donde=m); d.voluta(200 + s * 148, 690, -90 - s * 16, 90, -s * 320, 3.6, donde=m)
    d.pluma([(200, v) for v in np.linspace(858, 704, 12)], 13, 8)
    for s in (1, -1):                              # cordones trenzados con borla
        x = 200 + s * 118; d.trazo([(x, 4), (x, 236)], 2.4, 3, m)
        for i in range(12): d.pluma([(x, 150 + 13 * i), (x + 7 * (1 if i % 2 else -1), 158 + 13 * i), (x + 9 * (1 if i % 2 else -1), 170 + 13 * i), (x + 2, 180 + 13 * i)], 4.4, 6 + .3 * i)
        d.pluma([(x, v) for v in np.linspace(300, 366, 8)], 7, 6)
    D['d'], M['d'] = d, m > .5
    d = Hierro(660, 760, 46); m = d.poli([(52, 4), (608, 4), (648, 640), (386, 752), *curva([(386, 752), (366, 600), (344, 500), (330, 430)]), *curva([(330, 430), (316, 500), (294, 600), (274, 752)]), (12, 640)]); d.pano(m, LINO, 0, 5, 3); d.h += np.where(m > .5, 4 * np.sin(d.C / 30 + .6 * np.sin(d.F / 120)) * suave(0, 300, d.F), 0); orla(d, m); m0, m = m, m * (dentro(m) > 12)
    for s in (1, -1):
        for x, y, a, l, g, w in ((78, 690, -84, 150, 300, 5), (104, 690, -40, 130, 300, 5), (66, 600, -96, 120, -300, 4.4), (56, 520, -88, 110, 310, 4), (276, 600, -92, 130, -300, 5), (268, 616, -150, 110, 310, 4.6), (200, 650, -170, 90, 300, 4)): d.voluta(330 + s * x, y, a if s > 0 else 180 - a, l, s * g, w, donde=m)
    D['b'], M['b'] = d, m0 > .5; d = Hierro(1180, 560, 47); m = d.poli([(0, 0), (1180, 0), (1180, 552), (0, 552)]); d.cota(m, 17); D['q'], M['q'] = d, m > .5
    for k, (w0, w1, a, b, pico, dec) in dict(p=(196, 240, 4, 330, 70, 1), t=(232, 262, 4, 330, 84, .8), k=(240, 268, 4, 350, 110, .6)).items():
        d = Hierro(600, 380, 48 + ord(k) % 7); m = d.poli(simetrica(300, [(0, a), (w0, a)], [(w0, a), (w1, b - pico - 10)], [(w1, b - pico - 10), (w1 - 14, b - pico + 4)], curva([(w1 - 14, b - pico + 4), (120, b - 34), (0, b + 16)]))); d.chapa(m, 0, 12, 7, 17, 6); d.arista(300, 9, 60, m)
        m0, m = m, m * (dentro(m) > 19)
        for s in (1, -1):
            x, y = 300 + s * (w1 - 52), b - pico - 40; P = d.voluta(x, y, 90 + s * 150, 150 * dec + 30, s * 310, 5, donde=m); d.hojas(P, .3, -s, 34, 3.4, m); d.voluta(x, y, -90 - s * 14, 120 * dec + 30, -s * 300, 4.4, donde=m); d.voluta(x - s * 8, y + 6, 90 + s * 60, 60, -s * 330, 3.4, donde=m)
        D[k], M[k] = d, m0 > .5
    return D, M


def muslera():
    """Quijote: láminas oscuras en ángulo delante (columna 824), paño negro y correas detrás; 550 es el lado de fuera."""
    d = Hierro(1100, 660, 49); m = d.poli([(0, 60), (1100, 60), (1100, 656), (0, 656)]); d.pano(m, CARBON, 0, 5, 2); d.h += np.where(m > .5, 3 * np.sin(d.F / 13 + 2 * np.sin(d.C / 90)) * suave(560, 480, d.C), 0)
    for v in (390, 575): d.banda([(-10, v), (300, v + 6), (640, v)], 46, 1.5, .62); d.banda([(1000, v), (1110, v)], 46, 1.5)
    X = 824
    for i, (a, b, w) in enumerate(((170, 390, 240), (290, 500, 240), (405, 600, 238), (515, 690, 236))):
        q = d.poli([(X, a), (X + w, a + 74), (X + w, b + 90), (X, b + 60), (X - w, b + 90), (X - w, a + 74)]) * m; d.chapa(q, 10 + 4 * i, 12, 7, 0); d.oscura(q, .56); e = dentro(q); d.col = np.where(((e > 0) & (e < 11) & (d.F < a + 95))[..., None], d.base * 1.25, d.col); d.arista(X, 12, 150, q); [d.remache(X + s * (w - 24), a + 118, 6) for s in (1, -1)]
    return dict(m=d), dict(m=m > .5)


def bota():
    """Greba («f»), pantorrilla con correas («b»), rodillera con sus galones («r»), alita («w»), escarpe («e») y talón («t»)."""
    D, M = {}, {}; X = 230; f = Hierro(460, 860, 50); m = f.poli(simetrica(X, [(0, 6), (150, 6)], curva([(150, 6), (190, 40), (208, 110), (212, 200)]), [(212, 200), (206, 420), (202, 700)], [(202, 700), (214, 800), (206, 822)], curva([(206, 822), (110, 790), (0, 744)]))); f.chapa(m, 0, 9, 5); f.moldura(m, 18, alto=6)
    for s in (1, -1): [f.grabar([(X + s * x, y) for x, y in curva(P)], 1.9, m) for P in ([(120, 210), (96, 340), (84, 520), (92, 700)], [(172, 160), (158, 300), (150, 500), (158, 720)])]
    q = f.poli([(X - 110, 60), (X + 110, 60), (X + 80, 340), (X + 66, 520), (X + 76, 730), (X, 726), (X - 76, 730), (X - 66, 520), (X - 80, 340)]) * m; f.chapa(q, 5, 16, 6, 0, gasto=.6); f.arista(X, 14, 90, q); D['f'], M['f'] = f, m > .5
    b = Hierro(460, 860, 51); m = b.poli([(14, 30), (446, 30), (446, 822), (230, 850), (14, 822)]); b.chapa(m, 0, 8, 4, 16); q = b.poli([(14, 30), (446, 30), (446, 250), *curva([(446, 250), (340, 226), (230, 216), (120, 226), (14, 250)])]); b.chapa(q, 7, 9, 5, 0); b.ribete(q, 17, 5, donde=b.F < 120); [b.remache(230 + s * 180, 210, 7) for s in (1, -1)]; b.arista(230, 6, 120, m)
    for v in (320, 650): b.banda([(4, v), (230, v + 8), (456, v)], 58, 1.55, .24)
    D['b'], M['b'] = b, m > .5
    r = Hierro(400, 800, 52); X = 200; K = 2.35; y = lambda v: (v - 1272) * K + 6; g = lambda T: [(x * K, y(v)) for x, v in T]; M0 = np.zeros((r.AL, r.AN))
    q = r.poli(simetrica(X, g([(0, 1476), (76, 1420)]), g([(76, 1490), (66, 1512), (0, 1594)]))); r.dorada(q, 0, 10, 6, 11); r.labrado(q, 15); [r.roleos([(X + s * 66 * K, y(1470)), (X + s * 34 * K, y(1502)), (X + s * 3 * K, y(1540))], 5, 20, 4, q) for s in (1, -1)]; M0 = np.maximum(M0, q)
    q = r.poli(simetrica(X, g([(0, 1440), (72, 1400)]), g([(72, 1440), (62, 1462), (0, 1522)]))); r.dorada(q, 11, 11, 6, 12); r.trazo_dentro(q, 20); M0 = np.maximum(M0, q)
    q = r.poli(simetrica(X, g([(0, 1290), (62, 1330)]), g([(62, 1330), (66, 1400), (60, 1428), (0, 1478)]))); r.chapa(q, 22, 10, 6, 12); r.h += np.where(q > .5, 46 * np.clip(1 - np.abs(r.C - X) / (62 * K) - np.abs(r.F - y(1398)) / (100 * K), 0, 1), 0); M0 = np.maximum(M0, q); r.col *= (1 - .30 * (q > .5) * (r.F > y(1398) + np.abs(r.C - X) * -.10) * (r.oro < .5))[..., None]
    for s in (1, -1): r.grabar([(X + s * x * K, y(v)) for x, v in curva([(52, 1396), (26, 1400), (2, 1408)])], 1.8, q); r.voluta(X + s * 40 * K, y(1356), -90 + s * 40, 66, -s * 300, 3, 2, donde=q); r.voluta(X + s * 40 * K, y(1434), 90 - s * 40, 50, s * 300, 2.6, 2, donde=q)
    q = r.poli(simetrica(X, g([(0, 1274), (66, 1320)]), g([(66, 1320), (64, 1358), (0, 1312)]))); r.dorada(q, 36, 10, 6, 10); r.labrado(q, 13); [r.roleos([(X + s * 60 * K, y(1336)), (X + s * 4 * K, y(1296))], 5, 12, 3.2, q) for s in (1, -1)]; M0 = np.maximum(M0, q); D['r'], M['r'] = r, M0 > .5
    w = Hierro(330, 440, 53); k = lambda P: [((x - 1465) * 2.3, (v - 1272) * 2.3) for x, v in P]; a = w.poli(k(curva([(1484, 1372), (1500, 1330), (1556, 1282)], [(1556, 1282), (1574, 1330), (1568, 1366), (1520, 1392)]))); a2 = w.poli(k(curva([(1476, 1368), (1530, 1366), (1574, 1388), (1580, 1436)], [(1580, 1436), (1530, 1430), (1496, 1410), (1476, 1368)]))); w.chapa(a, 0, 12, 7, 10); w.trazo(k(curva([(1492, 1370), (1530, 1346), (1562, 1340)])), [5, 1], 5, a); w.grabar(k(curva([(1500, 1350), (1535, 1318), (1552, 1300)])), 1.8, a)
    w.chapa(a2, 8, 12, 7, 10); w.trazo(k(curva([(1492, 1378), (1530, 1396), (1572, 1428)])), [5, 1], 5, a2); m = np.maximum(a, a2); c = k([(1490, 1373)])[0]; q = np.clip(30 - np.hypot(w.C - c[0], w.F - c[1]) + .5, 0, 1); w.chapa(q, 18, 12, 6, 0); w.remache(*c, 12); D['w'], M['w'] = w, np.maximum(m, q) > .5
    e = Hierro(1320, 660, 54); X = 660; m = e.poli([(428, 14), (892, 14), (892, 648), (428, 648)]); e.chapa(m, 0, 8, 3)                            # pie: filas hacia la punta
    for i, (a, b_) in enumerate(((260, 660), (190, 330), (100, 236), (10, 150))):
        q = e.poli([(424, a), (896, a), (896, b_ - 34), *curva([(896, b_ - 34), (760, b_ - 8), (660, b_ + 14), (560, b_ - 8), (424, b_ - 34)])]) * m; e.chapa(q, 6.0 * i, 11, 6, 0, gasto=.9); [e.remache(X + s * 200, b_ - 62, 8) for s in (1, -1)] if i else None
        if i == 3: e.ribete(q, 12, 5, donde=(e.F > b_ - 50) * 1.0)
    e.arista(X, 12, 110, m); e.oscura(m, .62); D['e'], M['e'] = e, m > .5
    t = Hierro(1320, 330, 55); m = t.poli([(418, 40), (660, 34), (902, 40), (902, 304), (418, 304)]); t.chapa(m, 0, 8, 4, 0, gasto=.8); q = t.poli([(418, 40), (902, 40), (902, 120), *curva([(902, 120), (780, 130), (660, 150), (540, 130), (418, 120)])]) * m; t.chapa(q, 6, 9, 5, 0); t.oscura(m, .62); D['t'], M['t'] = t, m > .5; return D, M


def espada():
    """Hoja («h», la punta arriba), guarda alada («g») y pomo («q»). Todo a 0,55 mm por píxel."""
    K = 1.9; cx = 130; d = Hierro(260, 1640, 56); y = lambda v: 10 + (1855 - v) * K; W = [(0, 1855), (14, 1822), (34, 1735), (40, 1600), (44, 1400), (50, 1200), (57, 1104), (40, 1098), (30, 1070), (26, 1010)]                       # (medio ancho, y de hoja)
    m = d.poli([(cx + x * K, y(v)) for x, v in W] + [(cx - x * K, y(v)) for x, v in W[::-1]]); e = dentro(m); ancho = np.interp(d.F, [y(v) for _, v in W], [w * K for w, _ in W]); d.placa(m, 0, 1, 0, 'plata', np.array([.52, .54, .57]) * (d.base / HIERRO)); d.h = np.where(m > .5, 1 + 15 * np.clip(e / 26, 0, 1), 0); d._entintar(np.where(m > .5, np.abs(e - 26) + .5, 0), 1.8, .45); d.col *= (1 + .25 * suave(26, 20, e) * (m > .5))[..., None]
    U = np.abs(d.C - cx); z = d.poli([(cx + q * x * K, y(v)) for q, T in ((1, [(0, 1705), (7, 1660), (8, 1300), (17, 1290), (18, 1060)]), (-1, [(18, 1060), (17, 1290), (8, 1300), (7, 1660)])) for x, v in T]); d.placa(z, 8, 7, 5, 'plata', np.array([.24, .25, .27]) * (d.base / HIERRO))      # vaceo
    r = d.poli([(cx + x * K, y(v)) for x, v in ((18, 1040), (17, 1270), (0, 1345), (-17, 1270), (-18, 1040))]); d.placa(r, 9, 6, 4, None, HIERRO * .45); d.ribete(r, 6, 4); t = np.linspace(0, 1, 90); amp = np.interp(t, [0, .75, 1], [11.5, 11, 3]) * K
    for q in (1, -1): d.trazo(np.stack([cx + q * amp * np.sin(np.pi * 5 * t + .3), y(1050) + (y(1326) - y(1050)) * t], 1), 3.4, 4, r); d.trazo(np.stack([cx + q * amp * .55 * np.sin(np.pi * 5 * t + .3), y(1050) + (y(1326) - y(1050)) * t], 1), 1.8, 3, r)
    d.voluta(cx, y(1310), -90, 40, 300, 3, donde=r); D, M = {'h': d}, {'h': m > .5}
    k = 3.8; g = Hierro(1160, 480, 57); cx = 580; f = lambda T: [(cx + x * k, (v - 962) * k + 6) for x, v in T]
    for s in (1, -1):
        for i, (a, b, c, w) in enumerate((((30, 1046), (70, 1034), (100, 1040), 7), ((28, 1036), (80, 1020), (118, 1048), 8), ((26, 1026), (90, 1008), (134, 1052), 8.5), ((24, 1016), (92, 994), (143, 1056), 9), ((26, 1008), (70, 984), (118, 1002), 8.5), ((28, 1002), (54, 984), (84, 984), 7.5))): g.pluma([(cx + s * (x - cx), v) for x, v in curva(f([a, b, c]))], w * k * .82, 6 + 5 * i, None, s)
        g.voluta(cx + s * 44 * k, (1016 - 962) * k, -90 + s * 100, 150, s * 320, 8, 6)
    n = g.poli(simetrica(cx, [(0, 2), (20 * k, 2)], curva([(x, v) for x, v in ((20 * k, 2), (24 * k, 60), (40 * k, 150), (44 * k, 220))]), [(44 * k, 220), (24 * k, 290), (0, 104 * k)])); g.dorada(n, 34, 16, 10, 12); [g.filete([(cx + s * x * k, (v - 962) * k) for x, v in curva([(4, 975), (12, 990), (26, 1016), (14, 1040), (2, 1058)])], 7, n) for s in (1, -1)]; g.joya(cx, (1015 - 962) * k + 6, 15 * k * .82, 23 * k * .82, 14)
    D['g'], M['g'] = g, g.al.copy(); g = Hierro(300, 330, 58); m = g.poli(simetrica(150, [(0, 6), (118, 136)], [(118, 136), (76, 268), (70, 322)], [(70, 322), (0, 322)])); g.dorada(m, 0, 20, 14, 18); g.joya(150, 140, 52, 86, 16); g.trazo([(80, 292), (220, 292)], 8, 6, m); D['q'], M['q'] = g, m > .5; return D, M


TODAS = dict(peto=peto, hombrera=hombrera, brazal=brazal, cinturon=cinturon, falda=falda, muslera=muslera, bota=bota, espada=espada, gola=gola)

if __name__ == '__main__':                         # python laminas_orco.py pieza carpeta: vista previa de los dibujos
    import sys
    from dibujo import ver
    for n in sys.argv[1].split(','):
        D, M = TODAS[n]()
        for k, d in D.items(): d.al = d.al & M[k]; ver(d, f'{sys.argv[2]}/{n}_{k}.png')
