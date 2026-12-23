"""Tema «centinela» (★ Centinela de Ceniza, pesada de grado D): hierro remachado, cota de malla, correas y sobrevesta de color óxido con una torre."""
import numpy as np
from scipy import ndimage as ndi

import formas
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_arquero import curva, simetrica
from laminas_dragon import Dragon as Base

SUF, SIN_CUERNOS = 'Ceniza', True
OXIDO, CARBON = np.array([.250, .058, .016]), np.array([.050, .042, .038]); SANGRE, NOCHE = OXIDO * .30, CARBON
PIEL = np.array([.235, .225, .225])


class Dragon(Base):
    def hierro(s, m, nivel=0.0, bisel=12, caida=8, clavos=0, r=6, hueco=20, donde=None):
        """Chapa de hierro con el canto doblado, manchas de óxido y remaches cada `clavos` píxeles."""
        s.chapa(m, nivel, bisel, caida, 0, gasto=.9); d = dentro(m); n = lambda q: (lambda v: (v - v.mean()) / v.std())(ndi.gaussian_filter(s.g.random((s.AL, s.AN)), q)); g = .55 * n(16) + .55 * n((9, 3)) + .65 * n(1.6); k = .50 * suave(1.0, 2.6, g + 1.7 * suave(30, 3, d)) * (m > .5); s.col = s.col * (1 - k)[..., None] + np.array([.20, .085, .035]) * k[..., None]
        c = suave(3, 1, np.abs(d - hueco * .5 - r - 5)) * (m > .5); s.h -= 2 * c; s.col *= (1 - .45 * c)[..., None]
        if clavos:
            gy, gx = np.gradient(ndi.gaussian_filter(d, 2)); Q = np.argwhere((np.abs(d - hueco * .55) < .8) & (m > .5) & (True if donde is None else donde > .5)).astype(float); q = Q[0] if len(Q) else None
            while len(Q):
                s.remache(q[1], q[0], r); e = np.hypot(*(Q - q).T); Q, e = Q[e >= clavos], e[e >= clavos]; q = Q[np.argmin(e)] if len(Q) else None

    def malla_(s, m, nivel=0.0): s.cota(m, 19, nivel)

    def sobrevesta(s, m, nivel, bajo=False, borde=26):
        """Paño óxido con cenefa de carbón y el bajo gastado."""
        g = ndi.gaussian_filter(s.g.random((s.AL, s.AN)), 5); g = (g - g.mean()) / g.std(); s.pano(m, OXIDO, nivel, 5, 3); o = np.sin(s.C / 27 + .7 * np.sin(s.F / 130)); s.h += np.where(m > .5, 2.6 * o, 0); s.col = np.where((m > .5)[..., None], s.col * (1 + .10 * g + .14 * o)[..., None], s.col)
        d = dentro(m); z = (m > .5) & (d < borde); s.col = np.where(z[..., None], CARBON * (1 + .12 * g)[..., None], s.col); s.pespunte(m, borde + 6, 13, 7.5)
        if bajo: k = .62 * suave(s.AL * .55, s.AL * .95, s.F) * (m > .5); s.col *= (1 - k)[..., None]

    def torre(s, X, Y, K, donde=None):
        """Emblema: la torre de guardia con su fuego encendido."""
        q = 1 if donde is None else donde; f = lambda T: [(X + x * K, Y + y * K) for x, y in T]; z = float(s.h[int(Y), int(X)]) + 4; B = ORO * .80
        t = s.poli(f(simetrica(0, [(0, -34), (34, -34)], [(34, -34), (30, 60), (48, 104)], [(48, 104), (0, 104)]))) * q; c = np.zeros_like(t)
        for x in (-46, -16, 16, 46): c = np.maximum(c, s.poli(f([(x - 11, -84), (x + 11, -84), (x + 11, -54), (x - 11, -54)])))
        c = np.maximum(c, s.poli(f([(-57, -62), (57, -62), (57, -48), (38, -30), (-38, -30), (-57, -48)]))) * q; s.placa(t, z, 7 * K**.5, 5, 'oro', B); s.placa(c, z + 3, 6 * K**.5, 5, 'oro', B)
        for y in (-8, 18, 44, 70): s.trazo(f([(-44, y), (44, y)]), max(1.2 * K, .9), -2, t, CARBON * .4, None, 0)
        p = s.poli(f([(-11, 104), (-11, 78), (0, 62), (11, 78), (11, 104)])) * q; s._capa(p, CARBON * .25, tela=1.0)
        for (r, col) in ((1.0, np.array([.55, .10, .012])), (.62, np.array([.80, .36, .05]))): l = s.poli(f([(x * r, -88 + (y + 88) * r) for x, y in curva([(0, -168), (12, -138), (30, -118), (24, -92), (0, -86)], [(0, -86), (-26, -92), (-30, -118), (-12, -128), (0, -168)])])) * q; s.placa(l, z + 3, 8 * K**.5, 5, 'tela', col)

    def pespunte(s, m, d0, paso=13, largo=7.5, donde=None):
        d = dentro(m); a = np.arctan2(s.F - s.AL / 2, s.C - s.AN / 2); k = suave(1.6, .6, np.abs(d - d0)) * (np.sin((s.C + s.F) / paso * 2 * np.pi * .5) > -.2) * (m > .5) * (1 if donde is None else donde); s.col = s.col * (1 - .8 * k)[..., None] + np.array([.42, .34, .24]) * (.8 * k)[..., None]; s.h += 1.6 * k


HE = lambda d, y, x0, x1, w=44, u=None, m=None: d.banda([(x0, y), ((x0 + x1) / 2, y + 7), (x1, y)], w, 1.0, u, m, 9, 0)


def peto():
    X = 480; D, M = {}, {}
    for v, sem in (('f', 171), ('b', 172)):
        d = Dragon(960, 1010, sem); m = d.poli([(4, 0), (956, 0), (956, 1008), (4, 1008)]); d.malla_(m)
        for i, (a, b, w) in enumerate(((850, 1008, 420), (740, 920, 408), (640, 810, 396))): q = d.poli(simetrica(X, [(0, a), (w, a - 26)], [(w, a - 26), (w + 6, b - 40)], curva([(w + 6, b - 40), (w * .5, b - 10), (0, b)]))) * m; d.hierro(q, 8 + 7 * i, 11, 7, 74, 6, 18, 1.0 * (d.F > b - 60))
        t = d.poli(simetrica(X, [(0, 60), (170, 40), (300, 0)], curva([(300, 0), (318, 150), (344, 260), (430, 340)]), curva([(430, 340), (436, 520), (404, 640)]), curva([(404, 640), (230, 712), (0, 738)]))) * m; d.hierro(t, 34, 16, 12, 78, 7, 26); d.arista(X, 16 if v == 'f' else 8, 120, t)
        for s in (1, -1): d.grabar([(X + s * x, y) for x, y in curva([(250, 90), (270, 300), (330, 470), (320, 620)])], 2.4, t)
        for s in (1, -1): d.banda([(X + s * 262, -20), (X + s * 232, 80), (X + s * 214, 190)], 62, .9, .62, m, 12)                                  # tirantes con hebilla
        if v == 'b':
            for s in (1, -1): d.banda([(X + s * 440, 330), (X + s * 140, 470), (X + s * 20, 560)], 48, .8, .40, m, 10)
        w0, w1 = (128, 146) if v == 'f' else (112, 146); q = d.poli([(X - w0, 60), (X + w0, 60), (X + w1, 1030), (X - w1, 1030)]) * m; n = ndi.gaussian_filter(d.h, 14) + 9; d.sobrevesta(q, n); d.torre(X, 400 if v == 'f' else 420, 1.12 if v == 'f' else .92, q); D[v], M[v] = d, m > .5
    return D, M


def gola():
    d = Dragon(1100, 460, 173); m = d.poli([(0, 60), (1100, 60), (1100, 456), (0, 456)]); d.malla_(m); q = d.poli([(-10, 470), (1110, 470)] + curva([(1110, 232), (820, 226), (550, 300), (280, 226), (-10, 232)])) * m; d.hierro(q, 12, 12, 9, 62, 6, 22, 1.0 * (d.F < 330)); d.trazo([(-10, 72), (1110, 72)], 13, 7, m, PIEL * .8, 'cuero'); return dict(g=d), dict(g=m > .5)


def hombrera():
    """Casquete remachado con su rodela («a») y tres launas con el canto de cuero («l»)."""
    X = 310; d = Dragon(620, 560, 174); m = d.poli(simetrica(X, [(0, 4), (300, 4)], [(300, 4), (304, 390)], curva([(304, 390), (250, 462), (140, 500), (0, 516)]))); d.cuero_(m, 0, 9, 6, 1.0, 9, 0); q = d.poli(simetrica(X, [(0, 4), (300, 4)], [(300, 4), (296, 370)], curva([(296, 370), (240, 436), (134, 472), (0, 488)]))); d.hierro(q, 10, 16, 12, 66, 7, 24); d.arista(X, 14, 90, q)
    for s in (1, -1):
        for x in (96, 178): d.trazo([(X + s * x, y) for x, y in curva([(x * .55, 20), (x, 210), (x * .94, 430)])], np.linspace(5, 3, len(curva([(x * .55, 20), (x, 210), (x * .94, 430)]))), 7, q, d.base.mean((0, 1)) * 1.3, None)
    r = np.clip(74 - np.hypot(d.C - X, d.F - 236) + .5, 0, 1); d.hierro(r, 32, 18, 13, 0); d.torre(X, 246, .44, r); [d.remache(X + 62 * np.cos(a), 236 + 62 * np.sin(a), 5) for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
    l = Dragon(420, 420, 175); Z = np.zeros((l.AL, l.AN))
    for i, (a, b, w) in enumerate(((246, 402, 176), (132, 284, 182), (6, 166, 186))):
        q = l.poli(simetrica(210, [(0, a), (w, a)], curva([(w, a), (w, b - 34), (w * .6, b - 8), (0, b + 6)]))); l.cuero_(q, 13.0 * i, 8, 6, 1.0, 7, 0); z = l.poli(simetrica(210, [(0, a), (w, a)], curva([(w, a), (w - 5, b - 48), (w * .58, b - 24), (0, b - 10)]))); l.hierro(z, 13.0 * i + 7, 11, 8, 58, 5, 18, 1.0 * (l.F > b - 62)); Z = np.maximum(Z, q)
    return dict(a=d, l=l), dict(a=m > .5, l=Z > .5)


def brazal():
    X = 200; d = Dragon(400, 760, 176); m = d.poli(simetrica(X, curva([(0, 10), (110, 30), (170, 110)]), curva([(170, 110), (180, 260), (150, 440), (138, 650)]), [(138, 650), (0, 690)])); d.hierro(m, 0, 14, 10, 70, 6, 22); d.arista(X, 16, 80, m)
    c = np.clip(72 - np.hypot(d.C - X, (d.F - 130) * .92) + .5, 0, 1); d.hierro(c, 18, 30, 16, 0)                                                                     # codal redondo
    for y in (330, 540): HE(d, y, X - 200, X + 200, 46, .30, m)
    g = Dragon(1100, 560, 177); q = g.poli([(0, 26), (550, 4), (1100, 26), (1100, 530), (550, 552), (0, 530)]); g.malla_(q, 13); b = g.poli([(-9, 420), (1109, 420), (1109, 530), (550, 556), (-9, 530)]) * q; g.cuero_(b, 20, 8, 6, 1.0, 10); b = g.poli([(-9, 20), (550, 0), (1109, 20), (1109, 70), (550, 60), (-9, 70)]) * q; g.cuero_(b, 20, 8, 6, 1.0, 8)
    n = Dragon(560, 380, 178); M = np.zeros((n.AL, n.AN)); w = n.poli(simetrica(280, [(0, 90), (176, 90)], [(176, 90), (184, 250), (176, 340)], [(176, 340), (0, 350)])); n.cuero_(w, 0, 9, 6, 1.0, 9); M = np.maximum(M, w)
    for i, (a, b, e) in enumerate(((150, 280, 168), (76, 200, 172), (6, 124, 172))): q = n.poli(simetrica(280, [(0, a), (e, a)], [(e + 4, b - 30), (0, b)])); n.hierro(q, 8 + 8 * i, 10, 7, 60, 5, 16, 1.0 * (n.F > b - 48)); M = np.maximum(M, q)
    return dict(p=d, g=g, n=n), dict(p=m > .5, g=g.al.copy(), n=M > .5)


def cinturon():
    D, M = {}, {}
    for k in 'fb':
        d = Dragon(1280, 240, 179 + (k == 'b')); m = d.poli([(0, 40), (1280, 40), (1280, 204), (0, 204)]); d.cuero_(m, 0, 9, 6, 1.0, 12)
        for x in range(60, 1280, 116): q = d.poli([(x - 34, 72), (x + 34, 72), (x + 34, 172), (x - 34, 172)]); d.hierro(q, 9, 9, 6, 0); [d.remache(x + a, y, 5) for a in (-23, 23) for y in (84, 160)]
        D[k], M[k] = d, m > .5
    d = Dragon(480, 480, 181); a = np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8; q = d.poli([(240 + 196 * np.cos(t), 240 + 150 * np.sin(t)) for t in a]); d.hierro(q, 0, 20, 14, 78, 8, 30); d.torre(240, 256, .92, q); D['m'], M['m'] = d, q > .5
    d = Dragon(560, 300, 182); m = d.poli([(150, 4), (410, 4), (396, 210), (280, 290), (164, 210)]); d.cuero_(m, 0, 9, 6, .55, 11); d.ribete(m, 8, 5); [d.remache(280 + x, 40, 8) for x in (-90, 0, 90)]; D['v'], M['v'] = d, m > .5; d = Dragon(520, 420, 183); Z = np.zeros((d.AL, d.AN))
    for i, (a, b) in enumerate(((150, 392), (6, 240))): q = d.poli(simetrica(260, [(0, a), (236, a)], curva([(236, a), (238, b - 70), (130, b - 20), (0, b)]))); d.hierro(q, 14.0 * i, 13, 9, 70, 6, 20); Z = np.maximum(Z, q)
    D['z'], M['z'] = d, Z > .5; return D, M


def falda():
    from laminas_dragon import jirones
    D, M = {}, {}
    for k, (w, h, y0, prof, n, s_) in dict(d=(400, 900, 800, 60, 3, 5), b=(660, 760, 670, 60, 4, 8)).items():
        d = Dragon(w, h, 184); a = 14 if k == 'd' else 52; m = jirones(d, d.poli([(a, 4), (w - a, 4), (w - 8, h * .6), (w - 8, h), (8, h), (8, h * .6)]), y0, prof, n, s_); d.sobrevesta(m, 0, True); d.torre(w / 2, h * .44, 1.05 if k == 'd' else 1.2, m); D[k], M[k] = d, m > .5
    d = Dragon(1180, 560, 185); m = d.poli([(0, 0), (1180, 0), (1180, 540)] + [(x, 552 if i % 2 else 512) for i, x in enumerate(range(1180, -1, -30))] + [(0, 540)]); d.malla_(m); D['q'], M['q'] = d, m > .5
    for k, (w0, w1, b) in dict(p=(196, 236, 320), t=(232, 260, 326), k=(240, 268, 350)).items():
        d = Dragon(600, 380, 186 + ord(k) % 7); m = d.poli(simetrica(300, [(0, 4), (w0, 4)], [(w0, 4), (w1, b - 50)], curva([(w1, b - 50), (w1 * .55, b + 4), (0, b + 20)]))); d.hierro(m, 0, 13, 9, 76, 7, 24); d.arista(300, 10, 90, m); [d.banda([(300 + s * w0 * .62, -10), (300 + s * w0 * .64, 110)], 46, .9, .55, m, 10) for s in (1, -1)]; D[k], M[k] = d, m > .5
    return D, M


def muslera():
    """Pernera guateada y quijote de hierro delante (columna 824), con sus correas."""
    d = Dragon(1100, 660, 187); m = d.poli([(0, 60), (1100, 60), (1100, 656), (0, 656)]); d.pano(m, CARBON * 1.5, 0, 5, 3); b = np.abs(((d.C + 4 * np.sin(d.F / 50)) / 44) % 1 - .5) * 2; d.h += np.where(m > .5, 7 * (1 - b**4), 0); d.col *= (.42 + .72 * (1 - b**5))[..., None]
    for y in (260, 470): d.banda([(-10, y), (300, y + 6), (600, y)], 44, .9, .5, m, 9); d.banda([(1020, y), (1110, y)], 44, .9, None, m, 9)
    X = 824; q = d.poli(simetrica(X, curva([(0, 110), (150, 130), (228, 200)]), curva([(228, 200), (236, 380), (200, 560)]), curva([(200, 560), (100, 610), (0, 620)]))); d.hierro(q, 12, 15, 11, 76, 7, 24); d.arista(X, 15, 110, q); return dict(m=d), dict(m=m > .5)


def bota():
    D, M = {}, {}; X = 230; f = Dragon(460, 860, 188); m = f.poli(simetrica(X, curva([(0, 6), (120, 16), (196, 60)]), [(196, 60), (212, 220), (202, 640)], curva([(202, 640), (212, 780), (160, 836), (0, 848)]))); f.hierro(m, 0, 14, 10, 82, 7, 24); f.arista(X, 20, 100, m); D['f'], M['f'] = f, m > .5
    b = Dragon(460, 860, 189); m = b.poli([(14, 30), (446, 30), (446, 822), (230, 850), (14, 822)]); b.cuero_(m, 0, 8, 5, 1.0, 12); [HE(b, y, 0, 460, 46, u, m) for y, u in ((190, .30), (420, .66), (650, .30))]; D['b'], M['b'] = b, m > .5
    r = Dragon(400, 800, 190); g = r.poli(simetrica(200, curva([(0, 60), (90, 90), (140, 170)]), [(140, 170), (164, 420), (150, 600)], curva([(150, 600), (90, 700), (0, 740)]))); r.hierro(g, 0, 12, 9, 64, 6, 20); c = r.poli(simetrica(200, curva([(0, 196), (100, 230), (138, 330)]), curva([(138, 330), (104, 440), (0, 480)]))); r.hierro(c, 16, 46, 26, 0); r.arista(200, 12, 90, c); D['r'], M['r'] = r, g > .5
    w = Dragon(330, 440, 191); q = w.poli([(40, 160), (200, 100), (300, 220), (200, 340), (40, 300)]); w.hierro(q, 0, 12, 9, 0); D['w'], M['w'] = w, q > .5
    e = Dragon(1320, 660, 192); X = 660; m = e.poli([(428, 14), (892, 14), (892, 648), (428, 648)]); e.cuero_(m, 0, 8, 5, .7, 0)
    for i, (a, b_) in enumerate(((420, 652), (300, 480), (190, 360), (80, 246), (10, 130))): q = e.poli(simetrica(X, [(0, a), (170, a + 6)], curva([(170, a + 6), (188, b_ - 50), (90, b_ - 14), (0, b_)]))) * m; e.hierro(q, 6 + 6.0 * i, 11, 8, 70, 5, 16, 1.0 * (e.F > b_ - 60))
    D['e'], M['e'] = e, m > .5; t = Dragon(1320, 330, 193); m = t.poli([(418, 40), (902, 40), (902, 304), (418, 304)]); t.cuero_(m, 0, 8, 5, .8, 10); D['t'], M['t'] = t, m > .5; return D, M


def corona():
    """Capacete: copa («c»: fila 0, el borde; 550, delante), ala («l»: fila 0, junto a la copa) y almófar de malla («k»)."""
    c = Dragon(1100, 520, 194); m = c.poli([(0, 0), (1100, 0), (1100, 520), (0, 520)]); c.hierro(m, 0, 2, 1, 0)
    for x in (0, 275, 550, 825, 1100): q = c.poli([(x - 34, 0), (x + 34, 0), (x + 34, 520), (x - 34, 520)]); c.hierro(q, 9, 8, 6, 0); [c.remache(x + s * 20, y, 7) for s in (1, -1) for y in range(110, 440, 74)]
    q = c.poli([(0, -9), (1100, -9), (1100, 74), (0, 74)]); c.hierro(q, 16, 9, 7, 0); [c.remache(x, 38, 8) for x in range(28, 1100, 58)]
    l = Dragon(1100, 300, 195); n = l.poli([(0, 0), (1100, 0), (1100, 300), (0, 300)]); l.hierro(n, 0, 2, 1, 0); b = l.poli([(-9, 246), (1109, 246), (1109, 310), (-9, 310)]) * n; l.hierro(b, 8, 10, 7, 0); [l.remache(x, 272, 7) for x in range(24, 1100, 48)]
    k = Dragon(1100, 520, 196); p = k.poli([(24, 0), (1076, 0), (1076, 500), (24, 500)]); k.malla_(p); b = k.poli([(24, 0), (1076, 0), (1076, 26), (24, 26)]); k.cuero_(b, 6, 7, 5, .9, 0); return dict(c=c, l=l, k=k), dict(c=m > .5, l=n > .5, k=p > .5)


def espada():
    d = Dragon(200, 1560, 197); E = d.poli(espejar([(np.interp(y, [6, 90, 220, 1540], [1, 26, 38, 50]), y) for y in np.linspace(6, 1540, 80)], 100)); e = dentro(E); d.placa(E, 0, 1, 0, 'plata', np.array([.40, .42, .45]) * (d.base / d.base.mean())); w = np.interp(d.F, [6, 90, 220, 1540], [1, 26, 38, 50]); d.h = np.where(E > .5, 1 + 12 * np.clip(e / np.maximum(w * .8, 1), 0, 1), 0); X = np.abs(d.C - 100); c = suave(15, 11, X) * suave(420, 520, d.F) * (E > .5); d.h -= 6 * c; d.col *= (1 - .42 * c)[..., None]
    for y, s in ((560, 1), (760, -1), (1010, 1)): d.col *= (1 - .5 * np.exp(-(np.hypot(d.C - 100 - s * 46, d.F - y) / 6)**2))[..., None]
    return dict(h=d), dict(h=E > .5)


def escudo():
    """Rodela de tablas («f») con aro y umbo de hierro, y su dorso de cuero («b»)."""
    d = Dragon(820, 820, 198); X = 410; R = np.hypot(d.C - X, d.F - X); E = np.clip(400 - R + .5, 0, 1); v = np.sin(d.F / 7 + 3 * np.sin(d.C / 120) + 1.4 * np.sin(d.C / 41 + d.F / 90)); q = ((d.C / 91) % 1); d.placa(E, 0, 6, 3, 'tela', np.where((((d.C > X) ^ (d.F > X)))[..., None], OXIDO * 1.1, CARBON * 1.7) * (1 + .13 * v + .10 * ndi.gaussian_filter(d.g.standard_normal((820, 820)), 3) * 6)[..., None])
    j = np.minimum(q, 1 - q) * 91; d.h -= 5 * suave(4, 1, j); d.col *= (1 - .65 * suave(4, 1, j))[..., None]; d.h += .8 * v
    for a, b in ((X, None), (None, X)): t = d.poli([(X - 30, 20), (X + 30, 20), (X + 30, 800), (X - 30, 800)] if a else [(20, X - 30), (800, X - 30), (800, X + 30), (20, X + 30)]); d.hierro(t * E, 12, 9, 7, 0)
    for s in (1, -1): [(d.remache(X, X + s * y, 8), d.remache(X + s * y, X, 8)) for y in (170, 235, 300)]
    o = E * np.clip(R - 348 + .5, 0, 1); d.hierro(o, 20, 14, 10, 0); [d.remache(X + 374 * np.cos(a), X + 374 * np.sin(a), 9) for a in np.linspace(0, 2 * np.pi, 25)[:-1]]
    u = np.clip(124 - R + .5, 0, 1); d.hierro(u, 24, 10, 7, 0); [d.remache(X + 104 * np.cos(a), X + 104 * np.sin(a), 8) for a in np.linspace(0, 2 * np.pi, 9)[:-1] + .4]; z = np.clip(84 - R + .5, 0, 1); d.hierro(z, 30, 20, 8, 0); d.h += np.where(z > .5, 74 * np.sqrt(np.clip(1 - (R / 84)**2, 0, 1)), 0)
    b = Dragon(820, 820, 199); b.cuero_(E, 0, 10, 5, .8, 16); [b.banda([(20, y), (X, y + 5), (800, y)], 56, 1.1, None, E, 8, 7) for y in (250, 570)]; return dict(f=d, b=b), dict(f=E > .5, b=E > .5)


TODAS = dict(peto=peto, gola=gola, hombrera=hombrera, brazal=brazal, cinturon=cinturon, falda=falda, muslera=muslera, bota=bota, corona=corona, espada=espada, escudo=escudo)


def _capacete(k):
    from enrollar import N, cuerpo, malla_cuerpo, polar, rad
    from scipy.interpolate import PchipInterpolator as Pch
    T, M, H = k.T, k.M, k.H; T.unidad = u = .0005; T.colocar('c', 8, 8, 1.25, (0, 0, 1100, 520)); T.colocar('l', 8, 680, 1.25, (0, 0, 1100, 300)); T.colocar('k', 8, 1070, 1.30, (0, 0, 1100, 510)); INT, TEL = k.r4(1420, 8, 600, 500), k.r4(1420, 540, 600, 400); k.rect_de(INT, lambda d, m: d.placa(m, 0, 1, 0, None, d.base * .5)); k.tela(TEL, CARBON * .6)
    cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']; ov = lambda th: .5 * cab(th, 1.945) + .5 * (cab(th, 1.945) + cab(-np.asarray(th), 1.945)) / 2 + .024; Rr, Zz = Pch([0, .3, .6, .85, 1], [1.0, .97, .76, .40, .004]), Pch([0, .3, .6, .85, 1], [0, .052, .098, .124, .132]); B0 = 1.950
    def copa(c, f, h): th = (c - 550) / 550 * 180.4; v = np.clip(f / 520., 0, 1); p = lambda v: (Rr(v) * ov(th), B0 + Zz(v)); (a, z), (a1, z1), (a2, z2) = p(v), p(np.clip(v + .01, 0, 1)), p(np.clip(v - .01, 0, 1)); dr, dz = a1 - a2, z1 - z2; n = np.maximum(np.hypot(dr, dz), 1e-6); q = np.asarray(h) * u * suave(1.0, .93, v); return polar(th, np.maximum(a + dz / n * q, .0003), z - dr / n * q, C0)
    def ala(c, f, h): th = (c - 550) / 550 * 180.4; t = np.clip(f / 300., 0, 1); return polar(th, ov(th) - .002 + .068 * t, B0 + .006 - .046 * t**1.25 + np.asarray(h) * u, C0)
    T.mapas['c'] = copa; k.cara('c', 'c', M['c'], 4600); T.mapas['l'] = ala; k.cara('l', 'l', M['l'], 3000); uvi = lambda c, f: ((INT[0] + 4 + c / 1100 * (INT[2] - 8)) / T.TAM, 1 - (INT[1] + 4 + f / 520 * (INT[3] - 8)) / T.TAM); k.cara('ld', 'l', M['l'], 900, h=H['l'] * 0 - 7, uv=uvi, voltear=True)
    base = formas.tela_capucha(u)
    def almofar(c, f, h):                          # la capucha, ceñida: por debajo del casco no debe asomar
        P = base(c, f, h).copy(); e = np.array([0, .012]); s = suave(1.90, 1.95, P[..., 2]); q = 1 - .13 * s; P[..., 0] *= q; P[..., 1] = e[1] + (P[..., 1] - e[1]) * (1 - .10 * s); z = P[..., 2]; P[..., 2] = np.where(z > 1.918, 1.918 + .20 * (z - 1.918), z); P[..., 0] *= suave(499, 484, f) * .999 + .001; return P
    T.mapas['k'] = almofar; k.cara('k', 'k', M['k'], 4600, canto=5); uvt = lambda c, f: ((TEL[0] + 4 + c / 1100 * (TEL[2] - 8)) / T.TAM, 1 - (TEL[1] + 4 + f / 520 * (TEL[3] - 8)) / T.TAM); k.cara('kd', 'k', ndi.binary_erosion(M['k'], iterations=3), 1300, h=H['k'] * 0 - 18, uv=uvt, voltear=True)
    T.montar('Capucha_Dragon' + SUF, k.igual, distancia_ao=.05, cuerpo=malla_cuerpo(cuerpo(N['craneo']), 1.69, 1.99), px=u * 2); T.pintar(tinta=k.TINTAS); k.al_hueso('Head')


def _espada(k):
    from enrollar import C4, N, cordon
    T, M = k.T, k.M; T.unidad = u = .0005; T.colocar('h', 8, 8, 1.29, (40, 0, 160, 1560)); CUE, MET = k.r4(240, 8, 700, 500), k.r4(240, 540, 700, 300); k.metal(MET); Y = .105 + 1540 * u * .98
    def trenza(d, m): d.cuero_(m, 0, 1, 0, .9, 0); b = (d.F / d.AL * 9 + d.C / d.AN) % 1; d.h += 6 * np.sin(np.pi * b)**.5; d.col *= (.45 + .6 * np.sin(np.pi * b)**.5)[..., None]
    k.rect_de(CUE, trenza); T.mapas['h'] = lambda c, f, h: np.stack([(c - 100) * u * 1.05, -h * u, Y - f * u * .98], -1); k.cara('hoja', 'h', M['h'], 2600); T.piezas[-1]['doble'] = 1
    k.tira('guarda', cordon([(x, 0, .098 + .010 * abs(x / .1)**2) for x in np.linspace(-.102, .102, 13)], np.array([.004, .0125, .0125, .0095, .0095, .0105, .0135, .0105, .0095, .0095, .0125, .0125, .004])), (25, 11), (161, 41), MET)
    k.tira('mango', cordon([(0, 0, z) for z in np.linspace(.090, -.088, 13)], .0150), (13, 13), (161, 65), CUE); formas.esfera(T, 'pomo', (0, 0, -.106), (.024, .0135, .024), MET)
    for i, z in enumerate((.084, -.082)): k.tira(f'virola{i}', cordon([(0, 0, z + d) for d in (-.006, 0, .006)], .0182), (3, 13), (21, 49), MET)
    A = N['agarre']['espada']; mano, loc = C4 @ np.array(A['mano']) @ C4.T, C4 @ np.array(A['local']) @ C4.T; T.padres['Mano_Espada'] = ('hand_R', mano); T.montar('Espada_Dragon' + SUF, k.igual, distancia_ao=.03, px=u); T.pintar(tinta=k.TINTAS); T.exportar({'Mano_Espada': (loc, False)})


def _rodela(k):
    from enrollar import C4, N, cordon
    T, M, H = k.T, k.M, k.H; T.unidad = u = .00074; T.colocar('f', 8, 8, 1.72, (4, 4, 816, 816)); T.colocar('b', 1420, 8, .72, (4, 4, 816, 816)); CUE = k.r4(1420, 620, 600, 300); k.cuero(CUE, .8)
    f = lambda c, q, h, s: np.stack([(c - 410) * u, -(.120 - (((c - 410) * u)**2 + ((q - 410) * u)**2) / 1.5 + s + h * u * .75), (410 - q) * u], -1); T.mapas['f'] = lambda c, q, h: f(c, q, h, 0); T.mapas['b'] = lambda c, q, h: f(c, q, -np.asarray(h) * .6, -.018)
    k.cara('cara', 'f', M['f'], 9000, canto=48); T.anadir('dorso', lambda p: T.lamina('b', M['b'], H['b'], T.uv('b'), p), 1500); T.piezas[-1]['grupo'] = ''
    k.tira('asa', cordon([(0, .052, z) for z in (-.0851, -.085, -.04, 0, .04, .085, .0851)], (0, .016, .016, .016, .016, .016, 0)), (7, 13), (41, 49), CUE)
    for s in (1, -1): k.tira(f'soporte{s}', cordon([(0, .058, s * .078), (0, .02, s * .080), (0, -.04, s * .086), (0, -.100, s * .092)], .0085), (9, 9), (41, 33), CUE)
    A = N['agarre']['escudo']; T.padres['Mano_Escudo'] = (A['hueso'], C4 @ np.array(A['mano']) @ C4.T); T.montar('Escudo_Dragon' + SUF, k.igual, distancia_ao=.06, px=u); T.pintar(tinta=k.TINTAS); T.exportar({'Mano_Escudo': (C4 @ np.array(A['local']) @ C4.T, False)})


FORMAS = {'corona': _capacete, 'espada': _espada, 'escudo': _rodela}


def rampas(T):
    T.BRASA = False
    T.ACERO_R = [(0, '#070809'), (.35, '#1d1f21'), (.62, '#3d4043'), (.84, '#6b6e71'), (1, '#b6b8b8')]                                   # hierro
    T.PLATA_R = [(0, '#0e1012'), (.35, '#383c40'), (.62, '#6c7277'), (.84, '#a7adb1'), (1, '#e6eaec')]
    T.ORO_R = [(0, '#14110e'), (.3, '#4a433a'), (.58, '#857a69'), (.8, '#b5a991'), (.94, '#dcd2bb'), (1, '#f4eee0')]                      # hierro pulido por el uso
    T.CUERO_R = [(0, '#050302'), (.35, '#140b06'), (.65, '#2c1a0f'), (.88, '#4e3220'), (1, '#8a6547')]
