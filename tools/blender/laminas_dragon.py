"""Los dibujos del ★ Caballero Dragón: obsidiana, bronce viejo, escamas y brasa. Diseño propio, sin hoja de referencia.

Se dibuja en los mismos lienzos que los demás conjuntos (columnas, filas y altura en píxeles); crear_conjunto_dragon.py los enrolla
sobre el cuerpo. La capa «gema» es la brasa: el taller la pinta encendida.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator

from dibujo import ORO, dentro
from hoja_placas import suave
from laminas_arquero import ambos, curva, simetrica
from laminas_orco import HIERRO, Hierro

SANGRE, NOCHE, FUEGO = (np.array(c) for c in ((.085, .005, .007), (.030, .024, .027), (1., .42, .08)))


class Dragon(Hierro):
    def escamas(s, m, paso=44, nivel=0.0, largo=1.9, alto=8, tono=1.0, capa=None, col=None, sube=False):
        """Escamas en punta con quilla, que se pisan como tejas (sube: las de abajo pisan a las de arriba)."""
        s.placa(m, nivel, 6, 3, capa, col); b = m > .5; dy = paso * .62; L = dy * largo; F = -s.F if sube else s.F; Hh = np.zeros_like(s.C); luz = np.full_like(s.C, .35); puesto = np.zeros_like(b)
        j0 = np.floor(F / dy)
        for k in range(0, int(np.ceil(largo)) + 1)[::-1]:          # de la fila que cae más arriba (encima) a la más baja
            j = j0 - k; v = (F - j * dy) / L; u = s.C / paso - .5 * (j % 2); du = np.abs(u - np.round(u)) * 2; W = np.where(v < .30, 1.0, 1 - np.clip((v - .30) / .70, 0, 1)**1.7) * 1.02
            q = (v >= 0) & (v < 1) & (du < W) & ~puesto; e = np.clip((W - du) * paso * .5, 0, None); p = np.sqrt(np.clip(e / 5, 0, 1)); g = np.sin(np.round(u) * 12.9 + j * 78.2) * .5 + .5
            Hh = np.where(q, alto * (.25 + .75 * v) * (.55 + .45 * p) + alto * .45 * np.clip(1 - du * 2.2, 0, 1) * (.3 + .7 * v), Hh); luz = np.where(q, (.50 + .55 * v) * (.62 + .38 * p) * (.86 + .28 * g) + .35 * suave(4.5, 1.2, e) * (v > .25), luz); puesto |= q
        s.h += np.where(b, Hh, 0); s.col = np.where(b[..., None], s.col * (luz * tono)[..., None], s.col)

    def escudos(s, m, n, X, ancho, y0, y1, nivel=6, pico=26, paso=5, rib=0, brasa=False):
        """Placas de vientre de reptil: bandas en pico, la de arriba encima. ancho: función de la fila."""
        a = (y1 - y0) / n; M = np.zeros_like(s.C)
        for i in range(n)[::-1]:
            t, f = y0 + a * i - a * .3, y0 + a * (i + 1); q = s.poli([(X - ancho(t), t), (X, t + pico * .5), (X + ancho(t), t), (X + ancho(f), f - pico * .4), (X, f + pico), (X - ancho(f), f - pico * .4)]) * m
            s.chapa(q, nivel + (n - i) * paso, 13, 9, rib, gasto=.7); fin = dentro(q); z = (q > .5) * (s.F > f - pico * .5 - 14)
            if brasa: s.brasa_zona(suave(9, 4, fin) * z * .95); s.h -= 6 * suave(10, 5, fin) * z; s.arista(X, 10, ancho(f) * .5, q); M = np.maximum(M, q)
        return M

    def brasa_zona(s, k):
        k = np.clip(k, 0, 1); s._capa(k, FUEGO * (.30 + .32 * k)[..., None], gema=1.0)

    def grieta_viva(s, P, w=3.0, donde=None):
        """Grieta por la que asoma la brasa: surco negro con el fondo encendido."""
        W = np.interp(np.linspace(0, 1, len(P)), [0, .15, 1], [w, w, .5]); s.trazo(P, W + 2.2, -3.0, donde, NOCHE, None, 0); s.trazo(P, W, .4, donde, FUEGO * .62, 'gema', 0)

    def rayo(s, x, y, ang, largo, w=3.0, donde=None, ramas=2):
        """Grieta quebrada que sale de (x, y)."""
        n = 7; a = np.radians(ang) + s.g.uniform(-.5, .5, n); P = np.stack([x + np.cumsum(np.cos(a)) * largo / n, y + np.cumsum(np.sin(a)) * largo / n], 1); P = np.concatenate([[[x, y]], P]); s.grieta_viva(P, w, donde)
        for i in range(ramas): k = 2 + 2 * i; s.rayo(*P[k], ang + (38 if i % 2 else -38), largo * .38, w * .6, donde, 0) if k < len(P) else None

    def membrana(s, g):
        """Piel del ala entre dos huesos: hundida, rojo sangre, más clara en el centro."""
        e = dentro(g); k = (.62 + .55 * np.clip(e / 40, 0, 1)) * (s.base / HIERRO).mean(-1); s._capa(g, SANGRE * k[..., None], tela=1.0); s.h += np.where(g > .5, -4 - 9 * np.sqrt(np.clip(e / 26, 0, 1)) + 1.6 * np.sin(s.F / 15 + s.C / 40), 0)

    def zarpa(s, P, w, nivel, donde=None, tono=.92):
        """Garra: cono curvo de bronce, con la uña afilada en la punta."""
        P = np.asarray(P, float); u = np.linspace(0, 1, len(P)); W = w * (1 - u)**.75 * (.75 + .5 * np.sin(np.pi * np.clip(u * 1.5, 0, 1))) + .6; N = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
        f = s.poli(np.concatenate([P + N * W[:, None], (P - N * W[:, None])[::-1]]).tolist()); f = f if donde is None else f * donde; s.dorada(f, nivel, w * .95, w * .8, 0, tono); s.trazo(P[1:-1], np.linspace(w * .22, .6, len(P) - 2), 2.0, f); return f

    def esculpir(s, m, lineas, nivel=0.0, borde=4.0, pulido=1.6, col=None):
        """Relieve facetado: lineas = polilíneas (x, y, altura) que son las aristas y los valles; entre ellas, planos."""
        A = [];
        for T in lineas:
            T = np.asarray(T, float); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(T[:, :2], axis=0).T))]); k = np.linspace(0, L[-1], max(2, int(L[-1] / 7))); A.append(np.stack([np.interp(k, L, T[:, i]) for i in range(3)], 1))
        d = ndi.distance_transform_edt(m > .5); f, c = np.nonzero((d > 0) & (d <= 1.0)); A.append(np.stack([c, f, np.full(len(c), borde)], 1)[::5]); A = np.concatenate(A); _, i = np.unique(np.round(A[:, :2] / 3), axis=0, return_index=True); A = A[np.sort(i)]
        z = LinearNDInterpolator(A[:, :2], A[:, 2], borde)(s.C, s.F); z = ndi.gaussian_filter(z, pulido); s.placa(m, nivel, 3, 2, None, col); s.h += np.where(m > .5, z, 0)
        r = z - ndi.gaussian_filter(z, 9); s.col = np.where((m > .5)[..., None], s.col * np.clip(1 + .075 * r, .35, 1.55)[..., None], s.col); return z      # aristas pulidas por el uso y valles oscuros


def testa(d, X, Y, K, nivel=0, dientes=True):
    """Cabeza de dragón vista desde arriba, el hocico hacia abajo. Lienzo propio de 520 × 700, a escala K con su centro en (X, Y)."""
    p = lambda T: [(X + x * K, Y + (y - 350) * K, h * K * 1.15) if len(q) > 2 else (X + x * K, Y + (y - 350) * K) for q in T for x, y, h in [(*q, 0)[:3]]]; xy = lambda T: [(x * K, Y + (y - 350) * K) for x, y in T]
    if dientes:                                    # colmillos que asoman por el labio
        for x, y, a, l, w in ((128, 452, 28, 62, 13), (126, 508, 22, 50, 11), (120, 560, 34, 74, 16), (88, 640, 62, 56, 13), (48, 664, 80, 40, 10)):
            for s in (1, -1): t = np.linspace(0, 1, 9); g = np.radians(a + 34 * t); P = np.stack([X + s * K * (x - 8 + np.cumsum(np.cos(g)) * l / 9), Y + K * (y - 350 + np.cumsum(np.sin(g)) * l / 9)], 1); u = 1 - t; N = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); N /= np.linalg.norm(N, axis=1, keepdims=True); q = d.poli(np.concatenate([P + N * (w * K * u**.7)[:, None], (P - N * (w * K * u**.7)[:, None])[::-1]]).tolist()); d.placa(q, nivel + 2, w * K, w * K * .8, 'cuero', np.array([.80, .70, .55]))
    m = d.poli([(X + x, y) for x, y in curva(xy([(0, 24), (38, 6), (70, 40)]), xy([(70, 40), (128, 26), (214, -4)]), xy([(214, -4), (196, 70), (184, 118)]), xy([(184, 118), (214, 140), (258, 146)]), xy([(258, 146), (222, 190), (196, 220)]), xy([(196, 220), (222, 246), (250, 262)]), xy([(250, 262), (206, 294), (178, 316)]), xy([(178, 316), (196, 346), (212, 372)]), xy([(212, 372), (168, 388), (146, 402), (126, 452), (118, 510)]), xy([(118, 510), (128, 560), (118, 612), (80, 660), (34, 684), (0, 690)]))]
        + [(X - x, y) for x, y in curva(xy([(0, 24), (38, 6), (70, 40)]), xy([(70, 40), (128, 26), (214, -4)]), xy([(214, -4), (196, 70), (184, 118)]), xy([(184, 118), (214, 140), (258, 146)]), xy([(258, 146), (222, 190), (196, 220)]), xy([(196, 220), (222, 246), (250, 262)]), xy([(250, 262), (206, 294), (178, 316)]), xy([(178, 316), (196, 346), (212, 372)]), xy([(212, 372), (168, 388), (146, 402), (126, 452), (118, 510)]), xy([(118, 510), (128, 560), (118, 612), (80, 660), (34, 684), (0, 690)]))[::-1]])
    L = [p([(0, 24, 30), (0, 110, 62), (0, 200, 80), (0, 262, 74), (0, 300, 60), (0, 380, 78), (0, 470, 82), (0, 560, 92), (0, 630, 84), (0, 676, 40)])]
    for s in (1, -1):
        g = lambda T: p([(s * x, y, h) for x, y, h in T])
        L += [g([(16, 296, 74), (44, 268, 100), (90, 232, 112), (140, 178, 104), (176, 104, 74), (208, 10, 22)]),      # arco de la ceja, hasta su cuerno
              g([(30, 226, 66), (72, 176, 70), (112, 110, 50), (134, 50, 28)]), g([(36, 60, 44), (44, 130, 56), (38, 200, 64)]),
              g([(38, 306, 56), (70, 282, 34), (116, 246, 30), (152, 208, 40)]),                                          # cuenca del ojo
              g([(48, 340, 74), (92, 312, 80), (140, 268, 74), (180, 212, 56), (246, 150, 12)]),                          # pómulo y sus púas
              g([(96, 344, 56), (144, 306, 56), (190, 278, 40), (238, 263, 12)]), g([(104, 372, 48), (150, 360, 40), (202, 371, 12)]), g([(150, 238, 44), (190, 222, 20)]), g([(128, 330, 42), (172, 318, 18)]),
              g([(34, 340, 74), (44, 420, 82), (54, 500, 92), (74, 548, 104), (72, 592, 100), (44, 640, 82)]),               # lomo del hocico y aleta
              g([(20, 420, 68), (26, 500, 74), (30, 570, 82)]), g([(82, 420, 52), (90, 490, 54), (104, 540, 62), (108, 596, 48)]), g([(112, 440, 40), (112, 500, 38)])]
    z = d.esculpir(m, L, nivel, 5 * K, 1.8 * max(K, .6)); y = lambda v: Y + (v - 350) * K
    for s in (1, -1):
        o = d.poli([(X + s * x * K, y(v)) for x, v in curva([(46, 300), (84, 262), (138, 222)], [(138, 222), (128, 262), (92, 292), (46, 300)])]); d._entintar(np.where(o < .5, ndi.distance_transform_edt(o < .5), 0), 9 * K, .75); d._capa(o, FUEGO * (.42 + .58 * np.exp(-(np.hypot(np.abs(d.C - X) - 94 * K, d.F - y(262)) / (24 * K))**2))[..., None], gema=1.0); d.h += np.where(o > .5, 8 * K * np.sqrt(np.clip(dentro(o) / (12 * K), 0, 1)), 0)
        d.trazo([(X + s * 104 * K, y(240)), (X + s * 90 * K, y(284))], [1.5 * K, 5 * K, 1.5 * K], 1, o, NOCHE, None, 0)                                  # pupila rasgada
        q = d.poli([(X + s * x * K, y(v)) for x, v in curva([(62, 566), (92, 560), (100, 588), (72, 600), (62, 566)])]); d._capa(q, NOCHE * np.ones((d.AL, d.AN, 1))); d.h -= 14 * K * ndi.gaussian_filter(q, 2)
        for i in range(5): v = 420 + i * 26; d.grabar([(X + s * a * K, y(b)) for a, b in curva([(6, v + 10), (28, v), (46, v + 12)])], 1.6 * max(K, .7), m)     # arrugas del hocico
    e = ndi.gaussian_filter(d.poli([(X + x, v) for x, v in xy([(-60, 40), (60, 40), (120, 60), (70, 180), (0, 250), (-70, 180), (-120, 60)])]), 6) * m           # escamas finas en la frente
    t = Dragon(d.AN, d.AL, 5); t.escamas(np.ones_like(e), 40 * K, 0, 1.9, 7 * K, 1.0); d.h += t.h * e; k = t.col.mean(-1) / t.base.mean(-1); d.col *= (1 + e * (k - .8) * .8)[..., None]
    return m


def peto():
    """Delante («f») y detrás («b»). Columnas: 4,9 px por grado; filas: 0,5 mm."""
    X0 = 480; yy = lambda v: (v - 384) * 2.08; xx = lambda x: np.sign(x) * (1.90 * abs(x) + .0015 * x * x); p = lambda T: [(xx(x), yy(y)) for x, y in T]; D, M = {}, {}; W = lambda P, q: [(X0 + q * x, y) for x, y in curva(p(P))]
    d = Dragon(960, 1010, 71); m = d.poli([(4, 0), (956, 0), (956, 1008), (4, 1008)]); d.escamas(m, 40, 0, 1.9, 8, .85)
    c = d.poli(simetrica(X0, p([(0, 600), (128, 600)]), curva(p([(128, 680), (108, 735), (98, 780), (100, 870)])), p([(100, 870), (0, 870)])))
    d.escudos(c, 6, X0, lambda f: np.interp(f, [yy(620), yy(740), yy(870)], [xx(104), xx(78), xx(76)]), yy(630), yy(866), 8, 26, 4, 0, True)
    for q in (1, -1): d.filete(W([(126, 676), (106, 735), (94, 780), (96, 872)], q), 6, None, 6)
    t = d.poli(simetrica(X0, p([(0, 370), (205, 370)]), curva(p([(205, 370), (190, 450), (189, 530), (204, 610), (208, 716)])), curva(p([(208, 716), (182, 684), (156, 676), (150, 700)])), curva(p([(150, 700), (128, 660), (104, 650), (92, 676)])), curva(p([(92, 676), (74, 642), (52, 636), (40, 662)])), p([(40, 662), (0, 716)])))
    d.chapa(t, 34, 14, 10, 0, gasto=.8); hs = [((178, 396), (184, 520), (208, 716)), ((172, 396), (164, 540), (150, 700)), ((164, 398), (128, 520), (92, 676)), ((150, 400), (84, 500), (40, 662)), ((140, 398), (60, 440), (20, 520))]
    for q in (1, -1):                              # ala plegada: huesos de bronce y membrana hundida entre ellos
        R = [np.array(W(P, q)) for P in hs]
        for a, b in zip(R[:-1], R[1:]): g = d.poli(np.concatenate([a, b[::-1]]).tolist()) * t; d.membrana(g)
        for a, b in zip(R[:-1], R[1:]):            # nervios de la membrana
            for k in (.33, .66): d.grabar((a * (1 - k) + b * k)[6:-3], 1.4, t)
        for i, P in enumerate(R): d.filete(P, np.linspace(9 - i * .5, 3.5, len(P)), t, 10)
        d.zarpa(W([(166, 408), (160, 384), (140, 372)], q), 13, 48)
    d.ribete(t, 13, 6)
    e = d.poli(simetrica(X0, curva(p([(0, 384), (36, 400), (52, 460), (50, 530)])), curva(p([(50, 530), (40, 600), (18, 670), (0, 730)])))); d.chapa(e, 52, 20, 13, 13); d.arista(X0, 16, 80, e)         # esternón
    G = d.poli([(X0 + x, yy(536) + y) for x, y in simetrica(0, curva([(0, -92), (34, -50), (48, 0)], [(48, 0), (34, 56), (0, 116)]))]); d.dorada(d.poli([(X0 + x * 1.32, yy(536) + y * 1.20) for x, y in simetrica(0, curva([(0, -92), (34, -50), (48, 0)], [(48, 0), (34, 56), (0, 116)]))]), 66, 12, 9)
    for q in (1, -1):
        for a, l in ((-76, 210), (72, 230), (84, 330)): g = np.radians(a); d.rayo(X0 + q * 62 * np.cos(g), yy(536) + 104 * np.sin(g), a if q > 0 else 180 - a, l, 3.6, e * (dentro(e) > 15), 3)
    k = np.hypot((d.C - X0) / 48, (d.F - yy(540)) / 104); b = G > .5; fac = np.abs(np.sin(3 * np.arctan2(d.F - yy(540), d.C - X0))); d._capa(G, FUEGO * (np.clip(1.05 - .80 * k, .12, 1)**1.3 * (.55 + .45 * fac))[..., None], gema=1.0); d.h += np.where(b, 30 * np.sqrt(np.clip(1 - k * k, 0, 1)) + 4 * fac * (1 - np.clip(k, 0, 1)), 0); d._entintar(np.where(b, dentro(G) - .5, 0), 2.4, .8)
    for q in (1, -1):                              # garras que sujetan el corazón
        for P, w in (([(72, -100), (62, -54), (24, -22)], 15), ([(74, 74), (50, 62), (18, 46)], 13)): d.zarpa([(X0 + q * x, yy(536) + y) for x, y in curva(P)], w, 92)
    d.zarpa([(X0, yy(536) + v) for v in np.linspace(-150, -46, 10)], 17, 92); d.zarpa([(X0, yy(536) + v) for v in np.linspace(172, 74, 10)], 14, 92); D['f'], M['f'] = d, m > .5
    d = Dragon(960, 1010, 72); m = d.poli([(4, 0), (956, 0), (956, 1008), (4, 1008)]); d.escamas(m, 40, 0, 1.9, 8, .85)                                                                 # espalda
    t = d.poli(simetrica(X0, p([(0, 370), (205, 370)]), curva(p([(205, 370), (190, 450), (189, 540), (204, 620), (208, 722)])), curva(p([(208, 722), (176, 690), (146, 684), (136, 706)])), curva(p([(136, 706), (112, 664), (84, 650), (66, 672)])), p([(66, 672), (0, 700)]))); d.chapa(t, 30, 14, 10, 0, gasto=.8)
    hs = [((186, 392), (186, 540), (208, 722)), ((178, 392), (160, 560), (136, 706)), ((164, 394), (112, 520), (66, 672)), ((150, 396), (74, 470), (30, 600))]
    for q in (1, -1):
        R = [np.array(W(P, q)) for P in hs]
        for a, b in zip(R[:-1], R[1:]): g = d.poli(np.concatenate([a, b[::-1]]).tolist()) * t; d.membrana(g); [d.grabar((a * (1 - k) + b * k)[6:-3], 1.4, t) for k in (.33, .66)]
        for i, P in enumerate(R): d.filete(P, np.linspace(9 - i * .5, 3.5, len(P)), t, 10)
    d.ribete(t, 13, 6); z = d.poli(simetrica(X0, p([(0, 380), (30, 380), (34, 640), (26, 868), (0, 868)]))); d.placa(z, 34, 8, 5, None, d.base * .5); d.brasa_zona(z * suave(15, 5, np.abs(d.C - X0)) * .9)
    for i in range(11)[::-1]:                      # vértebras
        v = 384 + 44 * i; w = np.interp(v, [384, 520, 868], [40, 48, 32]); q = d.poli(simetrica(X0, p([(0, v), (w * .62, v + 4), (w, v + 14)]), p([(w * .86, v + 34), (w * .30, v + 40), (0, v + 56)]))); d.dorada(q, 46 + (11 - i) * .6, 12, 9, 0, .92) if i % 11 == 99 else d.chapa(q, 48, 12, 9, 6, gasto=.9); d.h += np.where(q > .5, 26 * np.clip(1 - np.abs(d.C - X0) / 26, 0, 1) * suave(yy(v), yy(v + 46), d.F), 0)
    D['b'], M['b'] = d, m > .5; return D, M


def gola():
    """Cuello alto de escamas con el borde almenado de púas, y hombros de placas (550 = delante)."""
    d = Dragon(1100, 460, 73); m = d.poli([(0, 4), (420, 4), *curva([(420, 4), (490, 30), (550, 74)]), *curva([(550, 74), (610, 30), (680, 4)]), (1100, 4), (1100, 456), (0, 456)]); d.escamas(m, 46, 0, 1.9, 9, .9, sube=False)
    P = curva([(-10, 222), (170, 214), (330, 230), (450, 270), (550, 330)], [(550, 330), (650, 270), (770, 230), (930, 214), (1110, 222)]); q = d.poli([(-10, 470), (1110, 470)] + P[::-1]) * m; d.chapa(q, 12, 12, 8, 0, gasto=.8); d.filete(P, 9, m, 8); d.ribete(m, 14, 6, donde=d.F < 200); d.trazo([(-10, 446), (1110, 446)], 9, 6, m)
    for s in (1, -1):
        for x in (110, 220, 330, 440, 520): y = np.interp(x, [0, 220, 550], [330, 226, 214]); d.zarpa([(550 + s * (x + u * 10), v) for u, v in zip(np.linspace(0, 1, 9), np.linspace(y + 4, y + 118, 9))], 15, 24, q)
    d.zarpa([(550, v) for v in np.linspace(322, 440, 9)], 20, 26, q); return dict(g=d), dict(g=m > .5)


def hombrera():
    """Cabeza de dragón que muerde el hombro («a») y tres láminas de escudos («l»)."""
    X = 310; d = Dragon(620, 560, 74); m0 = d.poli(simetrica(X, [(0, 4), (304, 4)], [(304, 4), (304, 330)], curva([(304, 330), (268, 356), (236, 340)]), curva([(236, 340), (214, 392), (170, 400)]), [(170, 400), (0, 400)])); d.escamas(m0, 50, 0, 1.9, 9, .9); d.ribete(m0, 12, 6)
    m = testa(d, X, 290, .78, 16); D, M = dict(a=d), dict(a=np.maximum(m0 > .5, d.al)); l = Dragon(420, 420, 75); Z = np.zeros((l.AL, l.AN))
    for i, (a, b, w) in enumerate(((246, 402, 176), (132, 284, 182), (6, 166, 186))):
        q = l.poli(simetrica(210, [(0, a), (w, a)], curva([(w, b - 40), (w - 26, b - 8), (w - 52, b - 34)]), curva([(w - 52, b - 34), (w - 86, b + 2), (w - 120, b - 24)]), [(w - 120, b - 24), (0, b + 14)])); l.chapa(q, 12.0 * i, 12, 8, 9, 5, gasto=.8); l.arista(210, 9, 46, q)
        for s in (1, -1): l.grabar([(210 + s * (w - 22), a + 60), (210 + s * (w - 26), b - 30)], 1.8, q); l.grabar([(210 + s * (w - 84), a + 60), (210 + s * (w - 86), b - 24)], 1.8, q)
        Z = np.maximum(Z, q)
    D['l'], M['l'] = l, Z > .5; return D, M


def aro_ojo(d, X, Y, K, m0=None):
    """El ojo del dragón: iris de brasa con la pupila rasgada, entre dos párpados de escamas y con garras de bronce que lo sujetan."""
    al = lambda k: d.poli([(X + x * K * k, Y + y * K * k) for x, y in curva([(-150, 20), (-90, -66), (20, -84), (150, -26)], [(150, -26), (90, 62), (-30, 76), (-150, 20)])])
    d.dorada(al(1.30), 22, 14, 10); d.chapa(al(1.16), 30, 16, 12, 0); o = al(.92); r = np.hypot((d.C - X) / (92 * K), (d.F - Y) / (84 * K)); a = np.arctan2(d.F - Y, d.C - X); f = .62 + .34 * np.sin(a * 23 + 3 * np.sin(a * 5)) * suave(.15, .5, r)
    d._capa(o, FUEGO * (np.clip(1.30 - 1.05 * r, .05, 1.2)**1.4 * f)[..., None], gema=1.0); b = o > .5; d.h += np.where(b, 26 * K * np.sqrt(np.clip(dentro(o) / (70 * K), 0, 1)), 0); d._entintar(np.where(b, dentro(o) - .5, 0), 6 * K, .85)
    d.trazo([(X, Y - 78 * K), (X, Y), (X, Y + 74 * K)], [2 * K, 17 * K, 2 * K], 0, o, NOCHE * .4, None, 0); b = np.hypot((d.C - X + 34 * K) / (15 * K), (d.F - Y + 34 * K) / (11 * K)); d._capa(np.clip((1 - b) * 9, 0, 1), np.array([1., .85, .6]) * np.ones((d.AL, d.AN, 1)), gema=1.0)
    for s in (1, -1):
        for x, y, tx, ty, w in ((150, -96, 84, -44, 15), (60, -128, 34, -70, 14), (150, 88, 84, 42, 15), (56, 122, 32, 66, 14)): d.zarpa(curva([(X + s * x * K, Y + y * K), (X + s * (x * .86 + tx * .2) * K, Y + (y * .7 + ty * .1) * K), (X + s * tx * K, Y + ty * K)]), w * K, 66)
    return al(1.30)


def brazal():
    """Placa de fuera («p»), manga de escamas («g») y dorso de la mano con garras («n»)."""
    X = 200; d = Dragon(400, 760, 76); K = 2.45; h = lambda T: [(x * K, 6 + (y - 700) * K) for x, y in T]; y = lambda v: 6 + (v - 700) * K
    m = d.poli(simetrica(X, h([(0, 700), (26, 732), (66, 738)]), curva(h([(66, 738), (76, 800), (70, 840), (60, 870)])), h([(60, 870), (68, 884), (50, 910), (56, 930), (44, 972), (0, 1000)]))); d.escamas(m, 46, 0, 1.9, 9, .95)
    for i, (a, b, w) in enumerate(((880, 994, 50), (800, 912, 60), (704, 836, 70))):
        q = d.poli(simetrica(X, h([(0, a), (w * .62, a + 24)]), curva(h([(w * .62, a + 24), (w * .74, b - 60), (w * .50, b - 36)])), h([(w * .50, b - 36), (0, b)]))) * m; d.chapa(q, 14 + 9 * i, 13, 9, 9, gasto=.8); d.arista(X, 16, 70, q)
        for s in (1, -1): d.grabar([(X + s * x * K, y(v)) for x, v in curva([(w * .44, a + 40), (w * .50, b - 64), (w * .26, b - 34)])], 1.7, q)
    d.ribete(m, 13, 7); g = Dragon(1100, 560, 77); q = g.poli([(0, 26), (550, 4), (1100, 26), (1100, 530), (550, 552), (0, 530)]); g.escamas(q, 44, 0, 1.9, 8, .85); g.ribete(q, 15, 6)
    for v in (150, 390): g.banda([(-10, v), (300, v + 6), (550, v + 8), (800, v + 6), (1110, v)], 40, tela=NOCHE * 1.4, remaches=22)
    n = Dragon(560, 380, 78); M = np.zeros((n.AL, n.AN)); w = n.poli(simetrica(280, [(0, 90), (176, 90)], [(176, 90), (184, 250), (176, 300)], [(176, 300), (0, 306)])); n.escamas(w, 40, 0, 1.9, 8, 1.0); M = np.maximum(M, w)
    for i, (a, b, e) in enumerate(((60, 190, 178), (6, 112, 176))): q = n.poli(simetrica(280, [(0, a), (e, a)], [(e + 6, b - 56), (0, b)])); n.chapa(q, 8 + 8 * i, 10, 6, 11, gasto=.8); n.arista(280, 10, 70, q); M = np.maximum(M, q)
    for i in range(4):
        c = 280 + (i - 1.5) * 86; e = np.hypot((n.C - c) / 41, (n.F - 312) / 46); q = np.clip((1 - e) * 40 + .5, 0, 1); n.chapa(q, 6, 26, 16, 0, gasto=.9); n.h += 14 * np.sqrt(np.clip(1 - e * e, 0, 1)); M = np.maximum(M, q); n.zarpa([(c, v) for v in np.linspace(268, 352, 9)], 14, 26, None)
    return dict(p=d, g=g, n=n), dict(p=m > .5, g=g.al.copy(), n=M > .5)


def cinturon():
    """Cinto de placas («f» delante, «b» detrás), el ojo del dragón («m»), punta («v») y guardarriñones («z»)."""
    D, M = {}, {}
    for k in 'fb':
        d = Dragon(1280, 240, 79 + (k == 'b')); m = d.poli([(0, 40), (640, 34), (1280, 40), (1280, 206), (640, 210), (0, 206)]); d.escamas(m, 40, 0, 1.9, 7, .8); d.ribete(m, 13, 6)
        for i in range(6, -1, -1):
            for s in ((1, -1) if i else (1,)):
                c = 640 + s * i * 104; q = d.poli([(c - 44, 54), (c, 42), (c + 44, 54), (c + 50, 122), (c + 40, 190), (c, 204), (c - 40, 190), (c - 50, 122)]); d.chapa(q, 12, 12, 8, 7, gasto=.8); d.arista(c, 12, 44, q); d.zarpa([(c, v) for v in np.linspace(74, 178, 9)], 12, 26)
        D[k], M[k] = d, m > .5
    d = Dragon(480, 480, 81); q = d.poli([(240 + x, 240 + v) for x, v in simetrica(0, [(0, -196), (60, -150), (150, -176), (170, -108), (232, -60)], [(232, -60), (196, 0), (226, 70), (160, 96)], [(160, 96), (130, 160), (66, 150), (0, 224)])]); d.chapa(q, 0, 18, 13, 13, gasto=.8); d.arista(240, 14, 60, q); o = aro_ojo(d, 240, 236, 1.08); D['m'], M['m'] = d, np.maximum(q, o) > .5
    d = Dragon(560, 300, 82); m = d.poli([(4, 4), (280, 150), (556, 4), (540, 90), (430, 150), (400, 210), (330, 226), (280, 292), (230, 226), (160, 210), (130, 150), (20, 90)]); d.chapa(m, 0, 13, 9, 11, gasto=.8); d.arista(280, 14, 50, m); [d.zarpa([(280 + s * (220 - 130 * t), 96 + 90 * t) for t in np.linspace(0, 1, 9)], 13, 12, m) for s in (1, -1)]; D['v'], M['v'] = d, m > .5
    d = Dragon(520, 420, 83); Z = np.zeros((d.AL, d.AN))
    for i, (a, b) in enumerate(((160, 400), (6, 250))): q = d.poli(simetrica(260, [(0, a), (242, a)], curva([(242, a), (244, b - 130), (200, b - 92), (170, b - 116)]), curva([(170, b - 116), (120, b - 40), (70, b - 66)]), [(70, b - 66), (0, b)])); d.chapa(q, 12 * i, 12, 8, 12, gasto=.8); d.arista(260, 18, 60, q); Z = np.maximum(Z, q); [d.grabar([(260 + s * x, v) for x, v in curva([(20, a + 40), (90, b - 150), (150, b - 130)])], 1.8, q) for s in (1, -1)]
    D['z'], M['z'] = d, Z > .5; return D, M


def jirones(d, m0, y0, prof, n, semilla):
    """Borde de abajo deshilachado: devuelve la máscara con picos rotos desde la fila y0."""
    g = np.random.default_rng(semilla); x = np.arange(d.AN); k = np.linspace(0, d.AN, n * 2 + 1); v = np.where(np.arange(n * 2 + 1) % 2 == 0, 0, 1) * g.uniform(.45, 1, n * 2 + 1); fino = ndi.gaussian_filter1d(g.normal(0, 1, d.AN), 1.2) * 5; lim = y0 + prof * np.interp(x + 6 * np.sin(x / 9.), k, v) + fino; m = m0 * np.clip(lim[None] - d.F + .5, 0, 1)
    for i in range(n):                             # rajas largas
        c, l, w = g.uniform(.08, .92) * d.AN, g.uniform(.6, 1.6) * prof, g.uniform(3, 6); m = m * (1 - d.poli([(c - w, d.AL + 9), (c + g.uniform(-14, 14), y0 - l), (c + w, d.AL + 9)]))
    return m


def falda():
    """Paños rojo sangre rasgados («d» delante, «b» detrás), faldar de escamas («q») y tres placas por cadera («p», «t», «k»)."""
    D, M = {}, {}
    for k, (w, h, y0, prof, n, s_) in dict(d=(400, 900, 740, 150, 4, 5), b=(660, 760, 610, 146, 6, 8)).items():
        d = Dragon(w, h, 84); a = 14 if k == 'd' else 52; m = jirones(d, d.poli([(a, 4), (w - a, 4), (w - 8, h * .6), (w - 8, h), (8, h), (8, h * .6)]), y0, prof, n, s_); g = ndi.gaussian_filter(d.g.random((h, w)), 5); g = (g - g.mean()) / g.std()
        baja = suave(h * .45, h * .98, d.F); d.pano(m, SANGRE * 1.25, 0, 5, 3); d.col *= ((1 - .72 * baja) * (1 + .10 * g))[..., None]; d.h += np.where(m > .5, 3.5 * np.sin(d.C / 26 + .6 * np.sin(d.F / 120)) * suave(0, 300, d.F), 0); X = w / 2
        e = dentro(d.poli([(a, 4), (w - a, 4), (w - 8, h * .6), (w - 8, h + 90), (8, h + 90), (8, h * .6)])); [d._capa(suave(q + 2.5, q + 1.5, np.abs(e - c)) * m, ORO * (1 - .5 * baja)[..., None], oro=1.0) for c, q in ((16, 3), (27, .6))]
        S_ = d.poli(simetrica(X, [(0, 0)], [(0, 0)])) * 0; y1 = h * (.40 if k == 'd' else .42); K = .52 if k == 'd' else .74               # el emblema: cabeza y alas de dragón bordadas en bronce
        def borda(P, a_, b_): d.trazo(P, np.linspace(a_, b_, len(P)), 2.4, m, ORO * .75, 'oro', 0)
        for s in (1, -1):
            f = lambda T: [(X + s * x * K, y1 + v * K) for x, v in curva(T)]
            for T, a_, b_ in (([(14, 150), (60, 20), (120, -60), (250, -150)], 8, 3), ([(250, -150), (270, -40), (250, 80)], 6, 1.5), ([(236, -120), (200, 0), (190, 120)], 5, 1.5), ([(210, -120), (140, 20), (120, 140)], 5, 1.5), ([(250, 80), (222, 44), (190, 120)], 4, 2), ([(190, 120), (158, 70), (120, 140)], 4, 2), ([(120, 140), (90, 100), (40, 170)], 4, 2),
                              ([(0, -30), (22, -70), (34, -120), (70, -180), (64, -240)], 6, 1.5), ([(0, 0), (30, -34), (52, -60)], 5, 1.5), ([(0, 300), (16, 220), (20, 150), (12, 40), (0, 0)], 7, 5), ([(0, 300), (30, 330), (10, 370), (0, 420)], 5, 1.5)): borda(f(T), a_ * K, b_ * K)
        D[k], M[k] = d, m > .5
    d = Dragon(1180, 560, 85); m = d.poli([(0, 0), (1180, 0), (1180, 552), (0, 552)]); d.escamas(m, 40, 0, 1.9, 8, .8); D['q'], M['q'] = d, m > .5
    for k, (w0, w1, b, pico) in dict(p=(196, 236, 320, 96), t=(232, 260, 326, 104), k=(240, 268, 350, 130)).items():
        d = Dragon(600, 380, 86 + ord(k) % 7); m = d.poli(simetrica(300, [(0, 4), (w0, 4)], [(w0, 4), (w1, b - pico)], curva([(w1, b - pico), (w1 - 50, b - pico + 20), (w1 - 90, b - pico + 60)]), curva([(w1 - 90, b - pico + 60), (w1 - 130, b - 44), (60, b - 30)]), [(60, b - 30), (0, b + 22)])); d.chapa(m, 0, 13, 8, 12, 6, gasto=.8); d.arista(300, 10, 80, m)
        z = d.poli(simetrica(300, [(0, 30), (w0 * .55, 40)], curva([(w0 * .55, 40), (w1 * .60, b - pico - 40), (60, b - 70)]), [(60, b - 70), (0, b - 34)])); z0 = z * (np.abs(d.C - 300) > 16); d.escamas(z, 44, 4, 1.9, 8, .9); d.filete(np.array(simetrica(300, [(0, 30), (w0 * .55, 40)], curva([(w0 * .55, 40), (w1 * .60, b - pico - 40), (60, b - 70)]), [(60, b - 70), (0, b - 34)])), 5, m)
        d.zarpa([(300, v) for v in np.linspace(b - 90, b + 12, 9)], 15, 30, m); D[k], M[k] = d, m > .5
    return D, M


def muslera():
    """Quijote: láminas en pico delante (columna 824) y escamas en lo demás; 550 es el lado de fuera."""
    d = Dragon(1100, 660, 87); m = d.poli([(0, 60), (1100, 60), (1100, 656), (0, 656)]); d.escamas(m, 44, 0, 1.9, 7, .8)
    for v in (400, 580): d.banda([(-10, v), (300, v + 6), (640, v)], 34, tela=NOCHE * 1.4, remaches=9); d.banda([(1000, v), (1110, v)], 34, tela=NOCHE * 1.4)
    X = 824
    for i, (a, b, w) in enumerate(((150, 330, 236), (270, 440, 240), (385, 545, 238), (490, 650, 232))[::-1]): q = d.poli([(X, a), (X + w, a + 60), (X + w - 8, b + 4), (X + 120, b - 10), (X + 70, b + 26), (X, b + 60), (X - 70, b + 26), (X - 120, b - 10), (X - w + 8, b + 4), (X - w, a + 60)]) * m; d.chapa(q, 8 + 9 * i, 12, 8, 9, gasto=.8); d.arista(X, 16, 110, q)
    return dict(m=d), dict(m=m > .5)


def bota():
    """Greba («f»), pantorrilla de escamas («b»), rodillera de cabeza de dragón («r»), aleta («w»), escarpe con garras («e») y talón («t»)."""
    D, M = {}, {}; X = 230; f = Dragon(460, 860, 88); m = f.poli(simetrica(X, [(0, 6), (150, 6)], curva([(150, 6), (190, 40), (208, 110), (212, 200)]), [(212, 200), (206, 420), (202, 700)], [(202, 700), (214, 800), (206, 822)], curva([(206, 822), (110, 790), (0, 744)]))); f.escamas(m, 40, 0, 1.9, 8, .95); f.ribete(m, 14, 7)
    for i, (a, b, w) in enumerate(((560, 752, 92), (400, 610, 98), (230, 450, 108), (30, 290, 120))): q = f.poli(simetrica(X, [(0, a), (w * .8, a + 36)], [(w * .8, a + 36), (w, b - 90), (w * .56, b - 62)], [(w * .56, b - 62), (0, b)])) * m; f.chapa(q, 12 + 7 * i, 13, 9, 8, gasto=.8); f.arista(X, 22, 80, q)
    D['f'], M['f'] = f, m > .5; b = Dragon(460, 860, 89); m = b.poli([(14, 30), (446, 30), (446, 822), (230, 850), (14, 822)]); b.escamas(m, 40, 0, 1.9, 8, .85); b.ribete(m, 14, 6)
    for v in (200, 430, 660): b.banda([(4, v), (230, v + 8), (456, v)], 38, tela=NOCHE * 1.4, remaches=9)
    D['b'], M['b'] = b, m > .5; r = Dragon(400, 800, 90); g = r.poli(simetrica(200, [(0, 330), (168, 420), (160, 560)], curva([(160, 560), (120, 590), (96, 650)]), [(96, 650), (60, 660), (0, 770)])); r.chapa(g, 0, 13, 9, 11, gasto=.8); r.arista(200, 14, 80, g); q = testa(r, 200, 316, .84, 24); D['r'], M['r'] = r, np.maximum(np.maximum(g, q) > .5, r.al)
    w = Dragon(330, 440, 91); O = np.array([40., 238.]); T = [(300, 20), (322, 130), (312, 236), (262, 330)]; B = [np.array(curva([O, (O + np.array(t)) / 2 + (0, -18), t])) for t in T]                   # aleta: abanico de huesos con membrana
    a = w.poli(np.concatenate([B[0], curva([T[0], (262, 96), T[1]]), curva([T[1], (266, 190), T[2]]), curva([T[2], (236, 262), T[3]]), B[3][::-1]]).tolist()); w.placa(a, 0, 6, 4); w.membrana(a); w.ribete(a, 7, 4); [w.filete(P, np.linspace(9, 3, len(P)), a, 9) for P in B]; q = np.clip(34 - np.hypot(w.C - O[0], w.F - O[1]) + .5, 0, 1); w.dorada(q, 18, 12, 8); w.remache(*O, 13); D['w'], M['w'] = w, np.maximum(a, q) > .5
    e = Dragon(1320, 660, 92); X = 660; m = e.poli([(428, 14), (892, 14), (892, 648), (428, 648)]); e.escamas(m, 40, 0, 1.9, 7, .85)                                                                 # pie: filas hacia la punta
    for i, (a, b_) in enumerate(((430, 660), (300, 480), (180, 350), (70, 230), (10, 120))): q = e.poli([(520, a), (X, a - 10), (800, a), (840, b_ - 60), (760, b_ - 40), (X, b_ + 14), (560, b_ - 40), (480, b_ - 60)]) * m; e.chapa(q, 6 + 6.0 * i, 12, 8, 9, 0, gasto=.8); e.arista(X, 16, 90, q)
    e.oscura(m, .66); D['e'], M['e'] = e, m > .5; t = Dragon(1320, 330, 93); m = t.poli([(418, 40), (660, 34), (902, 40), (902, 304), (418, 304)]); t.escamas(m, 40, 0, 1.9, 7, .85); q = t.poli([(500, 60), (660, 50), (820, 60), (790, 200), (660, 270), (530, 200)]); t.chapa(q, 8, 12, 8, 10, gasto=.8); D['t'], M['t'] = t, m > .5; return D, M


def corona():
    """Corona de cuernos: banda en pico con la gema de brasa («f» delante, «b» detrás). Los cuernos se ponen en volumen."""
    D, M = {}, {}; X = 550; y0, y1 = 322, 382; d = Dragon(1100, 420, 94)
    c = d.poli(simetrica(X, curva([(0, 60), (20, 170), (56, 232), (120, 256)]), curva([(120, 256), (150, 200), (150, 176)]), curva([(150, 176), (190, 240), (250, 262)]), curva([(250, 262), (290, 220), (294, 196)]), curva([(294, 196), (330, 270), (420, y0), (551, y0)]), [(551, y1)], curva([(551, y1), (300, y1), (150, 392), (0, 419)]))); d.chapa(c, 0, 12, 8, 9, 5, gasto=.8); d.arista(X, 14, 60, c)
    for s in (1, -1): d.filete([(X + s * x, y) for x, y in curva([(56, 330), (180, 318), (300, 326), (540, 350)])], np.linspace(8, 3, len(curva([(56, 330), (180, 318), (300, 326), (540, 350)]))), c, 6); [d.zarpa([(X + s * (x + u * 26), y) for u, y in zip(np.linspace(0, 1, 9), np.linspace(382, 316, 9))], 9, 14, c) for x in (150, 230, 310, 390, 470)]
    G = lambda k: d.poli([(X + x * k, 300 + y * k) for x, y in simetrica(0, curva([(0, -82), (28, -36), (34, 0)], [(34, 0), (24, 44), (0, 84)]))]); d.dorada(G(1.34), 16, 10, 7); o = G(1.); k = np.hypot((d.C - X) / 34, (d.F - 300) / 84); d._capa(o, FUEGO * (1.15 - .5 * k)[..., None], gema=1.0); d.h += np.where(o > .5, 20 * np.sqrt(np.clip(1 - k * k, 0, 1)), 0); d._entintar(np.where(o > .5, dentro(o) - .5, 0), 2.2, .8); D['f'], M['f'] = d, c > .5
    d = Dragon(1100, 420, 95); c = d.poli([(0, y0), (1100, y0), (1100, y1), (0, y1)]); d.chapa(c, 0, 9, 6, 9, 5, gasto=.8); [d.zarpa([(x, y) for y in np.linspace(374, 332, 9)], 9, 10, c) for x in range(70, 1100, 80)]; D['b'], M['b'] = d, c > .5; return D, M


def espada():
    """Mandoble: hoja negra con dientes y el alma encendida («h»), guarda de cabeza de dragón que escupe la hoja («g») y garra con brasa («q»)."""
    K = 1.9; cx = 130; d = Dragon(260, 1640, 96); y = lambda v: 10 + (1855 - v) * K; W = [(0, 1855), (12, 1816), (30, 1730), (37, 1640), (37, 1560), (47, 1530), (38, 1500), (38, 1400), (39, 1330), (52, 1296), (41, 1262), (42, 1180), (62, 1130), (44, 1104), (34, 1070), (28, 1010)]                 # (medio ancho, y de hoja)
    m = d.poli([(cx + x * K, y(v)) for x, v in W] + [(cx - x * K, y(v)) for x, v in W[::-1]]); e = dentro(m); d.placa(m, 0, 1, 0, 'plata', np.array([.30, .30, .33]) * (d.base / HIERRO)); d.h = np.where(m > .5, 1 + 15 * np.clip(e / 24, 0, 1), 0); d._entintar(np.where(m > .5, np.abs(e - 24) + .5, 0), 1.8, .5); d.col *= (1 + .9 * suave(20, 6, e) * (m > .5))[..., None]
    n = d.poli([(cx + x * K, y(v)) for x, v in ((0, 1770), (13, 1690), (17, 1400), (22, 1100), (20, 1010), (-20, 1010), (-22, 1100), (-17, 1400), (-13, 1690))]); d.placa(n, 10, 7, 5, None, HIERRO * .34); d.escamas(n * (d.F > y(1300)), 30, 8, 1.9, 5, .55)
    t = np.linspace(0, 1, 120); P = np.stack([cx + 7 * K * np.sin(t * 17) * (1 - t) * .6, y(1020 + 690 * t)], 1); d.grieta_viva(P, 5.5, n)                                    # el alma: grieta de brasa que se va cerrando
    for i, v in enumerate(range(1090, 1650, 62)): s = 1 if i % 2 else -1; d.rayo(cx, y(v), -62 if s > 0 else -118, 60, 2.6, n, 1)
    z = np.exp(-(np.abs(d.C - cx) / 22)**2) * (n > .5) * suave(y(1700), y(1100), d.F) * .16; d.brasa_zona(z * (d.gema < .3)); D, M = {'h': d}, {'h': m > .5}
    g = Dragon(1160, 480, 97); cx = 580; q = np.zeros((g.AL, g.AN))
    for s in (1, -1):                              # alas cortas a los lados
        O = np.array([cx + s * 60, 130.]); T = [(cx + s * 330, 300), (cx + s * 320, 200), (cx + s * 290, 110), (cx + s * 220, 40)]; B = [np.array(curva([O, (O + np.array(t)) / 2 + (0, 26), t])) for t in T]
        a = g.poli(np.concatenate([B[0], curva([T[0], (cx + s * 268, 222), T[1]]), curva([T[1], (cx + s * 262, 150), T[2]]), curva([T[2], (cx + s * 220, 96), T[3]]), B[3][::-1]]).tolist()); g.placa(a, 0, 6, 4); g.membrana(a); g.ribete(a, 8, 5); [g.filete(P, np.linspace(11, 4, len(P)), a, 9) for P in B]; q = np.maximum(q, a)
    t = testa(g, cx, 226, .62, 26); D['g'], M['g'] = g, g.al | (np.maximum(q, t) > .5)
    g = Dragon(300, 330, 98); m = g.poli(simetrica(150, [(0, 14), (60, 40), (110, 130)], [(110, 130), (84, 240), (64, 322)], [(64, 322), (0, 322)])); g.dorada(m, 0, 18, 12); k = np.hypot((g.C - 150) / 62, (g.F - 140) / 74); o = np.clip((1 - k) * 60, 0, 1); g._capa(o, FUEGO * (1.15 - .5 * k)[..., None], gema=1.0); g.h += np.where(o > .5, 40 * np.sqrt(np.clip(1 - k * k, 0, 1)), 0); g._entintar(np.where(o > .5, dentro(o) - .5, 0), 2.4, .8)
    for x0, x1 in ((96, 30), (0, 0), (-96, -30)): g.zarpa(curva([(150 + x0 * .7, 262), (150 + x0 * 1.05, 150), (150 + x1, 50)]), 17, 40)
    g.trazo([(78, 296), (222, 296)], 9, 7, m); D['q'], M['q'] = g, m > .5; return D, M


TODAS = dict(peto=peto, hombrera=hombrera, brazal=brazal, cinturon=cinturon, falda=falda, muslera=muslera, bota=bota, corona=corona, espada=espada, gola=gola)

if __name__ == '__main__':                         # python laminas_dragon.py pieza carpeta: vista previa de los dibujos
    import sys
    from dibujo import ver
    for n in sys.argv[1].split(','):
        D, M = TODAS[n]()
        for k, d in D.items(): d.al = d.al & M[k]; d.col = d.col * np.where((d.gema + d.oro + d.cuero + d.tela < .4)[..., None], .55, 1); ver(d, f'{sys.argv[2]}/{n}_{k}.png')
