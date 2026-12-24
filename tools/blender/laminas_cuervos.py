"""Tema «cuervos» (★ Augur de los Cuervos, mago de grado C): paño de ceniza, plumas negras en dibujo y en volumen, hueso, la cabeza del cuervo por capucha y su cráneo en el báculo."""
import numpy as np

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, bez, espejar
from hoja_placas import suave
from laminas_mago import Lienzo as Base
from temas import copia

SUF = 'Cuervos'
CARBON, ALA, CENIZA, HUESO = (np.array(c) for c in ((.050, .048, .062), (.040, .046, .078), (.225, .215, .235), (.62, .56, .45)))


def pc(a, b, c, d): return bez(a, b, c, d, 30)


class Lienzo(Base):
    def trama(s, du, dv, r, a): return .8 * suave(.10, .03, np.abs(du - .32 * np.sin(dv * 1.6))) * (np.abs(dv) < .8) + .5 * suave(.07, .02, np.abs(np.abs(du) - .22 * (1 - np.abs(dv)))) * (np.abs(dv) < .85)

    def voluta(s, x, y, ang, largo, giro, w=6.0, alto=4.5, cola=.30, donde=None, bola=True):
        """Pluma de hueso que se curva."""
        t = np.linspace(0, 1, 24); a = np.radians(ang + np.sign(giro) * 55 * t); L = largo * .56; P = np.stack([x + np.cumsum(np.cos(a)) * L / 23, y + np.cumsum(np.sin(a)) * L / 23], 1); pt.pluma(s, P, w * 1.9, float(s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))]) + 3, ALA * 1.4, ORO * .8, donde=donde); return P

    def hojas(s, *a, **k): pass

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """El ojo del cuervo entre dos alas."""
        z = float(s.h[int(y), int(x)])
        for q in (1, -1):
            for i, (g, l) in enumerate(((62, 1.05), (36, 1.35), (12, 1.55), (-12, 1.55), (-36, 1.35), (-60, 1.05))): b = np.radians(g if q > 0 else 180 - g); c = np.array([x + q * r * .22, y]); pt.pluma(s, pt.linea(c, c + r * l * np.array([np.cos(b), np.sin(b)]), -q * r * .10, 16), r * .17, z + 2 + 1.5 * i, ALA * 1.5, ORO * .85, donde=donde)
        m = s.poli([(x + r * .40 * np.cos(t), y + r * .40 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 40)[:-1]]) * (1 if donde is None else donde); s.placa(m, z + 13, r * .10, r * .08, 'oro', ORO * .9); e = np.hypot(s.C - x, s.F - y) / (r * .28); k = np.clip((1 - e) * r * .28 + .5, 0, 1) * (1 if donde is None else donde); s._capa(k, (.95 - .45 * e)[..., None] * np.ones(3), gema=1.0); s.h += np.where(k > .5, r * .16 * np.sqrt(np.clip(1 - e * e, 0, 1)), 0); s.trazo([(x, y - r * .22), (x, y), (x, y + r * .22)], [.6, r * .07, .6], 0, k, np.array([.02, .02, .02]), None, 0)


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=CARBON, NOCHE=ALA, MARFIL=CENIZA, LARGO=.97, BAJO=lambda t: 1225 * (.60 + .40 * pt.lenguas(((t - 42) / 13.8) % 1, (np.asarray(t) - 42) // 13.8 % 2 if np.ndim(t) else int((t - 42) // 13.8))) + (t - 180) * .4)
VIOLETA, NOCHE, MARFIL = CARBON, ALA, CENIZA


def plumaje(D, P, filas, largo, w, col=ALA, x0=0, x1=1100, alto=None, abre=0.0):
    """Hileras de plumas que cuelgan y se pisan, de abajo arriba. alto(x): hasta dónde baja la capa en esa columna."""
    D.pano(P, col * .7, 0, 6, 2)
    for j in range(filas)[::-1]:
        n = int((x1 - x0) / w) + 1
        for i in range(n + 1):
            x = x0 + (i + (.5 if j % 2 else 0)) * w; b = (alto(x) if alto else D.AL) * (1 - .84 * j / filas); a = max(b - largo * (1.1 - .3 * j / filas), -30); k = abre * (x - (x0 + x1) / 2); g = 9 * np.sin(i * 7.3 + j * 3.1); pt.pluma(D, pt.linea((x, a), (x + k + g, b - 2 - 14 * abs(np.sin(i * 3.7 + j))), g, 14), w * .62, 4 + 5 * (filas - j), col * (.95 + .5 * abs(np.sin(i * 2.3 + j * 1.7))))


def esclavina():
    """Manto de cuatro hileras de plumas de cuervo."""
    def f(D, P, Q): plumaje(D, P, 5, 230, 42, ALA, 60, 1130, lambda x: float(pt.largo(x / 6.0)) * 1.10); D.trazo([(80, 30), (1100, 30)], 9, 7, None, ORO * .8); D.trazo([(80, 52), (1100, 52)], 3, 3, None, ORO * .8)
    V, M = pt.esclavina(B, Lienzo, [(1.0, 9, 14, pt.recto, f)]); D = V['m']; M['m'] = D.al & (D.F < 690) & (D.C < 1081) & (D.C > 84); return V, M


def hombrera():
    def f(n, w): return lambda D, P, cx, Q: plumaje(D, P, n, 260, w, ALA, cx - 440, cx + 440, lambda x: max(q[1] for q in Q) * (1 - .22 * ((x - cx) / 440)**2) * 1.02, .10)
    V, M = pt.hombrera(Lienzo, [('c', 610, 440, 7, pt.recto, f(2, 58), 65), ('q', 470, 425, 7, pt.recto, f(2, 54), 66), ('a', 330, 405, 7, pt.recto, f(2, 50), 67)])
    for k in V: M[k] = V[k].al & (np.abs(V[k].C - 480) < 440)
    V['a'].media_luna(480, 120, 60); return V, M


def tunica():
    """Corsé de costillas de hueso sobre paño de ceniza, con el ojo en el esternón."""
    def f(D, C, cx):
        D.pano(C, CARBON, damasco=74); V = D.poli(espejar([(0, 150), (60, 118), (150, 20), (200, 14), (176, 420), (120, 1010), (0, 1010)], cx)) * C; D.pano(V, CENIZA, 4, 6, 3, damasco=40, contra=.82)
        for i in range(7):                         # costillas: nacen del esternón, suben y se cierran atrás
            y = 420 + 74 * i; l = 330 - 26 * abs(i - 2)
            for s in (1, -1): D.trazo(pc((cx + s * 14, y), (cx + s * l * .5, y - 74 + 4 * i), (cx + s * l * .92, y - 30), (cx + s * l, y + 40)), np.linspace(15, 4, 30), 15, C, HUESO * 1.05)
        for i in range(8)[::-1]: q = D.poli(espejar([(0, 372 + 74 * i), (22, 380 + 74 * i), (30, 410 + 74 * i), (14, 440 + 74 * i), (0, 446 + 74 * i)], cx)) * C; D.placa(q, 26, 12, 9, 'oro', ORO * .95)
        for s in (1, -1): D.trazo(pc((cx + s * 240, 16), (cx + s * 250, 200), (cx + s * 190, 330), (cx + s * 20, 372)), 9, 9, C, HUESO); D.voluta(cx + s * 300, 190, 90 + s * 20, 250, s, 9, donde=C)
        D.media_luna(cx, 268, 84, C); D.ribete(C, 10, 5, 1.0 * (D.F > 300))
    return pt.tunica(B, Lienzo, f)


TODAS = {**B.TODAS, 'tunica': tunica, 'esclavina': esclavina, 'hombrera': hombrera}


def tiara():
    """Capucha de plumas menudas que apuntan hacia la nuca."""
    D = Lienzo(1100, 520, 112); P = D.poli([(24, 0), (1076, 0), (1076, 516), (24, 516)]); D.pano(P, ALA * .8, 0, 4, 2)
    for j in range(8)[::-1]:
        for i in range(24):
            x = 24 + (i + (.5 if j % 2 else 0)) * 46; pt.pluma(D, pt.linea((x, 60 * j - 6), (x + 6 * np.sin(i * 5.1), 60 * j + 116), 4 * np.sin(i), 12), 27, 3 + 1.6 * (8 - j), ALA * (.9 + .6 * abs(np.sin(i * 2.7 + j))), donde=P)
    D.trazo([(24, 10), (1076, 10)], 9, 6, P, ORO * .8); return {'k': D}, {'k': P > .5}


TODAS['tiara'] = tiara


def rampas(T):
    T.BRASA = True
    T.ORO_R = [(0, '#17120c'), (.3, '#4d4232'), (.58, '#8d7f66'), (.8, '#c3b697'), (.94, '#e8dfc6'), (1, '#fbf6e8')]                       # hueso
    T.CUERO_R = [(0, '#050406'), (.35, '#141016'), (.65, '#2c2530'), (.88, '#51485a'), (1, '#8d8296')]
    T.GEMA_R = [(0, '#2a1400'), (.4, '#a86604'), (.75, '#f5b81e'), (.95, '#ffe88a'), (1, '#fffbe0')]
    cual = vo.pieza(TODAS); g = np.radians
    def antes():
        if cual == 'hombrera':                     # plumas largas que se abren hacia arriba y hacia fuera
            PL, HU = vo.zonas(T, 'hombrera_mago', 2); vo.pinta(T, PL, 'pluma', ALA * 2.2); vo.pinta(T, HU, 'cuerno', HUESO)
            for i, (a, b, l, w) in enumerate(((12, -34, .200, .019), (20, 30, .215, .020), (34, -20, .230, .021), (42, 22, .235, .021), (56, -6, .235, .021), (66, -34, .190, .018), (72, 34, .195, .018), (86, 4, .190, .018))):
                d = np.array([np.sin(g(a)) * np.cos(g(b)), np.sin(g(b)) * .8, np.cos(g(a))]); p = np.array([.050 + .0007 * a, .0010 * b, .078 - .0006 * a]); vo.pluma(T, f'pluma{i}', p, d, l, w, PL, (np.cos(g(a)), .5 * np.sign(b), -np.sin(g(a))), '', (.030, .012, -.030 - .0004 * a))
            for i, b in enumerate((-.030, .004, .036)): vo.cuerno(T, f'garra{i}', [(.066, b, .070), (.098, b * 1.2, .068), (.116, b * 1.35, .038)], .0105, HU)
    T.antes = antes


def _cabeza(k):
    """La cabeza del cuervo: el pico se adelanta sobre la frente."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; T.colocar('k', 8, 8, 1.84, (0, 0, 1100, 518)); PI, PL, OJ, HU = vo.zonas(T, (8, 985, 1960, 880), 4); vo.pinta(T, PI, 'cuerno', (.17, .16, .19)); vo.pinta(T, PL, 'pluma', ALA * 2.2); vo.pinta(T, OJ, 'llama', (.9, .9, .9)); vo.pinta(T, HU, 'metal', ORO * .9)
    def dobla(P, c, f): q = np.exp(-((c - 550) / 95.)**2) * suave(150, 0, f); P[..., 1] -= .034 * q; P[..., 2] -= .006 * q; return P
    pto = vo.capucha(k, 'k', col=ALA * .5, abre=.024, deforma=dobla); p = pto(550, 24, 8)
    vo.tubo(T, 'pico', [p + (0, .050, .012), p + (0, .010, .014), p + (0, -.040, .006), p + (0, -.085, -.020), p + (0, -.108, -.056)], [.020, .036, .030, .017, .0015], PI, '', 12, 16); vo.tubo(T, 'pico_bajo', [p + (0, .020, -.016), p + (0, -.030, -.018), p + (0, -.070, -.034)], [.024, .018, .001], PI, '', 10, 10)
    for i, s in enumerate((1, -1)):
        c = pto(550 + s * 92, 86, 6); n = np.array([s * .75, -.60, .30]); formas.esfera(T, f'orbita{i}', c, .0175, HU, '', (9, 13)); formas.esfera(T, f'ojo{i}', c + n * .0065, .0132, OJ, '', (9, 13))
        for j, (cc, ff, l) in enumerate(((120, 110, .115), (175, 170, .125), (240, 210, .115), (60, 160, .120), (300, 250, .100))): q = pto(550 + s * cc, ff, 0); vo.pluma(T, f'cresta{i}{j}', q, (s * (.12 + cc / 1300), .90, .42 - cc / 500), l, .0165, PL, (0, .5, 1) if cc > 150 else (1, 0, 0), '', (s * .010, .02, -.030))
    for j, ff in enumerate((60, 120, 190)): vo.pluma(T, f'mono{j}', pto(550, ff, 0), (0, .62, .78 - .22 * j), .120 - .008 * j, .0175, PL, (1, 0, 0), '', (0, .035, -.030))
    vo.a_la_cabeza(k, 'Capucha_Mago' + SUF, .06, 2.2)


def _craneo(k):
    """Vara negra con el cráneo del cuervo, sus plumas y dos ramas que lo abrazan."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; MA, CU, HU, PL, OJ = vo.zonas(T, (8, 8, 2030, 2030), 5); formas.madera(T, MA, (.15, .13, .14)); vo.pinta(T, CU, 'trenza', CENIZA * .7); vo.pinta(T, HU, 'metal', ORO * .95); vo.pinta(T, PL, 'pluma', ALA * 2.4); vo.pinta(T, OJ, 'llama', (.9, .9, .9))
    vo.asta(T, -1.15, .455, .0135, MA, HU, ((.145, .021), (-.145, .021), (-.66, .020), (.33, .023), (-1.10, .020)), CU); c = np.array([0, 0, .487])
    for i, s in enumerate((1, -1)): vo.tubo(T, f'rama{i}', [(0, 0, .35), (s * .040, 0, .405), (s * .092, 0, .470), (s * .100, 0, .570), (s * .060, 0, .655), (s * .085, 0, .720)], [.0120, .0110, .0095, .0075, .0050, .0008], MA, '', 9, 18); vo.tubo(T, f'brote{i}', [(s * .100, 0, .560), (s * .130, 0, .610), (s * .126, 0, .670)], [.0060, .0040, .0006], MA, '', 7, 8)
    formas.esfera(T, 'craneo', c + (.020, 0, .010), (.056, .044, .047), HU); vo.tubo(T, 'pico', [c + (-.010, 0, .010), c + (-.055, 0, .006), c + (-.105, 0, -.012), c + (-.142, 0, -.050)], [.036, .025, .0145, .001], HU, '', 10, 14); vo.tubo(T, 'mandibula', [c + (.010, 0, -.022), c + (-.045, 0, -.030), c + (-.100, 0, -.052)], [.020, .012, .001], HU, '', 9, 10)
    for i, s in enumerate((1, -1)): vo.aro(T, f'cuenca{i}', c + (-.004, s * .037, .016), .0165, .0045, HU, '', 'y', 17, 7); formas.esfera(T, f'ojo{i}', c + (-.004, s * .031, .016), .0135, OJ, '', (9, 13))
    for i, (a, l) in enumerate(((-26, .19), (-10, .23), (8, .24), (24, .20))): vo.pluma(T, f'pluma{i}', (0, .012 * (-1)**i, .345), (np.sin(g_(a)), .10 * (-1)**i, -np.cos(g_(a))), l, .0165, PL, (np.cos(g_(a)), 0, np.sin(g_(a))), '', (0, 0, 0))
    vo.a_la_mano(k, 'Baculo_Mago' + SUF, ao=.05)


g_ = np.radians
FORMAS = {'tiara': _cabeza, 'baculo': _craneo}
