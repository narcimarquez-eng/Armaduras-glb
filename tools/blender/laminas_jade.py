"""Tema «jade» (★ Pantera de Jade, ligera de grado A): piel de pantera negra, placas de jade labrado, oro, grecas y plumas de quetzal; garras en los puños."""
import sys

import numpy as np

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import Sombra as Base
from temas import copia

SUF = 'Jade'
SIN_CUCHILLAS = True
JADE, SELVA, NEGRO, TURQ = (np.array(c) for c in ((.115, .400, .235), (.020, .105, .060), (.030, .030, .036), (.050, .420, .420)))


class Sombra(Base):
    def piedra(s, m, nivel=0.0, bisel=10, caida=7, tono=1.0):
        """Jade pulido, con vetas."""
        v = np.sin(s.C / 31 + 2.2 * np.sin(s.F / 43) + 1.1 * np.sin((s.C + s.F) / 17)); s.placa(m, nivel, bisel, caida, 'tela', JADE * (tono * (.86 + .20 * v + .10 * np.sin(s.C / 9 + s.F / 13)))[..., None])

    def acero_(s, m, nivel=0.0, bisel=9, caida=6, ribete=6, tono=.42): s.piedra(m, nivel, bisel, caida, tono / .42); s.ribete(m, ribete * .7, ribete * .5) if ribete else None

    def cuero_(s, m, nivel=0.0, bisel=8, caida=4.0, tono=1.0, cosido=11, ribete=0):
        """Las piezas grandes, de piel de pantera con rosetas apenas visibles y greca de oro."""
        if tono < 1.1: return Base.cuero_(s, m, nivel, bisel, caida, tono * .9, cosido, ribete)
        a, b = s.C / 46, s.F / 40; j = np.floor(b); u, w = (a + .5 * (j % 2)) % 1 - .5, b - j - .5; r = np.hypot(u + .10 * np.sin(j * 3.1), w); an = np.arctan2(w, u); k = suave(.10, .04, np.abs(r - .30)) * (np.sin(3 * an + j * 2.3) > -.55); p = .85 + .25 * np.sin(s.F * .9 + 4 * np.sin(s.C / 13)); s.placa(m, nivel, bisel, caida, 'tela', NEGRO * (p * (1.6 - 1.1 * k))[..., None]); s.h += np.where(m > .5, 1.2 * p, 0)
        if ribete: s.greca(m, ribete + 4, 20); s.ribete(m, ribete, ribete * .5)

    def greca(s, m, d0, alto):
        """Greca escalonada que corre a lo largo del borde."""
        d = dentro(m) - d0; b = (m > .5) & (d > 0) & (d < alto); s._capa(b * 1.0, SELVA * 1.4 * np.ones((s.AL, s.AN, 1)), tela=1.0); t = np.where(np.abs(np.gradient(d, axis=0)) > .7, s.C, s.F) / alto; u, v = (t % 2), d / alto; q = ((np.abs(v - .16) < .10) & (u < 1.7)) | ((np.abs(u - .14) < .12) & (v < .9)) | ((np.abs(v - .82) < .10) & (u < 1.1)) | ((np.abs(u - 1.02) < .12) & (v > .42)) | ((np.abs(v - .48) < .09) & (np.abs(u - .78) < .34)); s._capa((q & b) * 1.0, ORO * .9, oro=1.0); s.h += np.where(q & b, 3, 0)

    def tajos(s, x, y, ang, largo, n=3, sep=24, w=7, donde=None): Base.tajos(s, x, y, ang, largo, 4, sep * .8, w * .8, donde)

    def emblema(s, x, y, r, donde=None, alas=2):
        """Máscara de jade: pantera con colmillos de oro y penacho."""
        q = 1 if donde is None else donde; z = float(s.h[int(y), int(x)])
        for i, a in enumerate((-150, -132, -114, -90, -66, -48, -30)): b = np.radians(a); pt.pluma(s, pt.linea((x + r * .3 * np.cos(b), y - r * .3), (x + r * 1.45 * np.cos(b), y - r * .3 + r * 1.35 * np.sin(b)), 0, 16), r * .15, z + 3 + i % 2, TURQ * .8 if i % 2 else JADE, ORO * .8, donde=donde)
        m = s.poli(espejar([(0, y - r * .56), (r * .34, y - r * .58), (r * .62, y - r * .86), (r * .78, y - r * .28), (r * .66, y + r * .34), (r * .36, y + r * .80), (0, y + r * .90)], x)) * q; s.piedra(m, z + 10, r * .2, r * .16, 1.25); s.ribete(m, r * .08, 4)
        for k in (1, -1): o = s.poli([(x + k * r * a, y + r * b) for a, b in ((.14, -.02), (.34, -.22), (.58, -.24), (.40, .02))]) * m; s._capa(o, np.array([1., .85, .3]) * np.ones(3), gema=1.0); s.trazo([(x + k * r * .10, y + r * .02), (x + k * r * .34, y - r * .28), (x + k * r * .64, y - r * .32)], r * .05, 4, m); s.garra(x + k * r * .20, y + r * .46, 90, r * .42, -k * 8, r * .07, z + 18, donde=donde)
        n = s.poli(espejar([(0, y + r * .10), (r * .16, y + r * .12), (0, y + r * .32)], x)) * m; s.placa(n, z + 20, 5, 5, 'oro', ORO * .6); s.trazo([(x - r * .34, y + r * .46), (x, y + r * .40), (x + r * .34, y + r * .46)], r * .045, 4, m)


B = copia('laminas_asesino', Sombra=Sombra, CARMESI=SELVA, SOMBRA=NEGRO, GRANATE=SELVA * .7)
GRANATE, SOMBRA = SELVA * .7, NEGRO


def bufanda():
    """Gran collar de placas de jade y cuentas."""
    D = Sombra(1100, 420, 93); P = D.poli([(0, 0), (1100, 0), (1100, 400), (0, 400)]); Base.cuero_(D, P, 0, 3, 1, .8, 0)
    for j, (y, n, h) in enumerate(((300, 22, 150), (165, 26, 130), (45, 30, 110))):
        for i in range(n): x = 1100 * (i + .5) / n; w = 1100 / n * .47; q = D.poli([(x - w, y - h * .5), (x + w, y - h * .5), (x + w * .92, y + h * .40), (x, y + h * .55), (x - w * .92, y + h * .40)]) * P; D.piedra(q, 6 + 6 * j, 7, 6, .85 + .35 * ((i * 7) % 3) / 2) if (i + j) % 3 else D.placa(q, 6 + 6 * j, 7, 6, 'oro', ORO * .85)
        D.trazo([(0, y - h * .42), (1100, y - h * .42)], 6, 7, P)
    return {'m': D}, {'m': P > .5}


def capucha():
    """Cabeza de pantera: piel negra, hocico, ojos de ámbar y franja de jade en el borde."""
    D = Sombra(1100, 520, 112); cx = 550; P = D.poli([(24, 0), (1076, 0), (1076, 516), (24, 516)]); D.cuero_(P, 0, 4, 2, 1.2, 0); H = D.poli(espejar([(0, -10), (74, -4), (86, 60), (100, 130), (142, 196), (120, 280), (0, 310)], cx)) * P; D.h += np.where(H > .5, 36 * np.clip(1 - (np.abs(D.C - cx) / (80 + .22 * D.F))**2, 0, 1) * suave(330, 170, D.F), 0)
    for i in range(24):
        x = 24 + 1052 * (i + .5) / 24
        if abs(x - cx) > 96: q = D.poli([(x - 20, 0), (x + 20, 0), (x + 17, 40), (x, 58), (x - 17, 40)]) * P; D.piedra(q, 8, 7, 6, .9 + .3 * (i % 2)); D.ribete(q, 4, 3)
    N = D.poli(espejar([(0, -10), (42, -10), (46, 18), (26, 42), (0, 52)], cx)); D.placa(N, 46, 16, 10, 'oro', ORO * .55); D.trazo([(cx, 54), (cx, 140)], [3, 1], -4, H, NEGRO * .3, 'tela', 0)
    for s in (1, -1):
        o = D.poli([(cx + s * (58 + 82 * u), 180 - 34 * u + q * 19 * np.sin(np.pi * u)) for q, U in ((-1, np.linspace(0, 1, 16)), (1, np.linspace(1, 0, 16))) for u in U]); D._capa(o, np.array([1., .85, .3]) * (.55 + .5 * suave(145, 185, D.F))[..., None], gema=1.0); D.h += 7 * o; D.trazo([(cx + s * 100, 146), (cx + s * 100, 178)], 5, 0, o, NEGRO * .3, 'tela', 0); D.trazo(bez((cx + s * 44, 196), (cx + s * 80, 140), (cx + s * 120, 118), (cx + s * 160, 120), 3), [3, 7, 3], 6, P); [D.trazo([(cx + s * (54 + 6 * j), 56 + 26 * j), (cx + s * (84 + 8 * j), 50 + 24 * j)], [4, 1], 4, P) for j in range(3)]
    return {'k': D}, {'k': P > .5}


def jubon():
    """Piel de pantera, gran pectoral de jade con la máscara y faja de grecas."""
    def f(D, C, cx):
        D.cuero_(C, 0, 8, 4, 1.2, 0)
        for s in (1, -1):
            for j in range(4): y = 520 + 96 * j; q = D.poli([(cx + s * 30, y), (cx + s * (190 - 12 * j), y - 44), (cx + s * (214 - 12 * j), y + 22), (cx + s * 30, y + 84)]) * C; D.acero_(q, 9 + 2 * (4 - j), 11, 8, 7, .42)
            for y in (560, 700): D.banda([(cx + s * 205, y), (cx + s * 480, y - 26)], 38, .8, .55, C, 10, 5)
        P = D.poli(espejar([(0, 170), (90, 120), (170, 60), (262, 40), (306, 130), (340, 330), (250, 470), (120, 540), (0, 590)], cx)) * C; D.placa(P, 20, 16, 12, 'oro', ORO * .8); D.greca(P, 14, 30); D.ribete(P, 12, 8); I = 1.0 * (dentro(P) > 50)
        for j, r in enumerate((190, 140)):
            for i in range(-7, 8): a = np.radians(90 + i * (17 - 2 * j)); c = np.array([cx + r * 1.35 * np.cos(a), 250 + r * np.sin(a) * 1.15]); v = np.array([np.cos(a), np.sin(a)]); n = np.array([-v[1], v[0]]); q = D.poli([tuple(c + v * u * 34 + n * w * 19) for u, w in ((-.9, -.8), (-.9, .8), (.6, 1), (1.1, 0), (.6, -1))]) * I; D.piedra(q, 26 + 4 * j, 8, 7, .95 + .3 * (i % 2)); D.ribete(q, 4, 3)
        D.emblema(cx, 300, 92, C)
    def b(D, C, cx):
        D.cuero_(C, 0, 8, 4, 1.2, 0); D.emblema(cx, 270, 124, C)
        for j in range(6)[::-1]: y = 500 + 84 * j; q = D.poli(espejar([(0, y - 26), (74, y - 40), (92, y + 10), (52, y + 56), (0, y + 84)], cx)) * C; D.acero_(q, 9 + 2 * (6 - j), 12, 9, 7, .42)
        for s in (1, -1): D.tajos(cx + s * 320, 470, 90 + s * 22, 260, donde=C); [D.banda([(cx + s * 100, y + 14), (cx + s * 480, y - 26)], 38, .8, .55, C, 10, 5) for y in (680, 820)]
    return pt.jubon(Sombra, f, b)


TODAS = {**B.TODAS, 'jubon': jubon, 'bufanda': bufanda, 'capucha': capucha}


def rampas(T):
    T.ORO_R = [(0, '#231102'), (.3, '#744609'), (.58, '#c08619'), (.8, '#ecba49'), (.94, '#ffe49a'), (1, '#fff9de')]
    T.ACERO_R = [(0, '#03100a'), (.35, '#0a3a24'), (.62, '#177049'), (.84, '#49b183'), (1, '#b6f0d3')]
    T.CUERO_R = [(0, '#050304'), (.35, '#120d0c'), (.65, '#271c18'), (.88, '#49372e'), (1, '#856c5c')]
    T.GEMA_R = [(0, '#3a1a00'), (.4, '#b87004'), (.75, '#ffc12a'), (.95, '#ffee9c'), (1, '#fffce8')]
    cual = vo.pieza(TODAS); g = np.radians
    def antes():
        if cual == 'hombrera':                     # plumas de quetzal, colmillos de jade y disco de oro
            VE, AZ, OR_, JA = vo.zonas(T, 'hombrera_asesino', 4); vo.pinta(T, VE, 'pluma', JADE * 1.25); vo.pinta(T, AZ, 'pluma', TURQ); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, JA, 'laca', JADE * 1.5)
            for i, a in enumerate((8, 24, 40, 56, 72, 88)): d = np.array([np.sin(g(a)), .30, np.cos(g(a))]); p = np.array([.060 + .0005 * a, .030, .078 - .0005 * a]); l = np.array([np.cos(g(a)), 0, -np.sin(g(a))]); vo.pluma(T, f'larga{i}', p, d, (.25, .28, .29, .28, .25, .21)[i], .0185, VE, l, '', (.020, .045, -.050 - .0004 * a)); vo.pluma(T, f'corta{i}', p + (.004, -.012, -.002), d, (.115, .125, .130, .125, .115, .10)[i], .0170, AZ, l, '', (.008, .016, -.012))
            c = np.array([.092, .006, .072]); vo.tubo(T, 'disco', [c + (.0, 0, -.010), c + (.004, 0, 0), c + (.006, 0, .004), c + (.008, 0, .006)], [.046, .050, .040, .003], OR_, '', 17, 6)
            for i, b in enumerate((-.050, -.018, .016, .048)): vo.cuerno(T, f'colmillo{i}', [(.098 + .012 * (1 - abs(b) * 16), b, .066), (.146, b * 1.15, .060), (.166, b * 1.25, .018)], .0125, JA)
    T.antes = antes


def _pantera(k):
    """La cabeza de la pantera, con orejas, colmillos y un penacho de quetzal."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; T.colocar('k', 8, 8, 1.84, (0, 0, 1100, 518)); VE, AZ, OR_, JA, NE = vo.zonas(T, (8, 985, 1960, 1040), 5); vo.pinta(T, VE, 'pluma', JADE * 1.25); vo.pinta(T, AZ, 'pluma', TURQ); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, JA, 'laca', JADE * 1.5); vo.pinta(T, NE, 'piel', NEGRO * 1.6, .5)
    def hocico(P, c, f): q = np.exp(-((c - 550) / 84.)**2) * suave(150, 0, f); P[..., 1] -= .032 * q; P[..., 2] -= .010 * q; return P
    pto = vo.capucha(k, 'k', col=SELVA * .7, abre=.008, deforma=hocico)
    for s in (1, -1):
        p = pto(550 + s * 168, 258, 0); d = np.array([s * .42, .10, 1.]); vo.hoja(T, f'oreja{s}', [p - d * .012, p + d * .022, p + d * .046, p + d * .058], [.028, .030, .022, .006], [.012, .010, .007, .002], NE, (1, 0, -s * .42), '', 9, 12, .16, 1.2); vo.hoja(T, f'dentro{s}', [p + (0, -.010, 0), p + d * .020 + (0, -.0095, 0), p + d * .042 + (0, -.005, 0)], [.016, .018, .008], [.003, .003, .001], JA, (1, 0, -s * .42), '', 7, 10, .16, 1.2)
        for j, (dc, l) in enumerate(((68, .044), (100, .026), (40, .022))): q = pto(550 + s * dc, 6, -4); vo.cuerno(T, f'colmillo{s}{j}', [q + (0, .004, .006), q + (0, -.005, -l * .45), q + (-s * .002, .005, -l)], .0072 if j == 0 else .0050, OR_, '', 8, 7)
        for j, (cc, ff, l) in enumerate(((150, 330, .20), (230, 330, .22), (310, 330, .21))): q = pto(550 + s * cc, ff, 0); vo.pluma(T, f'caida{s}{j}', q, (s * (.62 + .10 * j), .75, .30 - .30 * j), l, .0185, VE if j % 2 else AZ, (.2, .3 * s, 1), '', (s * .015, .02, -.075))
    b = pto(550, 330, 4); vo.tubo(T, 'broche', [b + (0, .010, -.004), b + (0, .006, .010), b + (0, .004, .016)], [.034, .036, .012], OR_, '', 15, 5)
    for i, a in enumerate(np.linspace(-62, 62, 9)): x, z = np.sin(g_(a)), np.cos(g_(a)); d = (x, .42, z); lado = (z, 0, -x); vo.pluma(T, f'penacho{i}', b + (x * .022, .012, z * .012), d, .30 - .0012 * abs(a), .0205, VE, lado, '', (x * .03, .075, -.030)); vo.pluma(T, f'corta{i}', b + (x * .022, .002, z * .012), (x, .36, z), .125, .0185, AZ if i % 2 else OR_, lado, '', (0, .018, -.004))
    vo.a_la_cabeza(k, 'Capucha_Asesino' + SUF, .06, 2.2)


def _garra(k):
    """Garra de puño: tres hojas de jade curvas que salen de una manopla de oro."""
    k = vo.caras(k); T = k.T; T.unidad = .0004; JA, OR_, CU, AZ = vo.zonas(T, (8, 8, 2030, 2030), 4); vo.pinta(T, JA, 'acero', (.62, .64, .66)); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, CU, 'trenza', NEGRO * 3); vo.pinta(T, AZ, 'pluma', TURQ)
    vo.mango(T, -.062, .062, .0145, CU, OR_, (.064, -.064))
    for i, s in enumerate((-1, 0, 1)):
        y = s * .026; vo.hoja(T, f'hoja{i}', [(0, y, .060), (.004, y * 1.15, .150), (.030, y * 1.35, .270), (.092, y * 1.5, .385 - .020 * abs(s))], [.0165, .0175, .0150, .0006], [.0042, .0038, .0028, .0004], JA, (1, 0, -.15), '', 16, 8, 0, 2.2); vo.hoja(T, f'lomo{i}', [(-.012, y, .062), (-.012, y * 1.12, .130), (.002, y * 1.25, .205)], [.0075, .0080, .0010], [.0066, .0060, .0010], OR_, (1, 0, -.1), '', 9, 8, 0, 1.2); vo.cuerno(T, f'pua{i}', [(-.018, y * 1.1, .105), (-.036, y * 1.15, .118), (-.044, y * 1.15, .145)], .0062, OR_)
    vo.tubo(T, 'nudillera', [(0, -.050, .062), (0, -.026, .072), (0, 0, .075), (0, .026, .072), (0, .050, .062)], [.004, .0145, .0165, .0145, .004], OR_, '', 11, 14); vo.tubo(T, 'pomo', [(0, 0, -.062), (0, 0, -.074), (0, 0, -.088), (0, 0, -.104)], [.012, .021, .016, .001], OR_, '', 11, 7)
    for i, a in enumerate((-16, 14)): vo.pluma(T, f'pluma{i}', (0, .004 * (-1)**i, -.084), (np.sin(g_(a)), .1 * (-1)**i, -np.cos(g_(a))), .125, .0110, AZ, (np.cos(g_(a)), 0, np.sin(g_(a))))
    vo.a_la_mano(k, 'Daga_Asesino' + SUF, '--izquierda' in sys.argv)


g_ = np.radians
FORMAS = {'capucha': _pantera, 'daga': _garra}
