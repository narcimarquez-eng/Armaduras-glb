"""Tema «vacio» (★ Danzante del Vacío, ligera de grado SR): noche con estrellas que brillan, plata azulada, eclipse, cuchillas que flotan y dos medias lunas de luz."""
import sys

import numpy as np

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import Sombra as Base
from temas import copia

SUF = 'Vacio'
SIN_CUCHILLAS = True
NOCHE_, VIOLA, ABISMO, LUZ = (np.array(c) for c in ((.022, .020, .062), (.150, .040, .300), (.010, .010, .026), (.80, .92, 1.0)))


class Sombra(Base):
    def cielo(s, m, fuerza=1.0):
        """Nebulosa y estrellas encendidas."""
        F, C = s.F, s.C; n = np.sin(C / 71 + 2 * np.sin(F / 93)) + np.sin(F / 57 + 1.7 * np.sin(C / 83)) + .6 * np.sin((C + F) / 31 + np.sin(C / 23)); k = suave(.2, 2.2, n) * (m > .5) * fuerza; s.col = s.col * (1 - .75 * k[..., None]) + VIOLA * 1.5 * (.75 * k)[..., None]; g = np.random.default_rng(int(m.sum()) % 9999); f, c = np.nonzero(m > .5)
        if len(f) < 50: return
        for i in g.integers(0, len(f), int(min(len(f) / 2600, 160))): r = .9 + 2.2 * g.random()**4; e = np.array([c[i], f[i]], float); s.trazo([e, e + .1], r, 1.5, m, LUZ, 'gema', 0); r > 2.0 and [s.trazo([e - v * r * 4, e, e + v * r * 4], [.3, .9, .3], 1, m, LUZ, 'gema', 0) for v in np.eye(2)]

    def cuero_(s, m, nivel=0.0, bisel=8, caida=4.0, tono=1.0, cosido=11, ribete=0):
        if tono < 1.1: return Base.cuero_(s, m, nivel, bisel, caida, tono * .9, 0, ribete)
        s.pano(m, NOCHE_, nivel, bisel, caida, contra=1.3); s.cielo(m)
        if ribete: s.ribete(m, ribete * .7, ribete * .5); s.vena(m, ribete + 7)

    def vena(s, m, d0):
        """Hilo de luz paralelo al borde."""
        d = dentro(m); k = np.exp(-((d - d0) / 1.6)**2) * (m > .5); s._capa(k * 1.0, np.array([.75, .95, 1.0]) * np.ones((s.AL, s.AN, 1)), gema=1.0)

    def pano(s, m, col, nivel=0.0, bisel=6, caida=2.0, damasco=0, pliegue=0, contra=1.5): Base.pano(s, m, col, nivel, bisel, caida, 0, pliegue, contra); s.cielo(m, .8) if col is VIOLA else None

    def acero_(s, m, nivel=0.0, bisel=9, caida=6, ribete=6, tono=.42): Base.acero_(s, m, nivel, bisel, caida, 0, tono); s.vena(m, max(ribete, 4) + 2); s.ribete(m, max(ribete, 3) * .7, 3)

    def tajos(s, x, y, ang, largo, n=3, sep=16, w=5, donde=None):
        a = np.radians(ang); v, p = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        for i in range(n): c = np.array([x, y]) + p * sep * (i - (n - 1) / 2); l = largo * (1 - .25 * abs(i - (n - 1) / 2)); s.trazo([c - v * l / 2, c, c + v * l / 2], [.5, w * .8, .5], 3, donde, LUZ, 'gema')

    def emblema(s, x, y, r, donde=None, alas=2):
        """Eclipse: disco negro, corona de luz y cuatro cuchillas."""
        q = 1 if donde is None else donde; z = float(s.h[int(y), int(x)])
        for a, l in ((-90, 1.75), (90, 1.95), (0, 1.35), (180, 1.35), (-45, 1.05), (45, 1.05), (135, 1.05), (-135, 1.05)): b = np.radians(a); v = np.array([np.cos(b), np.sin(b)]); c = np.array([x, y]); s.filo([tuple(c + v * r * (.66 + (l - .66) * t)) for t in np.linspace(0, 1, 12)], r * (.13 if l > 1.2 else .08) * np.linspace(1, .04, 12), z + 6, r * .1, donde)
        e = np.hypot(s.C - x, s.F - y) / r; k = np.clip((.80 - e) * r + .5, 0, 1) * q; s._capa(k, (np.array([.75, .95, 1.]) * (1.0 - .9 * np.clip((e - .56) / .24, 0, 1))[..., None]), gema=1.0); d = np.clip((.56 - np.hypot(s.C - x - r * .05, s.F - y) / r) * r + .5, 0, 1) * q; s._capa(d, ABISMO, tela=1.0); s.h += np.where(d > .5, r * .16 * np.sqrt(np.clip(1 - (e / .6)**2, 0, 1)), 0); s.trazo([(x + r * .80 * np.cos(t), y + r * .80 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 48)], r * .05, 5, donde)


B = copia('laminas_asesino', Sombra=Sombra, CARMESI=VIOLA, SOMBRA=NOCHE_, GRANATE=VIOLA * .6)
GRANATE, SOMBRA = VIOLA * .6, NOCHE_
def jubon():
    """Corpiño asimétrico: noche estrellada, placas de sombra y el eclipse en el pecho."""
    def f(D, C, cx):
        D.cuero_(C, 0, 8, 4, 1.2, 0); G = D.poli([(cx - 150, 10), (cx - 60, 118), (cx, 150), (cx + 60, 118), (cx + 200, 330), (cx + 60, 700), (cx + 170, 1010), (cx - 170, 1010), (cx - 230, 600)]) * C; D.pano(G, VIOLA, 6, 8, 4); D.ribete(G, 7, 5); D.vena(G, 14)
        for i in range(6): D.trazo(bez((cx - 60 - 14 * i, 560), (cx - 20 + 20 * i, 700), (cx - 60 + 30 * i, 860), (cx - 130 + 50 * i, 1000), 24), 2, -4, G, VIOLA * .3, 'tela', .3)
        for s, n in ((-1, 4), (1, 5)):             # láminas que se abren desde el esternón como un ala
            for j in range(n)[::-1]: a = np.radians(-58 + 30 * j); c = np.array([cx + s * 34, 300. + 26 * j]); v = np.array([s * np.cos(a), np.sin(a)]); m = np.array([-v[1], v[0]]); l = (330, 372, 380, 340, 280)[j]; q = D.poli([tuple(c + v * u * l + m * w * 34) for u, w in ((0, -.7), (.55, -1.15), (1, 0), (.55, 1.0), (0, .7))]) * C; D.acero_(q, 14 + 3 * (5 - j), 13, 10, 7, .55)
        D.emblema(cx, 318, 96, C)
        for y in (640, 760, 880): D.joya(cx - 20 + (y - 640) * .10, y, 13, 26, 6)
    def b(D, C, cx):
        D.cuero_(C, 0, 8, 4, 1.2, 0)
        for s in (1, -1):
            for j in range(5)[::-1]: a = np.radians(-60 + 32 * j); c = np.array([cx + s * 30, 260. + 40 * j]); v = np.array([s * np.cos(a), np.sin(a)]); m = np.array([-v[1], v[0]]); l = (330, 380, 390, 350, 330)[j]; q = D.poli([tuple(c + v * u * l + m * w * 36) for u, w in ((0, -.7), (.55, -1.15), (1, 0), (.55, 1.0), (0, .7))]) * C; D.acero_(q, 12 + 3 * (5 - j), 13, 10, 7, .55)
        for j in range(9)[::-1]: y = 330 + 72 * j; q = D.poli(espejar([(0, y - 30), (34, y - 6), (0, y + 62)], cx)) * C; D.placa(q, 34, 12, 10, 'oro', ORO * .8)
        D.emblema(cx, 240, 110, C)
    return pt.jubon(Sombra, f, b)


TODAS = {**B.TODAS, 'jubon': jubon}


def rampas(T):
    T.BRASA = True
    T.ORO_R = [(0, '#10131f'), (.3, '#384468'), (.58, '#7587b5'), (.8, '#b3c2e4'), (.94, '#e4ecfb'), (1, '#ffffff')]                       # plata de luna
    T.ACERO_R = [(0, '#05050c'), (.35, '#0f1026'), (.62, '#212348'), (.84, '#454a80'), (1, '#8f98cf')]
    T.CUERO_R = [(0, '#040409'), (.35, '#0c0c1a'), (.65, '#1b1b33'), (.88, '#383858'), (1, '#74749a')]
    T.GEMA_R = [(0, '#1c0650'), (.35, '#5a24d6'), (.65, '#4f9dff'), (.9, '#a6f2ff'), (1, '#f4feff')]
    cual = vo.pieza(TODAS); g = np.radians
    def antes():
        if cual == 'hombrera':                     # tres cuchillas que flotan junto al hombro
            ME, LL = vo.zonas(T, 'hombrera_asesino', 2); vo.pinta(T, ME, 'metal', ORO * .95); vo.pinta(T, LL, 'llama', LUZ)
            for i, (a, l, y) in enumerate(((20, .25, .000), (50, .22, -.012), (82, .185, .010))): c = np.array([.082 + .0006 * a, y, .118 - .0008 * a]); cuchilla(T, f'h{i}', c, (np.sin(g(a)), .10, np.cos(g(a))), l, .030 - .003 * i, (np.cos(g(a)), 0, -np.sin(g(a))), ME, LL)
        if cual == 'jubon':                        # ocho hojas suspendidas a la espalda, como alas
            ME, LL = vo.zonas(T, 'jubon', 2); vo.pinta(T, ME, 'metal', ORO * .95); vo.pinta(T, LL, 'llama', LUZ)
            for s in (1, -1):
                for i, (a, l) in enumerate(((36, .56), (64, .50), (94, .42), (126, .36))): d = np.array([s * np.sin(g(a)), .16, np.cos(g(a))]); c = np.array([0, .185, 1.46]) + d * .11; cuchilla(T, f'a{s}{i}', c, d, l, .040 - .004 * i, (s * np.cos(g(a)), 0, -np.sin(g(a))), ME, LL)
            formas.esfera(T, 'nucleo', (0, .185, 1.46), .030, LL, '', (11, 17)); vo.aro(T, 'orbita', (0, .185, 1.46), .062, .0045, ME, '', 'y', 33, 7)
    T.antes = antes


def cuchilla(T, n, p, d, l, w, lado, ME, LL, grupo=''):
    """Hoja romboidal partida por una veta de luz."""
    p, d = np.asarray(p, float), np.asarray(d, float) / np.linalg.norm(d); vo.hoja(T, n + 'hoja', [p, p + d * l * .25, p + d * l * .6, p + d * l], [.0006, w, w * .62, .0006], [.0006, .0060, .0046, .0006], ME, lado, grupo, 10, 8, 0, 2); vo.hoja(T, n + 'luz', [p + d * l * .10, p + d * l * .28, p + d * l * .6, p + d * l * .86], [.0006, w * .30, w * .20, .0006], [.0006, .0082, .0066, .0006], LL, lado, grupo, 8, 6, 0, 1.2)


def _corona(k):
    """Diadema con una luna partida que flota sobre la cabeza y esquirlas a su alrededor."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; ME, LL, OS = vo.zonas(T, (8, 8, 2030, 2030), 3); vo.pinta(T, ME, 'metal', ORO * .95); vo.pinta(T, LL, 'llama', LUZ); vo.pinta(T, OS, 'laca', NOCHE_ * 1.5); cab, C0 = vo.cabeza()
    P = [vo.en_cabeza(t, 1.950 + .004 * np.cos(np.radians(t)) - .020 * np.exp(-(((t + 180) % 360 - 180) / 20.)**2), .009) for t in np.linspace(-180, 180, 81)]; vo._anade(T, 'aro', vo.cordon(P, .0042), (61, 7), (241, 25), ME, ''); q = vo.en_cabeza(0, 1.934, .014); formas.cristal(T, 'lagrima', q + (0, 0, .012), (0, -.05, -1), .046, .0085, LL)
    for s in (1, -1): b = vo.en_cabeza(s * 62, 1.952, .012); cuchilla(T, f'sien{s}', b + (0, 0, -.018), (s * .22, .22, 1), .135, .0150, (1, 0, -s * .22), ME, LL); b = vo.en_cabeza(s * 86, 1.950, .012); cuchilla(T, f'ala{s}', b + (0, 0, -.012), (s * .60, .42, .80), .115, .0140, (.8, 0, -s * .6), ME, LL)
    H = np.array([0, -C0[1] + .055, 2.120]); t = np.linspace(-215, 35, 41); R = .115; f = lambda a, r=R: H + (r * np.cos(np.radians(a)), .10 * r * np.sin(np.radians(a)), r * np.sin(np.radians(a)))
    vo.hoja(T, 'luna', [f(a) for a in np.linspace(-212, 32, 13)], [.0008, .010, .016, .021, .024, .026, .027, .026, .024, .021, .016, .010, .0008], [.0008, .005, .006, .007, .007, .007, .007, .007, .007, .007, .006, .005, .0008], ME, (1, 0, 0), '', 34, 8, 0, 1.6) if 0 else None
    u = np.linspace(-212, 32, 41); W = .027 * np.sin(np.pi * np.linspace(0, 1, 41))**.7 + .0006
    def luna(U, V, e=1.0, g_=.0070): a = np.interp(U, np.linspace(0, 1, 41), u); w = np.interp(U, np.linspace(0, 1, 41), W) * e; q = 2 * np.pi * V; r = R + w * np.sign(np.cos(q)) * np.abs(np.cos(q))**1.6; a_ = np.radians(a); return np.stack([H[0] + r * np.cos(a_), H[1] + g_ * np.sin(q) * np.sqrt(np.clip(w / .027, 0, 1)), H[2] + r * np.sin(a_)], -1)
    vo._anade(T, 'luna', luna, (37, 9), (161, 33), ME, ''); vo._anade(T, 'filo', lambda U, V: luna(U, V, .34, .0092), (37, 7), (161, 25), LL, ''); formas.esfera(T, 'astro', H, .026, LL, '', (13, 21))
    for i, a in enumerate((52, 74, 90, 106, 128)): d = np.array([np.cos(np.radians(a)), 0, np.sin(np.radians(a))]); cuchilla(T, f'rayo{i}', H + d * (.060 if i % 2 else .072), d, .070 if i % 2 else .105, .0095, (-d[2], 0, d[0]), ME, LL)
    vo.a_la_cabeza(k, 'Tiara_Asesino' + SUF, .03, 1.4)


def _hoz(k):
    """Media luna de empuñadura central: filo de luz por fuera y plata por dentro."""
    k = vo.caras(k); T = k.T; T.unidad = .0004; ME, LL, CU, OS = vo.zonas(T, (8, 8, 2030, 2030), 4); vo.pinta(T, ME, 'metal', ORO * .95); vo.pinta(T, LL, 'llama', LUZ); vo.pinta(T, CU, 'trenza', VIOLA * 1.6); vo.pinta(T, OS, 'acero', (.3, .3, .5)); vo.mango(T, -.066, .066, .0135, CU, ME, (.068, -.068))
    for s, l in ((1, 1.0), (-1, .62)):
        C = [(0, 0, s * .060), (-.012, 0, s * .130 * l + s * .03), (.018, 0, s * .300 * l), (.100, 0, s * .440 * l), (.215, 0, s * .520 * l)]; vo.hoja(T, f'hoja{s}', C, [.012, .034 * l + .006, .040 * l, .028 * l, .0006], [.0085, .0062, .0050, .0036, .0004], ME, (1, 0, 0), '', 20, 8, 0, 2); F = [np.array(p) + (.012 + .016 * l * q, 0, -s * .010 * q) for p, q in zip(C, (0, 1, 1.3, 1.1, .2))]; vo.hoja(T, f'filo{s}', F, [.0006, .0125, .0150, .0110, .0004], [.0006, .0076, .0066, .0048, .0004], LL, (1, 0, 0), '', 20, 6, 0, 1.4)
        vo.cuerno(T, f'pua{s}', [(-.016, 0, s * .105), (-.050, 0, s * .118), (-.072, 0, s * .165)], .0085, ME); formas.esfera(T, f'gema{s}', (0, 0, s * .078), .0165, LL, '', (9, 13)); vo.aro(T, f'engaste{s}', (0, 0, s * .078), .0175, .0032, ME, '', 'y', 21, 6)
    cuchilla(T, 'suelta', (.070, 0, -.085), (0, 0, 1), .170, .012, (1, 0, 0), ME, LL); vo.a_la_mano(k, 'Daga_Asesino' + SUF, '--izquierda' in sys.argv)


FORMAS = {'capucha': _corona, 'daga': _hoz}
