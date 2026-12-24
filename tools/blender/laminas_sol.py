"""Tema «sol» (★ Serafín del Sol, mago de grado SR): seda blanca y bermellón, oro labrado, el disco solar detrás de la cabeza y seis alas a la espalda."""
import numpy as np

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_mago import Lienzo as Base
from temas import copia

SUF = 'Sol'
MARFIL_, GRANA, BERMEJO = (np.array(c) for c in ((.700, .625, .500), (.200, .016, .012), (.420, .046, .020)))


class Lienzo(Base):
    def trama(s, du, dv, r, a): return suave(.05, -.01, r - .20) + suave(.05, .0, r - (.46 + .16 * np.cos(12 * a))) * suave(.27, .32, r)

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """El sol: disco labrado, corona de rayos rectos y ondulados."""
        q = 1 if donde is None else donde; z = float(s.h[int(y), int(x)])
        for i in range(24):
            t = 2 * np.pi * i / 24 - np.pi / 2; l = 1.78 if i % 2 == 0 else 1.46; w = .13 if i % 2 == 0 else .085; v, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]); c = np.array([x, y]); m = s.poli([tuple(c + v * r * .86 - n * r * w), tuple(c + v * r * l), tuple(c + v * r * .86 + n * r * w)]) * q; s.placa(m, z + 3 + 2 * (i % 2 == 0), r * .06, r * .05, 'oro', ORO * (.95 if i % 2 == 0 else .75))
        for k, n, t in ((1.0, 7, .88), (.74, 10, .70)): m = s.poli([(x + k * r * np.cos(t_), y + k * r * np.sin(t_)) for t_ in np.linspace(0, 2 * np.pi, 48)[:-1]]) * q; s.placa(m, z + n, r * .09, r * .06, 'oro', ORO * t); s.ribete(m, max(r * .07, 2), 3)
        e = np.hypot(s.C - x, s.F - y) / (r * .52); k = np.clip((1 - e) * r * .52 + .5, 0, 1) * q; s._capa(k, np.array([1., .8, .5]) * (1.0 - .62 * e * e)[..., None], gema=1.0); s.h += np.where(k > .5, r * .20 * np.sqrt(np.clip(1 - e * e, 0, 1)), 0)


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=MARFIL_, NOCHE=GRANA, MARFIL=BERMEJO, BAJO=lambda t: 1225 * (.72 + .28 * np.clip(1 - np.abs(2 * (((t - 42) / 23) % 1) - 1)**1.5, 0, 1)) + (t - 180) * .4)
VIOLETA, NOCHE, MARFIL = MARFIL_, GRANA, BERMEJO


def oros(D, P, Q, filas, w, col=ORO, cap='oro'):
    """Hileras de plumas de oro."""
    xs, ys = zip(*sorted(Q)); y = lambda x: np.interp(x, xs, ys); D.placa(P, 0, 6, 3, 'oro', ORO * .5)
    for j in range(filas)[::-1]:
        for i in range(-1, int((xs[-1] - xs[0]) / w) + 2): x = xs[0] + (i + (.5 if j % 2 else 0)) * w; b = y(x) * (1 - .66 * j / filas); pt.pluma(D, pt.linea((x, b - w * 3.0), (x, b), 0, 14), w * .60, 5 + 6 * (filas - j), (ORO if (j % 2 == 0) else MARFIL_ * 1.05) * (.86 + .14 * abs(np.sin(i * 2.1))), capa='oro' if j % 2 == 0 else 'tela', filo=3 if j % 2 else None)


def tunica():
    def f(D, C, cx):
        D.pano(C, MARFIL_, damasco=78, contra=.86)
        for s in (1, -1):
            L = D.poli([(cx + s * 160, -9), (cx + s * 268, -9)] + bez((cx + s * 268, 0), (cx + s * 262, 360), (cx + s * 330, 560), (cx + s * 236, 1010)) + [(cx + s * 120, 1010)] + bez((cx + s * 120, 1010), (cx + s * 190, 600), (cx + s * 150, 380), (cx + s * 160, 0))) * C; D.pano(L, BERMEJO, 6, 6, 3, damasco=44); D.ribete(L, 9, 5)
            P = D.voluta(cx + s * 330, 470, 90 - s * 30, 330, -s * 330, 8, donde=C * (1 - L)); D.hojas(P, .3, s, 36, 5, C)
        E = D.poli(espejar([(0, 170), (150, 90), (276, 110), (318, 330), (250, 440), (130, 474), (0, 560)], cx)) * C; D.placa(E, 22, 26, 18, 'oro', ORO * .80); D.ribete(E, 15, 9); I = 1.0 * (dentro(E) > 18)
        for s in (1, -1):
            for i in range(6): a = np.radians(-62 + 24 * i); c = np.array([cx + s * 66, 320.]); pt.pluma(D, pt.linea(c, c + (210 - 8 * abs(i - 2)) * np.array([s * np.cos(a), np.sin(a)]), s * 12, 18), 23, 24 + 2 * i, ORO, capa='oro', donde=I)
        D.media_luna(cx, 320, 84, 1.0 * (E > .5))
        for y, r in ((640, 40), (760, 34), (870, 30)): D.media_luna(cx, y, r, C); [D.trazo([(cx + s * 60, y), (cx + s * 118, y - 6)], [7, 2.5], 6, C) for s in (1, -1)]
        D.ribete(C, 10, 5, 1.0 * (D.F > 300))
    return pt.tunica(B, Lienzo, f)


def esclavina():
    def a(D, P, Q): D.pano(P, BERMEJO, 0, damasco=52); D.cenefa(P, 10, 26, 5, GRANA, None, 44)
    def b(D, P, Q): oros(D, P, Q, 4, 58); D.trazo([(80, 34), (1090, 34)], 10, 8, P)
    V, M = pt.esclavina(B, Lienzo, [(1.06, 7, 16, pt.picos, a), (.78, 9, 14, pt.recto, b)]); M['m'] &= V['m'].C > 84; return V, M


def hombrera():
    def pl(D, P, cx, Q): oros(D, P, [(cx - 430, Q[0][1])] + Q + [(cx + 430, Q[-1][1])], 3, 66)
    def se(D, P, cx, Q): D.pano(P, BERMEJO, 0, 10, 4, damasco=56); D.cenefa(P, 14, 26, 8, GRANA)
    def me(D, P, cx, Q): D.placa(P, 0, 24, 16, 'oro', ORO * .82); D.ribete(P, 15, 9); I = 1.0 * (dentro(P) > 20); D.media_luna(cx, 160, 70, I); [D.voluta(cx + s * 170, 90, 90 - s * 50, 300, -s * 330, 9, donde=I) for s in (1, -1)]
    V, M = pt.hombrera(Lienzo, [('c', 620, 440, 5, pt.picos, se, 65), ('q', 470, 425, 7, pt.recto, pl, 66), ('a', 330, 405, 3, pt.picos, me, 67)]); M['q'] = V['q'].al & (np.abs(V['q'].C - 480) < 440); return V, M


TODAS = {**B.TODAS, 'tunica': tunica, 'esclavina': esclavina, 'hombrera': hombrera}


def rampas(T):
    T.BRASA = True
    T.ORO_R = [(0, '#241002'), (.3, '#6e4008'), (.58, '#bd8317'), (.8, '#eebb48'), (.94, '#ffe79c'), (1, '#fffbe2')]
    T.GEMA_R = [(0, '#6a1200'), (.35, '#d64a06'), (.7, '#ffab30'), (.92, '#ffe48a'), (1, '#fffdf0')]
    cual = vo.pieza(TODAS); g = np.radians
    def antes():
        if cual == 'tunica':                       # tres pares de alas que nacen entre los omóplatos
            PL, OR_ = vo.zonas(T, 'tunica', 2); vo.pinta(T, PL, 'pluma', (.80, .73, .60)); vo.pinta(T, OR_, 'metal', ORO)
            for s in (1, -1):
                for a, (ang0, ang1, l0, l1, n, z, w) in enumerate(((38, 84, .60, .44, 8, 1.545, .031), (92, 124, .46, .34, 5, 1.475, .027), (132, 158, .40, .30, 4, 1.415, .024))):
                    r = np.array([s * .060, .172, z]); br = [r, r + (s * .060, .040, .055 - .05 * a), r + (s * .135, .070, .075 - .10 * a)]; vo.tubo(T, f'hueso{s}{a}', br, [.016, .014, .007], OR_, '', 9, 10)
                    for i in range(n):
                        t = i / (n - 1); an = g(ang0 + (ang1 - ang0) * t); l = (l0 + (l1 - l0) * t) * (.90 + .10 * np.sin(np.pi * t)); d = np.array([s * np.sin(an), .22 + .05 * a, np.cos(an)]); p = br[1] * (.35 + .65 * t) + br[2] * (.65 - .65 * t); p = p + (0, .0032 * i, 0); lado = np.array([s * np.cos(an), 0, -np.sin(an)]); vo.pluma(T, f'pluma{s}{a}{i}', p, d, l, w, PL, lado, '', (s * .02, .03, -.05), .0018, .18)
                        if i < n - 1: vo.pluma(T, f'cobertora{s}{a}{i}', p + (0, -.007, 0), d + (0, -.03, 0), l * .42, w * .86, OR_, lado, '', (0, .01, -.012), .0020, .22)
        if cual == 'hombrera':                     # abanico de plumas de oro y marfil
            PL, OR_ = vo.zonas(T, 'hombrera_mago', 2); vo.pinta(T, PL, 'pluma', (.80, .73, .60)); vo.pinta(T, OR_, 'metal', ORO)
            for i, a in enumerate((6, 22, 38, 54, 70)):
                d = np.array([np.sin(g(a)), .16, np.cos(g(a))]); p = np.array([.048 + .0004 * a, .016 + .004 * i, .082 - .0004 * a]); l = np.array([np.cos(g(a)), 0, -np.sin(g(a))]); vo.pluma(T, f'larga{i}', p, d, (.205, .215, .205, .185, .160)[i], .021, PL, l, '', (.012, .015, -.012)); vo.pluma(T, f'corta{i}', p + (.004, -.012, -.002), d + (0, -.10, 0), (.118, .125, .118, .105, .092)[i], .0185, OR_, l, '', (.008, .008, -.008), .002)
    T.antes = antes


def disco(T, c, r, OR_, LL, grupo='', eje=(0, 1.), n=16, doble=True):
    """Aro solar con rayos: rectos y ondulados, alternos. eje: (y, z) del plano, inclinado."""
    c = np.asarray(c, float); up = np.array([0, eje[0], eje[1]]); up = up / np.linalg.norm(up); X = np.array([1., 0, 0]); f = lambda a, q: c + X * (q * np.sin(a)) + up * (q * np.cos(a))
    for j, (k, w) in enumerate(((1.0, .0072), (.86, .0036)) if doble else ((1.0, .0065),)): T.anadir_tira(f'halo{j}', vo.cordon([f(a, r * k) for a in np.linspace(0, 2 * np.pi, 49)], w), (49, 8), (201, 33), OR_); T.piezas[-1]['grupo'] = grupo
    for i in range(n):
        a = 2 * np.pi * i / n; lado = X * np.cos(a) - up * np.sin(a); l = r * (.62 if i % 2 == 0 else .40)
        if i % 2 == 0: vo.hoja(T, f'rayo{i}', [f(a, r * .98), f(a, r + l * .5), f(a, r + l)], [r * .10, r * .085, .0006], [.0050, .0040, .0005], OR_, lado, grupo, 6, 8, 0, 2)
        else: vo.hoja(T, f'rayo{i}', [f(a, r * .98), f(a + .05, r + l * .35), f(a - .05, r + l * .7), f(a + .02, r + l)], [r * .075, r * .07, r * .045, .0006], [.0042, .0036, .0028, .0005], OR_, lado, grupo, 10, 8, 0, 2)
        formas.esfera(T, f'chispa{i}', f(a + np.pi / n, r * .93), r * .035, LL, grupo, (7, 9))


def _halo(k):
    """Diadema de sol y, detrás de la cabeza, el gran disco de rayos."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; OR_, LL, PL = vo.zonas(T, (8, 8, 2030, 2030), 3); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, LL, 'llama', (1., .8, .5)); vo.pinta(T, PL, 'pluma', (.80, .73, .60)); cab, C0 = vo.cabeza()
    def banda(U, V): th = 360 * U - 180; w = .5 - V; al = .009 + .026 * np.exp(-(th / 22.)**2); return vo.polar(th, cab(th, 1.945) + .010 + .0045 * np.cos(w * np.pi), 1.954 + .004 * np.cos(np.radians(th)) + 2 * w * al, C0)
    T.anadir_tira('banda', banda, (73, 7), (401, 33), OR_); T.piezas[-1]['grupo'] = ''; p = vo.en_cabeza(0, 1.958, .018); disco(T, p + (0, 0, .004), .021, OR_, LL, '', (0, 1.), 12, False); formas.esfera(T, 'gema', p + (0, .001, .004), (.013, .008, .013), LL, '', (11, 17))
    for i, (s, t, l, a) in enumerate([(s, t, l, a) for s in (1, -1) for t, l, a in ((60, .085, 24), (74, .105, 40), (88, .100, 58), (102, .080, 76))]): q = vo.en_cabeza(s * t, 1.955, .012); vo.pluma(T, f'pluma{i}', q, (s * np.sin(g_(a)) * .9, .55, np.cos(g_(a))), l, .0135, PL if i % 2 else OR_, (s * np.cos(g_(a)), 0, -np.sin(g_(a))), '', (s * .006, .02, .004), .0015)
    H = np.array([0, C0[1] * -1 + .150, 2.010]); vo.tubo(T, 'sosten', [vo.en_cabeza(180, 1.955, .010), H + (0, -.02, -.10), H + (0, 0, -.165)], [.006, .005, .005], OR_, '', 8, 8); disco(T, H, .165, OR_, LL, '', (.10, 1.), 24); vo.a_la_cabeza(k, 'Tiara_Mago' + SUF, .03, 1.4)


def _baculo(k):
    """Cetro del sol: el astro encendido entre aros que giran, con dos alas."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; BL, CU, OR_, LL, PL = vo.zonas(T, (8, 8, 2030, 2030), 5); vo.pinta(T, BL, 'laca', (.74, .67, .54)); vo.pinta(T, CU, 'trenza', BERMEJO * 1.5); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, LL, 'llama', (1., .8, .5)); vo.pinta(T, PL, 'pluma', (.80, .73, .60)); C = np.array([0, 0, .56])
    vo.asta(T, -1.15, .36, .0135, BL, OR_, ((.145, .023), (-.145, .023), (-.40, .020), (-.66, .022), (.24, .021), (-1.08, .022)), CU); vo.tubo(T, 'copa', [(0, 0, .33), (0, 0, .345), (0, 0, .37), (0, 0, .40), (0, 0, .42)], [.013, .024, .029, .018, .009], OR_, '', 13, 8); vo.tubo(T, 'contera', [(0, 0, -1.13), (0, 0, -1.17), (0, 0, -1.25)], [.018, .013, .001], OR_, '', 10, 6)
    disco(T, C, .110, OR_, LL, '', (0, 1.), 20); formas.esfera(T, 'sol', C, .050, LL, '', (17, 27)); vo.aro(T, 'giro1', C, .070, .0032, OR_, '', 'z', 33, 7); vo.aro(T, 'giro2', C, .078, .0032, OR_, '', 'x', 33, 7)
    for s in (1, -1):
        for i, a in enumerate((34, 52, 70, 88)): vo.pluma(T, f'pluma{s}{i}', (s * .012, 0, .372 - .006 * i), (s * np.sin(g_(a)), .02 * (-1)**i, np.cos(g_(a))), .175 - .018 * i, .0165, PL if i % 2 else OR_, (s * np.cos(g_(a)), 0, -np.sin(g_(a))), '', (0, 0, .022))
    vo.a_la_mano(k, 'Baculo_Mago' + SUF, ao=.05)


g_ = np.radians
FORMAS = {'tiara': _halo, 'baculo': _baculo}
