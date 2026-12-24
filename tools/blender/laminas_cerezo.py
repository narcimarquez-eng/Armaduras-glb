"""Tema «cerezo» (★ Espíritu del Cerezo, mago de grado B): seda rosa y nácar cruzada como un kimono, ramas en flor bordadas y en volumen, pétalos por hombreras."""
import numpy as np

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, dentro
from hoja_placas import suave
from laminas_mago import Lienzo as Base
from temas import copia

SUF = 'Cerezo'
ROSA, CIRUELA, NACAR, FLOR, RAMA = (np.array(c) for c in ((.520, .150, .225), (.135, .026, .070), (.700, .610, .585), (.93, .55, .63), (.20, .105, .075)))


class Lienzo(Base):
    def trama(s, du, dv, r, a): return suave(.05, -.02, r - (.40 + .13 * np.cos(5 * a))) * suave(.07, .12, r) + .7 * suave(.05, .02, np.abs(np.hypot(np.abs(du) - 1, np.abs(dv) - 1) - .16))

    def voluta(s, x, y, ang, largo, giro, w=6.0, alto=4.5, cola=.30, donde=None, bola=True):
        """Ramita de cerezo con flores y capullos."""
        t = np.linspace(0, 1, 40); a = np.radians(ang + np.sign(giro) * (70 * t + 16 * np.sin(t * 9))); L = largo * .62; P = np.stack([x + np.cumsum(np.cos(a)) * L / 39, y + np.cumsum(np.sin(a)) * L / 39], 1); s.trazo(P, w * .62 * (1 - .7 * t) + .7, 4, donde, RAMA * 1.3, 'tela', .6)
        for j, i in enumerate((9, 17, 25, 32)):
            b = a[i] + (1 if j % 2 else -1) * 1.0; q = P[i] + L * .13 * np.array([np.cos(b), np.sin(b)]); s.trazo([P[i], q], [w * .3, w * .2], 2, donde, RAMA * 1.3, 'tela', .4)
            pt.flor(s, *q, L * (.105 - .012 * j), FLOR if j % 2 else NACAR * 1.15, donde=donde, giro=j) if L > 90 else s.trazo([q, q + .1], w * .6, 3, donde, FLOR, 'tela', .4)
        pt.flor(s, *P[-1], max(L * .10, 7), FLOR, donde=donde); return P

    def hojas(s, *a, **k): pass

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """Flor abierta sobre un aro de oro, con pétalos sueltos."""
        s.trazo([(x + r * 1.18 * np.cos(t), y + r * 1.18 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 60)], r * .055, 4, donde); pt.flor(s, x, y, r * 1.12, FLOR, donde=donde, nivel=5); pt.flor(s, x, y, r * .62, NACAR * 1.2, donde=donde, giro=.63, nivel=4); s.joya(x, y, r * .15, r * .20, r * .05)
        for i in range(5): t = 2 * np.pi * i / 5 - np.pi / 2 + .63; s.joya(x + r * 1.18 * np.cos(t), y + r * 1.18 * np.sin(t), r * .07, r * .10, r * .03)

    def runas(s, pts, alto=20, paso=1.25, w=1.7, donde=None):
        """En lugar de letras, pétalos que caen."""
        P = np.asarray(pts, float); n = max(int(np.hypot(*(P[-1] - P[0])) / (alto * 1.5)), 2); t = np.linspace(0, 1, len(P))
        for i in range(n): u = (i + .5) / n; c = np.array([np.interp(u, t, P[:, k]) for k in (0, 1)]); a = 2.4 * i; pt.petalo(s, pt.linea(c, c + alto * .8 * np.array([np.cos(a), np.sin(a)]), 0, 10), alto * .28, float(s.h[int(np.clip(c[1], 0, s.AL - 1)), int(np.clip(c[0], 0, s.AN - 1))]) + 2, FLOR, donde=donde)


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=ROSA, NOCHE=CIRUELA, MARFIL=NACAR, BAJO=lambda t: 1225 * (.80 + .20 * np.sqrt(np.clip(1 - (2 * (((t - 42) / 23) % 1) - 1)**2, 0, 1))) + (t - 180) * .4)
VIOLETA, NOCHE, MARFIL = ROSA, CIRUELA, NACAR


def tunica():
    def f(D, C, cx):
        D.pano(C, CIRUELA, damasco=60); pt.cruzado(D, C, cx, ROSA, NACAR); D.voluta(cx + 330, 940, -112, 640, -1, 11, donde=C); D.voluta(cx - 300, 520, -70, 420, 1, 9, donde=C); D.media_luna(cx - 20, 560, 58, C); D.ribete(C, 10, 5, 1.0 * (D.F > 300))
    def b(D, C, cx):
        D.pano(C, ROSA, damasco=74); D.voluta(cx - 250, 960, -80, 900, 1, 15, donde=C); D.voluta(cx - 170, 620, -20, 520, -1, 11, donde=C); D.media_luna(cx, 250, 92, C); D.ribete(C, 10, 5, 1.0 * (D.F > 300))
    return pt.tunica(B, Lienzo, f, b)


def capa_petalos(D, P, Q, col, filas, w):
    """Pétalos grandes que se pisan."""
    D.pano(P, col * .55, 0, 6, 2); x0, x1 = Q[-1][0], Q[0][0]; x0, x1 = min(x0, x1), max(x0, x1); xs, ys = zip(*sorted(Q)); y = lambda x: np.interp(x, xs, ys)
    for j in range(filas)[::-1]:
        n = int((x1 - x0) / w) + 2
        for i in range(-1, n): x = x0 + (i + (.5 if j % 2 else 0)) * w; b = y(x) * (1 - .62 * j / filas); pt.petalo(D, pt.linea((x, b - w * 1.9), (x + 5 * np.sin(i * 3), b), 0, 14), w * .66, 5 + 7 * (filas - j), col * (.86 + .24 * abs(np.sin(i * 2.1 + j))))


def esclavina():
    def a(D, P, Q): D.pano(P, NACAR, 0, damasco=52, contra=.80); D.cenefa(P, 9, 22, 5, CIRUELA, None, 40)
    def b(D, P, Q): D.pano(P, ROSA, 12, damasco=60); D.cenefa(P, 11, 0, 6); I = 1.0 * (dentro(P) > 13); [D.voluta(x - 30, y * .86, -60, 240, 1, 8, donde=I) for x, y in Q[::2]]; [D.media_luna(x, y * .52, 24, I) for x, y in Q[1::2]]
    return pt.esclavina(B, Lienzo, [(1.02, 9, 16, pt.ondas, a), (.74, 7, 15, pt.ondas, b)])


def hombrera():
    f = lambda col, n, w: lambda D, P, cx, Q: capa_petalos(D, P, [(cx - 430, Q[0][1])] + Q + [(cx + 430, Q[-1][1])], col, n, w)
    V, M = pt.hombrera(Lienzo, [('c', 600, 440, 5, pt.recto, f(ROSA * 1.05, 2, 118), 65), ('q', 465, 425, 5, pt.recto, f(FLOR, 2, 112), 66), ('a', 330, 405, 5, pt.recto, f(NACAR * 1.12, 2, 106), 67)])
    for k in V: M[k] = V[k].al & (np.abs(V[k].C - 480) < 440)
    return V, M


TODAS = {**B.TODAS, 'tunica': tunica, 'esclavina': esclavina, 'hombrera': hombrera}


def rampas(T):
    T.ORO_R = [(0, '#20100a'), (.3, '#6a3d22'), (.58, '#b57a48'), (.8, '#e2b27c'), (.94, '#fbdcb4'), (1, '#fff5e4')]                       # oro viejo rosado
    T.CUERO_R = [(0, '#0b0405'), (.35, '#2a1214'), (.65, '#57292a'), (.88, '#8d5150'), (1, '#c99a94')]
    T.GEMA_R = [(0, '#3a0418'), (.5, '#b41d56'), (.85, '#ff7da8'), (1, '#ffe3ec')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':                     # una rama en flor que sube desde el hombro
            RA, FL, NA, OR_ = vo.zonas(T, 'hombrera_mago', 4); formas.madera(T, RA, RAMA * 2.0); vo.pinta(T, FL, 'petalo', FLOR); vo.pinta(T, NA, 'petalo', NACAR * 1.25); vo.pinta(T, OR_, 'metal', ORO)
            vo.tubo(T, 'rama', [(.050, .040, .070), (.090, .020, .110), (.110, -.010, .165), (.150, -.020, .215)], [.0105, .0090, .0060, .0012], RA, '', 8, 14); vo.tubo(T, 'rama2', [(.096, .012, .125), (.080, .030, .170), (.095, .050, .215)], [.0065, .0045, .0010], RA, '', 7, 9); vo.tubo(T, 'rama3', [(.104, -.004, .150), (.150, .020, .150), (.180, .010, .172)], [.0055, .0035, .0008], RA, '', 7, 8)
            for i, (p, n, r) in enumerate((((.066, -.012, .098), (.4, -.7, .9), .036), ((.150, -.022, .214), (.4, -.6, .8), .028), ((.095, .050, .214), (0, .1, 1), .026), ((.180, .009, .172), (1, -.2, .5), .027), ((.112, -.018, .164), (-.2, -1, .4), .026), ((.090, .028, .116), (.6, .7, .7), .030), ((.076, .032, .172), (-.8, .3, .5), .022))): vo.flor(T, i, p, n, r, FL if i % 3 else NA, OR_)
    T.antes = antes


def _ramas(k):
    """Corona de ramas de cerezo que suben como astas, con flores en las sienes."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; RA, FL, NA, OR_ = vo.zonas(T, (8, 8, 2030, 2030), 4); formas.madera(T, RA, RAMA * 2.0); vo.pinta(T, FL, 'petalo', FLOR); vo.pinta(T, NA, 'petalo', NACAR * 1.25); vo.pinta(T, OR_, 'metal', ORO)
    P = [vo.en_cabeza(t, 1.952 + .010 * np.cos(np.radians(t)) + .004 * np.sin(np.radians(t * 5)), .011) for t in np.linspace(0, 360, 41)]; T.anadir_tira('aro', vo.cordon(P, .0058), (37, 8), (201, 33), RA); T.piezas[-1]['grupo'] = ''; i = 0
    for s in (1, -1):
        p = vo.en_cabeza(s * 58, 1.955, .010); a = [p, p + (s * .022, .004, .030), p + (s * .032, .022, .078), p + (s * .064, .030, .122), p + (s * .070, .044, .168)]; vo.tubo(T, f'asta{s}', a, [.0085, .0078, .0060, .0040, .0008], RA, '', 8, 16)
        vo.tubo(T, f'gajo{s}', [a[1], a[1] + (s * .030, -.012, .020), a[1] + (s * .044, -.016, .050)], [.0058, .0038, .0007], RA, '', 7, 8); vo.tubo(T, f'ramo{s}', [a[2], a[2] + (-s * .012, .014, .034), a[2] + (-s * .004, .018, .066)], [.0050, .0032, .0006], RA, '', 7, 8)
        q = vo.en_cabeza(s * 74, 1.950, .018)
        for c, n, r in ((q, (s, -.35, .2), .031), (vo.en_cabeza(s * 48, 1.962, .016), (s * .7, -.8, .3), .023), (vo.en_cabeza(s * 98, 1.946, .018), (s, .3, .1), .024), (a[4], (s * .4, -.3, 1), .020), (a[1] + (s * .044, -.016, .050), (s * .6, -.6, .6), .019), (a[2] + (-s * .004, .018, .066), (0, -.4, 1), .017), (a[3], (s, -.4, .4), .018)): vo.flor(T, i, c, n, r, FL if i % 3 else NA, OR_); i += 1
        for j, (dx, l) in enumerate(((0, .13), (.012, .09))): b = q + (0, .012 * j, -.012); vo.tubo(T, f'hilo{s}{j}', [b, b + (s * .006, 0, -l * .5), b + (s * .004, 0, -l)], .0011, OR_, '', 5, 6); formas.esfera(T, f'cuenta{s}{j}', b + (s * .004, 0, -l), (.005, .005, .008), OR_, '', (6, 9))
    vo.flor(T, 20, vo.en_cabeza(0, 1.966, .014), (0, -1, .35), .022, FL, OR_); vo.a_la_cabeza(k, 'Tiara_Mago' + SUF, .03, 1.4)


def _rama(k):
    """Una rama viva de cerezo que se cierra en media luna alrededor de su espíritu."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; RA, CU, FL, NA, OR_, GE = vo.zonas(T, (8, 8, 2030, 2030), 6); formas.madera(T, RA, RAMA * 2.0); vo.pinta(T, CU, 'trenza', ROSA); vo.pinta(T, FL, 'petalo', FLOR); vo.pinta(T, NA, 'petalo', NACAR * 1.25); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, GE, 'brillo', (.8, .8, .8))
    vo.asta(T, -1.15, .30, .0140, RA, OR_, ((.145, .021), (-.145, .021), (-.66, .020), (.27, .022), (-1.10, .021)), CU); C = np.array([0, 0, .47]); f = lambda t, r: C + (r * np.sin(np.radians(t)), 0, -r * np.cos(np.radians(t)))
    vo.tubo(T, 'luna', [(0, 0, .28)] + [f(t, r) for t, r in ((22, .150), (60, .142), (100, .140), (140, .136), (175, .134), (205, .128), (228, .122))], [.0150, .0185, .0180, .0155, .0130, .0100, .0060, .0010], RA, '', 10, 30)
    vo.tubo(T, 'enredo', [(-.004, .010, .24), (-.020, 0, .32), (-.070, 0, .355), (-.118, 0, .42), (-.128, 0, .49)], [.0095, .0090, .0070, .0048, .0008], RA, '', 8, 16)
    G = [(f(100, .140), (.10, 0, .02)), (f(140, .136), (.075, .01, .075)), (f(175, .134), (.02, -.01, .095)), (f(60, .142), (.085, 0, -.030))]; i = 0
    for j, (a, d) in enumerate(G): a, d = np.array(a), np.array(d); vo.tubo(T, f'gajo{j}', [a, a + d * .5 + (0, .008, .006), a + d], [.0075, .0050, .0008], RA, '', 7, 8); vo.flor(T, i, a + d, d + (0, -.03, 0), .032, FL if j % 2 else NA, OR_); vo.flor(T, i + 1, a + d * .45 + (0, -.012, .012), (0, -1, .4), .025, FL, OR_); vo.flor(T, i + 2, a + d * .5 + (0, .016, 0), (0, 1, .4), .024, NA, OR_); i += 3
    for c, n, r in ((f(228, .122), (-.4, -.5, -.4), .026), ((-.128, 0, .488), (-.6, -.4, .8), .029), ((-.076, -.010, .356), (-.5, -1, 0), .025), ((-.072, .012, .356), (-.5, 1, 0), .024), (f(205, .128), (-.5, -.6, 1), .027), ((.012, -.016, .296), (.3, -1, .2), .024)): vo.flor(T, i, c, n, r, FL if i % 3 else NA, OR_); i += 1
    formas.cristal(T, 'alma', C + (0, 0, -.052), (0, 0, 1), .115, .024, GE); [vo.aro(T, f'orbita{j}', C + (0, 0, .006), .052, .0020, OR_, '', e, 29, 6) for j, e in enumerate('yz')]; vo.a_la_mano(k, 'Baculo_Mago' + SUF, ao=.05)


FORMAS = {'tiara': _ramas, 'baculo': _rama}
