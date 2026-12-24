"""Tema «tormenta» (★ Invocador de la Tormenta, mago de grado A): azul de nube cerrada, gris plata, cobre bobinado y relámpagos encendidos."""
import numpy as np

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_mago import Lienzo as Base
from temas import copia

SUF = 'Tormenta'
NUBE, NEGRO, PLOMO, RAYO = (np.array(c) for c in ((.030, .062, .175), (.014, .020, .052), (.300, .335, .420), (.72, .92, 1.0)))


class Lienzo(Base):
    def trama(s, du, dv, r, a): return sum(suave(.07, .02, np.abs(np.hypot(du - x, dv - y) - q)) * (dv < y + .1) for x, y, q in ((-.38, .2, .30), (.30, .12, .42), (0, .55, .30)))

    def rayo(s, a, b, w=5, donde=None, ramas=2, sem=0):
        """Relámpago encendido de a hasta b, con ramas."""
        a, b = np.asarray(a, float), np.asarray(b, float); v = b - a; L = max(np.hypot(*v), 1); n = np.array([-v[1], v[0]]) / L; k = max(4, int(L / 34)); g = np.random.default_rng(int(abs(a[0] * 7 + a[1] * 3 + sem))); q = g.uniform(.35, 1, k + 1) * np.where(np.arange(k + 1) % 2, 1, -1) * L * .075; q[0] = q[-1] = 0
        P = a + v * np.linspace(0, 1, k + 1)[:, None] + n * q[:, None]; W = np.linspace(w, w * .25, k + 1); s.trazo(P, W + 3, 2, donde, NUBE * 1.6, 'tela', .5); s.trazo(P, W, 3.5, donde, RAYO, 'gema', 0)
        for i in range(ramas):
            j = 1 + (i * 2 + 1) % (k - 1); d = (v / L * np.cos(.75) + n * np.sin(.75) * (1 if i % 2 else -1)); s.rayo(P[j], P[j] + d * L * .30, w * .55, donde, 0, i + 1) if L > 60 else None
        return P

    def voluta(s, x, y, ang, largo, giro, w=6.0, alto=4.5, cola=.30, donde=None, bola=True):
        a = np.radians(ang + np.sign(giro) * 22); return s.rayo((x, y), (x + largo * .55 * np.cos(a), y + largo * .55 * np.sin(a)), w * .62, donde, 2)

    def hojas(s, *a, **k): pass

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """El ojo de la tormenta: tres brazos de nube en espiral y el rayo en medio."""
        q = 1 if donde is None else donde; z = float(s.h[int(y), int(x)]); s.trazo([(x + r * 1.30 * np.cos(t), y + r * 1.30 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 60)], r * .09, 5, donde); s.trazo([(x + r * 1.12 * np.cos(t), y + r * 1.12 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 60)], r * .025, 3, donde)
        for i in range(8): t = 2 * np.pi * (i + .5) / 8; s.trazo([(x + r * 1.30 * np.cos(t), y + r * 1.30 * np.sin(t)), (x + r * 1.62 * np.cos(t), y + r * 1.62 * np.sin(t))], [r * .11, .7], 5, donde)
        for i in range(3): t = np.linspace(0, 1, 30); a = 2.094 * i + 3.4 * t; R = r * (1.02 - .72 * t); s.trazo(np.stack([x + R * np.cos(a), y + R * np.sin(a)], 1), r * (.13 * np.sin(np.pi * (.15 + .8 * t))), 6, donde, PLOMO * 1.7, 'plata')
        p = s.poli([(x + a * r, y + b * r) for a, b in ((.16, -.86), (-.34, .10), (-.04, .06), (-.18, .86), (.36, -.16), (.04, -.12))]) * q; s.placa(p, z + 11, r * .10, r * .07, 'gema', RAYO * np.ones((s.AL, s.AN, 1)))


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=NUBE, NOCHE=NEGRO, MARFIL=PLOMO, BAJO=lambda t: 1225 * (.70 + .30 * (1 - np.abs(2 * (((t - 42) / 17.25) % 1) - 1))) + (t - 180) * .4)
VIOLETA, NOCHE, MARFIL = NUBE, NEGRO, PLOMO


def tunica():
    def f(D, C, cx):
        D.pano(C, NUBE, damasco=80); [D.rayo((cx + s * 300, 60 + 330), (cx + s * 250, 940), 7, C, 3) for s in (1, -1)]
        S = D.poli(espejar([(0, 150), (60, 118), (150, 20), (190, 14), (150, 420), (170, 1010), (0, 1010)], cx)) * C; D.pano(S, PLOMO, 6, 6, 3, damasco=48, contra=.84); D.ribete(S, 11, 6)
        P = D.poli(espejar([(0, 190), (150, 120), (268, 150), (300, 330), (226, 470), (90, 520), (0, 600)], cx)) * C; D.placa(P, 20, 22, 15, 'plata', np.array([.42, .46, .54])); D.ribete(P, 14, 8); I = 1.0 * (dentro(P) > 18); D.media_luna(cx, 340, 100, I); [D.rayo((cx + s * 175, 250), (cx + s * 262, 400), 4, I, 1) for s in (1, -1)]
        for i in range(4):                         # abrazaderas de cobre con su bobina
            y = 660 + 86 * i; q = D.poli(espejar([(0, y - 28), (150, y - 20), (168, y), (150, y + 20), (0, y + 28)], cx)) * C; D.placa(q, 16, 9, 7, 'oro', ORO * .9); D.ribete(q, 6, 4); [D.trazo([(cx + x, y - 18), (cx + x + 6, y + 18)], 5, 6, q) for x in range(-66, 70, 13)]; [D.joya(cx + s * 112, y, 9, 13, 5) for s in (1, -1)]
        D.ribete(C, 10, 5, 1.0 * (D.F > 300))
    return pt.tunica(B, Lienzo, f)


def esclavina():
    def a(D, P, Q): D.pano(P, PLOMO, 0, damasco=56, contra=.84); D.cenefa(P, 9, 0, 5)
    def b(D, P, Q):
        D.pano(P, NUBE, 12, damasco=64); D.cenefa(P, 12, 0, 7); I = 1.0 * (dentro(P) > 14)
        for i, (x, y) in enumerate(Q): D.rayo((x + 14, 60), (x - 6, y * .92), 6, I, 3) if i % 2 else D.media_luna(x, y * .55, 34, I)
        D.trazo([(80, 34), (1090, 34)], 7, 6, P)
    return pt.esclavina(B, Lienzo, [(1.06, 11, 16, pt.picos, a), (.78, 9, 14, pt.picos, b)])


def hombrera():
    def t(col, c): return lambda D, P, cx, Q: (D.pano(P, col, 0, 10, 4, damasco=60, contra=c), D.cenefa(P, 13, 0, 8), [D.rayo((x, y * .50), (x + 5, y * .90), 5, 1.0 * (dentro(P) > 15), 2) for x, y in Q])
    def metal(D, P, cx, Q):
        D.placa(P, 0, 20, 13, 'plata', np.array([.42, .46, .54])); D.ribete(P, 15, 9); I = 1.0 * (dentro(P) > 20); D.media_luna(cx, 160, 66, I)
        for s in (1, -1): [D.trazo([(cx + s * x, 26), (cx + s * (x + 26), 250)], 7, 7, I) for x in range(170, 330, 24)]; D.rayo((cx + s * 120, 60), (cx + s * 150, 270), 4, I, 1)
    return pt.hombrera(Lienzo, [('c', 620, 440, 7, pt.picos, t(NUBE, 1.5), 65), ('q', 480, 425, 5, pt.picos, t(PLOMO, .84), 66), ('a', 340, 405, 3, pt.picos, metal, 67)])


TODAS = {**B.TODAS, 'tunica': tunica, 'esclavina': esclavina, 'hombrera': hombrera}


def bobina(T, n, a, b, r, w, vueltas, R, grupo=''):
    """Hilo de cobre enrollado de a hasta b."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = (b - a) / np.linalg.norm(b - a); p = np.cross(d, [0, 1., 0]); p /= np.linalg.norm(p); q = np.cross(d, p); t = np.linspace(0, 1, vueltas * 14); c = t * vueltas * 2 * np.pi; P = a + (b - a) * t[:, None] + r * (p * np.cos(c)[:, None] + q * np.sin(c)[:, None]); T.anadir_tira(n, vo.cordon(P, w), (vueltas * 9 + 1, 5), (vueltas * 24 + 1, 13), R); T.piezas[-1]['grupo'] = grupo


def chispa(T, n, a, b, w, R, grupo='', sem=1, ancho=.16):
    """Relámpago en volumen entre dos puntos."""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(sem); k = 7; L = np.linalg.norm(b - a); j = g.normal(0, 1, (k + 1, 3)) * L * ancho * .5; j[0] = j[-1] = 0; P = a + (b - a) * np.linspace(0, 1, k + 1)[:, None] + j; Q = np.concatenate([np.linspace(P[i], P[i + 1], 5)[:-1] for i in range(k)] + [P[-1:]]); T.anadir_tira(n, vo.cordon(Q, w * np.interp(np.linspace(0, 1, len(Q)), [0, .5, 1], [1, .75, 1])), (len(Q), 5), (len(Q), 13), R); T.piezas[-1]['grupo'] = grupo


def rampas(T):
    T.BRASA = True
    T.ORO_R = [(0, '#170804'), (.3, '#52230f'), (.58, '#9a4f27'), (.8, '#cf8450'), (.94, '#f3bd8e'), (1, '#ffe9d2')]                       # cobre
    T.PLATA_R = [(0, '#0c1018'), (.35, '#2b3442'), (.62, '#5f6c80'), (.84, '#a3b1c4'), (1, '#eef4fb')]
    T.CUERO_R = [(0, '#04050a'), (.35, '#10131f'), (.65, '#242a3d'), (.88, '#454f6a'), (1, '#8a96b4')]
    T.GEMA_R = [(0, '#062a5a'), (.4, '#0f7fd0'), (.75, '#5fd4ff'), (.95, '#d0f6ff'), (1, '#ffffff')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':                     # tres pararrayos de cobre con su bobina y el rayo que salta entre ellos
            CO, LL = vo.zonas(T, 'hombrera_mago', 2); vo.pinta(T, CO, 'metal', ORO); vo.pinta(T, LL, 'llama', RAYO); F = []
            for i, (p, d, l) in enumerate((((.058, .000, .086), (.42, .0, 1.), .150), ((.050, -.036, .074), (.30, -.42, 1.), .105), ((.050, .038, .074), (.30, .42, 1.), .110))):
                p, d = np.array(p), np.array(d) / np.linalg.norm(d); vo.tubo(T, f'pua{i}', [p - d * .014, p + d * l * .30, p + d * l * .7, p + d * l], [.0110, .0085, .0060, .0050], CO, '', 9, 8); bobina(T, f'bobina{i}', p + d * l * .12, p + d * l * .62, .0105, .0028, 6, CO); formas.esfera(T, f'bola{i}', p + d * (l + .010), .0150 if i == 0 else .0115, LL if i == 0 else CO, '', (10, 15)); F.append(p + d * (l + .010))
            chispa(T, 'chispa1', F[1], F[0], .0028, LL, '', 3); chispa(T, 'chispa2', F[2], F[0], .0028, LL, '', 5)
    T.antes = antes


def _corona(k):
    """Diadema de cobre con dos cuernos de pararrayos y el arco eléctrico entre las puntas."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; CO, PL, LL = vo.zonas(T, (8, 8, 2030, 2030), 3); vo.pinta(T, CO, 'metal', ORO); vo.pinta(T, PL, 'acero', (.45, .5, .58)); vo.pinta(T, LL, 'llama', RAYO); cab, C0 = vo.cabeza()
    def banda(U, V): th = 360 * U - 180; w = .5 - V; al = .012 + .030 * np.exp(-(th / 26.)**2) + .010 * np.exp(-((np.abs(th) - 74) / 16.)**2); return vo.polar(th, cab(th, 1.945) + .010 + .0045 * np.cos(w * np.pi), 1.952 + .004 * np.cos(np.radians(th)) + 2 * w * al, C0)
    T.anadir_tira('banda', banda, (73, 7), (401, 33), PL); T.piezas[-1]['grupo'] = ''
    for j, w in enumerate((.5, -.5)): P = [banda(np.array([[u]]), np.array([[.5 - w]]))[0, 0] for u in np.linspace(0, 1, 81)]; T.anadir_tira(f'canto{j}', vo.cordon(P, .0036), (73, 6), (321, 21), CO); T.piezas[-1]['grupo'] = ''
    F = []
    for s in (1, -1):
        p = vo.en_cabeza(s * 74, 1.955, .012); a = [p + (-s * .006, 0, -.004), p + (s * .026, -.006, .018), p + (s * .044, -.012, .062), p + (s * .032, -.016, .112), p + (s * .010, -.020, .150)]; vo.tubo(T, f'cuerno{s}', a, [.0125, .0115, .0088, .0062, .0040], CO, '', 10, 18); bobina(T, f'bobina{s}', p + (s * .036, -.009, .040), p + (s * .041, -.014, .092), .0105, .0026, 6, CO); formas.esfera(T, f'bola{s}', a[-1] + (0, 0, .008), .0110, LL, '', (10, 15)); F.append(a[-1] + (0, 0, .008)); formas.esfera(T, f'disco{s}', p + (s * .004, 0, .002), (.010, .019, .019), PL, '', (9, 17))
    chispa(T, 'arco', F[0], F[1], .0026, LL, '', 11, .13); chispa(T, 'arco2', F[0], F[1], .0018, LL, '', 4, .22); formas.cristal(T, 'gema', vo.en_cabeza(0, 1.938, .016), (0, -.10, 1), .046, .0105, LL); vo.a_la_cabeza(k, 'Tiara_Mago' + SUF, .03, 1.4)


def _baculo(k):
    """Horquilla de cobre con la tormenta encerrada entre las puntas."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; NE, CU, CO, PL, LL = vo.zonas(T, (8, 8, 2030, 2030), 5); vo.pinta(T, NE, 'acero', (.24, .27, .33)); vo.pinta(T, CU, 'trenza', NUBE * 2.2); vo.pinta(T, CO, 'metal', ORO); vo.pinta(T, PL, 'acero', (.5, .55, .62)); vo.pinta(T, LL, 'llama', RAYO); C = np.array([0, 0, .49])
    vo.asta(T, -1.15, .34, .0135, NE, CO, ((.145, .022), (-.145, .022), (-.66, .021), (-1.08, .021)), CU); bobina(T, 'espiral', (0, 0, .165), (0, 0, .315), .0165, .0042, 9, CO); vo.tubo(T, 'copa', [(0, 0, .32), (0, 0, .335), (0, 0, .36), (0, 0, .385), (0, 0, .39)], [.013, .024, .030, .021, .010], PL, '', 13, 7); vo.tubo(T, 'punta', [(0, 0, -1.13), (0, 0, -1.17), (0, 0, -1.24)], [.017, .012, .001], CO, '', 10, 6); F = []
    for i, s in enumerate((1, -1)): vo.hoja(T, f'brazo{i}', [(s * .010, 0, .355), (s * .075, 0, .385), (s * .118, 0, .470), (s * .098, 0, .575), (s * .052, 0, .660)], [.016, .020, .022, .017, .002], [.011, .011, .010, .008, .001], CO, (0, 0, 1) if 0 else (s, 0, -.2), '', 20, 8, 0, 1.3); vo.cuerno(T, f'espina{i}', [(s * .112, 0, .440), (s * .152, 0, .470), (s * .172, 0, .530)], .0125, PL); F.append(np.array([s * .098, 0, .560]))
    formas.esfera(T, 'nucleo', C, .036, LL, '', (15, 23)); [vo.aro(T, f'giro{j}', C, .056 + .007 * j, .0028, PL, '', e, 31, 6) for j, e in enumerate('yzx')]
    for j, (a, b) in enumerate(((F[0], C), (F[1], C), ((.052, 0, .655), (-.052, 0, .655)), ((.110, 0, .45), C), ((-.110, 0, .45), C))): chispa(T, f'chispa{j}', a, b, .0030, LL, '', 7 + j, .20)
    vo.a_la_mano(k, 'Baculo_Mago' + SUF, ao=.05)


FORMAS = {'tiara': _corona, 'baculo': _baculo}
