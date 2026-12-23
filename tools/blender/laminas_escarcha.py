"""Tema «escarcha» (★ Soberano de Escarcha, mago de grado A): seda blanca y azul glaciar, plata, copos de nieve y cristales de hielo en volumen."""
import numpy as np

import formas
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_mago import Lienzo as Base
from temas import copia

SUF = 'Escarcha'
GLACIAR, HONDO, NIEVE = (np.array(c) for c in ((.038, .118, .250), (.012, .034, .085), (.56, .66, .77)))


def diente(v, i=0): return .70 + (.30 if i % 2 == 0 else .20) * (1 - np.abs(2 * v - 1))**1.5      # carámbano: uno largo y uno corto


class Lienzo(Base):
    def trama(s, du, dv, r, a):                    # copos pequeños
        b = np.abs(((np.degrees(a) + 30) % 60) - 30); return suave(.055, .02, r * np.sin(np.radians(b))) * suave(.78, .70, r) + suave(.05, .0, np.abs(r - .40) - .02) * suave(6, 14, b) * .8

    def voluta(s, x, y, ang, largo, giro, w=6.0, alto=4.5, cola=.30, donde=None, bola=True):
        """Rama de escarcha: tallo casi recto con púas a 60°."""
        t = np.linspace(0, 1, 30); a = np.radians(ang + np.sign(giro) * 26 * t); L = largo * .60; P = np.stack([x + np.cumsum(np.cos(a)) * L / 29, y + np.cumsum(np.sin(a)) * L / 29], 1); s.trazo(P, w * .72 * (1 - .75 * t) + .5, alto, donde)
        for i in range(4, 27, 5):
            l = L * .26 * (1 - .62 * t[i])
            for q in (1, -1): b = a[i] + q * np.radians(56); s.trazo([P[i], P[i] + l * np.array([np.cos(b), np.sin(b)])], [w * .46, .5], alto * .8, donde)
        return P

    def hojas(s, P, i, lado, largo, w=4.0, donde=None): pass

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """Copo de nieve de plata con una gema de hielo en el centro."""
        for i in range(6):
            t = np.pi / 3 * i - np.pi / 2; v, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]); c = np.array([x, y], float); s.trazo([c, c + v * r * 1.5], [r * .13, r * .035], 7, donde)
            for d, l in ((.62, .46), (.94, .36), (1.22, .20)):
                for q in (1, -1): s.trazo([c + v * r * d, c + v * r * (d + l * .6) + n * q * l * r], [r * .075, r * .02], 6, donde)
            m = t + np.pi / 6; s.trazo([c + r * .42 * np.array([np.cos(m), np.sin(m)]), c + r * .78 * np.array([np.cos(m), np.sin(m)])], [r * .06, r * .02], 5, donde)
        s.joya(x, y, r * .26, r * .36, r * .10)


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=GLACIAR, NOCHE=HONDO, MARFIL=NIEVE, BAJO=lambda t: 1225 * (.52 + .48 * diente(((t - 42) / 19.7) % 1, int((t - 42) / 19.7))) + (t - 180) * .4)
VIOLETA, NOCHE, MARFIL = GLACIAR, HONDO, NIEVE


def esclavina():
    """Dos capas de carámbanos: la de abajo, blanca; la de encima, azul con el filo de plata."""
    V, M = B.esclavina(); g = 6.0; D = Lienzo(1100, 700, 63); th = lambda x: x * g; largo = lambda t: np.interp(t, [0, 14, 45, 90, 135, 180], [270, 285, 320, 360, 430, 520])
    def capa(k, n, corte): t = np.linspace(corte, 182, 500); v = (180 - t) / (180 - corte) * n + .5; return D.poli([(1400, 0), (th(corte), 0)] + [(th(a), largo(a) * k * diente(b % 1, int(b))) for a, b in zip(t, v)] + [(1400, largo(180) * k)])
    A = capa(1.08, 13, 17); D.pano(A, NIEVE, 0, damasco=52, contra=.74); D.cenefa(A, 8, 0, 6)
    Q = capa(.74, 9, 15); D.pano(Q, GLACIAR, 12, damasco=60); D.cenefa(Q, 11, 0, 7); I = 1.0 * (dentro(Q) > 14)
    for i in range(5): t = 180 - (180 - 15) / 9 * 2 * i; D.media_luna(th(t), largo(t) * .40, 30, I); D.voluta(th(t), largo(t) * .52, 90, 130, 0, 6, donde=I)
    D.trazo([(th(15), 34), (th(181), 34)], 6, 6, Q); D.trazo([(th(15), 52), (th(181), 52)], 2.4, 3, Q); V['m'], M['m'] = D, D.al & (D.F < 690) & (D.C < th(180.2)); return V, M


def hombrera():
    V, M = {}, {}; cx = 480
    for n, col, fila, an, k, sem in (('c', GLACIAR, 620, 440, 7, 65), ('q', NIEVE, 470, 425, 7, 66), ('a', None, 320, 405, 5, 67)):
        D = Lienzo(960, 640, sem); x = np.linspace(-an, an, 400); v = (x + an) / (2 * an) * k; P = D.poli([(cx + an, 0), (cx - an, 0)] + [(cx + a, fila * (1 - .20 * (a / an)**2) * diente(b % 1, int(b) + 1)) for a, b in zip(x, v)])
        if col is None: D.placa(P, 0, 14, 8, 'plata', np.array([.62, .70, .80])); D.ribete(P, 12, 7); I = 1.0 * (dentro(P) > 16); D.media_luna(cx, 138, 62, I); [D.voluta(cx + s * 120, 90, 90 - s * 62, 330, s, 9, 5, donde=I) for s in (1, -1)]; [D.voluta(cx + s * 250, 40, 90 - s * 20, 260, -s, 7, 5, donde=I) for s in (1, -1)]
        else:
            D.pano(P, col, 0, 10, 4, damasco=56, contra=1.45 if n == 'c' else .74); D.cenefa(P, 12, 0, 7); I = 1.0 * (dentro(P) > 14)
            for i in range(k):
                if i % 2: xx = cx - an + 2 * an * (i + .5) / k; D.joya(xx, fila * (1 - .20 * ((xx - cx) / an)**2) * .76, 13, 26, 6)
                else: xx = cx - an + 2 * an * (i + .5) / k; D.voluta(xx, fila * .50, 90, 130, 0, 6, donde=I)
        V[n], M[n] = D, P > .5
    return V, M


def tiara():
    """Aro de plata con copo al frente; en las sienes, abanicos de hielo."""
    V, M = {}, {}; cx = 550
    for v in 'fb':
        D = Lienzo(1100, 420, 79); y0, y1 = 322, 380
        C = D.poli(espejar([(0, 130), (34, 226), (70, 262), (108, 214), (150, 288), (204, 250), (250, 306), (300, 272), (350, y0), (551, y0), (551, y1), (300, y1), (140, 392), (0, 418)], cx)) if v == 'f' else D.poli([(0, y0), (1100, y0), (1100, y1), (0, y1)])
        D.placa(C, 0, 10, 6, 'oro', ORO * .86); D.ribete(C, 8, 5, 1.0 * (np.abs(D.C - cx) < 545))
        if v == 'f': D.media_luna(cx, 300, 44, C); [D.joya(cx + s * x, y, 9, r, 4) for s in (1, -1) for x, y, r in ((150, 338, 18), (250, 346, 14), (350, 350, 13), (450, 351, 13))]
        else: [D.joya(x, 351, 9, 13, 5) for x in range(100, 1100, 150)]
        V[v], M[v] = D, C > .5
    W = Lienzo(1100, 420, 80); A = np.zeros((420, 1100))
    for i, (a, l, w) in enumerate(((-6, 260, 20), (-26, 350, 24), (-48, 380, 25), (-70, 290, 21))):
        r = np.radians(a); v, n = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)]); c = np.array([70, 330.]); m = W.poli([tuple(c + v * l * t + n * w * q) for t, q in ((0, -.5), (.62, -1), (1, 0), (.62, 1), (0, .5))]); W.placa(m, 5 * i, 14, 10, 'plata', np.array([.70, .84, .94])); W.ribete(m, 3.5, 2); W.trazo([c + v * l * .1, c + v * l * .96], [3, .7], 6, m, np.array([.9, .96, 1.]), 'plata'); A = np.maximum(A, m)
    q = W.poli([(70 + 44 * np.sin(t), 330 - 44 * np.cos(t)) for t in np.linspace(0, 2 * np.pi, 7)[:-1]]); W.placa(q, 24, 12, 8, 'oro', ORO * .9); W.ribete(q, 7, 5); W.joya(70, 330, 15, 22, 5); V['w'], M['w'] = W, np.maximum(A, q) > .5; return V, M


def baculo():
    """Cabeza: anillo de plata del que salen puntas de copo; el cristal va en el centro."""
    from scipy import ndimage as ndi
    D = Lienzo(1100, 1100, 81); cx, cy = 550, 520; c = np.array([cx, cy], float); a = np.linspace(0, 2 * np.pi, 121)
    for i in range(6):
        t = np.pi / 3 * i - np.pi / 2
        if i == 3: continue
        v, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)]); L = 330 if i == 0 else 300
        for d, l in ((.52, .30), (.76, .20)):
            for q in (1, -1): p = c + v * (200 + L * (d - .4)); e = p + v * L * l * .62 + n * q * L * l; m = D.poli([tuple(p - v * 17), tuple(e), tuple(p + v * 17)]); D.placa(m, 4, 10, 7, 'oro', ORO * .82); D.ribete(m, 4, 3)
        m = D.poli([tuple(c + v * r_ + n * w) for r_, w in ((190, -20), (190 + L * .30, -34), (190 + L, 0), (190 + L * .30, 34), (190, 20))]); D.placa(m, 10, 18, 13, 'oro', ORO * .88); D.ribete(m, 7, 4); D.joya(*(c + v * (190 + L * .30)), 13 if i % 3 else 13, 30, 6)
    R = D.poli([(cx + 232 * np.cos(t), cy + 232 * np.sin(t)) for t in a[:-1]]) * (1 - D.poli([(cx + 168 * np.cos(t), cy + 168 * np.sin(t)) for t in a[:-1]])); D.placa(R, 18, 22, 15, 'oro', ORO * .9); D.ribete(R, 10, 6); D.runas([(cx + 200 * np.cos(t), cy + 200 * np.sin(t)) for t in a], 30, 1.3, 2.6, R)
    b = D.poli(espejar([(0, 720), (54, 740), (96, 830), (70, 930), (54, 1010), (0, 1060)], cx)); D.placa(b, 24, 20, 14, 'oro', ORO * .9); D.ribete(b, 10, 6); D.media_luna(cx, 850, 40, b)
    m = D.al & (D.h > -50); m = ndi.binary_opening(m, iterations=2); lab, n = ndi.label(m); m = lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))); return {'c': D}, {'c': m}


TODAS = {**B.TODAS, 'esclavina': esclavina, 'hombrera': hombrera, 'tiara': tiara, 'baculo': baculo}


def rampas(T):
    T.ORO_R = [(0, '#0b111b'), (.3, '#2c3949'), (.58, '#64768a'), (.8, '#a3b6c8'), (.94, '#dde8f2'), (1, '#ffffff')]                       # plata fría
    T.PLATA_R = [(0, '#0a2436'), (.3, '#24597c'), (.58, '#5a9cc0'), (.8, '#9ed0e6'), (.94, '#dcf3fb'), (1, '#ffffff')]                     # hielo
    T.GEMA_R = [(0, '#03202e'), (.5, '#0c6d96'), (.85, '#3fbce6'), (1, '#c4f4ff')]
    import sys
    cual = next(a for a in sys.argv[1:] if a in TODAS); r4 = lambda *q: tuple(int(v * T.ESC) for v in q)
    def hielo(R):
        x, y, w, h = R; F, C = np.mgrid[0:h, 0:w]; g = np.random.default_rng(3).random((h, w)); k = np.clip(F / h, 0, 1)[..., None]; luz = np.where((C / w * 6).astype(int) % 2 == 0, 1.12, .86)[..., None]; T.pegar(x, y, np.array([.62, .80, .92]) * luz * (.72 + .5 * k) * (.96 + .08 * g[..., None]), plata=np.ones((h, w)))
    def antes():
        if cual == 'hombrera':
            R = r4(1220, 1150, 500, 700); hielo(R)
            for i, (th, y0, r0, l, a, sube, ab) in enumerate(((90, .060, .058, .170, .019, 1.25, .80), (58, .058, .052, .125, .015, 1.0, .75), (124, .058, .052, .135, .016, 1.05, .75), (74, .020, .082, .095, .012, .55, 1.0), (108, .020, .082, .100, .012, .55, 1.0), (90, .092, .034, .115, .013, 1.7, .35))):
                q = np.radians(th); f = np.array([np.sin(q), -np.cos(q), 0]); formas.cristal(T, f'hielo{i}', f * r0 + [0, 0, y0], f * ab + [0, 0, sube], l, a, R, giro=.4 * i)
        if cual == 'tiara':
            from enrollar import N, cuerpo, polar
            R = r4(1100, 1840, 900, 190); hielo(R); cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']
            for i, th in enumerate((-78, -58, -38, -19, 0, 19, 38, 58, 78, 104, -104, 132, -132, 162, -162)):
                alto = (.125 if th == 0 else .092 - .00028 * abs(th)) * (1.0 if i % 2 == 0 else .74); p = polar(np.array([float(th)]), cab(th, 1.935) + .013, 1.952 - .006 * (1 - np.cos(np.radians(th))), C0)[0]; f = np.array([np.sin(np.radians(th)), -np.cos(np.radians(th)), 0]); formas.cristal(T, f'hielo{i}', p, f * .22 + [0, 0, 1], alto, .0098 if th == 0 else .0078, R, giro=.5 * i, fino=(6, 13))
        if cual == 'baculo':
            R = r4(1420, 1670, 600, 360)
            for i, (x, d, l, a) in enumerate(((.022, (.55, -.12, 1), .125, .013), (-.022, (-.55, .12, 1), .135, .013), (.0, (.1, .55, 1), .100, .011), (.0, (-.1, -.55, 1), .105, .011))): formas.cristal(T, f'hielo{i}', (x, 0, .390), d, l, a, R, giro=.5 * i)
    T.antes = antes
