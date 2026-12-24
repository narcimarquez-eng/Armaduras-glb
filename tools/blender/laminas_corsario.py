"""Tema «corsario» (★ Corsario de la Bruma, ligera de grado D): casaca azul marino con botones de latón, fajín rojo, charreteras, tricornio con pluma y dos sables de abordaje."""
import numpy as np

import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import Sombra as Base
from temas import copia

SUF, HOJA = 'Corsario', .00080
SIN_CUCHILLAS = True
MARINO, GRANA, CREMA = (np.array(c) for c in ((.030, .058, .125), (.330, .030, .028), (.520, .450, .330)))


class Sombra(Base):
    def cuero_(s, m, nivel=0.0, bisel=8, caida=4.0, tono=1.0, cosido=11, ribete=0):
        """Las piezas grandes son de paño marino con vuelta crema y botones."""
        if tono < .9 or tono == 1.0: return Base.cuero_(s, m, nivel, bisel, caida, tono * 1.1, cosido, ribete)
        s.pano(m, MARINO, nivel, bisel, caida, contra=1.3); d = dentro(m); o = np.sin(s.C * 1.4) * np.sin(s.F * 1.4); s.h += np.where(m > .5, .5 * o, 0); z = (m > .5) & (d > ribete + 2) & (d < ribete + 15); s.col = np.where(z[..., None], CREMA, s.col)
        if ribete: s.ribete(m, ribete, ribete * .5)
        s.pespunte(m, ribete + 24)

    def tajos(s, x, y, ang, largo, n=3, sep=20, ancho=6, donde=None):
        """Alamares: cordones de latón con su botón."""
        a = np.radians(ang); v, w = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); q = max(2, int(largo / 52))
        for i in range(q):
            p = np.array([x, y]) + v * largo * ((i + .5) / q - .5); l = min(largo * .30, 46)
            for k in (1, -1): s.trazo([p + w * k * l * t + v * 9 * np.sin(np.pi * t) for t in np.linspace(0, 1, 9)] + [p + w * k * l * t - v * 9 * np.sin(np.pi * t) for t in np.linspace(1, 0, 9)], 2.6, 4, donde)
            s.trazo([p, p + .1], 9, 7, donde)

    def acero_(s, m, nivel=0.0, bisel=9, caida=6, ribete=6, tono=.42): Base.cuero_(s, m, nivel, bisel, caida, 1.25, (ribete or 0) + 8, 0); s.ribete(m, ribete * .8, ribete * .5) if ribete else None

    def emblema(s, x, y, r, donde=None, alas=2):
        """Ancla con su cabo."""
        z = float(s.h[int(y), int(x)]); q = 1 if donde is None else donde; t = np.linspace(0, 1, 40); s.trazo(np.stack([x + r * .42 * np.sin(t * 9.5) * (1 - .3 * t), y - r * .75 + r * 1.9 * t], 1), r * .055, 4, donde, CREMA * 1.2, 'tela', .7)
        s.trazo([(x + r * .20 * np.cos(a), y - r * 1.02 + r * .20 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 24)], r * .07, 7, donde); s.trazo([(x, y - r * .84), (x, y + r * 1.02)], [r * .09, r * .12], 9, donde); s.trazo([(x - r * .48, y - r * .52), (x + r * .48, y - r * .52)], r * .08, 9, donde)
        for k in (1, -1): s.trazo([(x + k * r * .48, y - r * .52), (x + k * r * .481, y - r * .52)], r * .12, 9, donde); s.filo(bez((x, y + r * 1.08), (x + k * r * .55, y + r * 1.06), (x + k * r * .84, y + r * .70), (x + k * r * .88, y + r * .28), 18), r * np.linspace(.15, .08, 18), z + 8, r * .1, donde); p = s.poli([(x + k * r * a, y + r * b) for a, b in ((.88, .02), (1.12, .52), (.60, .46))]) * q; s.placa(p, z + 11, r * .1, r * .08, 'oro', ORO * .8)

    def joya(s, x, y, rx, ry, marco=8):
        """Botón de latón."""
        s.trazo([(x, y), (x + .1, y)], max(rx, 5) * .95, 8); s.trazo([(x + rx * .6 * np.cos(a), y + rx * .6 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16)], max(rx * .10, 1), -2)


B = copia('laminas_asesino', Sombra=Sombra, CARMESI=GRANA, SOMBRA=MARINO, GRANATE=GRANA * .7)
GRANATE, SOMBRA = GRANA * .7, MARINO


def daga():
    """Sable de abordaje: hoja ancha y corta con contrafilo."""
    D = Sombra(620, 1100, 114); cx = 300; t = np.linspace(0, 1, 90); L = 800; x = cx + 70 * t**2.2; y = 884 - L * t; iz = np.interp(t, [0, .5, .82, 1], [27, 31, 34, 2.5]); de = np.interp(t, [0, .5, .72, .86, 1], [27, 32, 38, 24, 2.5]); m = D.poli(np.concatenate([np.stack([x - iz, y], 1), np.stack([x + de, y], 1)[::-1]]).tolist())
    D.placa(m, 0, 22, 12, 'plata', np.array([.60, .63, .68])); xx = np.interp(D.F, y[::-1], x[::-1]); v = np.interp(D.F, y[::-1], t[::-1]); c = np.exp(-((D.C - xx + 14) / 6)**2) * suave(.02, .06, v) * suave(.70, .62, v) * (m > .5); D.h -= 5 * c; D.col *= (1 - .55 * c)[..., None]
    g = D.poli(espejar([(0, 846), (50, 862), (112, 880), (120, 902), (96, 924), (0, 952)], cx)); D.placa(g, 12, 16, 12, 'oro', ORO * .85); D.ribete(g, 9, 5); D.trazo([(cx, 900), (cx + .1, 900)], 22, 9); [D.trazo([(cx + s * 60, 876), (cx + s * 66, 926)], 5, 5, g) for s in (1, -1)]
    a = vo.solo_grande(D.al); e = dentro(a * 1.0); D.h = np.where(a, np.clip(D.h + 12, 0, None) * np.clip(e / 9, 0, 1), 0); return {'c': D}, {'c': a}


def capucha():
    """Tricornio: la copa («k»; fila 0, abajo) y el ala doblada en tres picos («a»; fila 0, junto a la cabeza)."""
    D = Sombra(1100, 330, 112); P = D.poli([(0, 0), (1100, 0), (1100, 330), (0, 330)]); Base.cuero_(D, P, 0, 3, 1, 1.0, 0); D.banda([(-10, 26), (1110, 26)], 40, .7, None, P, 5, 0, GRANA)
    E = Sombra(1100, 270, 113); Q = E.poli([(0, 0), (1100, 0), (1100, 262), (0, 262)]); Base.cuero_(E, Q, 0, 3, 1, 1.15, 0); E.ribete(Q, 17, 7, 1.0 * (E.F > 120)); E.pespunte(Q, 30, 16, 9, 1.0 * (E.F > 120))
    return {'k': D, 'a': E}, {'k': P > .5, 'a': Q > .5}


def jubon():
    """Casaca cruzada de doble botonadura sobre camisa crema, con fajín rojo y tahalí."""
    def f(D, C, cx):
        D.pano(C, CREMA, 0, 6, 2, contra=.9); D.h += np.where(C > .5, 4 * np.sin(D.C / 21 + .8 * np.sin(D.F / 80)) * suave(170, 60, np.abs(D.C - cx)), 0); [D.trazo([(cx - 34, y), (cx + 34, y + 44)], 3, 4, C, CREMA * .55, 'tela') for y in range(190, 480, 62)]; [D.trazo([(cx + 34, y), (cx - 34, y + 44)], 3, 4, C, CREMA * .55, 'tela') for y in range(190, 480, 62)]
        for s in (-1, 1):
            P = D.poli([(cx + s * 62, 100), (cx + s * 152, 12), (cx + s * 480, 0), (cx + s * 480, 1010), (cx + s * 60, 1010), (cx + s * 92, 560)]) * C; D.cuero_(P, 10, 10, 7, 1.2, 0, 9)
            L = D.poli([(cx + s * 62, 100), (cx + s * 156, 10), (cx + s * 250, 60), (cx + s * 262, 210), (cx + s * 210, 250), (cx + s * 236, 300), (cx + s * 92, 560)]) * C; D.pano(L, GRANA, 20, 9, 6, contra=1.2); D.ribete(L, 9, 6)
            for y in (270, 380, 490): D.joya(cx + s * (292 - .10 * (y - 270)), y, 15, 15)
            for y in (330, 440): D.tajos(cx + s * 382, y, 90, 60, 1, donde=P)
        F = pt.faja(D, C, cx, 610, 800, GRANA, 5, 24, 16); B_ = D.banda(bez((cx - 270, 6), (cx - 80, 260), (cx + 150, 480), (cx + 420, 640), 30), 60, 1.0, .62, C, 15, 0); D.emblema(cx - 128, 250, 34, C)
        for s, x in ((1, 250), (-1, 300)): D.cuchillo(cx + s * x, 640, 70 if s > 0 else 105, 170)
    def b(D, C, cx):
        D.cuero_(C, 0, 8, 4, 1.2, 0); D.trazo([(cx, 0), (cx, 620)], 2.4, -5, C, MARINO * .4, 'tela', .5); [D.trazo(bez((cx + s * 260, 90), (cx + s * 200, 320), (cx + s * 130, 440), (cx + s * 110, 620), 30), 3.6, 4, C) for s in (1, -1)]; D.emblema(cx, 250, 96, C); pt.faja(D, C, cx, 620, 800, GRANA, 5, 14, -10)
        for s in (1, -1): D.joya(cx + s * 70, 580, 17, 17); q = D.poli([(cx + s * 40, 800), (cx + s * 250, 806), (cx + s * 236, 900), (cx + s * 145, 930), (cx + s * 52, 900)]) * C; D.cuero_(q, 9, 7, 5, 1.3, 0, 7); D.joya(cx + s * 145, 896, 11, 11)
    return pt.jubon(Sombra, f, b)


TODAS = {**B.TODAS, 'jubon': jubon, 'daga': daga, 'capucha': capucha}


def _tricornio(k):
    k = vo.caras(k); T, M = k.T, k.M; T.unidad = .0005; T.colocar('k', 8, 8, 1.84, (0, 0, 1100, 330)); T.colocar('a', 8, 640, 1.84, (0, 0, 1100, 266)); PL, OR_, RO = vo.zonas(T, (8, 1160, 2030, 860), 3); vo.pinta(T, PL, 'pluma', (.78, .74, .68)); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, RO, 'petalo', GRANA * 1.4)
    cab, C0 = vo.cabeza(); y0 = 1.925; incl = lambda th: .012 * np.cos(np.radians(th)); vo.cupula(k, 'k', 326, [(0, 1.02, 0), (.40, 1.0, .055), (.70, .90, .083), (.88, .60, .095), (1, .01, .098)], y0, .013, 3600, lambda th, v: incl(th)); u = T.unidad
    def ala(c, q, h):
        th = (c - 550) / 550 * 180.4; t = np.clip(q / 262., 0, 1); up = (.5 - .5 * np.cos(np.radians(3 * th)))**.8; r0 = .5 * (cab(th, y0) + cab(-np.asarray(th), y0)) + .012; l = .128; a = np.radians(8 + 96 * up * np.clip(t * 1.5, 0, 1)); g = np.radians(4 + 60 * up * np.clip(t * 1.5, 0, 1)); n = np.asarray(h) * u
        return vo.polar(th, r0 + l * t * np.cos(g) * (1 - .25 * up) - n * np.sin(a), y0 + incl(th) + l * t * np.sin(g) * (1.0 - .12 * up) + n * np.cos(a), C0)
    T.mapas['a'] = ala; k.cara('a', 'a', M['a'], 4200, canto=6); p = ala(np.array([[550 + 305 * .62]]), np.array([[70.]]), np.array([[0.]]))[0, 0]
    for i, (d, l, w) in enumerate((((.28, .80, .62), .235, .030), ((.45, .75, .30), .205, .027), ((.12, .92, .42), .215, .026))): vo.pluma(T, f'pluma{i}', p + (.012, .004 * i, .010), d, l, w, PL, (.7, -.2, .5), '', (.030, .050, -.060), .002, .3)
    vo.flor(T, 0, p + (.022, -.004, .010), (1, -.35, .15), .032, RO, OR_, '', 8, .12); vo.a_la_cabeza(k, 'Sombrero_Asesino' + SUF, .05, 2.0)


FORMAS = {'capucha': _tricornio}


def rampas(T):
    T.ORO_R = [(0, '#1e1003'), (.3, '#65410f'), (.58, '#ad7c26'), (.8, '#dcb054'), (.94, '#f6dd98'), (1, '#fff6d8')]                       # latón
    T.ACERO_R = [(0, '#0a0c10'), (.35, '#1d2229'), (.62, '#3c444f'), (.84, '#6b7684'), (1, '#b3bdc8')]
    T.CUERO_R = [(0, '#080402'), (.35, '#1e0f07'), (.65, '#442411'), (.88, '#784624'), (1, '#b98656')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':                     # charretera: plato de latón y flecos de canutillo
            OR_, FL = vo.zonas(T, 'hombrera_asesino', 2); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, FL, 'cuerda', ORO * .95)
            g = np.radians(36); X, Z = np.array([np.cos(g), 0, -np.sin(g)]), np.array([np.sin(g), 0, np.cos(g)]); c = np.array([.074, .000, .088])      # tumbada sobre el hombro, cayendo hacia fuera
            disco = lambda R, z, n=41: [c + Z * z + X * R * np.cos(a) + np.array([0, R * np.sin(a), 0]) for a in np.linspace(0, 2 * np.pi, n)]
            vo.tubo(T, 'plato', [c - Z * .012, c - Z * .002, c + Z * .006, c + Z * .010], [.066, .074, .052, .004], OR_, '', 25, 6); vo.tubo(T, 'canto', disco(.074, -.003), .0072, OR_, '', 7, 40); vo.tubo(T, 'canto2', disco(.050, .0065), .0036, OR_, '', 6, 40)
            for i in range(27):
                a = np.radians(-128 + 256 * i / 26); o = X * np.cos(a) + np.array([0, np.sin(a), 0]); q = c - Z * .007 + o * .073; b = np.array([-.42, 0, -.91]); vo.tubo(T, f'fleco{i}', [q, q + o * .007 + b * .020, q + o * .006 + b * (.062 + .005 * (i % 2))], [.0062, .0074, .0070], FL, '', 7, 6)
    T.antes = antes
