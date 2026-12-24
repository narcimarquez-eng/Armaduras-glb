"""Tema «fenix» (★ Fénix Imperial, pesada de grado A): esmalte bermellón y oro, plumas de fuego; yelmo con pico y cresta de llamas, alas a la espalda y espadón de fuego."""
import numpy as np

import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_arquero import curva, simetrica
from laminas_centinela import Dragon as Base
from temas import copia

SUF, SIN_CUERNOS = 'Fenix', True
BERMELLON, NARANJA, AMBAR, GRANATE = (np.array(c) for c in ((.420, .026, .012), (.800, .150, .018), (.950, .420, .060), (.120, .008, .010))); SANGRE, NOCHE = GRANATE, GRANATE


class Dragon(Base):
    def hierro(s, m, nivel=0.0, bisel=12, caida=8, clavos=0, r=6, hueco=20, donde=None):
        """Esmalte que pasa del bermellón al ámbar hacia abajo, con llamas de oro finas y ribete doble."""
        f = np.nonzero((m > .5).any(1))[0]; a, b = (f[0], f[-1] + 1) if len(f) else (0, 1); t = np.clip((s.F - a) / (b - a), 0, 1); o = t + .10 * np.sin(s.C / 31 + 1.6 * np.sin(s.C / 67)) + .05 * np.sin(s.C / 11); k = suave(.55, 1.15, o)[..., None]; s.placa(m, nivel, bisel, caida, 'tela', BERMELLON * (1 - k) + NARANJA * k); s.ribete(m, max(bisel * .75, 6), 6); d = dentro(m); c = suave(2, .8, np.abs(d - bisel - 9)) * (m > .5); s._capa(c, ORO * .8 * np.ones((s.AL, s.AN, 1)), oro=1.0)

    def malla_(s, m, nivel=0.0):
        """Escama menuda de oro."""
        s.escamas(m, 30, nivel, 1.8, 6, .95, 'oro', ORO * .72)

    def sobrevesta(s, m, nivel, bajo=False, borde=26): s.plumaje(m, 0, s.AL, 7, 46, nivel)

    def plumaje(s, m, y0, y1, filas, w, nivel=6):
        """Pisos de plumas de fuego: arriba granate, abajo ámbar."""
        a = (y1 - y0) / filas; s.pano(m, GRANATE, nivel, 4, 2); xs = np.nonzero((m > .5).any(0))[0]; x0, x1 = xs[0], xs[-1]
        for j in range(filas)[::-1]:
            t = j / max(filas - 1, 1); col = np.stack([np.interp(t, [0, .45, .8, 1], [q[i] for q in (GRANATE * 2, BERMELLON, NARANJA, AMBAR)]) for i in range(3)])
            for x in np.arange(x0 + (j % 2) * w * .5, x1 + w, w): pt.pluma(s, pt.linea((x, y0 + a * (j - .5)), (x + 3 * np.sin(x + j), y0 + a * (j + 1.12)), 0, 14), w * .56, nivel + 3 * (filas - j), col, ORO * .85, donde=m)

    def torre(s, X, Y, K, donde=None):
        """El fénix: alas de fuego en alto, cola de tres plumas."""
        q = 1 if donde is None else donde; p = lambda x, y: np.array([X + x * K, Y + y * K]); z = float(s.h[int(Y), int(X)]) + 4
        for i, x in enumerate((-46, 46, -24, 24, 0)): pt.pluma(s, pt.linea(p(x * .15, 24), p(x, 150 - abs(x) * .7), x * .3 * K, 20), 12 * K, z + 2 * i, NARANJA if i < 4 else AMBAR, ORO, donde=donde)
        for k in (1, -1):
            for i, (g, l) in enumerate(((22, 84), (4, 112), (-14, 132), (-32, 146), (-50, 152), (-68, 146))): a = np.radians(g); c = p(k * 12, 6 - 5 * i); pt.pluma(s, pt.linea(c, c + l * K * np.array([k * np.cos(a), np.sin(a)]), k * 20 * K, 20), 13 * K, z + 5 + 3 * i, ORO * .9, capa='oro', donde=donde)
        b = s.poli([p(x, y) for x, y in curva([(0, -52), (18, -26), (20, 10), (0, 50)], [(0, 50), (-20, 10), (-18, -26), (0, -52)])]) * q; s.placa(b, z + 26, 13 * K, 11, 'oro', ORO); h = s.poli([p(x, y) for x, y in curva([(-9, -40), (-14, -66), (2, -84), (18, -74)], [(18, -74), (38, -62), (16, -56)], [(16, -56), (10, -38)])]) * q; s.placa(h, z + 30, 8 * K, 7, 'oro', ORO); s.joya(X, Y - 4 * K, 9 * K, 16 * K, 5)
        for i in range(3): s.trazo([p(-2 - 5 * i, -82), p(-12 - 12 * i, -104 + 8 * i), p(-10 - 18 * i, -124 + 14 * i)], [4 * K, 3 * K, .6], 6, donde, NARANJA, 'tela')


def peto():
    """Coraza de esmalte con el fénix en el pecho, vientre de láminas y plumón de fuego."""
    def base(d, m, X, v):
        d.malla_(m); w = lambda f: np.interp(f, [600, 780, 1010], [330, 270, 300])
        for i in range(5)[::-1]: t, f = 560 + 90 * i, 690 + 90 * i; q = d.poli(simetrica(X, [(0, t), (w(t), t)], curva([(w(f), f - 40), (w(f) * .5, f - 14), (0, f + 26)]))) * m; d.hierro(q, 10 + 5 * (5 - i), 12, 8); d.arista(X, 9, 80, q)
        t = d.poli(simetrica(X, [(0, 64), (180, 40), (306, 0)], curva([(306, 0), (318, 150), (350, 260), (440, 330)]), curva([(440, 330), (430, 470), (330, 600)]), curva([(330, 600), (180, 610), (0, 716)]))) * m; d.hierro(t, 40, 18, 13); I = 1.0 * (dentro(t) > 30)
        for s in (1, -1):
            d.h += np.where(t > .5, 20 * np.exp(-((d.C - X - s * 180) / 130)**2 - ((d.F - 330) / 130)**2), 0) if v else 0
            for i in range(5): pt.pluma(d, pt.linea((X + s * (420 - 6 * i), 372 + 46 * i), (X + s * (250 + 8 * i), 560 + 12 * i), s * 20, 18), 20, 44 + 2 * i, (BERMELLON, NARANJA, NARANJA, AMBAR, AMBAR)[i], ORO, donde=I)
            [d.voluta(X + s * 60, 640 - 24 * i, 20 if s > 0 else 160, 170 - 30 * i, -s * 300, 5, 5, donde=I) for i in range(2)]
        d.torre(X, 330, 1.70 if v else 1.85, I)
    return pt.peto(Dragon, lambda d, m, X: base(d, m, X, 1), lambda d, m, X: base(d, m, X, 0))


def gola():
    d = Dragon(1100, 460, 173); m = d.poli([(0, 60), (1100, 60), (1100, 456), (0, 456)]); d.malla_(m); d.trazo([(-10, 74), (1110, 74)], 13, 8, m); q = d.poli([(-10, 470), (1110, 470)] + curva([(1110, 220), (820, 214), (550, 300), (280, 214), (-10, 220)])) * m; d.plumaje(q, 210, 470, 3, 42, 12); d.trazo(curva([(-10, 220), (280, 214), (550, 300), (820, 214), (1110, 220)]), 10, 9, m); return dict(g=d), dict(g=m > .5)


def hombrera():
    X = 310; d = Dragon(620, 560, 174); m = d.poli(simetrica(X, [(0, 4), (302, 4)], [(302, 4), (304, 380)], curva([(304, 380), (200, 480), (0, 526)]))); d.plumaje(m, 60, 540, 5, 58, 0); q = d.poli(simetrica(X, [(0, 4), (290, 4)], curva([(290, 4), (270, 110), (150, 190), (0, 280)]))); d.hierro(q, 40, 17, 12); d.torre(X, 128, .62, 1.0 * (dentro(q) > 20)); l = Dragon(420, 420, 175); z = l.poli(simetrica(210, [(0, 4), (180, 4)], curva([(180, 4), (176, 330), (100, 390), (0, 412)]))); l.plumaje(z, 0, 420, 5, 46, 0); return dict(a=d, l=l), dict(a=m > .5, l=z > .5)


B = copia('laminas_centinela', Dragon=Dragon, OXIDO=BERMELLON, CARBON=GRANATE, SUF=SUF)


def falda():
    def f(d, m, w, y): d.plumaje(m, -20, y + 10, 8, 52 if w < 500 else 58, 0); d.torre(w / 2, y * .30, .95 if w < 500 else 1.3, m)
    return pt.falda(B.TODAS['falda'], Dragon, f)


def corona():
    """Yelmo alado («c»), carrilleras de pluma («m») y nuca («n»)."""
    d = Dragon(1100, 520, 194); m = d.poli([(0, 0), (1100, 0), (1100, 520), (0, 520)]); d.placa(m, 0, 2, 1, 'tela', BERMELLON); q = d.poli([(0, -9), (1100, -9), (1100, 58), (0, 58)]); d.placa(q, 14, 9, 7, 'oro', ORO * .9); [d.trazo([(x, 28), (x + .1, 28)], 9, 6) for x in range(25, 1100, 50)]
    for s in (1, -1):
        for i in range(7): pt.pluma(d, pt.linea((550 + s * (60 + 22 * i), 86 + 16 * i), (550 + s * (320 + 20 * i), 130 + 52 * i), -s * 30, 22), 24, 6 + 3 * (7 - i), (ORO * .9 if i % 2 else NARANJA), ORO, capa='oro' if i % 2 else 'tela')
        d.trazo([(550 + s * a, b) for a, b in ((30, 100), (110, 80), (200, 110))], [12, 9, 3], 16)
    g = Dragon(1100, 460, 195); a = g.poli(simetrica(550, [(0, 0), (500, 0)], curva([(500, 0), (520, 300), (440, 440), (0, 456)]))); g.plumaje(a, -20, 470, 6, 50, 0); g.ribete(a, 9, 5); h = Dragon(420, 520, 196); p = h.poli(curva([(20, 0), (400, 0)], [(400, 0), (390, 160), (330, 340), (240, 510)], [(240, 510), (90, 420), (40, 240), (20, 0)])); h.hierro(p, 0, 14, 10); [pt.pluma(h, pt.linea((60 + 40 * i, 60), (170 + 30 * i, 400 - 40 * i), -20, 18), 24, 10 + 2 * i, (BERMELLON, NARANJA, AMBAR, NARANJA)[i], ORO, donde=1.0 * (dentro(p) > 24)) for i in range(4)]
    return dict(c=d, n=g, m=h), dict(c=m > .5, n=a > .5, m=p > .5)


def espada():
    """Hoja flamígera con el corazón encendido."""
    d = Dragon(320, 1900, 197); y = np.linspace(8, 1890, 170); w = np.interp(y, [8, 120, 1500, 1890], [1, 48, 62, 70]) + 15 * np.sin(y / 58) * np.interp(y, [8, 200, 1500, 1700], [0, 1, 1, 0]); m = d.poli(np.concatenate([np.stack([160 - w, y], 1), np.stack([160 + w, y], 1)[::-1]]).tolist()); vo.filos(d, m, 26, 13); X = np.abs(d.C - 160); W = np.interp(d.F, y, w); k = suave(.36, .24, X / np.maximum(W, 1) + .08 * np.sin(d.F / 24)) * suave(150, 420, d.F) * (m > .5); d._capa(k, np.array([1., .52, .16]) * (.55 + .5 * k)[..., None], gema=1.0); d.h -= 4 * k; [d.trazo([(160 + s * np.interp(q, y, w) * .42, q) for q in np.arange(420, 1880, 12)], 3, 5, m) for s in (1, -1)]; return dict(h=d), dict(h=m > .5)


TODAS = {**B.TODAS, 'peto': peto, 'gola': gola, 'hombrera': hombrera, 'falda': falda, 'corona': corona, 'espada': espada}; TODAS.pop('escudo')



def rampas(T):
    T.BRASA = False
    T.ORO_R = [(0, '#241002'), (.3, '#75460b'), (.58, '#c28a22'), (.8, '#efbf52'), (.94, '#ffe69c'), (1, '#fffae0')]
    T.PLATA_R = [(0, '#180f0c'), (.35, '#4a3f3a'), (.62, '#8c827a'), (.84, '#cbc3b8'), (1, '#fdf8ee')]
    T.CUERO_R = [(0, '#080202'), (.35, '#260a07'), (.65, '#541a10'), (.88, '#8a3a20'), (1, '#cc7a50')]
    T.GEMA_R = [(0, '#3a0400'), (.45, '#d43a04'), (.8, '#ffab2e'), (1, '#fff6c4')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':                     # ala de fuego que se abre sobre el hombro
            A, C, O = vo.zonas(T, 'hombrera_dragon', 3); vo.pinta(T, A, 'pluma', BERMELLON * 1.9); vo.pinta(T, C, 'pluma', NARANJA * 1.2); vo.pinta(T, O, 'metal', ORO)
            for j, (n, l, a, z0, R) in enumerate(((7, .220, .0235, 0, A), (6, .160, .0215, .012, C), (5, .100, .0170, .022, O))):
                for i in range(n): t = i / (n - 1) * 2 - 1; g = t * 58 * np.pi / 180; d = (.50 + .10 * j, np.sin(g) * .95, .80 * np.cos(g) + .10); vo.pluma(T, f'pluma{j}{i}', (.066 + .010 * j, t * .048, .076 - .014 * t * t + z0 * .2), d, l * (1 - .18 * abs(t)), a, R, (0, np.cos(g), -np.sin(g)), '', (.045, t * .02, .010), .0022, -.18)
        if cual == 'peto':                         # dos alas plegadas a la espalda
            A, C = vo.zonas(T, 'peto', 2); vo.pinta(T, A, 'plumon', (.86, .075, .018)); vo.pinta(T, C, 'plumon', (.95, .26, .03))
            for s in (1, -1):
                for j, (n, l, a, R) in enumerate(((9, .56, .034, A), (8, .33, .029, C), (6, .17, .026, A))):
                    for i in range(n): t = i / (n - 1); g = np.radians(78 - 104 * t); d = (s * np.cos(g) * .92, .30 + .05 * j, np.sin(g)); u = .5 + .5 * np.cos(np.pi * (1 - t)); vo.pluma(T, f'ala{s}{j}{i}', (s * (.050 + .085 * np.sin(np.pi * .5 * t)), .150 + .011 * j, 1.60 - .150 * u), d, l * (1.0 - .46 * t), a * (1 - .12 * t), R, (-s * np.sin(g), 0, np.cos(g)), '', (s * .05, .03, -.10 * (1 - t) - .03), .0024, .14)
        if cual == 'brazal':
            A, = vo.zonas(T, 'brazal_dragon', 1); vo.pinta(T, A, 'pluma', NARANJA * 1.2)
            for i in range(4): vo.pluma(T, f'pluma{i}', (.066, (i - 1.5) * .017, -.03 - .008 * abs(i - 1.5)), (.55, (i - 1.5) * .22, .80), .120 - .012 * abs(i - 1.5), .0135, A, (0, 1, 0), '', (.02, 0, .02), .0018, -.15)
    T.antes = antes


def _yelmo(k):
    """Yelmo del fénix: pico sobre la frente, alas a los lados y cresta de plumas de fuego."""
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('c', 8, 8, 1.30, (0, 0, 1100, 520)); T.colocar('n', 8, 700, 1.30, (0, 0, 1100, 460)); T.colocar('m', 1450, 8, 1.35, (0, 0, 420, 520)); A, C, D, O, J = vo.zonas(T, (8, 1320, 2030, 710), 5); vo.pinta(T, A, 'pluma', BERMELLON * 1.9); vo.pinta(T, C, 'pluma', NARANJA * 1.2); vo.pinta(T, D, 'pluma', AMBAR); vo.pinta(T, O, 'metal', ORO); vo.pinta(T, J, 'brillo', (1., .7, .4))
    pto = vo.yelmo_pesado(k, [(0, 1.0, 0), (.30, 1.0, .052), (.60, .83, .100), (.85, .45, .131), (1, .006, .141)]); vo.cubre_nuca(k, 'n', 460, 116, 1.972, .020, .150, .050); cab, C0 = vo.cabeza()
    for s in (1, -1):
        def carr(c, q, h, s=s): th = s * (82 - (c - 210) / 210 * 28); t = q / 520.; return vo.polar(th, cab(th, 1.945) + .019 - .024 * t + .008 * np.cos((c - 210) / 210 * 1.4) + np.asarray(h) * T.unidad, 1.955 - .160 * t, C0)
        T.mapas['m'] = carr; k.cara(f'carrillera{s}', 'm', M['m'], 1500, canto=8)
    p = pto(550, 90, 8); vo.tubo(T, 'pico', [p + (0, .012, .040), p + (0, -.010, .036), p + (0, -.034, .018), p + (0, -.046, -.012), p + (0, -.044, -.034)], [.010, .021, .0195, .012, .001], O, '', 12, 16)
    for s in (1, -1):
        import formas; formas.esfera(T, f'ojo{s}', p + (s * .022, -.004, .034), (.0085, .007, .006), J, '', (9, 11)); vo.tubo(T, f'ceja{s}', [p + (s * .006, -.022, .044), p + (s * .026, -.010, .050), p + (s * .056, .018, .064)], [.004, .0058, .001], O, '', 7, 10)
        for j, (n, l, a, R) in enumerate(((6, .185, .0195, A), (5, .130, .0175, C), (4, .080, .0145, O))):
            for i in range(n): t = i / (n - 1); g = np.radians(86 - 78 * t); q = vo.en_cabeza(s * 96, 1.975, .030 + .006 * j); vo.pluma(T, f'ala{s}{j}{i}', q + (0, .014 * (t - .5), -.020 * t), (s * .30, np.cos(g) * .95, np.sin(g)), l * (1 - .25 * t), a, R, (0, -np.sin(g), np.cos(g)), '', (s * .035, .01, 0), .0020, s * .16)
    for i in range(11):                            # cresta
        t = i / 10; a = np.radians(44 + 112 * t); R = np.array([0, -C0[1] - np.cos(a) * .120, 1.966 + np.sin(a) * .120]); n = np.array([0, -np.cos(a) * .55 + .62, np.sin(a)]); vo.pluma(T, f'cresta{i}', R - n * .02, n, .150 + .075 * np.sin(np.pi * t), .0205, (A, C, D)[i % 3], (0, -n[2], n[1]), '', (0, .06, -.012), .0030, 0)
        for s in (1, -1): vo.pluma(T, f'flanco{s}{i}', R - n * .02 + (s * .008, 0, 0), n + (s * .30, 0, 0), .095 + .05 * np.sin(np.pi * t), .0150, (C, D, A)[i % 3], (0, -n[2], n[1]), '', (0, .04, -.01), .0022, 0)
    vo.a_la_cabeza(k, 'Capucha_Dragon' + SUF, .05, 2.0)


def _espadon(k):
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('h', 8, 8, 1.06, (0, 0, 320, 1900)); CU, O, A, C, J = vo.zonas(T, (370, 8, 1660, 1400), 5); vo.pinta(T, CU, 'trenza', GRANATE * 3); vo.pinta(T, O, 'metal', ORO); vo.pinta(T, A, 'pluma', BERMELLON * 1.9); vo.pinta(T, C, 'pluma', NARANJA * 1.2); vo.pinta(T, J, 'brillo', (1., .7, .4)); vo.chapa_plana(k, 'h', 160, 1890, .00056, .135, 1.0, 5200, 9, 'hoja'); vo.mango(T, -.26, .110, .0160, CU, O, (.106, -.066, -.258))
    import formas; formas.esfera(T, 'corazon', (0, 0, .138), (.034, .021, .034), J, '', (15, 21)); vo.aro(T, 'cerco', (0, 0, .138), .037, .0075, O, '', 'y')
    for s in (1, -1):
        for j, (n, l, a, R, y) in enumerate(((5, .200, .0195, O, 0), (4, .135, .0170, A, .010), (4, .135, .0170, A, -.010), (3, .085, .0145, C, .017), (3, .085, .0145, C, -.017))):
            for i in range(n): t = i / max(n - 1, 1); g = np.radians(58 - 74 * t); vo.pluma(T, f'g{s}{j}{i}', (s * .026, y, .136), (s * np.cos(g), 0, np.sin(g)), l * (1 - .28 * t), a, R, (-s * np.sin(g), 0, np.cos(g)), '', (0, 0, .035), .0042, 0)
    formas.esfera(T, 'pomo', (0, 0, -.286), (.026, .022, .026), J, '', (11, 15)); [vo.cuerno(T, f'garra{i}', [(np.cos(a) * .012, np.sin(a) * .012, -.258), (np.cos(a) * .030, np.sin(a) * .028, -.284), (np.cos(a) * .008, np.sin(a) * .008, -.322)], .0072, O, '', 7, 9) for i, a in enumerate(np.linspace(0, 2 * np.pi, 5)[:-1])]; vo.a_la_mano(k, 'Espada_Dragon' + SUF, ao=.03)


FORMAS = {'corona': _yelmo, 'espada': _espadon}
