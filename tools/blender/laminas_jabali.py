"""Tema «jabali» (★ Jabalí de Bronce, pesada de grado D): bronce batido, cuero grueso, pelo de jabalí y colmillos; yelmo con jeta y crin, y hacha de dos filos."""
import numpy as np
from scipy import ndimage as ndi

import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_arquero import curva, simetrica
from laminas_lobo import Sombra as Lobo
from laminas_centinela import Dragon as Base
from temas import copia

SUF, SIN_CUERNOS = 'Jabali', True
PARDO, CASTANO, HUESO, PELO = (np.array(c) for c in ((.115, .052, .026), (.060, .030, .018), (.66, .57, .40), (.150, .095, .058))); SANGRE, NOCHE = CASTANO, CASTANO


class Dragon(Base):
    pelo = Lobo.pelo

    def hierro(s, m, nivel=0.0, bisel=12, caida=8, clavos=0, r=6, hueco=20, donde=None):
        """Bronce batido a martillo, con remaches."""
        g = s.g.random((s.AL, s.AN)); n = lambda q: (lambda v: (v - v.mean()) / v.std())(ndi.gaussian_filter(g, q)); b = n(9); s.placa(m, nivel, bisel, caida, 'oro', ORO * (.72 * (1 + .10 * n(30) + .07 * b))[..., None]); s.h += np.where(m > .5, 1.5 * b, 0); d = dentro(m); c = suave(3, 1, np.abs(d - hueco * .5 - r - 5)) * (m > .5); s.h -= 2 * c; s.col *= (1 - .5 * c)[..., None]
        if clavos:
            gy, gx = np.gradient(ndi.gaussian_filter(d, 2)); Q = np.argwhere((np.abs(d - hueco * .55) < .8) & (m > .5) & (True if donde is None else donde > .5)).astype(float); q = Q[0] if len(Q) else None
            while len(Q): s.remache(q[1], q[0], r); e = np.hypot(*(Q - q).T); Q, e = Q[e >= clavos], e[e >= clavos]; q = Q[np.argmin(e)] if len(Q) else None

    def malla_(s, m, nivel=0.0):
        """Bajo las placas, cuero acolchado."""
        s.cuero_(m, nivel, 6, 3, .85, 0); a, b = (s.C + s.F) / 60 % 1, (s.C - s.F) / 60 % 1; q = np.minimum(np.minimum(a, 1 - a), np.minimum(b, 1 - b)); s.h += np.where(m > .5, 8 * np.sqrt(np.clip(q * 2, 0, 1)), 0); s.col *= (1 - .55 * suave(.10, .02, q) * (m > .5))[..., None]

    def sobrevesta(s, m, nivel, bajo=False, borde=26): s.pelo(m, nivel, PELO, 30, 74, 1.15)

    def torre(s, X, Y, K, donde=None):
        """Cabeza de jabalí de frente."""
        q = 1 if donde is None else donde; f = lambda T: [(X + x * K, Y + y * K) for x, y in T]; z = float(s.h[int(Y), int(X)]) + 4; P = lambda T: s.poli(f(T)) * q
        for k in (1, -1): s.placa(P([(k * 40, -70), (k * 92, -112), (k * 88, -52), (k * 60, -34)]), z, 7, 5, 'oro', ORO * .75)
        for i in range(5): x = (i - 2) * 16; s.placa(P([(x - 11, -76), (x * 1.4, -130 + 5 * abs(i - 2)), (x + 11, -76)]), z, 5, 4, 'oro', ORO * .6)
        c = P(simetrica(0, curva([(0, -92), (44, -80), (74, -40), (66, 10)]), curva([(66, 10), (46, 60), (40, 92)]), [(40, 92), (0, 100)])); s.placa(c, z + 4, 16 * K, 13, 'oro', ORO * .82); s.h += np.where(c > .5, 10 * K * np.exp(-((s.C - X) / (20 * K))**2), 0); j = P(simetrica(0, curva([(0, 48), (30, 52), (38, 78), (24, 102)]), [(24, 102), (0, 106)])); s.placa(j, z + 22 * K, 9 * K, 7, 'oro', ORO * .9); [s.trazo(f([(k * 12, 74), (k * 14, 86)]), 6 * K, -5, j, CASTANO * .3, None, 0) for k in (1, -1)]
        for k in (1, -1): s.trazo(f([(k * 24, -8), (k * 50, -26)]), [3 * K, 6 * K], -3, c, CASTANO * .3, None, 0); s.trazo(f([(k * 18, -20), (k * 60, -46)]), [4 * K, 7 * K], 6, c); s.placa(P([tuple(p) for p in curva([(k * 30, 84), (k * 62, 74), (k * 74, 18)], [(k * 74, 18), (k * 88, 74), (k * 52, 106)])]), z + 20, 8 * K, 7, 'tela', HUESO)


def peto():
    def base(d, m, X, v):
        d.malla_(m)
        for i, (a, b, w) in enumerate(((850, 1008, 420), (740, 920, 408), (640, 810, 396))): q = d.poli(simetrica(X, [(0, a), (w, a - 26)], [(w, a - 26), (w + 6, b - 40)], curva([(w + 6, b - 40), (w * .5, b - 10), (0, b)]))) * m; d.hierro(q, 8 + 7 * i, 11, 7, 74, 6, 18, 1.0 * (d.F > b - 60))
        t = d.poli(simetrica(X, [(0, 60), (170, 40), (300, 0)], curva([(300, 0), (318, 150), (344, 260), (430, 340)]), curva([(430, 340), (436, 520), (404, 640)]), curva([(404, 640), (230, 712), (0, 738)]))) * m; d.hierro(t, 34, 16, 12, 78, 7, 26)
        if v:                                      # músculos repujados y la cabeza del jabalí
            for s in (1, -1): e = np.hypot((d.C - X - s * 150) / 190, (d.F - 300) / 170); d.h += np.where(t > .5, 26 * np.clip(1 - e**2, 0, 1), 0); d.grabar([(X + s * x, y) for x, y in curva([(8, 440), (150, 480), (300, 420), (346, 300)])], 3, t); [d.trazo([(X + s * x, y) for x, y in curva([(20, 520 + 60 * i), (110, 500 + 60 * i), (190, 520 + 60 * i)])], 3, -4, t, ORO * .3) for i in range(3)]
            d.torre(X, 330, 1.55, t)
        else: d.arista(X, 14, 100, t); [d.trazo([(X + s * (60 + 70 * i), 130), (X + s * (90 + 86 * i), 560 - 40 * i)], [7, 3], 7, t) for s in (1, -1) for i in range(4)]
        for s in (1, -1): d.banda([(X + s * 262, -20), (X + s * 232, 80), (X + s * 214, 170)], 66, .9, .62, m, 12)
    return pt.peto(Dragon, lambda d, m, X: base(d, m, X, 1), lambda d, m, X: base(d, m, X, 0))


def gola():
    """Cuello de pelo de jabalí."""
    d = Dragon(1100, 460, 173); m = d.poli([(0, 60), (1100, 60), (1100, 456), (0, 456)]); d.pelo(m, 0, PELO * 1.1, 27, 90, 1.2); d.h += 26 * np.sin(np.clip((d.F - 60) / 396, 0, 1) * np.pi); return dict(g=d), dict(g=m > .5)


B = copia('laminas_centinela', Dragon=Dragon, OXIDO=PARDO, CARBON=CASTANO, SUF=SUF)


def corona():
    """Yelmo: copa con la jeta («c»; fila 0, el borde; 550, delante), carrilleras («m») y faldón de la nuca («n»)."""
    d = Dragon(1100, 520, 194); m = d.poli([(0, 0), (1100, 0), (1100, 520), (0, 520)]); d.hierro(m, 0, 2, 1, 0); q = d.poli([(0, -9), (1100, -9), (1100, 60), (0, 60)]); d.hierro(q, 14, 9, 7, 0); [d.remache(x, 30, 8) for x in range(28, 1100, 58)]
    for s in (1, -1):
        e = d.poli([(550 + s * a, b) for a, b in ((64, 150), (108, 112), (190, 104), (150, 156), (96, 176))]); d._capa(e, np.array([1., .5, .12]) * np.ones(3), gema=1.0); d.h -= 8 * e; d.trazo([(550 + s * a, b) for a, b in ((46, 176), (110, 196), (214, 130))], [14, 17, 5], 20); d.trazo([(550 + s * a, b) for a, b in ((60, 130), (120, 96), (200, 92))], [4, 7, 3], 8)
        for i in range(4): d.trazo(bez((550 + s * (250 + 60 * i), 80), (550 + s * (230 + 60 * i), 200), (550 + s * (200 + 50 * i), 300), (550 + s * (120 + 34 * i), 420), 20), np.linspace(8, 3, 20), 7)
    g = Dragon(1100, 460, 195); a = g.poli(simetrica(550, [(0, 0), (470, 0)], curva([(470, 0), (500, 260), (420, 420)]), curva([(420, 420), (200, 450), (0, 440)]))); g.cuero_(a, 0, 8, 5, .9, 0)
    for j in range(5)[::-1]: q = g.poli([(40, 84 * j - 20), (1060, 84 * j - 20), (1060, 84 * j + 60), (550, 84 * j + 96), (40, 84 * j + 60)]) * a; g.hierro(q, 6 + 6 * (5 - j), 10, 7, 60, 5, 16, 1.0 * (g.F > 84 * j + 20))
    h = Dragon(420, 520, 196); p = h.poli(curva([(20, 0), (400, 0)], [(400, 0), (396, 200), (330, 380), (210, 500)], [(210, 500), (90, 420), (40, 240), (20, 0)])); h.hierro(p, 0, 14, 10, 66, 6, 20); h.trazo(curva([(90, 60), (180, 200), (240, 400)]), 5, 6, p); return dict(c=d, n=g, m=h), dict(c=m > .5, n=a > .5, m=p > .5)


TODAS = {**B.TODAS, 'peto': peto, 'gola': gola, 'corona': corona}


def rampas(T):
    T.BRASA = False
    T.ORO_R = [(0, '#160a03'), (.3, '#4d2a10'), (.58, '#8f5a26'), (.8, '#c38b48'), (.94, '#ebc286'), (1, '#fdeccb')]                       # bronce
    T.ACERO_R = [(0, '#0a0705'), (.35, '#241a13'), (.62, '#4a382a'), (.84, '#7d6550'), (1, '#c2ac94')]
    T.PLATA_R = [(0, '#0e1012'), (.35, '#383c40'), (.62, '#6c7277'), (.84, '#a7adb1'), (1, '#e6eaec')]
    T.CUERO_R = [(0, '#060302'), (.35, '#190c06'), (.65, '#381d0f'), (.88, '#633820'), (1, '#a36f49')]
    T.GEMA_R = [(0, '#2a0600'), (.5, '#b03404'), (.85, '#ff9a2a'), (1, '#fff0b8')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':                     # tres colmillos y el pelo que asoma por debajo
            HU, PE = vo.zonas(T, 'hombrera_dragon', 2); vo.pinta(T, HU, 'cuerno', HUESO * 1.05); vo.pinta(T, PE, 'piel', PELO * 1.8, .7)
            for i, (y, l, a) in enumerate(((-.052, .120, .0185), (.000, .155, .0225), (.052, .120, .0185))): vo.cuerno(T, f'colmillo{i}', [(.086, y, .066), (.150, y * 1.3, .062), (.150 + l * .42, y * 1.6, .100), (.150 + l * .40, y * 1.7, .066 + l)], a, HU); vo.tubo(T, f'casquillo{i}', [(.092, y, .067), (.112, y * 1.08, .064), (.124, y * 1.15, .063)], [a * 1.05, a * 1.30, a * 1.10], PE, '', 10, 5)
        if cual == 'brazal':
            HU, = vo.zonas(T, 'brazal_dragon', 1); vo.pinta(T, HU, 'cuerno', HUESO * 1.05); vo.cuerno(T, 'espolon', [(.075, 0, .010), (.112, 0, .018), (.130, 0, .062)], .0145, HU)
    T.antes = antes


PERFIL = [(0, 1.0, 0), (.30, 1.0, .050), (.60, .82, .098), (.85, .44, .130), (1, .006, .140)]


def _yelmo(k):
    """Yelmo de jabalí: jeta sobre la frente, colmillos, orejas y crin erizada."""
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('c', 8, 8, 1.30, (0, 0, 1100, 520)); T.colocar('n', 8, 700, 1.30, (0, 0, 1100, 460)); T.colocar('m', 1450, 8, 1.35, (0, 0, 420, 520)); HU, PE, BR, CU = vo.zonas(T, (8, 1320, 2030, 700), 4); vo.pinta(T, HU, 'cuerno', HUESO * 1.05); vo.pinta(T, PE, 'pluma', PELO * 1.3); vo.pinta(T, BR, 'metal', ORO * .85); vo.pinta(T, CU, 'laca', CASTANO)
    pto = vo.yelmo_pesado(k, PERFIL, baja=lambda th, v: -.012 * np.cos(np.radians(th)) * (1 - v)); vo.cubre_nuca(k, 'n', 460, 112, 1.972, .020, .150, .045); cab, C0 = vo.cabeza()
    for s in (1, -1):
        def carr(c, q, h, s=s): th = s * (84 - (c - 210) / 210 * 26); t = q / 520.; return vo.polar(th, cab(th, 1.945) + .020 - .020 * t + .010 * np.cos((c - 210) / 210 * 1.4) + np.asarray(h) * T.unidad, 1.955 - .155 * t, C0)
        T.mapas['m'] = carr; k.cara(f'carrillera{s}', 'm', M['m'], 1500, canto=8)
    p = pto(550, 60, 10); vo.tubo(T, 'jeta', [p + (0, .030, .006), p + (0, -.004, .004), p + (0, -.044, -.006), p + (0, -.066, -.010), p + (0, -.0705, -.011), p + (0, -.0712, -.011)], [.034, .037, .030, .0325, .029, .0006], BR, '', 14, 13)
    for s in (1, -1):
        vo.tubo(T, f'nariz{s}', [p + (s * .012, -.0700, -.007), p + (s * .012, -.0728, -.0075), p + (s * .012, -.0732, -.0075)], [.0058, .0052, .0004], CU, '', 8, 5); vo.cuerno(T, f'colmillo{s}', [p + (s * .022, -.030, -.014), p + (s * .050, -.056, -.020), p + (s * .062, -.074, .010), p + (s * .056, -.074, .052)], .0110, HU, '', 9, 12); vo.cuerno(T, f'menor{s}', [p + (s * .024, -.044, -.012), p + (s * .038, -.066, -.010), p + (s * .040, -.076, .014)], .0065, HU)
        q = pto(550 + s * 172, 330, 0); d = np.array([s * .75, .10, .75]); vo.hoja(T, f'oreja{s}', [q - d * .010, q + d * .026, q + d * .054, q + d * .078], [.018, .022, .015, .001], [.008, .007, .005, .001], BR, (.7, -.2, -s * .7), '', 9, 10, .22, 1.2)
    for i in range(15):                            # crin
        t = i / 14; a = np.radians(28 + 138 * t); R = np.array([0, -C0[1] - np.cos(a) * .118 + .0, 1.968 + np.sin(a) * .118]); n = np.array([0, -np.cos(a) * .75 + .5, np.sin(a) + .10]); [vo.pluma(T, f'crin{i}{j}', R + (j * .006, 0, -.012), n + (j * .16, .10 * abs(j), 0), .078 + .034 * np.sin(np.pi * t) - .014 * abs(j), .0115, PE, (.25, .97 * np.sin(a), .97 * np.cos(a)), '', (0, .030, -.006), .0035) for j in (-1, 0, 1)]
    vo.a_la_cabeza(k, 'Capucha_Dragon' + SUF, .05, 2.0)


def _hacha(k):
    """Hacha de dos filos, con la cabeza del jabalí en el ojo y un colmillo por contera."""
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('h', 8, 8, 1.55, (0, 0, 1000, 720)); MA, CU, BR, HU, PE = vo.zonas(T, (8, 1140, 2030, 890), 5); import formas; formas.madera(T, MA, (.30, .19, .11)); vo.pinta(T, CU, 'trenza', CASTANO * 2.2); vo.pinta(T, BR, 'metal', ORO * .85); vo.pinta(T, HU, 'cuerno', HUESO * 1.05); vo.pinta(T, PE, 'piel', PELO * 1.7, .6)
    z = np.linspace(.86, -.50, 24); vo._anade(T, 'asta', vo.cordon([(0, 0, q) for q in z], .0165), (24, 12), (201, 49), MA, ''); vo._anade(T, 'puno', vo.cordon([(0, 0, q) for q in np.linspace(.12, -.40, 13)], .0195), (13, 13), (161, 65), CU, '')
    for i, q in enumerate((.135, -.41, .40, .52)): vo._anade(T, f'anilla{i}', vo.cordon([(0, 0, q + d) for d in np.linspace(-.012, .012, 7)], [.016, .023, .026, .0225, .026, .023, .016]), (7, 14), (51, 57), BR, '')
    vo.chapa_plana(k, 'h', 500, 360, .00056, .705, 1.0, 5200, 9); vo.cuerno(T, 'contera', [(0, 0, -.49), (0, 0, -.55), (.012, 0, -.64)], .0175, HU); vo.cuerno(T, 'punta', [(0, 0, .85), (0, 0, .92), (0, 0, 1.03)], .0185, BR); [vo.pluma(T, f'pelo{i}', (0, 0, .505), (np.sin(a), np.cos(a), -1.3), .13, .017, PE, (np.cos(a), -np.sin(a), 0)) for i, a in enumerate(np.linspace(0, 2 * np.pi, 8)[:-1])]
    vo.a_la_mano(k, 'Espada_Dragon' + SUF, ao=.05)


def espada():
    """Cabeza del hacha, de dos caras: el centro en (500, 360)."""
    D = Dragon(1000, 720, 197); cx = 500; m = np.zeros((720, 1000))
    for s in (1, -1):
        f = curva([(cx + s * 40, 250), (cx + s * 180, 236), (cx + s * 330, 130), (cx + s * 400, 10)], [(cx + s * 400, 10), (cx + s * 486, 180), (cx + s * 492, 420), (cx + s * 392, 690)], [(cx + s * 392, 690), (cx + s * 320, 560), (cx + s * 180, 476), (cx + s * 40, 470)]); q = D.poli(f); D.placa(q, 0, 30, 14, 'plata', np.array([.50, .52, .55]) * (.92 + .16 * D.g.random((720, 1000)))[..., None]); R = np.hypot(D.C - cx, (D.F - 360) * .86); b = suave(392, 398, R) * q; D.col *= (1 + .55 * b)[..., None]; D.h -= 9 * suave(388, 486, R) * q; i = D.poli([(cx + s * (abs(x - cx) * .70), 360 + (y - 360) * .60) for x, y in f]) * q; D.hierro(i, 8, 9, 7, 0); D.trazo([(cx + s * 150, 300), (cx + s * 250, 260), (cx + s * 210, 330), (cx + s * 290, 340), (cx + s * 200, 390), (cx + s * 260, 440), (cx + s * 150, 420)], 5, 6, i); m = np.maximum(m, q)
    c = D.poli(espejar([(0, 190), (60, 200), (78, 360), (60, 520), (0, 530)], cx)); D.hierro(c, 26, 16, 12, 0); D.torre(cx, 372, 1.05, None); a = vo.solo_grande(D.al); e = dentro(a * 1.0); D.h = np.where(a, np.clip(D.h + 14, 0, None) * np.clip(e / 9, 0, 1), 0); return dict(h=D), dict(h=a)


TODAS['espada'] = espada; TODAS.pop('escudo')
FORMAS = {'corona': _yelmo, 'espada': _hacha}
