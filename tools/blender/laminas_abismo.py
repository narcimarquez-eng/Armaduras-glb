"""Tema «abismo» (★ Emperador Abisal, pesada de grado SR): concha y escama verde mar, oro viejo, perlas, coral y luz de las profundidades; corona de coral, tentáculos y tridente."""
import numpy as np

import patrones as pt
import formas
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_arquero import curva, simetrica
from laminas_centinela import Dragon as Base
from temas import copia

SUF, SIN_CUERNOS = 'Abismo', True
MAR, HONDO, CORAL, PERLA, LUZ = (np.array(c) for c in ((.020, .150, .170), (.008, .030, .052), (.560, .070, .060), (.66, .64, .62), (.35, 1.0, .90))); SANGRE, NOCHE = HONDO, HONDO


class Dragon(Base):
    def perla(s, x, y, r):
        q = pt.disco(s, x, y, r); R = np.hypot(s.C - x, s.F - y); z = float(s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))]); s._capa(q, PERLA * (1 + .3 * suave(r, 0, np.hypot(s.C - x + r * .3, s.F - y + r * .3)))[..., None], tela=1.0); s.h = np.where(q > .5, z + r * .9 * np.sqrt(np.clip(1 - (R / r)**2, 0, 1)), s.h)

    def concha(s, m, x, y, nivel=0.0, bisel=14, caida=10, n=26, rib=9, tono=1.0):
        """Valva: surcos que salen de (x, y), con anillos de crecimiento."""
        a = np.arctan2(s.C - x, s.F - y); R = np.hypot(s.C - x, s.F - y); u = a * n / np.pi; w = np.abs((u % 1) - .5) * 2; c = np.sqrt(np.clip(1 - w**2.2, 0, 1)); t = np.clip(R / max(np.percentile(R[m > .5], 98) if (m > .5).any() else 1, 1), 0, 1); k = (.45 + .75 * c) * (.62 + .75 * t) * (1 - .22 * suave(.75, 1, (t * 7) % 1)) * tono; col = MAR * (1 - .45 * t**3)[..., None] + np.array([.10, .30, .28]) * (.45 * t**3)[..., None]; s.placa(m, nivel, bisel, caida, 'tela', col * k[..., None]); s.h += np.where(m > .5, 8 * c * (.4 + .6 * t), 0); s.ribete(m, rib, rib * .6) if rib else None

    def hierro(s, m, nivel=0.0, bisel=12, caida=8, clavos=0, r=6, hueco=20, donde=None):
        """Placa de concha, con perlas en el canto donde iban los clavos."""
        f, c = np.nonzero(m > .5)
        if not len(f): return
        s.concha(m, (c.min() + c.max()) / 2, f.min() - .45 * (f.max() - f.min()) - 60, nivel, bisel, caida, 22, max(bisel * .6, 6))
        if clavos:
            d = dentro(m); Q = np.argwhere((np.abs(d - hueco * .55 - 7) < .8) & (m > .5) & (True if donde is None else donde > .5)).astype(float); q = Q[0] if len(Q) else None
            while len(Q): s.perla(q[1], q[0], r * 1.5); e = np.hypot(*(Q - q).T); Q, e = Q[e >= clavos], e[e >= clavos]; q = Q[np.argmin(e)] if len(Q) else None

    def malla_(s, m, nivel=0.0): s.escamas(m, 40, nivel, 1.8, 7, 1.15, 'tela', MAR * .85)

    def sobrevesta(s, m, nivel, bajo=False, borde=26):
        """Seda de aguas hondas, con algas de luz."""
        t = np.clip(s.F / s.AL, 0, 1)[..., None]; s.pano(m, HONDO * (1 - t) + MAR * 1.1 * t, nivel, 5, 3); o = np.sin(s.C / 25 + 1.2 * np.sin(s.F / 95)); s.h += np.where(m > .5, 4 * o, 0); s.col = np.where((m > .5)[..., None], s.col * (1 + .22 * o)[..., None], s.col); s.ribete(m, 10, 6); xs = np.nonzero((m > .5).any(0))[0]
        for i, x in enumerate(np.linspace(xs[0] + 34, xs[-1] - 34, max(int(len(xs) / 70), 3))): y = s.AL * (.52 + .16 * ((i * 2) % 3)); P = np.array([(x + 13 * np.sin(q / 42 + i), q) for q in np.arange(y, s.AL * .93, 9)]); s.luz(P, np.linspace(1, 3.4, len(P)), m); [s.luz([P[j], P[j] + (17 * (-1)**j, -20)], [2.4, .8], m) for j in range(4, len(P) - 2, 5)]

    def luz(s, P, w, m=None): s.trazo(P, np.asarray(w) * 1.0, 2.2, m, LUZ * .8, 'gema', 0)

    def torre(s, X, Y, K, donde=None):
        """El kraken: ojo de luz y ocho brazos que se enroscan."""
        q = 1 if donde is None else donde
        for k in (1, -1):
            for i, (a, l, g) in enumerate(((-62, 210, 330), (-18, 230, 340), (26, 225, 330), (68, 215, -320))): s.voluta(X + k * 20 * K, Y + (i - 1.5) * 15 * K, (a if k > 0 else 180 - a), l * K, k * g, 11 * K, 8, donde=donde)
        c = s.poli([(X + x * K, Y + y * K) for x, y in simetrica(0, curva([(0, -112), (40, -78), (52, -28), (38, 30), (0, 50)]))]) * q; z = float(s.h[int(Y), int(X)]) + 6; s.placa(c, z, 22 * K, 16, 'oro', ORO * .95); s.ribete(c, 6 * K, 4)
        for k in (1, -1): s.trazo([(X + k * 10 * K, Y - 6 * K), (X + k * 32 * K, Y - 20 * K)], [6 * K, 3 * K], -2, c, LUZ, 'gema', 0)
        s.joya(X, Y - 52 * K, 13 * K, 22 * K, 7)


def peto():
    def base(d, m, X, v):
        d.malla_(m); w = lambda f: np.interp(f, [600, 780, 1010], [330, 262, 300])
        for i in range(5)[::-1]: t, f = 566 + 90 * i, 694 + 90 * i; q = d.poli(simetrica(X, [(0, t), (w(t), t)], curva([(w(f), f - 60), (w(f) * .72, f - 14), (w(f) * .5, f - 26)]), curva([(w(f) * .5, f - 26), (w(f) * .25, f + 6), (0, f + 14)]))) * m; d.concha(q, X, t - 160, 10 + 6 * (5 - i), 12, 9, 22, 8); d.perla(X, f - 14, 14)
        for s in (1, -1):                          # dos valvas que se cierran sobre el pecho
            q = d.poli([(X + s * x, y) for x, y in curva([(0, 70), (180, 44), (308, 0)], [(308, 0), (322, 150), (352, 260), (440, 330)], [(440, 330), (424, 470), (330, 590)], [(330, 590), (290, 560), (250, 612)], [(250, 612), (200, 580), (160, 650)], [(160, 650), (110, 620), (60, 700)], [(60, 700), (30, 660), (0, 720)])]) * m; d.concha(q, X + s * 330, -90, 42, 18, 14, 30, 13); [d.perla(X + s * x, y, 13) for x, y in ((250, 580), (160, 616), (60, 660))] if v else None; d.h += np.where(q > .5, 18 * np.exp(-((d.C - X - s * 180) / 130)**2 - ((d.F - 330) / 130)**2), 0) if v else 0
        d.torre(X, 350, 1.45 if v else 1.6, m)
    return pt.peto(Dragon, lambda d, m, X: base(d, m, X, 1), lambda d, m, X: base(d, m, X, 0))


def gola():
    d = Dragon(1100, 460, 173); m = d.poli([(0, 60), (1100, 60), (1100, 456), (0, 456)]); d.malla_(m); d.trazo([(-10, 74), (1110, 74)], 13, 8, m); [d.perla(x, 122, 19) for x in range(23, 1100, 46)]
    for i in range(12): x = i * 100; q = d.poli(curva([(x - 58, 230), (x + 58, 230)], [(x + 58, 230), (x + 62, 380), (x, 440)], [(x, 440), (x - 62, 380), (x - 58, 230)])) * m; d.concha(q, x, 130, 14 + 3 * (i % 2), 11, 8, 16, 7)
    q = d.poli([(-10, 400), (1110, 400), (1110, 470), (-10, 470)]) * m; return dict(g=d), dict(g=m > .5)


def hombrera():
    """Gran valva con ondas («a») y valvas menores («l»)."""
    X = 310; d = Dragon(620, 560, 174); L = [(302, 4), (304, 330), (286, 400), (236, 390)]; m = d.poli(simetrica(X, [(0, 4), (302, 4)], curva([(302, 4), (306, 330), (280, 404), (232, 396)]), curva([(232, 396), (190, 470), (128, 452)]), curva([(128, 452), (70, 520), (0, 500)]))); d.concha(m, X, -150, 0, 18, 13, 34, 13); q = d.poli(simetrica(X, [(0, 4), (200, 4)], curva([(200, 4), (170, 130), (90, 200), (0, 226)]))); d.placa(q, 36, 16, 12, 'oro', ORO * .85); d.ribete(q, 10, 6); d.torre(X, 120, .60, 1.0 * (dentro(q) > 12)); [d.perla(X + s * x, y, 13) for s in (1, -1) for x, y in ((240, 340), (160, 400), (60, 436))]
    l = Dragon(420, 420, 175); Z = np.zeros((420, 420))
    for i, (a, b) in enumerate(((210, 400), (106, 296), (4, 190))):
        for j in (0, 2, 1): x = 210 + (j - 1) * 116; q = l.poli(curva([(x - 62, a), (x + 62, a)], [(x + 62, a), (x + 64, b - 60), (x, b)], [(x, b), (x - 64, b - 60), (x - 62, a)])); l.concha(q, x, a - 90, 12 * i + 3 * (j == 1), 11, 8, 18, 7); Z = np.maximum(Z, q)
    return dict(a=d, l=l), dict(a=m > .5, l=Z > .5)


B = copia('laminas_centinela', Dragon=Dragon, OXIDO=MAR, CARBON=HONDO, SUF=SUF)


def falda():
    def f(d, m, w, y): d.sobrevesta(m, 0); d.torre(w / 2, y * .30, .95 if w < 500 else 1.3, m)
    return pt.falda(B.TODAS['falda'], Dragon, f)


def corona():
    """Aro de la corona («c»: columna 550, delante)."""
    d = Dragon(1100, 150, 194); m = d.poli([(0, 0), (1100, 0), (1100, 150), (0, 150)]); d.placa(m, 0, 2, 1, 'oro', ORO * .9); [d.trazo([(-9, y), (1109, y)], 9, 8, m) for y in (12, 138)]; [d.perla(x, 75, 22) if i % 2 else d.joya(x, 75, 17, 26, 8) for i, x in enumerate(np.arange(0, 1101, 55))]; return dict(c=d), dict(c=m > .5)


def espada():
    """Las tres puntas del tridente, de dos caras; el centro del asta, en (400, 1000)."""
    d = Dragon(800, 1010, 197); X = 400; m = np.zeros((1010, 800))
    for s in (1, -1): q = d.poli([(X + s * x, y) for x, y in curva([(0, 900), (120, 850), (228, 720), (240, 500), (210, 300), (250, 130)], [(250, 130), (318, 300), (352, 400)], [(352, 400), (300, 390), (306, 520), (318, 720), (230, 900), (0, 985)])]); m = np.maximum(m, q)
    m = np.maximum(m, d.poli(espejar([(0, 6), (44, 190), (84, 330), (40, 318), (44, 620), (60, 900), (0, 960)], X))); vo.filos(d, m, 20, 12); e = dentro(m); k = suave(26, 32, e) * (m > .5); d._capa(k, LUZ * (.45 + .4 * k)[..., None], gema=1.0); [d.trazo([(X + s * x, y) for x, y in curva([(20, 930), (150, 880), (268, 740), (276, 520)])], 5, 6, m) for s in (1, -1)]; d.h = np.where(m > .5, np.clip(d.h + 12, 0, None) * np.clip(e / 9, 0, 1), 0); return dict(h=d), dict(h=vo.solo_grande(m))


TODAS = {**B.TODAS, 'peto': peto, 'gola': gola, 'hombrera': hombrera, 'falda': falda, 'corona': corona, 'espada': espada}; TODAS.pop('escudo')


def rizo(p, dirs, largo, s=1, giro=1, onda=.05, n=16, y=.05):
    """Brazo que sale de p hacia el ángulo `dirs` (en el plano de la espalda), ondea y acaba en espiral."""
    g = np.radians(dirs); d, l = np.array([s * np.cos(g), 0, np.sin(g)]), np.array([-s * np.sin(g), 0, np.cos(g)]) * giro; t = np.linspace(0, 1, n); P = [np.asarray(p, float) + d * largo * q + l * onda * np.sin(q * 5.6) * q**.6 + (0, y * np.sin(np.pi * min(q * 1.1, 1)) + .05 * q, 0) for q in t]
    e = P[-1] - P[-2]; e = e / np.linalg.norm(e); m = np.cross([0, 1., 0], e); m = m / np.linalg.norm(m) * (1 if m @ l > 0 else -1); r0 = largo * .17; c = P[-1] + m * r0
    return P + [c + (-m * np.cos(a) + e * np.sin(a)) * r0 * (1 - a / 9.5) + (0, -.010 * a / 6, 0) for a in np.linspace(.35, 7.6, 20)]


def tentaculo(T, nombre, P, a, R, Rv=None, grupo='', anillos=30):
    """Brazo de pulpo con sus ventosas de luz."""
    Q = vo.curva3(P, 40); u = np.linspace(0, 1, 70); vo._anade(T, nombre, vo.cordon(vo.curva3(P, 70), a * np.maximum(1 - u, 0)**.85 + .0014), (anillos, 9), (161, 41), R, grupo)
    if Rv: [formas.esfera(T, f'{nombre}v{i}', Q[i] + np.array([0, 0, -1.]) * a * (1 - i / 40)**.75 * .85, (r := a * .34 * (1 - i / 40)**.7 + .0008, r, r * .7), Rv, grupo, (5, 7)) for i in range(3, 34, 4)]


def coral(T, nombre, p, d, l, a, R, g=None, nivel=2, semilla=1, grupo=''):
    """Rama de coral que se bifurca."""
    g = g or np.random.default_rng(semilla); p, d = np.asarray(p, float), np.asarray(d, float); d = d / np.linalg.norm(d); v = g.normal(0, .22, 3); q = p + d * l * .5 + v * l * .22; f = p + d * l + v * l * .1; vo.tubo(T, nombre, [p, q, f], [a, a * .85, a * .72 if nivel else a * .9, a * .60 if nivel else a * .35], R, grupo, 7, 8)
    if nivel:
        n = np.cross(d, [0, 1., 0]); n /= max(np.linalg.norm(n), 1e-6)
        for i, s in enumerate((1, -1, .2)): coral(T, f'{nombre}{i}', f - d * a * .5 if i != 1 else q, d + n * s * .75 + g.normal(0, .15, 3), l * (.72 - .1 * i), a * .68, R, g, nivel - 1, grupo=grupo)


def rampas(T):
    T.BRASA = False
    T.ORO_R = [(0, '#120e04'), (.3, '#4b3d14'), (.58, '#937c34'), (.8, '#cdb465'), (.94, '#f2e2a8'), (1, '#fffbe4')]                       # oro viejo
    T.PLATA_R = [(0, '#081418'), (.35, '#2a4a50'), (.62, '#5f8a8e'), (.84, '#a6cbca'), (1, '#f0fffc')]
    T.CUERO_R = [(0, '#020506'), (.35, '#081a1e'), (.65, '#133238'), (.88, '#28545a'), (1, '#6a9a9c')]
    T.GEMA_R = [(0, '#003038'), (.45, '#00a7a4'), (.8, '#5cf7dc'), (1, '#e8fff8')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':
            CO, TE, LU = vo.zonas(T, 'hombrera_dragon', 3); vo.pinta(T, CO, 'laca', CORAL * 1.3); vo.pinta(T, TE, 'piel', MAR * 1.5, .3); vo.pinta(T, LU, 'brillo', LUZ)
            for i, (y, a, l) in enumerate(((-.050, -.35, .085), (.006, .0, .110), (.056, .35, .085))): coral(T, f'coral{i}', (.080, y, .066), (.45, a, .85), l, .0105, CO, semilla=7 + i)
            for i, y in enumerate((-.055, .050)): s = np.sign(y); tentaculo(T, f'brazo{i}', [(.070, y * .6, .066), (.128, y * 1.2, .058), (.168, y * 1.8, .020), (.176, y * 2.1, -.040), (.200, y * 1.9, -.072), (.226, y * 1.6, -.052), (.216, y * 1.4, -.030)], .0150, TE, LU)
        if cual == 'peto':                         # tentáculos que salen de la espalda
            TE, LU = vo.zonas(T, 'peto', 2); vo.pinta(T, TE, 'laca', MAR * 1.5); vo.pinta(T, LU, 'brillo', LUZ)
            for s in (1, -1):
                for i, (g, l, w, v, z) in enumerate(((66, .46, .034, -1, 1.545), (34, .47, .036, 1, 1.505), (2, .44, .034, -1, 1.455), (-34, .40, .030, 1, 1.405))): tentaculo(T, f'brazo{s}{i}', rizo((s * .035, .130, z), g, l, s, v * 1, .050), w, TE, LU, '', 44)
        if cual == 'brazal':
            CO, = vo.zonas(T, 'brazal_dragon', 1); vo.pinta(T, CO, 'laca', CORAL * 1.3); [coral(T, f'coral{i}', (.070, y, -.010), (.70, y * 14, .72), .046, .0062, CO, nivel=1, semilla=3 + i) for i, y in enumerate((-.022, .022))]
    T.antes = antes


def _corona(k):
    """Corona de oro viejo con ramas de coral, perlas y tres puntas de tridente; el pelo queda a la vista."""
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('c', 8, 8, 1.30, (0, 0, 1100, 150)); CO, OR_, PE, LU = vo.zonas(T, (8, 230, 2030, 1000), 4); vo.pinta(T, CO, 'laca', CORAL * 1.3); vo.pinta(T, OR_, 'metal', ORO * .95); vo.pinta(T, PE, 'laca', PERLA * 1.2); vo.pinta(T, LU, 'brillo', LUZ); cab, C0 = vo.cabeza(); import formas
    r0 = lambda th: .5 * cab(th, 1.945) + .25 * (cab(th, 1.945) + cab(-np.asarray(th), 1.945)) + .016
    def aro(c, q, h): th = (c - 550) / 550 * 180.4; t = q / 150.; return vo.polar(th, r0(th) + .004 * (1 - t) + np.asarray(h) * T.unidad, 1.962 + .012 * np.cos(np.radians(th)) - .040 * t, C0)
    T.mapas['c'] = aro; k.cara('c', 'c', M['c'], 3800, canto=6)
    p0 = lambda th, z=0.: aro(np.array([[550 + th / 180.4 * 550]]), np.array([[0.]]), np.array([[4.]]))[0, 0] + (0, 0, z)
    for i, th in enumerate((0, 38, -38)):          # puntas de tridente, con su perla
        p, n = p0(th, -.004), vo.afuera(th); l = np.array([np.cos(np.radians(th)), np.sin(np.radians(th)), 0]); H = .125 if not i else .088; vo.hoja(T, f'punta{i}', [p, p + n * .010 + (0, 0, H * .4), p + n * .012 + (0, 0, H * .72), p + n * .010 + (0, 0, H)], [.0085, .0060, .0175, .0006], [.006, .005, .005, .0006], OR_, l, '', 12, 10, 0, 1.2); formas.esfera(T, f'perla{i}', p + n * .012 + (0, 0, H * .36), (.0125 if not i else .010,) * 3, LU if not i else PE, '', (11, 15))
        for s in (1, -1): vo.cuerno(T, f'garfio{i}{s}', [p + l * s * .006 + (0, 0, .006), p + l * s * .024 + n * .008 + (0, 0, H * .26), p + l * s * .021 + n * .010 + (0, 0, H * .60)], .0052, OR_, '', 7, 10)
    for i, th in enumerate((64, -64, 92, -92, 122, -122, 152, -152, 180)): n = vo.afuera(th); coral(T, f'coral{i}', p0(th, -.008), n * .50 + (0, 0, 1.), .064 - .010 * (i // 2 % 2), .0080, CO, semilla=20 + i // 2); formas.esfera(T, f'pie{i}', p0(th, .002) + n * .008, (.0085,) * 3, PE, '', (9, 11))
    for s in (1, -1):                              # aletas de pez a los lados de la sien
        for j in range(5): g = np.radians(66 - 30 * j); q = vo.en_cabeza(s * 100, 1.925, .018); vo.hoja(T, f'aleta{s}{j}', [q, q + (s * .030, np.cos(g) * .045, np.sin(g) * .045), q + (s * .052, np.cos(g) * .095, np.sin(g) * .095)], [.004, .0130, .0010], [.0022, .0018, .0006], LU if j % 2 else OR_, (0, -np.sin(g), np.cos(g)), '', 7, 8)
    vo.a_la_cabeza(k, 'Corona_Dragon' + SUF, .04, 1.6)


def _tridente(k):
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('h', 8, 8, 1.20, (0, 0, 800, 1010)); AS, OR_, TE, PE, CO = vo.zonas(T, (8, 1240, 2030, 790), 5); vo.pinta(T, AS, 'escama', MAR * 1.5, .5); vo.pinta(T, OR_, 'metal', ORO * .95); vo.pinta(T, TE, 'laca', MAR * 1.7); vo.pinta(T, PE, 'laca', PERLA * 1.2); vo.pinta(T, CO, 'laca', CORAL * 1.3); vo.asta(T, -.78, .90, .0145, AS, OR_, ((.88, .026), (.76, .022), (.16, .021), (-.16, .021), (-.74, .024))); vo.chapa_plana(k, 'h', 400, 985, .00052, .865, 1.0, 5200, 9, 'hoja'); import formas
    for i in range(2): a = np.linspace(0, 2 * np.pi * 1.6, 9) + np.pi * i; tentaculo(T, f'brazo{i}', [(np.cos(q) * (.022 + .002 * j), np.sin(q) * (.022 + .002 * j), .50 + .044 * j) for j, q in enumerate(a)] + [(np.cos(a[-1]) * .075, np.sin(a[-1]) * .06, .93), (np.cos(a[-1]) * .100, np.sin(a[-1]) * .07, .90)], .0125, TE)
    for s in (1, -1): formas.esfera(T, f'perla{s}', (0, s * .020, .925), (.026, .016, .026), PE, '', (13, 17))
    vo.cuerno(T, 'contera', [(0, 0, -.77), (0, 0, -.84), (0, 0, -.93)], .0195, OR_); [coral(T, f'coral{i}', (np.cos(a) * .014, np.sin(a) * .014, -.70), (np.cos(a), np.sin(a), .6), .040, .0055, CO, nivel=1, semilla=i) for i, a in enumerate((0, 2.1, 4.2))]; vo.a_la_mano(k, 'Espada_Dragon' + SUF, ao=.03)


FORMAS = {'corona': _corona, 'espada': _tridente}
