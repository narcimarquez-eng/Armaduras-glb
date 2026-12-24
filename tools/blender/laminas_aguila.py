"""Tema «aguila» (★ Legionario del Águila, pesada de grado C): bandas de acero articuladas, latón, túnica roja y faldellín de tiras; gálea de cresta, gladio y escudo de teja."""
import numpy as np

import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_arquero import curva, simetrica
from laminas_centinela import Dragon as Base
from temas import copia

SUF, SIN_CUERNOS = 'Aguila', True
ROJO, VINO, CUERO_ = (np.array(c) for c in ((.360, .024, .020), (.160, .012, .012), (.235, .225, .225))); SANGRE, NOCHE = VINO, VINO


class Dragon(Base):
    def hierro(s, m, nivel=0.0, bisel=12, caida=8, clavos=0, r=6, hueco=20, donde=None):
        """Acero pulido con canto de latón."""
        s.placa(m, nivel, bisel, caida, 'plata', np.array([.56, .59, .63]) * (.92 + .10 * s.base.mean(-1) / s.base.mean())[..., None]); s.ribete(m, max(bisel * .55, 5), 4)
        if clavos: d = dentro(m); f, c = np.nonzero((m > .5) & (np.abs(d - bisel - 12) < .8) & (True if donde is None else donde > .5)); [s.remache(c[i], f[i], r * .8) for i in np.linspace(0, len(f) - 1, max(int(len(f) / clavos), 1)).astype(int)] if len(f) else None

    def laton(s, m, nivel=0.0, bisel=10, caida=7, t=.85): s.placa(m, nivel, bisel, caida, 'oro', ORO * t); s.ribete(m, 6, 4)

    def malla_(s, m, nivel=0.0): s.tunica(m, nivel)

    def tunica(s, m, nivel=0.0): s.pano(m, ROJO, nivel, 5, 3, contra=1.2); o = np.sin(s.C / 21 + .8 * np.sin(s.F / 110)); s.h += np.where(m > .5, 5 * o, 0); s.col = np.where((m > .5)[..., None], s.col * (1 + .26 * o)[..., None], s.col)

    def sobrevesta(s, m, nivel, bajo=False, borde=26):
        """Faldellín: tiras de cuero con tachones y remate de latón."""
        s.tunica(m, nivel); w = 82; c0 = (s.C[0][m.any(0)].min() + s.C[0][m.any(0)].max()) / 2 if (m > .5).any() else 0; n = int(s.AN / w / 2) + 1
        for i in sorted(range(-n, n + 1), key=lambda i: -abs(i)):
            x = c0 + i * w; q = s.poli([(x - w * .46, 0), (x + w * .46, 0), (x + w * .46, s.AL * .80), (x, s.AL * .845), (x - w * .46, s.AL * .80)]) * m; s.cuero_(q, nivel + 9 + 3 * (i % 2), 9, 6, .95, 8, 0); [s.trazo([(x, y), (x + .1, y)], 12, 8, q) for y in range(90, int(s.AL * .68), 78)]; t = s.poli([(x - w * .40, s.AL * .72), (x + w * .40, s.AL * .72), (x + w * .40, s.AL * .795), (x, s.AL * .83), (x - w * .40, s.AL * .795)]) * m; s.laton(t, nivel + 17, 8, 6)

    def torre(s, X, Y, K, donde=None):
        """Águila de alas abiertas sobre el rayo."""
        q = 1 if donde is None else donde; p = lambda x, y: (X + x * K, Y + y * K); z = float(s.h[int(Y), int(X)]) + 4
        s.trazo([p(-92, 62), p(92, 62)], [2, 8 * K, 2][:2], 6, donde)
        for k in (1, -1):
            for i, (g, l) in enumerate(((-72, 118), (-52, 128), (-32, 128), (-12, 118), (8, 100))): a = np.radians(g); c = np.array(p(k * 20, -8 + 5 * i)); v = np.array([k * np.cos(a), np.sin(a)]); pt.pluma(s, pt.linea(c, c + v * l * K, k * 10 * K, 18), 13 * K, z + 2 + 2 * i, ORO * .85, capa='oro', donde=donde)
            [s.trazo([p(k * (30 + 26 * j), 62), p(k * (42 + 26 * j), 50), p(k * (50 + 26 * j), 74)], 3 * K, 4, donde) for j in range(2)]
        for x in (-16, 0, 16): c = np.array(p(x * .4, 26)); pt.pluma(s, pt.linea(c, np.array(p(x * 1.6, 92)), 0, 14), 11 * K, z + 10, ORO * .8, capa='oro', donde=donde)
        b = s.poli([p(x, y) for x, y in curva([(0, -44), (24, -24), (22, 18), (0, 44)], [(0, 44), (-22, 18), (-24, -24), (0, -44)])]) * q; s.placa(b, z + 16, 14 * K, 11, 'oro', ORO * .92); h = s.poli([p(x, y) for x, y in curva([(-10, -34), (-16, -62), (4, -80), (22, -70)], [(22, -70), (40, -58), (36, -48)], [(36, -48), (20, -52), (14, -34)])]) * q; s.placa(h, z + 22, 9 * K, 7, 'oro', ORO); s.trazo([p(12, -64), p(12.1, -64)], 3 * K, -3, h, VINO * .2, None, 0)


def lamina(d, m, X, y, w, a, i, n, b=20):
    q = d.poli(simetrica(X, [(0, y), (w, y - b)], [(w, y - b), (w + 2, y + a - b)], curva([(w + 2, y + a - b), (w * .5, y + a - 2), (0, y + a)]))) * m; d.hierro(q, 14 + 6 * (n - i), 11, 8); return q


def peto():
    """Lóriga segmentada: bandas sobre bandas, bisagras y cierres de latón."""
    def base(d, m, X, v):
        d.tunica(m); n = 6
        for i in range(n)[::-1]:
            y = 452 + 92 * i; q = lamina(d, m, X, y, 436 - 4 * i, 122, i, n)
            for s in (1, -1): d.laton(d.poli([(X + s * 20, y + 40), (X + s * 62, y + 38), (X + s * 62, y + 84), (X + s * 20, y + 86)]) * q, 30 + 6 * (n - i), 6, 5) if v else None; d.laton(d.poli([(X + s * 250, y + 8), (X + s * 300, y + 4), (X + s * 300, y + 92), (X + s * 250, y + 96)]) * q, 26 + 6 * (n - i), 6, 5, .75)
            if v: d.trazo([(X - 40, y + 62), (X + 40, y + 62)], 6, 9, m)
        for j, (a, b, w) in enumerate(((300, 470, 430), (170, 350, 380), (40, 226, 318))):                                  # placas del pecho
            q = d.poli(simetrica(X, [(0, a + 40), (w, a - 30 if j else a)], [(w, a - 30 if j else a), (w + 6, b - 60)], curva([(w + 6, b - 60), (w * .6, b), (0, b + 12)]))) * m; d.hierro(q, 58 + 7 * j, 13, 9, 70, 6, 20, 1.0 * (d.F > b - 80)); d.arista(X, 8, 100, q) if not v else None
        for s in (1, -1): [d.laton(d.poli([(X + s * a, y), (X + s * (a + 56), y - 4), (X + s * (a + 56), y + 74), (X + s * a, y + 78)]) * m, 86, 7, 6, .8) for a, y in ((250, 150), (268, 280))]
        if v: c = pt.disco(d, X, 250, 116); d.laton(c, 84, 16, 11, .75); d.pano(pt.disco(d, X, 250, 92), VINO, 86, 6, 5); d.torre(X, 252, .84, pt.disco(d, X, 250, 98))
    return pt.peto(Dragon, lambda d, m, X: base(d, m, X, 1), lambda d, m, X: base(d, m, X, 0))


def gola():
    """Pañuelo rojo del cuello y las hombreras de placa."""
    d = Dragon(1100, 460, 173); m = d.poli([(0, 60), (1100, 60), (1100, 456), (0, 456)]); d.tunica(m); o = np.sin((d.F + 26 * np.cos(np.radians((d.C - 550) / 1.53))) / 17); d.h += np.where(d.F < 270, 7 * o, 0); d.col *= np.where(d.F < 270, 1 + .22 * o, 1)[..., None]; q = d.poli([(-10, 470), (1110, 470)] + curva([(1110, 250), (820, 244), (550, 330), (280, 244), (-10, 250)])) * m; d.hierro(q, 16, 13, 10, 62, 6, 22, 1.0 * (d.F < 350)); return dict(g=d), dict(g=m > .5)


def hombrera():
    """Hombro de láminas en arco («a») y tiras de cuero con tachones («l»)."""
    X = 310; d = Dragon(620, 560, 174); m = d.poli(simetrica(X, [(0, 4), (300, 4)], [(300, 4), (304, 420)], curva([(304, 420), (160, 512), (0, 526)]))); d.cuero_(m, 0, 9, 6, 1.0, 0, 0)
    for i in range(6)[::-1]: b = 130 + 78 * i; q = d.poli(simetrica(X, [(0, b - 120), (300, b - 130)], [(300, b - 130), (302, b - 60)], curva([(302, b - 60), (160, b - 8), (0, b)]))) * m; d.hierro(q, 8 + 8 * (6 - i), 12, 9); [d.laton(d.poli([(X + s * 118, b - 74), (X + s * 156, b - 78), (X + s * 156, b - 24), (X + s * 118, b - 18)]) * q, 18 + 8 * (6 - i), 6, 5, .8) for s in (1, -1)]
    l = Dragon(420, 420, 175); Z = np.zeros((420, 420))
    for i in (0, 4, 1, 3, 2): x = 210 + (i - 2) * 76; q = l.poli([(x - 34, 4), (x + 34, 4), (x + 34, 336), (x, 372), (x - 34, 336)]); l.cuero_(q, 4 * (i % 2), 9, 6, 1.0, 8, 0); [l.trazo([(x, y), (x + .1, y)], 12, 8, q) for y in (130, 200)]; t = l.poli([(x - 30, 262), (x + 30, 262), (x + 30, 330), (x, 360), (x - 30, 330)]); l.laton(t, 10, 8, 6); Z = np.maximum(Z, q)
    return dict(a=d, l=l), dict(a=m > .5, l=Z > .5)


B = copia('laminas_centinela', Dragon=Dragon, OXIDO=ROJO, CARBON=VINO, SUF=SUF)


def corona():
    """Gálea: copa («c»), visera y cubrenuca («l»; fila 0, junto a la copa) y carrilleras («m»)."""
    d = Dragon(1100, 520, 194); m = d.poli([(0, 0), (1100, 0), (1100, 520), (0, 520)]); d.placa(m, 0, 2, 1, 'plata', np.array([.56, .59, .63])); q = d.poli([(0, -9), (1100, -9), (1100, 74), (0, 74)]); d.laton(q, 12, 8, 6); [d.trazo([(x, 36), (x + .1, 36)], 11, 7) for x in range(25, 1100, 50)]
    for s in (1, -1): [d.trazo(curva([(550 + s * 16, 120 + 34 * i), (550 + s * 90, 96 + 34 * i), (550 + s * (190 - 12 * i), 150 + 30 * i)]), np.linspace(9, 3, 28)[:len(curva([(0, 0), (1, 1), (2, 2)]))], 9) for i in range(3)]; d.trazo([(550 + s * a, b) for a, b in ((250, 74), (262, 220), (330, 330))], 6, 6)
    d.torre(550, 262, .72)
    l = Dragon(1100, 300, 195); n = l.poli([(0, 0), (1100, 0), (1100, 296), (0, 296)]); l.placa(n, 0, 2, 1, 'plata', np.array([.56, .59, .63])); [l.trazo([(-9, y), (1109, y)], 5, 6, n) for y in (90, 160, 226)]; l.laton(l.poli([(-9, 262), (1109, 262), (1109, 310), (-9, 310)]) * n, 8, 8, 6)
    h = Dragon(420, 520, 196); p = h.poli(curva([(20, 0), (400, 0)], [(400, 0), (380, 120), (330, 190), (350, 280), (290, 420), (190, 510)], [(190, 510), (90, 430), (50, 260), (20, 0)])); h.placa(p, 0, 14, 10, 'plata', np.array([.56, .59, .63])); h.ribete(p, 16, 9); c = pt.disco(h, 200, 230, 60) * p; h.laton(c, 12, 14, 10); return dict(c=d, l=l, m=h), dict(c=m > .5, l=n > .5, m=p > .5)


def espada():
    """Gladio."""
    d = Dragon(240, 1200, 197); m = d.poli(espejar([(0, 6), (22, 70), (62, 210), (66, 420), (56, 660), (66, 1000), (70, 1190)], 120)); vo.filos(d, m, 26, 12, False); X = np.abs(d.C - 120); w = np.interp(d.F, [6, 70, 210, 420, 660, 1000, 1190], [1, 22, 62, 66, 56, 66, 70]); d.h = np.where(m > .5, 1 + 14 * np.clip(1 - X / np.maximum(w, 1), 0, 1), 0); d.col *= (1 - .35 * suave(4, 1, X))[..., None]; return dict(h=d), dict(h=m > .5)


def escudo():
    """Escudo de teja rojo con alas y rayos de latón («f») y su dorso («b»)."""
    d = Dragon(700, 1100, 198); m = d.poli(curva([(40, 20), (350, 4), (660, 20)], [(660, 20), (684, 550), (660, 1080)], [(660, 1080), (350, 1096), (40, 1080)], [(40, 1080), (16, 550), (40, 20)])); d.pano(m, ROJO * 1.1, 0, 8, 4, contra=1.15); d.laton(m * (dentro(m) < 34), 8, 8, 6); X, Y = 350, 550; I = 1.0 * (dentro(m) > 36)
    for k in (1, -1):
        for e in (1, -1):                          # alas a los lados del umbo y rayos arriba y abajo
            for i, (g, l) in enumerate(((8, 262), (22, 272), (37, 290), (53, 300))): a = np.radians(g); c = np.array([X + k * 60, Y + e * 30.]); pt.pluma(d, pt.linea(c, c + l * np.array([k * np.cos(a), e * np.sin(a)]), -k * e * 24, 20), 25, 6 + 3 * i, ORO, capa='oro', donde=I)
        P = [(X, Y + k * 120), (X + 34, Y + k * 240), (X - 26, Y + k * 256), (X + 22, Y + k * 380), (X - 14, Y + k * 392), (X, Y + k * 490)]; d.filo(P, [16, 19, 19, 16, 13, 1], 12, 7, I) if hasattr(d, 'filo') else d.trazo(P, [16, 19, 19, 16, 13, 1], 10, I)
    q = d.poli([(X - 118, Y - 130), (X + 118, Y - 130), (X + 118, Y + 130), (X - 118, Y + 130)]); d.laton(q, 20, 9, 7, .7); [d.remache(X + a * 98, Y + b * 110, 9) for a in (1, -1) for b in (1, -1)]; c = pt.disco(d, X, Y, 96); d.placa(c, 28, 20, 12, 'plata', np.array([.58, .61, .65])); d.ribete(c, 12, 7); R = np.hypot(d.C - X, d.F - Y); d.h += np.where(R < 84, 76 * np.sqrt(np.clip(1 - (R / 84)**2, 0, 1)), 0)
    b = Dragon(700, 1100, 199); b.cuero_(m, 0, 10, 5, .8, 16); [b.banda([(20, y), (X, y + 5), (680, y)], 56, 1.1, None, m, 8, 7) for y in (330, 770)]; return dict(f=d, b=b), dict(f=m > .5, b=m > .5)


def falda(): return pt.falda(B.TODAS['falda'], Dragon, lambda d, m, w, y: (d.sobrevesta(m, 0), d.torre(w / 2, y * .34, .9 if w < 500 else 1.2, m)) and None)


TODAS = {**B.TODAS, 'falda': falda, 'peto': peto, 'gola': gola, 'hombrera': hombrera, 'corona': corona, 'espada': espada, 'escudo': escudo}


def rampas(T):
    T.BRASA = False
    T.ACERO_R = [(0, '#0a0c10'), (.35, '#23282f'), (.62, '#4b535d'), (.84, '#828d98'), (1, '#cfd8df')]
    T.PLATA_R = [(0, '#12161c'), (.35, '#38424d'), (.62, '#6f7c89'), (.84, '#b2bec9'), (1, '#f3f7fa')]
    T.ORO_R = [(0, '#1e1003'), (.3, '#684410'), (.58, '#b28128'), (.8, '#e0b557'), (.94, '#f8e09c'), (1, '#fff7da')]
    T.CUERO_R = [(0, '#080302'), (.35, '#220e07'), (.65, '#4b2413'), (.88, '#7f4526'), (1, '#bd8258')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'peto':                         # capa roja de oficial, recogida en los hombros
            CA, = vo.zonas(T, 'peto', 1); vo.pinta(T, CA, 'laca', ROJO * 1.05)
            def capa(U, V): t = V; x = (U - .5) * 2; an = .150 + .16 * t; o = np.cos(x * 15 + .8 * np.sin(3 * t)) * (.006 + .016 * t); z = 1.668 - .80 * t - .03 * np.abs(x)**2 * (1 - t); y = .150 + .062 * np.clip(t * 11, 0, 1) - .028 * np.clip(t * 2, 0, 1) + .065 * np.sin(np.pi * np.clip(t * .9, 0, 1)) + .075 * t - .060 * np.abs(x)**2.2 * (1 - .35 * t) + o; return np.stack([x * an, y, z], -1)
            T.anadir_tira('capa', capa, (45, 22), (121, 61), CA); T.piezas[-1]['grupo'] = ''
    T.antes = antes


def _galea(k):
    """Gálea con carrilleras, cubrenuca y cresta roja atravesada."""
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('c', 8, 8, 1.30, (0, 0, 1100, 520)); T.colocar('l', 8, 700, 1.30, (0, 0, 1100, 300)); T.colocar('m', 1450, 8, 1.35, (0, 0, 420, 520)); CR, OR_, CU = vo.zonas(T, (8, 1110, 2030, 900), 3); vo.pinta(T, CR, 'pluma', ROJO * 1.7); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, CU, 'laca', VINO)
    pto = vo.yelmo_pesado(k, [(0, 1.0, 0), (.30, 1.0, .056), (.60, .84, .104), (.85, .46, .134), (1, .006, .143)]); cab, C0 = vo.cabeza(); y0 = 1.950
    def ala(c, q, h): th = (c - 550) / 550 * 180.4; t = np.clip(q / 296., 0, 1); a = np.abs(th); r0 = .5 * (cab(th, 1.945) + cab(-np.asarray(th), 1.945)) + .024; at = suave(118, 160, a); de = suave(62, 30, a); return vo.polar(th, r0 + (.004 + .044 * de + .056 * at) * t, y0 + .006 - (.004 + .010 * de + .080 * at) * t + np.asarray(h) * T.unidad, C0)
    T.mapas['l'] = ala; k.cara('l', 'l', M['l'], 3600, canto=8)
    for s in (1, -1):
        def carr(c, q, h, s=s): th = s * (78 - (c - 210) / 210 * 30); t = q / 520.; return vo.polar(th, cab(th, 1.945) + .017 - .026 * t + .006 * np.cos((c - 210) / 210 * 1.4) + np.asarray(h) * T.unidad, 1.948 - .160 * t, C0)
        T.mapas['m'] = carr; k.cara(f'carrillera{s}', 'm', M['m'], 1700, canto=8)
    R = lambda a, r: np.array([(r - .021) * np.cos(a), -C0[1] + .012, 1.966 + r * np.sin(a)])
    vo.tubo(T, 'guia', [R(a, .148) for a in np.radians(np.linspace(10, 170, 13))], .0085, OR_, '', 9, 26)
    for i, a in enumerate(np.radians(np.linspace(12, 168, 27))): d = (np.cos(a), .03 * (-1)**i, np.sin(a)); vo.pluma(T, f'crin{i}', R(a, .144) + (0, .007 * (-1)**i, 0), d, .086 + .012 * np.sin(a), .0150, CR, (-np.sin(a), 0, np.cos(a)), '', (0, 0, 0), .0062, 0)
    vo.a_la_cabeza(k, 'Capucha_Dragon' + SUF, .05, 2.0)


def _gladio(k):
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('h', 8, 8, 1.65, (0, 0, 240, 1200)); CU, OR_, HU = vo.zonas(T, (440, 8, 1590, 1000), 3); vo.pinta(T, CU, 'cuerda', (.60, .52, .38)); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, HU, 'laca', (.35, .20, .12)); vo.chapa_plana(k, 'h', 120, 1190, .00050, .085, 1.0, 2400, 8, 'hoja'); vo.mango(T, -.060, .060, .0145, CU, OR_, (.058, -.058)); vo.tubo(T, 'guarda', [(0, 0, .062), (0, 0, .070), (0, 0, .084), (0, 0, .094)], [.022, .044, .046, .030], HU, '', 15, 7); vo.tubo(T, 'plato', [(0, 0, .090), (0, 0, .094), (0, 0, .099)], [.040, .043, .028], OR_, '', 15, 5)
    import formas; formas.esfera(T, 'pomo', (0, 0, -.088), (.030, .030, .028), HU, '', (13, 19)); vo.tubo(T, 'boton', [(0, 0, -.112), (0, 0, -.120), (0, 0, -.130)], [.012, .013, .002], OR_, '', 9, 5); vo.a_la_mano(k, 'Espada_Dragon' + SUF, ao=.03)


def _teja(k):
    T, M, H = k.T, k.M, k.H; T.unidad = u = .00086; T.colocar('f', 8, 8, 1.80, (0, 0, 700, 1100)); T.colocar('b', 1290, 8, 1.00, (0, 0, 700, 1100)); CUE = k.r4(1290, 1130, 700, 300); k.cuero(CUE, .8); R = .36
    f = lambda c, q, h, s: (lambda a: np.stack([(R + s + h * u * .75) * np.sin(a), -(.120 - R + (R + s + h * u * .75) * np.cos(a)), (550 - q) * u + .10], -1))((c - 350) * u / R); T.mapas['f'] = lambda c, q, h: f(c, q, np.asarray(h), 0); T.mapas['b'] = lambda c, q, h: f(c, q, -np.asarray(h) * .6, -.018)
    k.cara('cara', 'f', M['f'], 7600, canto=22); T.anadir('dorso', lambda p: T.lamina('b', M['b'], H['b'], T.uv('b'), p), 1500); T.piezas[-1]['grupo'] = ''; vo._anade(T, 'asa', vo.cordon([(0, .052, z) for z in (-.0851, -.085, -.04, 0, .04, .085, .0851)], [0.001, .016, .016, .016, .016, .016, 0.001]), (7, 13), (41, 49), CUE, '')
    for s in (1, -1): vo._anade(T, f'soporte{s}', vo.cordon([(0, .058, s * .078), (0, .02, s * .080), (0, -.04, s * .086), (0, -.096, s * .092)], .0085), (9, 9), (41, 33), CUE, '')
    vo.al_brazo(k, 'Escudo_Dragon' + SUF)


FORMAS = {'corona': _galea, 'espada': _gladio, 'escudo': _teja}
