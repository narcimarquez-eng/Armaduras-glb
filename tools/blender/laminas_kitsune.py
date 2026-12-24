"""Tema «kitsune» (★ Kitsune del Crepúsculo, ligera de grado B): seda blanca y bermellón, laca negra, máscara de zorro ladeada, cinco colas y dos catanas cortas."""
import numpy as np

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import Sombra as Base
from temas import copia

SUF, HOJA = 'Kitsune', .00080
SIN_CUCHILLAS = True
BERMEJO, TINTA, NIEVE = (np.array(c) for c in ((.480, .062, .022), (.030, .026, .034), (.680, .640, .590)))


class Sombra(Base):
    def trama(s, du, dv, r, a):
        """Olas de abanico."""
        return sum(suave(.07, .02, np.abs(np.hypot(du - x, dv - y) - q)) * (dv < y) for x, y in ((0, 1.0), (-1, .2), (1, .2)) for q in (.92, .62, .32))

    def cuero_(s, m, nivel=0.0, bisel=8, caida=4.0, tono=1.0, cosido=11, ribete=0):
        """Las piezas grandes son de seda blanca con llamas de zorro en el bajo."""
        if tono < 1.1: return Base.cuero_(s, m, nivel, bisel, caida, tono, cosido, ribete)
        s.pano(m, NIEVE, nivel, bisel, caida, contra=.92); f, c = np.nonzero(m > .5)
        if len(f):
            y = (s.F - f.min()) / max(np.ptp(f), 1); o = .10 * np.abs(np.sin(s.C / 24)) + .06 * np.sin(s.C / 11 + 1); k = suave(.66, .74, y + o - .04) * (m > .5); s.col = s.col * (1 - k[..., None]) + BERMEJO * k[..., None]
        if ribete: s.ribete(m, ribete * .7, ribete * .45)

    def acero_(s, m, nivel=0.0, bisel=9, caida=6, ribete=6, tono=.42):
        """Lámina de laca negra atada con cordón bermellón."""
        s.placa(m, nivel, bisel, caida, 'tela', TINTA * 1.5); s.ribete(m, ribete * .6, ribete * .4) if ribete else None; f, c = np.nonzero(m > .5)
        if len(f) and np.ptp(c) > 24: x = (c.min() + c.max()) / 2; y = f.min() + np.ptp(f) * .38; [s.trazo([(x + d, y - 7), (x + d, y + 7)], 3.2, 4, m, BERMEJO * 1.3, 'tela') for d in (-8, 8)]

    def tajos(s, x, y, ang, largo, n=3, sep=20, ancho=6, donde=None): s.llama_(x, y + largo * .30, largo * .62, donde)

    def llama_(s, x, y, h, donde=None):
        """Fuego de zorro bordado."""
        z = float(s.h[int(np.clip(y - h * .3, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))]) + 4
        for k, col in ((1.0, BERMEJO * 1.25), (.58, np.array([.80, .42, .08]))):
            for g, l in ((-.55, .62), (.55, .62), (0, 1.0)): t = np.linspace(0, 1, 24); P = np.stack([x + g * h * .30 * k + h * k * (g * .22 * np.sin(t * 2.6) + .07 * np.sin(t * 5)), y - h * k * l * t], 1); p, _ = pt.contorno(P, h * k * .17 * np.sin(np.pi * np.clip(t * .86 + .14, 0, 1))**.9 * (1 - .3 * t) + .4); q = s.poli(p); s.placa(q if donde is None else q * donde, z + 3 * (1 - k), 6, 4, 'tela', col)

    def emblema(s, x, y, r, donde=None, alas=2):
        """Máscara de zorro."""
        q = 1 if donde is None else donde; z = float(s.h[int(y), int(x)]); m = s.poli(espejar([(0, y - r * .30), (r * .22, y - r * .42), (r * .62, y - r * 1.18), (r * .82, y - r * .30), (r * .62, y + r * .28), (r * .26, y + r * .66), (r * .12, y + r * .98), (0, y + r * 1.04)], x)) * q; s.placa(m, z + 8, r * .22, r * .16, 'tela', NIEVE * 1.15)
        for k in (1, -1):
            e = s.poli([(x + k * r * a, y + r * b) for a, b in ((.36, -.46), (.60, -.96), (.68, -.40))]) * m; s._capa(e, BERMEJO, tela=1.0); o = s.poli([(x + k * r * a, y + r * b) for a, b in ((.16, .20), (.34, -.02), (.62, -.10), (.44, .14))]) * m; s._capa(o, np.array([.85, .55, .12]) * np.ones(3), oro=1.0); s.trazo([(x + k * r * .14, y + r * .22), (x + k * r * .34, y - r * .04), (x + k * r * .66, y - r * .14)], [r * .02, r * .05, r * .02], 2, m, BERMEJO, 'tela', 0)
            for j in range(2): s.trazo([(x + k * r * .28, y + r * (.40 + .13 * j)), (x + k * r * .56, y + r * (.24 + .15 * j))], [r * .03, r * .015], 2, m, BERMEJO, 'tela', 0)
        s.trazo([(x, y + r * .90), (x + .1, y + r * .90)], r * .08, 4, m, TINTA, 'tela'); f = s.poli([(x, y - r * .20), (x + r * .09, y), (x, y + r * .16), (x - r * .09, y)]) * m; s._capa(f, BERMEJO, tela=1.0); s.ribete(m, max(r * .05, 1.5), 2)


B = copia('laminas_asesino', Sombra=Sombra, CARMESI=BERMEJO, SOMBRA=TINTA, GRANATE=BERMEJO * .55)
GRANATE, SOMBRA = BERMEJO * .55, TINTA


def daga():
    """Catana corta: hoja estrecha con la línea del temple y guarda redonda."""
    D = Sombra(620, 1100, 114); cx = 300; t = np.linspace(0, 1, 90); L = 830; x = cx - 46 * np.sin(np.pi * t * .5)**2 * t; y = 884 - L * t; iz = np.interp(t, [0, .90, .965, 1], [17, 14, 11, 1.5]); de = np.interp(t, [0, .90, .965, 1], [17, 15, 7, 1.5]); m = D.poli(np.concatenate([np.stack([x - iz, y], 1), np.stack([x + de, y], 1)[::-1]]).tolist())
    D.placa(m, 0, 14, 10, 'plata', np.array([.60, .63, .68])); xx = np.interp(D.F, y[::-1], x[::-1]); q = (D.C - xx) + 3.5 * np.sin(D.F / 13) + 1.5 * np.sin(D.F / 5.3); k = suave(1, 4, q) * (m > .5); D.col = D.col * (1 + .45 * k)[..., None]; D.trazo(np.stack([x - 6, y], 1)[2:80].tolist(), 1.6, -3, m, np.array([.20, .21, .24]), 'plata', 0)
    g = D.poli([(cx + (62 + 5 * np.cos(6 * a)) * np.cos(a), 902 + 25 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 72)[:-1]]); D.placa(g, 13, 13, 11, 'oro', ORO * .8); D.ribete(g, 8, 5); h = D.poli([(cx - 23, 852), (cx + 23, 852), (cx + 25, 886), (cx - 25, 886)]); D.placa(h, 10, 9, 7, 'oro', ORO * .95)
    a = vo.solo_grande(D.al); e = dentro(a * 1.0); D.h = np.where(a, np.clip(D.h + 12, 0, None) * np.clip(e / 8, 0, 1), 0); return {'c': D}, {'c': a}


def capucha():
    """La máscara de zorro que se lleva ladeada («z»), en píxeles de 0,3 mm."""
    D = Sombra(700, 760, 112); cx = 350; m = D.poli(espejar([(0, 190), (70, 170), (100, 150), (168, 20), (232, 150), (262, 300), (228, 430), (120, 560), (66, 660), (34, 704), (0, 714)], cx)); D.placa(m, 0, 46, 30, 'tela', NIEVE * 1.18); e = np.hypot((D.C - cx) / 270, (D.F - 380) / 360); D.h += np.where(m > .5, 58 * np.clip(1 - e * e, 0, 1) + 70 * np.exp(-((D.C - cx) / 58)**2) * suave(330, 640, D.F), 0)
    for s in (1, -1):
        o = D.poli([(cx + s * a, b) for a, b in ((118, 150), (166, 56), (208, 170), (170, 210))]); D._capa(o, BERMEJO * 1.1, tela=1.0); D.h -= 16 * o; y = D.poli([(cx + s * a, b) for a, b in ((52, 400), (92, 344), (178, 306), (150, 368), (96, 400))]); D._capa(y, np.array([.02, .02, .02]), tela=1.0); D.h -= 18 * y; D.trazo([(cx + s * a, b) for a, b in ((44, 414), (84, 336), (150, 304), (204, 286))], [5, 12, 11, 2], 3, m, BERMEJO, 'tela', .3)
        D.trazo([(cx + s * a, b) for a, b in ((60, 268), (96, 232), (150, 226))], [3, 9, 2], 3, m, BERMEJO, 'tela', .3); D.trazo([(cx + s * 98, 404), (cx + s * 150, 372)], [6, 2], 2, m, ORO, 'oro', .3)
        for j in range(3): D.trazo([(cx + s * (92 - 8 * j), 480 + 34 * j), (cx + s * (196 - 22 * j), 432 + 40 * j)], [6, 1.5], 3, m, BERMEJO, 'tela', .2)
        D.trazo([(cx, 676), (cx + s * 34, 652), (cx + s * 66, 628)], [3, 3.5, 1.5], -5, m, np.array([.05, .02, .02]), 'tela', 0)
    D.trazo([(cx - 14, 694), (cx + 14, 694)], 15, 10, m, TINTA, 'tela'); f = D.poli([(cx, 186), (cx + 30, 246), (cx, 312), (cx - 30, 246)]); D._capa(f, BERMEJO * 1.2, tela=1.0); D.ribete(m, 9, 5); return {'z': D}, {'z': m > .5}


def jubon():
    """Kimono corto cruzado, con obi negro anudado y cordón de oro; el zorro, en la espalda."""
    def f(D, C, cx):
        D.pano(C, TINTA * 1.4, 0, 6, 2, contra=1.4); pt.cruzado(D, C, cx, NIEVE, BERMEJO, 88, 600); D.llama_(cx + 330, 520, 230, C); D.llama_(cx - 316, 480, 180, C); D.llama_(cx + 190, 400, 110, C)
        F = pt.faja(D, C, cx, 610, 850, TINTA * 1.5, 1, 26); [D.trazo([(cx - 480, y), (cx, y + 8), (cx + 480, y)], w, 6, F, c, k) for y, w, c, k in ((636, 5, ORO, 'oro'), (824, 5, ORO, 'oro'), (722, 13, BERMEJO * 1.2, 'tela'), (742, 5, ORO, 'oro'))]
        for x in range(-420, 430, 120): abs(x) > 60 and D.trazo([(cx + x + 30 * np.cos(a), 684 + 14 * np.sin(a)) for a in np.linspace(np.pi, 2 * np.pi, 12)], 3, 3, F, ORO * .9)
        D.emblema(cx, 728, 60, C); D.llama_(cx - 380, 960, 100, C); D.llama_(cx + 380, 960, 100, C)
    def b(D, C, cx):
        D.pano(C, NIEVE, 0, 6, 2, contra=.92); [D.llama_(cx + x, 600, h, C) for x, h in ((-400, 190), (-290, 250), (-170, 170), (170, 170), (290, 250), (400, 190), (-60, 120), (60, 120))]; D.emblema(cx, 250, 130, C); F = pt.faja(D, C, cx, 600, 850, TINTA * 1.5, 1, 24); [D.trazo([(cx - 480, y), (cx, y + 8), (cx + 480, y)], 5, 6, F) for y in (626, 824)]
        for s in (1, -1): q = D.poli([(cx + s * 10, 690), (cx + s * 170, 610), (cx + s * 250, 700), (cx + s * 190, 800), (cx + s * 10, 760)]) * C; D.pano(q, BERMEJO, 36, 20, 14); D.h += np.where(q > .5, 5 * np.sin((D.F - 725) / (.06 * np.abs(D.C - cx) + 5)), 0); D.ribete(q, 7, 5)
        q = D.poli(espejar([(0, 680), (40, 686), (46, 770), (0, 778)], cx)); D.pano(q, BERMEJO * .8, 52, 12, 9); D.ribete(q, 6, 4)
    return pt.jubon(Sombra, f, b)


TODAS = {**B.TODAS, 'jubon': jubon, 'daga': daga, 'capucha': capucha}


def cola(T, n, P, r, BL, RO, grupo=''):
    """Cola de zorro: blanca y mullida, con la punta encendida."""
    Q = vo.curva3(P, 40); u = np.linspace(0, 1, 40); a = r * np.interp(u, [0, .10, .30, .60, .80, .93, 1], [.22, .45, .80, 1.0, .80, .38, .02]); c = 29; vo._anade(T, n, vo.cordon(Q[:c], a[:c]), (14, 11), (161, 49), BL, grupo); vo._anade(T, n + 'p', vo.cordon(Q[c - 2:], a[c - 2:] * np.interp(np.arange(40 - c + 2), [0, 2, 4], [1.02, 1.06, 1.0])), (10, 11), (81, 49), RO, grupo)


def rampas(T):
    T.ORO_R = [(0, '#1f1002'), (.3, '#6a420a'), (.58, '#b98018'), (.8, '#e8b645'), (.94, '#fde298'), (1, '#fff8dc')]
    T.ACERO_R = [(0, '#070709'), (.35, '#141419'), (.62, '#27272f'), (.84, '#4a4a56'), (1, '#8d8d9c')]
    T.CUERO_R = [(0, '#050404'), (.35, '#141011'), (.65, '#2b2224'), (.88, '#4f4144'), (1, '#8a777b')]
    T.GEMA_R = [(0, '#3a0800'), (.5, '#c43206'), (.85, '#ff8a3a'), (1, '#ffe9c8')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'jubon':                        # cinco colas en abanico desde los riñones
            BL, RO = vo.zonas(T, 'jubon', 2); vo.pinta(T, BL, 'piel', NIEVE * 1.35, .6); vo.pinta(T, RO, 'piel', BERMEJO * 1.7, .6)
            for i, (a, l) in enumerate(((-66, .50), (-34, .60), (0, .66), (34, .60), (66, .50))): x = np.sin(np.radians(a)); z = np.cos(np.radians(a)); b = np.array([x * .040, .120, 1.055]); cola(T, f'cola{i}', [b, b + (x * .10, .13, -.02), b + (x * l * .62, .24, .06 + z * .14), b + (x * l * .95, .24, .16 + z * .30), b + (x * l * .86, .20, .22 + z * .46)], .058, BL, RO)
        if cual == 'hombrera':                     # soga sagrada con cascabeles y borlas
            SO, OR_, RO = vo.zonas(T, 'hombrera_asesino', 3); vo.pinta(T, SO, 'cuerda', NIEVE * 1.1); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, RO, 'pluma', BERMEJO * 1.5); a = np.linspace(-150, 150, 11); P = [np.array([.082 + .070 * np.cos(q), .080 * np.sin(q), .058 - .020 * np.cos(q)]) for q in np.radians(a)]; vo.tubo(T, 'soga', P, [.007, .013, .0165, .0175, .0165, .013, .007], SO, '', 9, 30)
            for i, q in enumerate(np.radians((-62, 0, 62))): c = np.array([.082 + .086 * np.cos(q), .094 * np.sin(q), .040 - .020 * np.cos(q)]); formas.esfera(T, f'cascabel{i}', c + (0, 0, -.018), .0145, OR_, '', (9, 13)); vo.aro(T, f'junta{i}', c + (0, 0, -.018), .0148, .0018, OR_, '', 'z', 17, 5); vo.tubo(T, f'borla{i}', [c + (0, 0, -.030), c + (.003 * np.cos(q), 0, -.042), c + (.008 * np.cos(q), .008 * np.sin(q), -.100)], [.004, .0085, .0105], RO, '', 9, 7)
    T.antes = antes


def _zorro(k):
    """Orejas de zorro sobre un cordón y la máscara ladeada."""
    k = vo.caras(k); T, M = k.T, k.M; T.unidad = .0003; T.colocar('z', 8, 8, 1.7, (60, 0, 640, 740)); BL, RO, OR_, CO, NE = vo.zonas(T, (1010, 8, 1030, 1240), 5); vo.pinta(T, BL, 'piel', NIEVE * 1.3, .6); vo.pinta(T, RO, 'piel', BERMEJO * 1.5, .5); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, CO, 'trenza', BERMEJO * 1.5); vo.pinta(T, NE, 'laca', TINTA)
    P = [vo.en_cabeza(t, 1.950 + .006 * np.cos(np.radians(t)), .009) for t in np.linspace(0, 360, 41)]; vo._anade(T, 'cordon', vo.cordon(P, .0052), (37, 8), (201, 33), CO, '')
    for s in (1, -1):
        p = vo.en_cabeza(s * 52, 1.958, -.012); d = np.array([s * .34, .06, 1.]); l = np.array([1., 0, -s * .34]); vo.hoja(T, f'oreja{s}', [p + (0, 0, -.010), p + d * .045, p + d * .085, p + d * .118], [.036, .036, .022, .001], [.014, .011, .007, .001], BL, l, '', 12, 12, .10, 1.2); vo.hoja(T, f'dentro{s}', [p + d * .010 + (0, -.0125, 0), p + d * .045 + (0, -.0105, 0), p + d * .096 + (0, -.0055, 0)], [.021, .0215, .001], [.004, .0035, .001], RO, l, '', 9, 10, .10, 1.2)
        q = vo.en_cabeza(s * 96, 1.945, .012); formas.esfera(T, f'cascabel{s}', q + (0, 0, -.010), .0115, OR_, '', (9, 13)); [vo.tubo(T, f'cinta{s}{j}', [q, q + (s * .010, .006 * j, -.07), q + (s * .004, .010 * j, -.150 - .03 * j)], [.0030, .0034, .0024], CO, '', 6, 9) for j in (0, 1)]
    c0 = vo.en_cabeza(64, 1.925, .030); n = np.array([.80, -.60, .10]); n /= np.linalg.norm(n); X = np.cross([0, 0, 1.], n); X /= np.linalg.norm(X); Z = np.cross(n, X); g = np.radians(16); X, Z = X * np.cos(g) + Z * np.sin(g), Z * np.cos(g) - X * np.sin(g); e = T.unidad * .82
    def cara(c, f, h): x, z = (c - 350) * e, (380 - f) * e; return c0 + X * x[..., None] + Z * z[..., None] + n * ((np.asarray(h) - 40) * e - 2.6 * x * x - 1.0 * z * z)[..., None]
    T.mapas['z'] = cara; k.cara('z', 'z', M['z'], 3600, canto=10); m = M['z']; T.anadir('reves', lambda p: T.lamina('z', m, k.H['z'] * 0 + 6, lambda c, f: ((NE[0] + 4 + c / 700 * (NE[2] - 8)) / T.TAM, 1 - (NE[1] + 4 + f / 760 * (NE[3] - 8)) / T.TAM), p, True), 500); T.piezas[-1]['grupo'] = ''; vo.a_la_cabeza(k, 'Tiara_Asesino' + SUF, .04, 3.0)


FORMAS = {'capucha': _zorro}
