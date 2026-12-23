"""Faldas, calzado, cintos y sombreros de la aldea (ver prendas_aldea.py)."""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch

from prendas_aldea import *  # noqa: F401,F403
from prendas_aldea import cuadros
from costura import _tr as _tr_

GR = 5.0                                           # faldas: píxeles por grado (1800 columnas, la 900 es el centro de delante)
CUE = np.array([.30, .165, .085])


def ang(c): return (c - 900) * 1.011 / GR       # se pisa un poco en la costura de detrás


# ---------------------------------------------------------------------------- faldas (las mueve el estudio: van todas en un hueso)
def _falda(k, nombre, capas, ao=.06):
    """capas: (letra, dibujo, máscara, tela, largo de la tela, sep, sitio, triángulos, canto)."""
    for l, d, m, p, sep, at, tr, ca in capas: k.capa(l, d, m > .5, lambda c, f, h, p=p, sep=sep, al=d.AL: p(ang(c) / 360., f / al, h + sep), *at, (0, 0, 1800, d.AL), tr, ca)
    k.abrir(); B = N['falda']; k.cocer(nombre, exportar_torso(), malla_cuerpo(cuerpo(B), .10, 1.3, C0, 40), ao=ao)


def _bajo(D, m, y1, onda=0): return m * D.poli([(-9, -9), (1809, -9), (1809, y1)] + [(x, y1 + onda * np.sin(x / 1800 * 2 * np.pi * 9)) for x in np.linspace(1800, 0, 90)] + [(-9, y1)])


def faldon_tunica(k):
    """Lo que cuelga de la túnica del campesino, por medio muslo y con aberturas a los lados."""
    p = tela_falda(.40, .20, 16, 1.18, 41); D = Tela(1800, 760, 301); m = np.ones((760, 1800)); m = m * (1 - sum(D.poli([(900 + q * 450 - 10, 300), (900 + q * 450 + 10, 300), (900 + q * 450 + 46, 770), (900 + q * 450 - 46, 770)]) for q in (1, -1))) * (D.F < 750); D.tejido(m, CRUDO, 'lino', 0, 3, 1); d = suave(70, 66, 750 - D.F) * m; D._capa(d * (D.F > 0), ROJO * D.hebra('lana')[0][..., None], tela=1.0); [D.raya([(x + a * 9, 704 + a * 9 * b), (x - a * 9, 704 - a * 9 * b)], 1.9, CRUDO * 1.25, 2) for x in range(16, 1800, 34) for a in (1,) for b in (1, -1)]; [D.hilvan(m, w, 13, 8, CRUDO * 1.2, 1.0 * (D.F > 400)) for w in (10, 62)]
    D.remiendo(1130, 420, 180, 160, 6, np.array([.36, .28, .20]), 'lana', CRUDO * 1.2); _falda(k, 'Falda_Aldea_Tunica', [('s', D, m, p, 0, (8, 8, 1.12), 6000, 3)])


def faldon_sayo(k):
    """Falda del sayo del herbolario, por la pantorrilla y abierta delante, con cenefa de hojas."""
    p = tela_falda(.70, .19, 16, 1.20, 42); co = np.array([.155, .215, .105]); D = Tela(1800, 1180, 303); m = np.ones((1180, 1800)); m = m * (1 - D.poli([(890, 240), (910, 240), (1010, 1190), (790, 1190)])) * (D.F < 1170); D.tejido(m, co, 'lana', 0, 3, 1); D.dobladillo(m, 20, NOGAL * 1.7, 1.0 * (D.F > 230), 4); I = 1.0 * (dentro(m) > 34)
    for i, x in enumerate(range(50, 1800, 100)): D.rama(x, 1130, -90 + (18 if i % 2 else -18), 200, -30 if i % 2 else 30, 5, (.42, .46, .20), I, (.82, .66, .30) if i % 2 else (.62, .30, .42), 5)
    D.raya([(0, 900), (1800, 900)], 4, OCRE * 1.2, 3, m); D.raya([(0, 916), (1800, 916)], 2, HILO, 2, m); _falda(k, 'Falda_Aldea_Sayo', [('s', D, m, p, 0, (8, 8, 1.12), 7000, 3)])


def falda_aldeana(k):
    """Falda larga de lana azul con cintas en el bajo, enagua que asoma y delantal de lino bordado."""
    p = tela_falda(.92, .24, 20, 1.26, 43); co = np.array([.085, .125, .215]); D = Tela(1800, 1400, 305); m = 1.0 * (D.F < 1330); D.tejido(m, co, 'lana', 0, 3, 1); ri = np.array([.66, .47, .18])
    D.banda_tela([(-20, 1190), (1820, 1190)], 46, np.array([.40, .08, .09]), 'lana', 4, m); [D.raya([(0, y), (1800, y)], 4, ri, 3, m) for y in (1160, 1220, 1276)]; [D.flor(x, 1190, 15, LINO * 1.05, ri * 1.2, 5, m) for x in range(30, 1800, 60)]; D.dobladillo(m, 14, None, 1.0 * (D.F > 1200))
    E = Tela(1800, 1400, 306); n = 1.0 * (E.F > 1240) * (E.F < 1375 + 14 * np.abs(np.sin(E.C / 1800 * np.pi * 45))); E.tejido(n, LINO * 1.1, 'lino', 0, 3, 1); E.hilvan(n, 14, 13, 8, LINO * .6, 1.0 * (E.F > 1300))
    A = Tela(1800, 1400, 307); a = A.poli(espejar([(0, 8), (150, 8), (190, 60)] + bez((190, 60), (250, 420), (292, 760), (300, 1010)) + bez((300, 1010), (290, 1090), (210, 1110), (0, 1116)), 900)); A.tejido(a, LINO * 1.05, 'lino', 0, 5, 3); A.dobladillo(a, 22, None, 1.0 * (A.F > 20), 4, np.array([.40, .08, .09])); I = 1.0 * (dentro(a) > 40)
    for q in (1, -1): A.rama(900 + q * 16, 1060, -90 + q * 84, 300, -q * 100, 6, (.22, .36, .16), I, (.70, .16, .14), 8); A.rama(900 + q * 10, 990, -90 + q * 50, 220, q * 40, 5, (.22, .36, .16), I, (.20, .28, .55), 5); A.rama(900 + q * 262, 960, -90 - q * 2, 420, -q * 8, 4, (.22, .36, .16), I, (.70, .16, .14), 8)
    A.flor(900, 1000, 40, (.70, .16, .14), ri * 1.3, 6, I); A.raya([(700, 1088), (1100, 1088)], 2, (.40, .08, .09), 2, a)
    s = lambda p, sep, al: (lambda c, f, h: p(ang(c) / 360., f / al, h + sep)); q = Pano(p.F, fino=2.2)
    k.capa('s', D, m > .5, s(p, 0, 1400), 8, 8, 1.06, (0, 0, 1800, 1340), 7000, 3); k.capa('a', A, a > .5, s(q, .017, 1400), 8, 1440, .53, (590, 0, 1210, 1130), 3200, 5); k.capa('e', E, n > .5, s(p, -.008, 1400), 380, 1440, .9, (0, 1235, 1800, 1400), 1600, 2)
    k.abrir(); k.cocer('Falda_Aldea_Larga', exportar_torso(), malla_cuerpo(cuerpo(N['falda']), .10, 1.3, C0, 40), ao=.06)


def _paneles(k, nombre, D, m, hol=.020, fino=2.0, tris=5200, canto=9, largo=.46, vuelo=.24, semilla=44, resto=(), rig=4.0, at=(8, 8, 1.12)):
    p = Pano(tela_falda(largo, vuelo, 6, 1.05, semilla, rigidez=rig).F, fino=fino); _falda(k, nombre, [('s', D, m, p, hol - .012, at, tris, canto), *resto])


def mandil_forja(k):
    """Falda del mandil del herrero: cuero hasta la rodilla, abierto por detrás, con parche y herramientas marcadas."""
    D = Tela(1800, 960, 309); m = D.poli(espejar([(0, 6), (520, 6), (560, 200), (600, 700), (560, 860), (380, 930), (0, 950)], 900)) * 1.0; D.piel(m, CUE, 0, 10, 8, 18, .7); D.costura([(900, 300), (900, 940)], 8, HILO * .8)
    for q in (1, -1): b = D.poli([(900 + q * 130, 250), (900 + q * 330, 230), (900 + q * 340, 440), (900 + q * 310, 480), (900 + q * 160, 490), (900 + q * 132, 450)]); D.piel(b, CUE * 1.15, 9, 9, 7, 12, .6); [D.boton(900 + q * x, y, 8, HIERRO * 1.4) for x, y in ((146, 266), (314, 250))]
    D.remiendo(700, 700, 200, 190, 5, CUE * .8, 'cuero')
    for x, y, r in ((840, 620, 44), (1010, 760, 34), (1150, 620, 30), (780, 840, 40), (930, 420, 24), (1240, 800, 30)): D.col *= (1 - .55 * suave(r, r * .3, np.hypot(D.C - x, (D.F - y) * 1.2) + 5 * ruido(D.g, (960, 1800), 12)) * m)[..., None]
    _paneles(k, 'Falda_Aldea_Mandil', D, m, .024, largo=.56, vuelo=.20)


def delantal(k):
    """Delantal de lino del tabernero, con bolsillo, manchas y una franja azul; detrás se ata con un lazo."""
    p = tela_falda(.60, .17, 14, 1.16, 45); D = Tela(1800, 1020, 311); m = D.poli(espejar([(0, 6), (430, 6), (470, 200), (500, 960), (0, 1006)], 900)); D.tejido(m, LINO * 1.08, 'lino', 0, 4, 2); az = np.array([.12, .19, .34]); [D.raya([(380, y), (1420, y)], w, az, .8, 1.0 * (dentro(m) > 4)) for y, w in ((860, 9), (888, 4), (904, 4))]; D.dobladillo(m, 16, None, None, 3.5, LINO * .6)
    b = D.poli([(760, 300), (1040, 300), (1034, 520), (900, 544), (766, 520)]); D.tejido(b, LINO * 1.0, 'lino', 6, 5, 3); D.dobladillo(b, 14, None, None, 3, LINO * .6); [D.raya([(766, y), (1034, y)], w, az, .8, 1.0 * (dentro(b) > 4)) for y, w in ((330, 5), (346, 3))]
    for x, y, r in ((1120, 620, 70), (700, 720, 54), (840, 660, 36), (1200, 760, 40)): z = suave(r, r * .7, np.hypot(D.C - x, D.F - y) + 8 * ruido(D.g, (1020, 1800), 20)); D.col *= 1 - (z * m)[..., None] * np.array([.10, .20, .30])
    c = D.poli([(-9, 6), (330, 6), (330, 46), (-9, 46)]) + D.poli([(1470, 6), (1809, 6), (1809, 46), (1470, 46)]); D.tejido(c, LINO * 1.0, 'lino', 0, 4, 2); m = np.maximum(m, D.poli([(-9, 6), (1809, 6), (1809, 46), (-9, 46)])); D.tejido(1.0 * (D.F < 46) * (D.F > 6) * (np.abs(D.C - 900) < 480), LINO, 'lino', 6, 4, 2)
    for q in (0, 1800):
        for e in (1, -1): D.cordon_(bez((q, 30), (q + e * 60, -10), (q + e * 110, 60), (q + e * 6, 40), 20), 10, LINO, 7); D.banda_tela(bez((q, 34), (q + e * 20, 120), (q + e * 50, 220), (q + e * 36, 330), 20), 26, LINO, 'lino', 5)
    m = D.al & (dentro(D.al) > .5); _falda(k, 'Falda_Aldea_Delantal', [('s', D, m, p, .010, (8, 8, 1.12), 5200, 3)])


def faldon_jubon(k):
    """Mercader: faldillas de terciopelo burdeos plisadas, con galón dorado."""
    p = tela_falda(.34, .30, 24, 1.30, 46, rigidez=1.6); co = np.array([.26, .035, .050]); D = Tela(1800, 660, 313); m = 1.0 * (D.F < 650) * (np.abs(D.C - 900) > 10); D.trama = lambda du, dv, r, a: suave(.05, -.02, r - (.46 + .20 * np.cos(4 * a) + .10 * np.cos(8 * a))) * suave(.10, .16, r); D.pano(m, co, 0, 3, 1, damasco=62, contra=1.5); D.trazo([(0, 590), (1800, 590)], 10, 7, m, LATON, 'oro'); D.trazo([(0, 562), (1800, 562)], 3.5, 4, m, LATON, 'oro'); [D.trazo(bez((x, 556), (x + 6, 520), (x + 34, 520), (x + 40, 556), 12), 3, 4, m, LATON, 'oro') for x in range(0, 1800, 50)]
    for q in (1, -1): D.trazo([(900 + q * 20, 0), (900 + q * 20, 590)], 6, 6, m, LATON, 'oro')
    _falda(k, 'Falda_Aldea_Jubon', [('s', D, m, p, 0, (8, 8, 1.12), 7000, 4)])


def faldon_zamarra(k):
    """Borde de la zamarra del leñador: cuero con el borrego asomando por abajo y por delante."""
    D = Tela(1800, 560, 315); co = np.array([.34, .19, .10]); m = 1.0 * (D.F < 540 + 5 * np.sin(D.C / 40)) * (np.abs(D.C - 900) > 60 + .10 * D.F); d = np.minimum(np.abs(D.C - 900) - 60 - .10 * D.F, 540 - D.F); D.piel(m, co, 0, 10, 8, 0, .5, 'ante'); D.rizo(m * (d < 62), (.66, .57, .43), 5, 16, 11); D.hilvan(m * (d > 62), 12, 16, 10, HILO); [D.costura([(x, 0), (x, 470)], 9, HILO) for x in (450, 1350, 1796)]; _paneles(k, 'Falda_Aldea_Zamarra', D, m, .026, 2.5, 5600, 16, .30, .26, 47)


def faldon_coleto(k):
    """Haldetas de cuero del cazador, en tiras que se pisan."""
    D = Tela(1800, 620, 317); co = np.array([.30, .17, .085]); M_ = np.zeros((620, 1800))
    for j, (n, y1, q) in enumerate(((9, 600, .86), (9, 450, 1.12))):
        for i in range(n + 1):
            x = 1800 * (i + (.5 if j == 0 else 0)) / n; w = 116 if j == 0 else 92; m = D.poli([(x - w * .8, 0), (x + w * .8, 0), (x + w, y1 * .6), (x + w * .8, y1 - 40), (x, y1), (x - w * .8, y1 - 40), (x - w, y1 * .6)]); D.piel(m, co * q * (.92 + .16 * D.g.random()), 12 * j, 9, 7, 13, .6); D.costura([(x, 60), (x, y1 - 70)], 6, HILO * .8, 3); D.boton(x, y1 - 44, 8); M_ = np.maximum(M_, m)
    _paneles(k, 'Falda_Aldea_Coleto', D, M_, .024, 3, 5200, 9, .33, .26, 48)


# ---------------------------------------------------------------------------- calzado
PI = cuerpo(VIEJO['pierna'], liso_=1.0)
A_PIE, K_PIE = reposo([.9992, .04, 0], [-.04, .9984, .04], [.0016, -.04, .9992], [.117, .6031, 0]), reposo([.9992, .04, 0], [-.04, .9992, 0], [0, 0, 1], [.1378, .0817, -.0209])
X0, S0 = .1392, -.004


def tela_cana(top, hol, B=1.2, A=1.05, rigidez=.5, semilla=51, nv=100, hol0=.006):
    """Caña o media: de la rodilla (o top) al tobillo, con las arrugas del empeine."""
    f = lambda t, y: np.maximum(PI(t, np.clip(y, -.52, .06)), .040); P, TH, Y = tubo(lambda t, y: f(t, y) + np.interp(y, [-.515, -.48, -.40, top - .03, top], [.012, .010 + hol * .5, hol, hol, hol0 + .3 * hol]), top, -.515, nv, 110); s = np.zeros((nv, 1)); s[:3] = 1; s[-3:] = 1; y = Y[:, 0]; C, *_ = tubo(lambda t, y: f(t, y) + .003, top + .02, -.53, 70, 60); return Pano(simular(P, A, np.interp(y, [-.5, -.40, -.25, top], [B + .12, B + .08, 1 + (B - 1) * .5, 1 + (B - 1) * .4]), s, [solido(C)], pasos=42, rigidez=rigidez, gravedad=.25, meneo=.0022, bulto=4, semilla=semilla))


def _pie(k, col, estilo, at, ancho=1.0):
    """Zapato: empeine con su puntera, talón, suela gorda y el tobillo. estilo(D, m) pinta el empeine."""
    zz = np.array([-.10, -.06, 0, .04, .08, .12, .15, .180, .206]); an = np.array([.046, .048, .050, .053, .058, .060, .056, .043, .003]) * ancho; al = np.array([.112, .124, .128, .100, .072, .056, .046, .034, .003]); fan, fal = Pch(zz, an), Pch(zz, al)
    D = Tela(480, 700, 331); m = np.ones((700, 480)); D.piel(m, col, 0, 1, 0, 0, 0); estilo(D, m); g = D.h * 1.0
    def pie(c, f, h):
        t = np.clip((c - 240) / 232., -1.02, 1.02) * np.pi / 2; z = .008 + (f - 6) * (.198 / 690); w, a = fan(z), fal(z); q = .72; sx, cx_ = np.sign(np.sin(t)) * np.abs(np.sin(t))**q, np.abs(np.cos(t))**q; n = h * suave(.206, .188, z); return np.stack([X0 + (w + n) * sx - .004 * suave(.05, .20, z), -(z + n * .25), S0 + (a - S0 + n) * cx_], -1)
    k.capa('e', D, m > .5, pie, *at, (0, 0, 480, 700), 3400, 8, '_pie'); E = Tela(480, 320, 332); n = 1.0 * (E.F > 8) * (E.F < 318); E.piel(n, col, 0, 4, 3, 10, .5); q = E.poli(espejar([(0, 60), (60, 70), (90, 316), (0, 316)], 240)); E.piel(q, col * .8, 5, 6, 5, 9, .5)
    def talon(c, f, h): t = np.pi + (c - 240) / 236 * 2.35; y = S0 + (316 - f) * .00048; r = .054 * ancho + .006 * suave(.05, 0, y) + h; return np.stack([X0 + r * np.sin(t) * 1.02, -(-.022 + r * 1.22 * np.cos(t)), y], -1)
    k.capa('t', E, n > .5, talon, at[0], at[1] + int(705 * at[2]), at[2], (0, 0, 480, 320), 1500, 7, '_pie'); return fan, g


def _suelas(k, fan, R, tob=None):
    """Suela de cuero de canto visto y, si hace falta, la media en el tobillo."""
    z = lambda U: -.090 + .3005 * U; w_ = lambda zz: np.where(zz < 0, .058 * np.sqrt(np.clip(1 - (np.minimum(zz, 0) / -.0915)**2, 0, 1)), fan(np.clip(zz, 0, .206)) + .007)
    def suela(U, V):
        zz = z(U); w = w_(zz) * np.sqrt(np.clip((.2105 - zz) / .010, 0, 1)); a = V * 2 * np.pi; sx = np.clip(1.25 * np.cos(a), -1, 1); sy = np.clip(1.6 * np.sin(a), -1, 1); return np.stack([X0 + sx * w - .004 * suave(.05, .20, zz), -zz, S0 + .002 + sy * .0085], -1)
    k.tira('suela', suela, (31, 13), (121, 49), R, '_pie')
    if tob: k.tira('tobillo', lambda U, V: polar(360 * U, .034 + .024 * V**.6, .178 - .108 * V, (X0, -.016)), (29, 4), (161, 41), tob, '_pie')


def _calzado(k, nombre, capas, col, estilo, at_pie, suela, tobillo=None, ancho=1.0, extra=None, pon_suela=None):
    """capas: (letra, dibujo, máscara, tela o función, filas, sitio, triángulos, canto) en la caña."""
    for l, d, m, p, al, at, tr, ca in capas:
        g = (lambda c, f, h, p=p, al=al: p(vu(c), f / al, h)); k.capa(l, d, m > .5, g, *at, (0, 0, 1100, al), tr, ca)
    fan, _ = _pie(k, col, estilo, at_pie, ancho); k.abrir(); S = k.rect(suela, lambda d, m: d.piel(m, NOGAL * 1.1, 0, 1, 0, 0, 0)); Tb = k.rect(tobillo[0], tobillo[1]) if tobillo else None; (pon_suela or _suelas)(k, fan, S, Tb); extra and extra(k, S)
    # la caña está en ejes de la pierna; el pie, en los del mundo
    T = k.T; A, K = A_PIE, K_PIE; antes = T.antes
    def gira():
        antes()
        for p in T.piezas:
            if p.get('grupo') != '_pie':
                for q in ('lo', 'hi'): v = p[q]; p[q] = (v[0] @ A[:3, :3].T + A[:3, 3], v[1], v[2])
    T.antes = gira; a, b = malla_cuerpo(PI, -.52, .1); k.cocer(nombre, {**par('Shin', A, '', np.linalg.inv(A)), **par('Ankle', K, '_pie', np.linalg.inv(K))}, (a @ A[:3, :3].T + A[:3, 3], b), REFV, ao=.04)


def _empeine(D, m, col, boca=250, cordones=0, hebilla=False, puntera=True):
    """Dibujo del zapato: costuras, puntera y lengüeta con cordones o hebilla."""
    if puntera: q = D.poli(espejar([(0, 500), (120, 470), (240, 420), (240, 710), (0, 710)], 240)); D.piel(q, np.asarray(col) * .82, 4, 7, 5, 9, .5)
    for s in (1, -1): D.costura(bez((240 + s * 60, 60), (240 + s * 90, 220), (240 + s * 150, 330), (240 + s * 236, 360), 24), 6, HILO * .8, 4)
    if cordones: D.lazada(240, 90, 90 + 62 * cordones, 40, cordones, HILO * .7, 5, False); D.costura([(240 - 56, 60), (240 - 56, 100 + 62 * cordones)], 5, HILO * .7, 3, False); D.costura([(240 + 56, 60), (240 + 56, 100 + 62 * cordones)], 5, HILO * .7, 3, False)
    if hebilla: D.correa_([(-9, 200), (489, 200)], 54, np.asarray(col) * .85, .5, m, 6)
    D.dobladillo(1.0 * (np.abs(D.C - 240) < 236), 9, np.asarray(col) * .6, None, 3, HILO * .6)


def zapato_media(k, nombre='Bota_Aldea_Zapato', media=np.array([.62, .57, .47]), liga=ROJO, col=CUE, hebilla=True, clase='punto'):
    """Zapato bajo de hebilla con media de punto y liga."""
    p = tela_cana(.030, .004, 1.10, 1.02, .3, 52); D = Tela(1100, 1000, 333); m = np.ones((1000, 1100)); D.tejido(m, media, clase, 0, 1, 0); D.banda_tela([(-20, 130), (1120, 130)], 40, liga, 'lana', 7); D.boton(280, 130, 13); [D.banda_tela([(825 + e * 10, 130), (825 + e * 34, 250)], 24, liga, 'lana', 9) for e in (1, -1)]
    _calzado(k, nombre, [('m', D, m, p, 1000, (8, 8, 1.3), 4200, 3)], col, lambda d, q: _empeine(d, q, col, hebilla=hebilla, cordones=0 if hebilla else 3), (1460, 8, 1.2), (1460, 1300, 560, 120), ((1460, 1450, 560, 200), lambda d, m: d.tejido(m, media, clase, 0, 1, 0)))


def zapato_azul(k): zapato_media(k, 'Bota_Aldea_Medias', LINO * .95, np.array([.12, .17, .32]), CUE * .85, False)


def vendas(k):
    """Campesino: vendas de lino cruzadas con cordel sobre la pierna y abarca de cuero."""
    base = tela_cana(.030, .008, 1.10, 1.03, .4, 53); D = Tela(1100, 1000, 335); m = np.ones((1000, 1100)); co = np.array([.52, .45, .34]); D.tejido(m, co, 'lino', 0, 1, 0)
    for i in range(13)[::-1]:                      # cada vuelta monta sobre la de abajo
        y = 40 + i * 78; q = D.poli([(-9, y - 40), (1109, y + 38), (1109, y + 138), (-9, y + 60)]); D.tejido(q, co * (.86 + .26 * D.g.random()), 'lino', 6 + 9 * suave(y - 40, y + 130, D.F - D.C * .071), 7, 5, .15); D.hilvan(q, 7, 17, 7, co * .6, 1.0 * (D.F > y + .071 * D.C + 20)) if i % 3 == 0 else None
    for s in (1, -1):
        for j in range(4): D.cordon_([(550 + s * (x - 550), 90 + 230 * j + 230 * np.abs(x - 550) / 550) for x in np.linspace(550, 1110, 12)], 6, NOGAL * 2.2, 8); D.cordon_([(550 + s * (x - 550), 320 + 230 * j - 230 * np.abs(x - 550) / 550) for x in np.linspace(550, 1110, 12)], 6, NOGAL * 2.2, 8)
    _calzado(k, 'Bota_Aldea_Vendas', [('m', D, m, base, 1000, (8, 8, 1.3), 4600, 4)], CUE * .9, lambda d, q: _empeine(d, q, CUE * .9, cordones=3), (1460, 8, 1.2), (1460, 1300, 560, 120), ((1460, 1450, 560, 200), lambda d, m: d.tejido(m, co, 'lino', 0, 1, 0)))


def _bota(k, nombre, col, top, dibuja, estilo, hol=.012, vuelta=None, media=None, B=1.16, rig=2.2, borrego=False):
    """Bota de caña: cuero que arruga en el tobillo. vuelta: color de la vuelta de arriba."""
    p = tela_cana(top, hol, B, 1.02, rig, 54); D = Tela(1100, 900, 337); m = np.ones((900, 1100)); D.piel(m, col, 0, 1, 0, 0, 0); dibuja(D, m); C_ = [('m', D, m, p, 900, (8, 8, 1.3), 4200, 7)]
    if vuelta is not None:
        q = lambda u, v, h: polar(np.asarray(u) * 360, PI(np.asarray(u) * 360, np.clip(top - .085 * np.asarray(v), -.5, .05)) + hol + .009 + .012 * np.sin(np.pi * np.clip(np.asarray(v) * .8 + .1, 0, 1)) + .010 * np.asarray(v) + .003 * np.sin(rad(np.asarray(u) * 360 * 5)) * v + h, top + .006 - .090 * np.asarray(v)); E = Tela(1100, 260, 338); n = 1.0 * (E.F < 236 + 14 * np.cos(E.C / 1100 * 4 * np.pi)); (E.rizo(n, (.66, .57, .43), 0, 16, 11) if borrego else (E.piel(n, vuelta, 0, 9, 7, 13, .6), E.dobladillo(n, 10, np.asarray(vuelta) * .6, 1.0 * (E.F > 60)))); C_.append(('v', E, n, q, 260, (8, 1190, 1.3), 1800, 10))
    if media is not None:
        q, *_ = tubo(lambda t, y: np.maximum(PI(t, np.clip(y, -.5, .06)), .04) + .0055, .050, top - .05, 30, 90); F_ = Tela(1100, 400, 339); o = np.ones((400, 1100)); F_.tejido(o, media, 'punto', 0, 1, 0); C_.append(('d', F_, o, Pano(q), 400, (8, 1540, 1.2), 1400, 2))
    _calzado(k, nombre, C_, col, estilo, (1460, 8, 1.2), (1460, 1300, 560, 120), ((1460, 1450, 560, 200), lambda d, m: d.piel(m, col, 0, 1, 0, 0, 0)))


def bota_vuelta(k):
    co = np.array([.21, .115, .06])
    def f(D, m): [D.costura([(x, 0), (x, 900)], 7, HILO * .8) for x in (275, 825)]; [D.correa_([(-20, y), (1120, y)], 40, co * .75, .75, None, 7) for y in (560,)]
    _bota(k, 'Bota_Aldea_Vuelta', co, -.080, f, lambda d, q: _empeine(d, q, co, hebilla=True), .014, np.array([.42, .26, .14]), np.array([.20, .19, .20]))


def bota_cordones(k):
    co = np.array([.27, .15, .075])
    def f(D, m): D.costura([(825, 0), (825, 900)], 7, HILO * .8); D.piel(D.poli([(490, -9), (610, -9), (610, 909), (490, 909)]), co * .7, -5, 5, 3, 0, 0); D.lazada(550, 60, 860, 46, 9, HILO * .6, 6, False); D.dobladillo(m, 16, co * .6, 1.0 * (D.F < 40)); D.piel(D.poli([(-9, 540), (150, 540), (190, 900), (-9, 900)]) + D.poli([(950, 540), (1109, 540), (1109, 900), (910, 900)]), co * .8, 6, 8, 6, 11, .5)
    _bota(k, 'Bota_Aldea_Cordones', co, -.050, f, lambda d, q: _empeine(d, q, co, cordones=4), .010, None, np.array([.24, .21, .15]))


def bota_borrego(k):
    co = np.array([.30, .175, .095])
    def f(D, m):
        [D.costura([(x, 0), (x, 900)], 8, HILO) for x in (275, 825)]
        for s in (1, -1):
            for j in range(3): D.correa_([(550 + s * (x - 550), 330 + 150 * j + 120 * np.abs(x - 550) / 550) for x in np.linspace(540, 1110, 10)], 26, NOGAL * 1.2, None, None, 7)
    _bota(k, 'Bota_Aldea_Borrego', co, -.075, f, lambda d, q: _empeine(d, q, co, cordones=2), .018, co, np.array([.22, .19, .15]), 1.2, 1.6, True)


def bota_mercader(k):
    co = np.array([.085, .055, .045])
    def f(D, m): D.costura([(825, 0), (825, 900)], 7, HILO * .7); [D.trazo(bez((275 + s * 10, 860), (275 + s * 130, 700), (275 + s * 40, 460), (275 + s * 120, 330), 24), 3.4, 3, None, LATON, 'oro') for s in (1, -1)]; [D.boton(825, y, 10) for y in range(300, 860, 80)]
    _bota(k, 'Bota_Aldea_Mercader', co, -.060, f, lambda d, q: _empeine(d, q, co, hebilla=True), .010, np.array([.40, .24, .12]), np.array([.13, .10, .11]), 1.12)


# ---------------------------------------------------------------------------- cintos
def _rc(th, y): return np.maximum(_tr_(th, 1.232) + .016, np.maximum(_tr_(th, 1.185), _tr_(th, 1.20)) + .008)


def _aro(k, D, m, ancho_px, y=1.224, sep=.012, at=(8, 8, 1.13), u=.0005, tris=4200, canto=7, cae=None):
    """Cinturón: el dibujo (1800 columnas, la 900 delante) rodea la cadera; fila central a la altura y."""
    c0 = D.AL / 2; k.capa('c', D, m > .5, lambda c, f, h: polar(ang(c), _rc(ang(c), y) + sep + .06 * np.maximum(y - .03 - (y - (f - c0) * u), 0) + h, y - (f - c0) * u - (cae(ang(c)) if cae else 0), C0), *at, (0, 0, 1800, D.AL), tris, canto)


def _en(a, y=1.224, sep=.012): """Punto de la cadera, hacia fuera y de lado."""; q = rad(a); n = np.array([np.sin(q), -np.cos(q), 0]); t = np.array([np.cos(q), np.sin(q), 0]); r = float(_rc(np.array([a]), y)[0]) + sep; return np.array([C0[0], -C0[1], 0]) + n * r + np.array([0, 0, y]), n, t


def _bulto(k, nombre, a, y, w, h, d, R, sep=.010, perfil=((0, .15), (.05, .55), (.14, .62), (.22, .60), (.40, .92), (.70, 1), (.90, .82), (1, .05)), lado=1.0, arr=0.0, fino=(17, 21)):
    """Bolsa en volumen colgada del cinto. perfil: (de arriba abajo, anchura)."""
    p, n, t = _en(a, y, sep); f = Pch(*zip(*perfil))
    def g(U, V):
        q = 2 * np.pi * V + np.pi; s, c = np.sin(q), np.cos(q); w_ = f(U); sq = lambda x: np.sign(x) * np.abs(x)**.8; r = 1 + arr * np.sin(q * 9) * np.interp(U, [0, .1, .3, .5], [1, 1, .4, 0]); dd = np.interp(U, [0, .15, .5, .8, 1], [.35, .55, 1, 1, .3]); return p + t * (w / 2 * w_ * sq(s) * r)[..., None] + n * (d / 2 + d / 2 * dd * sq(c) * r)[..., None] + np.array([0, 0, -1]) * (h * U)[..., None]
    k.tira(nombre, g, fino, (101, 121), R)


def _palo(k, nombre, P, a, R, lados=10, n=14): k.tira(nombre, cordon(np.array(P, float), a), (n, lados), (81, 41), R)


def _caja(k, nombre, c, ejes, medidas, R, redondo=5.0):
    """Bloque de cantos redondeados (cabeza de martillo, libro, frasco cuadrado)."""
    A = np.array(ejes, float); s = np.array(medidas) / 2
    def g(U, V):
        a, b = np.pi * (U - .5), 2 * np.pi * V; q = lambda x: np.sign(x) * np.abs(x)**(2 / redondo); X = np.stack([q(np.cos(a)) * q(np.cos(b)), q(np.cos(a)) * q(np.sin(b)), q(np.sin(a))], -1) * s; return np.asarray(c) + X @ A
    k.tira(nombre, g, (15, 25), (81, 121), R)


def _cierra(k, nombre): k.cocer(nombre, exportar_torso(), malla_cuerpo(lambda t, y: _rc(t, y), 1.12, 1.30, C0), ao=.04)


def _r_cuero(k, R, col): return k.rect(R, lambda d, m: (d.piel(m, col, 0, 1, 0, 0, 0), [d.costura([(0, y), (d.AN, y)], 6, HILO * .8, 3) for y in (d.AL * .25, d.AL * .75)]))
def _r_madera(k, R): return k.rect(R, lambda d, m: d.corteza(m, 0, 1, 0))
def _r_metal(k, R, col=HIERRO): return k.rect(R, lambda d, m: d.placa(m, 0, 1, 0, 'plata' if col is HIERRO else 'oro', np.asarray(col) * np.ones((d.AL, d.AN, 1)) * (1 + .10 * ruido(d.g, (d.AL, d.AN), 8))[..., None]))


def _cinto(D, col, ancho=88, hebilla=.5, metal=LATON, cosido=True):
    m = D.correa_([(-30, D.AL / 2), (1830, D.AL / 2)], ancho, col, hebilla, None, 0, 0, metal); D.dobladillo(1.0 * D.al, 7, np.asarray(col) * .6, None, 3, HILO * .7) if cosido else None; return D.al * 1.0


def soga(k):
    """Cuerda de cáñamo en dos vueltas con nudo y cabos, y una bolsa de cuero."""
    D = Tela(1800, 60, 351); m = np.zeros((60, 1800)); k.vistas['x'] = (D, m > 1); k.abrir(); co = np.array([.62, .50, .30]); C = k.rect((8, 8, 1900, 90), lambda d, m: (d.tejido(m, co, 'lino', 0, 1, 0), d.__setattr__('h', d.h + 12 * np.abs(np.sin((d.C / 26 + d.F / 90 * 3) * np.pi))), d.__setattr__('col', d.col * (.45 + .6 * np.abs(np.sin((d.C / 26 + d.F / 90 * 3) * np.pi)))[..., None])))
    for i, (y, s, q) in enumerate(((1.230, .006, 0), (1.212, .008, 40))): a = np.arange(0, 361, 6.); P = polar(a, _rc(a, y) + s, y + .004 * np.sin(rad(a * 2 + q)), C0); k.tira(f'cuerda{i}', cordon(P, .0088), (61, 9), (301, 33), C)
    p, n, t = _en(14, 1.220, .014); [k.tira(f'nudo{i}', cordon([p + t * .018 * np.cos(b) + np.array([0, 0, .020 * np.sin(b)]) + n * (.006 * np.sin(2 * b + i) + .004) for b in np.linspace(0, 2 * np.pi, 16)], .0085), (17, 9), (81, 33), C) for i in range(2)]
    for i, (dx, l) in enumerate(((-.012, .19), (.014, .15))): Q = [p + t * dx * (1 + u * 1.5) + n * (.006 + .010 * np.sin(u * 3)) - np.array([0, 0, l * u]) for u in np.linspace(0, 1, 9)]; k.tira(f'cabo{i}', cordon(Q, .0080), (9, 9), (81, 33), C); k.tira(f'borla{i}', cordon([Q[-1] - np.array([0, 0, .03 * u]) for u in np.linspace(-.3, 1, 7)], [.009, .0115, .009, .011, .013, .014, .012]), (7, 10), (31, 41), C)
    R = _r_cuero(k, (8, 140, 900, 500), CUE * 1.1); _bulto(k, 'bolsa', -52, 1.222, .105, .135, .060, R, arr=.10); F = k.rect((940, 140, 500, 60), lambda d, m: d.tejido(m, NOGAL * 2, 'ante', 0, 1, 0)); p, n, t = _en(-52, 1.196, .010); k.tira('frunce', cordon([p + n * .030 + t * .036 * np.sin(b) + n * .022 * np.cos(b) for b in np.linspace(0, 2 * np.pi, 22)], .004), (21, 7), (81, 17), F); _cierra(k, 'Cinturon_Aldea_Soga')


def cinto_forja(k):
    """Cinto ancho del herrero con martillo, tenazas y bolsa de clavos."""
    D = Tela(1800, 150, 353); m = _cinto(D, NOGAL * 1.3, 104, .5, HIERRO * 1.6); [D.boton(x, y, 7, HIERRO * 1.6) for x in list(range(60, 760, 100)) + list(range(1080, 1800, 100)) for y in (52, 98)]; _aro(k, D, m, 104); k.abrir()
    R, M_, H, L = _r_cuero(k, (8, 200, 900, 500), CUE), _r_madera(k, (940, 200, 400, 300)), _r_metal(k, (1360, 200, 500, 300)), _r_cuero(k, (940, 540, 500, 120), NOGAL * 1.3); _bulto(k, 'bolsa', 58, 1.215, .110, .120, .055, R)
    p, n, t = _en(-66, 1.200, .030); z = np.array([0, 0, 1]); _palo(k, 'mango', [p + z * .060, p - z * .03, p - z * .12, p - z * .20], [.010, .0095, .011, .0125], M_); _caja(k, 'cabeza', p + z * .072, (t, n, z), (.110, .046, .046), H, 7); [k.tira(f'aro{i}', cordon([p - n * .012 + t * .020 * np.cos(b) + n * (.022 * np.sin(b)) + z * .030 for b in np.linspace(0, 2 * np.pi, 16)], .0045), (15, 7), (61, 17), L) for i in (0,)]
    p, n, t = _en(-96, 1.205, .022); [_palo(k, f'tenaza{i}', [p + t * s * .010 + z * .040, p + t * s * .004, p - t * s * .010 - z * .06, p - t * s * .014 - z * .18], [.005, .0065, .006, .005], H, 8) for i, s in enumerate((1, -1))]; _palo(k, 'boca', [p + t * .012 + z * .038, p + z * .062, p - t * .012 + z * .038], [.006, .007, .006], H, 8, 8); _cierra(k, 'Cinturon_Aldea_Forja')


def cinto_taberna(k):
    """Cinto del tabernero con manojo de llaves, bolsa y paño a cuadros."""
    D = Tela(1800, 130, 355); m = _cinto(D, CUE * 1.05, 78, .5); _aro(k, D, m, 78)
    E = Tela(520, 700, 356); q = E.poli([(30, 0), (490, 0), (500, 640), (40, 660)]); cuadros(E, q, np.array([.62, .60, .55]), np.array([.16, .24, .42]), 90); E.dobladillo(q, 12, None, None, 3); E.vuelos(q, lambda c, f: c / 520 * 2 * np.pi * 2.6 + .4 * np.sin(f / 200), 16)
    a0 = 70.; k.capa('p', E, q > .5, lambda c, f, h: polar(a0 + (c - 260) * .070, _rc(a0 + (c - 260) * .070, 1.22) + .024 + .030 * suave(0, .1, f * .00034) + .02 * f / 700 + h, 1.246 - f * .00034, C0), 8, 200, 1.2, (0, 0, 520, 700), 2200, 5); k.abrir()
    R, H = _r_cuero(k, (700, 200, 800, 480), CUE * .9), _r_metal(k, (1540, 200, 400, 300)); _bulto(k, 'bolsa', -48, 1.215, .100, .115, .052, R); p, n, t = _en(-84, 1.180, .026); z = np.array([0, 0, 1.]); k.tira('aro', cordon([p + t * .026 * np.cos(b) + z * .026 * np.sin(b) for b in np.linspace(0, 2 * np.pi, 26)], .0032), (25, 7), (101, 17), H); _palo(k, 'gancho', [p + z * .024, p + z * .05 - n * .004], .004, H, 7, 4)
    for i, (g, l) in enumerate(((-.5, .075), (0, .090), (.45, .068))): b = p - z * .024 * np.cos(g) + t * .024 * np.sin(g) + n * .004 * (i - 1); e = -z * np.cos(g * .35) + t * np.sin(g * .35); w = np.cross(e, n); _palo(k, f'llave{i}', [b, b + e * l], .0032, H, 7, 4); k.tira(f'ojo{i}', cordon([b + e * .010 * (1 + np.cos(u)) * .9 + w * .010 * np.sin(u) for u in np.linspace(0, 2 * np.pi, 16)], .0028), (15, 6), (61, 13), H); [_palo(k, f'diente{i}{j}', [b + e * (l - .006 - .012 * j), b + e * (l - .006 - .012 * j) + w * .015], .0034, H, 6, 3) for j in (0, 1)]
    _cierra(k, 'Cinturon_Aldea_Taberna')


def cinto_mercader(k):
    """Cinto labrado con gran hebilla, escarcela de monedas, pergamino y daga."""
    D = Tela(1800, 140, 357); m = _cinto(D, np.array([.12, .07, .05]), 92, None); [D.boton(x, 70, 15, LATON) for x in range(75, 1800, 150) if abs(x - 900) > 100]; [D.trazo(bez((x - 40, 70), (x - 20, 36), (x + 20, 104), (x + 40, 70), 14), 3, 3, None, LATON, 'oro') for x in range(0, 1800, 150) if abs(x - 900) > 110]
    h = D.poli([(810, 14), (990, 14), (1006, 70), (990, 126), (810, 126), (794, 70)]); D.placa(h, 14, 9, 7, 'oro', LATON * np.ones((140, 1800, 1))); D.ribete(h, 9, 5); D.joya(900, 70, 26, 26, 7); _aro(k, D, m, 92); k.abrir(); k.T.GEMA_R = [(0, '#0a0102'), (.5, '#2c0408'), (.85, '#6b1218'), (1, '#c07068')]; z = np.array([0, 0, 1.])
    R, P_, M_, H = _r_cuero(k, (8, 200, 900, 480), np.array([.33, .05, .06])), k.rect((940, 200, 500, 200), lambda d, m: d.tejido(m, np.array([.74, .64, .44]), 'ante', 0, 1, 0)), _r_cuero(k, (940, 430, 500, 200), NOGAL), _r_metal(k, (1480, 200, 400, 300), LATON); _bulto(k, 'escarcela', -50, 1.214, .115, .135, .064, R, arr=.10); p, n, t = _en(-50, 1.190, .010); k.tira('frunce', cordon([p + n * .032 + t * .040 * np.sin(b) + n * .026 * np.cos(b) for b in np.linspace(0, 2 * np.pi, 22)], .0045), (21, 7), (81, 17), H)
    [k.tira(f'borla{i}', cordon([p + n * (.062 + .004 * u) + t * s * (.008 + .010 * u) - z * (.004 + .060 * u) for u in np.linspace(0, 1, 7)], [.003, .003, .003, .006, .0075, .008, .009]), (7, 9), (31, 33), H) for i, s in enumerate((1, -1))]
    p, n, t = _en(62, 1.200, .030); e = (-z * .96 + t * .28); _palo(k, 'pergamino', [p - e * .055, p + e * .11], .0175, P_, 13, 6); [k.tira(f'cinta{i}', cordon([p + e * d + n * .0185 * np.cos(b) + np.cross(e, n) * .0185 * np.sin(b) for b in np.linspace(0, 2 * np.pi, 18)], .003), (17, 6), (61, 13), R) for i, d in enumerate((-.01, .05))]
    p, n, t = _en(92, 1.210, .022); e = (-z * .97 - t * .24); _palo(k, 'vaina', [p, p + e * .10, p + e * .19], [.0155, .012, .004], M_, 11, 10); _palo(k, 'puno', [p - e * .004, p - e * .04, p - e * .085], [.009, .0105, .009], M_, 10, 8); _palo(k, 'cruz', [p - t * .036, p, p + t * .036], [.005, .007, .005], H, 8, 8); _caja(k, 'pomo', p - e * .092, (t, n, z), (.024, .024, .024), H, 2.2); _cierra(k, 'Cinturon_Aldea_Mercader')


def morral(k):
    """Herbolario: cinto con frascos, manojos de hierbas y el morral de cuero."""
    D = Tela(1800, 130, 359); m = _cinto(D, CUE * .9, 74, .5); _aro(k, D, m, 74)
    E = Tela(420, 420, 360); [E.rama(210 + 8 * (i - 4), 46, 90 - 11 * (i - 4), 300 - 40 * (i % 2), 14 * (i - 4), 10, tuple(np.array([.20, .30, .11]) * (.75 + .5 * ((i * 5) % 9) / 9)), None, (.42, .26, .50) if i % 2 else (.70, .58, .26), 7) for i in (0, 8, 2, 6, 1, 7, 3, 5, 4)]; E.cordon_([(166, 60), (254, 60)], 12, HILO * .8, 9); q = ndi.binary_closing(E.al, iterations=3)
    for i, a in enumerate((38, -30)): k.vistas[f'h{i}'] = (E, q); k.capa(f'h{i}', E, q, lambda c, f, h, a=a: polar(a + (c - 210) * .072, _rc(a + (c - 210) * .072, 1.21) + .026 + h * .9 + .01 * f / 420, 1.226 - (f - 40) * .00042, C0), 8 + 620 * i, 200, 1.4, (0, 0, 420, 420), 1100, 6)
    k.abrir(); k.T.GEMA_R = [(0, '#030603'), (.5, '#0c1809'), (.85, '#263a17'), (1, '#74844e')]; z = np.array([0, 0, 1.]); R = k.rect((8, 820, 1000, 560), lambda d, m: (d.piel(m, CUE * 1.1, 0, 1, 0, 0, 0), d.piel(d.poli([(0, 110), (540, 110), (640, 160), (640, 400), (540, 450), (0, 450)]), CUE * .8, 8, 9, 7, 12, .6), d.boton(590, 280, 14)))
    G, K_, C_ = k.rect((1040, 820, 300, 300), lambda d, m: d.placa(m, 0, 1, 0, 'gema', np.array([.25, .5, .3]) * (.8 + .5 * d.C / d.AN)[..., None])), k.rect((1380, 820, 200, 200), lambda d, m: d.tejido(m, np.array([.60, .44, .27]), 'ante', 0, 1, 0)), _r_cuero(k, (1040, 1150, 600, 200), NOGAL)
    _bulto(k, 'morral', -82, 1.226, .165, .160, .070, R, .012, ((0, .82), (.04, .94), (.3, 1), (.75, 1), (.94, .92), (1, .10)))
    for i, a in enumerate((62, 76, 90)): p, n, t = _en(a, 1.196, .028); _palo(k, f'frasco{i}', [p + z * .024, p + z * .014, p, p - z * .036, p - z * .052], [.0065, .008, .0145, .0165, .012], G, 13, 12); _palo(k, f'corcho{i}', [p + z * .020, p + z * .036], .0072, K_, 9, 4); k.tira(f'asa{i}', cordon([p - n * .010 + t * .0165 * np.cos(b) + n * .0265 * np.sin(b) * (np.sin(b) > -.2) - z * .006 for b in np.linspace(0, 2 * np.pi, 18)], .0042), (17, 7), (61, 13), C_)
    _cierra(k, 'Cinturon_Aldea_Morral')


def cinto_monte(k):
    """Cazador y leñador: cinto con cuchillo de monte, odre de agua y bolsa."""
    D = Tela(1800, 140, 361); m = _cinto(D, NOGAL * 1.5, 84, .5, HIERRO * 1.6); _aro(k, D, m, 84); k.abrir(); z = np.array([0, 0, 1.]); R, O, M_, H = _r_cuero(k, (8, 200, 800, 480), CUE), k.rect((840, 200, 700, 480), lambda d, m: (d.piel(m, CUE * 1.4, 0, 1, 0, 0, 0, 'ante'), d.costura([(0, 240), (700, 240)], 8, HILO))), _r_madera(k, (1580, 200, 300, 200)), _r_metal(k, (1580, 430, 300, 200))
    _bulto(k, 'bolsa', 52, 1.215, .095, .105, .050, R); _bulto(k, 'odre', 92, 1.205, .125, .185, .062, O, .012, ((0, .16), (.10, .17), (.18, .30), (.40, .80), (.70, 1), (.90, .80), (1, .05))); p, n, t = _en(92, 1.205, .012); _palo(k, 'tapon', [p + n * .030 + z * .020, p + n * .030 - z * .012], [.011, .012], M_, 10, 4)
    p, n, t = _en(-64, 1.205, .026); e = (-z * .96 + t * .28); _palo(k, 'vaina', [p, p + e * .10, p + e * .20], [.0185, .0165, .005], R, 12, 10); _palo(k, 'puno', [p - e * .004, p - e * .05, p - e * .100], [.0115, .0125, .0150], M_, 11, 8); _caja(k, 'virola', p - e * .004, (np.cross(e, n), n, e), (.046, .030, .012), H, 4); _cierra(k, 'Cinturon_Aldea_Monte')


def faja_aldeana(k):
    """Cinta de lana tejida con lazo, y la bolsita de labores."""
    D = Tela(1800, 130, 363); m = 1.0 * (np.abs(D.F - 65) < 40); D.tejido(m, np.array([.66, .47, .18]), 'lana', 0, 6, 4); [D.raya([(x - 14, 65 + s * 20), (x, 65), (x + 14, 65 + s * 20)], 3, np.array([.33, .075, .085]), 2.4, m) for x in range(15, 1800, 30) for s in (1, -1)]; D.dobladillo(m, 8, np.array([.33, .075, .085]), None, 3); _aro(k, D, m, 80, sep=.008); k.abrir(); z = np.array([0, 0, 1.]); T_ = k.rect((8, 200, 700, 200), lambda d, m: (d.tejido(m, np.array([.66, .47, .18]), 'lana', 0, 1, 0), d.dobladillo(m, 20, np.array([.33, .075, .085]), None, 3)))
    R = k.rect((8, 430, 800, 460), lambda d, m: (d.tejido(m, np.array([.33, .075, .085]), 'lana', 0, 1, 0), [d.flor(420, y, 50, LINO, (.85, .62, .2), 6) for y in (230, 0, 460)], [d.rama(420, y, s * 90, 110, 40, 5, (.3, .4, .18)) for y in (230,) for s in (1, -1)])); _bulto(k, 'bolsita', -56, 1.214, .092, .120, .050, R, arr=.12); p, n, t = _en(-56, 1.192, .008); k.tira('frunce', cordon([p + n * .026 + t * .032 * np.sin(b) + n * .021 * np.cos(b) for b in np.linspace(0, 2 * np.pi, 22)], .004), (21, 7), (81, 17), T_)
    p, n, t = _en(34, 1.222, .014)
    for i, s in enumerate((1, -1)): k.tira(f'lazo{i}', lambda U, V, s=s: p + t * (s * .048 * np.sin(np.pi * U) * (1 - .1 * U))[..., None] + z * (.020 * np.sin(2 * np.pi * U) + .004)[..., None] * 1.0 + n * (.008 + .014 * np.sin(np.pi * U) + .008 * np.cos(2 * np.pi * U))[..., None] + z * ((V - .5) * .024)[..., None], (15, 5), (81, 21), T_); k.tira(f'cabo{i}', lambda U, V, s=s: p + t * (s * (.004 + .030 * U))[..., None] + n * (.008 + .006 * np.sin(np.pi * U * 2))[..., None] - z * (.19 * U * (1 - .15 * i))[..., None] + t * ((V - .5) * .026)[..., None], (12, 5), (81, 21), T_)
    _caja(k, 'nudo', p + n * .014, (t, n, z), (.026, .022, .030), T_, 3); _cierra(k, 'Cinturon_Aldea_Faja')


# ---------------------------------------------------------------------------- cabeza
CAB, CC = cuerpo(N['cabeza']), N['cabeza']['centro']


def exportar_cabeza(): A = hueso('Head'); return {'Head': (A, False, '', np.linalg.inv(A))}


def paja(D, m, paso=17, col=PAJA):
    """Trenza de paja cosida en vueltas."""
    v = D.F / paso; f = v - np.floor(v); s = np.where(np.floor(v) % 2 == 0, 1, -1); w = np.abs(((D.C / 21 + s * (f - .5) * 1.1) % 1) - .5) * 2; g = ndi.gaussian_filter(D.g.normal(size=(D.AL, D.AN)), (1.0, 5)) * 5; D.placa(m, 0, 3, 1, 'tela', col * ((.50 + .55 * np.sin(np.pi * f)**.6) * (.74 + .30 * w) * (1 + .09 * g) * (1 + .10 * ruido(D.g, (D.AL, D.AN), 40)))[..., None]); D.h += np.where(m > .5, 5.5 * np.sin(np.pi * f)**.7 + 2.4 * w, 0)


def sombrero_paja(k):
    """Sombrero de paja de ala ancha, algo vencida, con cinta roja, espigas y una flor."""
    ZC = 1.952; r0 = lambda t: CAB(t, 1.945) + .012
    def ala(c, f, h): t = ang(c); q = np.clip(f / 380., 0, 1); r = r0(t) + .150 * q * (1 + .05 * np.sin(rad(2 * t + 30))); return polar(t, r, ZC + .006 - .050 * q**1.5 + .014 * np.sin(rad(3 * t + 50)) * q**2 + .026 * np.cos(rad(2 * t)) * q**1.6 * -1 + h, CC)
    s_ = np.array([0, .10, .32, .60, .86, 1]); Rk, Zk = Pch(s_, [1, 1.0, .97, .86, .50, .012]), Pch(s_, [0, .022, .065, .108, .128, .131])
    def copa(c, f, h): t = ang(c); s = np.clip(1 - f / 420., 0, 1); s2 = np.clip(s + .01, 0, 1); a, b = Rk(s2) - Rk(s2 - .02), (Zk(s2) - Zk(s2 - .02)) / .1; l = np.maximum(np.hypot(a, b), 1e-6); return polar(t, r0(t) * Rk(s) + b / l * h, ZC + Zk(s) - a / l * h - .010 * np.exp(-((s - .95) / .2)**2) * np.cos(rad(t))**2, CC)
    D = Tela(1800, 400, 371); m = 1.0 * (D.F < 378 + 3 * ruido(D.g, (400, 1800), 9)); paja(D, m); E = Tela(1800, 400, 371); paja(E, m, col=PAJA * .62); C = Tela(1800, 430, 372); n = np.ones((430, 1800)); paja(C, n); C.banda_tela([(-20, 385), (1820, 385)], 62, ROJO, 'lana', 6); [C.raya([(0, y), (1800, y)], 2.4, HILO, 2) for y in (362, 408)]
    k.capa('a', D, m > .5, ala, 8, 8, 1.12, (0, 0, 1800, 390), 3600, 4); k.capa('i', E, m > .5, lambda c, f, h: ala(c, f, -.0035 - h * .8), 8, 470, .8, (0, 0, 1800, 390), 1800, 0); k.capa('c', C, n > .5, copa, 8, 800, 1.12, (0, 0, 1800, 430), 3200, 3)
    F = Tela(420, 420, 373)
    for g, l in ((-150, 300), (-128, 340), (-108, 300)):       # espigas
        a = np.radians(g); v = np.array([np.cos(a), np.sin(a)]); F.raya([(330, 380), tuple(np.array([330, 380]) + v * l)], 3.4, PAJA * .9, 3); u = np.array([-v[1], v[0]])
        for j in range(9): q = np.array([330, 380]) + v * (l - 10 - j * 13); [F.hoja(*(q), g + s * 26, 34, PAJA * 1.15, None, 4) for s in (1, -1)]
    F.hoja(330, 380, 178, 180, np.array([.22, .34, .12]), None, 6); F.flor(330, 366, 44, (.74, .66, .50), (.80, .52, .14), 8); q = ndi.binary_opening(F.al | (F.tela > .4), iterations=1); F.al |= q
    k.capa('f', F, q, lambda c, f, h: polar(62 - (330 - c) * .105, r0(62.) + .013 - .006 * (380 - f) / 380 + h, ZC + .016 + (380 - f) * .00034, CC), 8, 1330, 1.3, (0, 0, 420, 420), 1800, 4)
    k.abrir(); k.cocer('Sombrero_Aldea_Paja', exportar_cabeza(), malla_cuerpo(CAB, 1.87, 2.0, CC), ao=.05)


def _tela_cabeza(baja=lambda t: 1.945 - .11 * (1 - np.cos(rad(t))) / 2, hol=.018, A=1.06, B=1.04, semilla=61, alto=2.034):
    """Pañuelo ceñido: de la coronilla (fila 0) a la frente y la nuca."""
    nv, nu = 70, 120; th = np.arange(nu) * 3.; fin = baja(th)[None]; hol = hol + .013 * (1 - np.cos(rad(th)))[None] / 2; ec = np.minimum(1.940, fin + .012); q = np.linspace(0, 1, 160)[:, None]; a = rad(3 + 87 * np.clip(q / .72, 0, 1)); d = np.clip((q - .72) / .28, 0, 1); Y = ec + (alto - ec) * np.cos(a); Y = np.where(d > 0, ec + (fin - ec) * d, Y); T_ = np.broadcast_to(th[None], Y.shape)
    R = np.where(d > 0, CAB(T_, np.clip(Y, 1.865, 1.940)) + hol - .010 * d, (CAB(T_, np.broadcast_to(np.clip(ec, 1.865, 1.940), Y.shape)) + hol) * np.sin(a)**.92); G = polar(T_, R, Y, CC); l = np.concatenate([np.zeros((1, nu)), np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=2), 0)]); l /= l[-1:]; P = np.stack([np.stack([np.interp(np.linspace(0, 1, nv), l[:, i], G[:, i, k]) for i in range(nu)], 1) for k in range(3)], -1); P = ndi.gaussian_filter1d(ndi.gaussian_filter1d(P, 1.2, axis=0, mode='nearest'), 1.0, axis=1, mode='wrap')
    s = np.zeros((nv, 1)); s[-3:] = 1; s[:4] = 1; n = Pano(P).n[:, 3:-3]; return Pano(simular(P, A, B, s, [solido(P[2:] - n[2:] * .010)], pasos=36, rigidez=.3, gravedad=.4, meneo=.0025, bulto=4, semilla=semilla))


def _panuelo(k, nombre, pinta, baja, cola, sem, hol=.018):
    p = _tela_cabeza(baja, hol, semilla=sem); D = Tela(1800, 900, 375); m = np.ones((900, 1800)); pinta(D, m); k.capa('p', D, m > .5, lambda c, f, h: p(ang(c) / 360., f / 900., h), 8, 8, 1.12, (0, 0, 1800, 900), 5200, 4); k.abrir(); R = k.rect((8, 1100, 900, 500), pinta); z = np.array([0, 0, 1.]); q = p(.5, .96); y = np.array([0, 1., 0]); x = np.array([1., 0, 0])
    _caja(k, 'nudo', q + y * .012, (x, y, z), (.040, .026, .030), R, 2.6)
    for i, s in enumerate((1, -1)): k.tira(f'cola{i}', lambda U, V, s=s, i=i: q + x * (s * (.006 + .034 * U) + (V - .5) * (.018 + .050 * np.sin(np.pi * np.clip(U, 0, 1)**1.2 * .85)))[..., None] + y * (.016 + .020 * np.sin(np.pi * U * .8) + .006 * np.cos((V - .5) * 12) * U)[..., None] - z * (cola * U * (1 - .16 * i))[..., None], (11, 7), (81, 41), R)
    k.cocer(nombre, exportar_cabeza(), malla_cuerpo(CAB, 1.87, 2.0, CC), ao=.05)


def panuelo(k):
    """Aldeana: pañuelo de cabeza granate con flores y ribete."""
    def f(d, m):
        d.tejido(m, np.array([.36, .07, .085]), 'lino', 0, 1, 0); g = np.random.default_rng(3)
        for j, y in enumerate(range(60, d.AL, 110)): [(d.flor(x, y, 24, LINO * 1.05, (.85, .62, .2)), d.hoja(x + 26, y + 12, 30, 34, np.array([.42, .46, .20]), None, 1), d.hoja(x - 26, y - 12, 210, 34, np.array([.42, .46, .20]), None, 1)) for x in range(50 + 75 * (j % 2), d.AN, 150)]
        d.dobladillo(m, 26, np.array([.66, .47, .18]), 1.0 * (d.F > d.AL - 60), 4)
    _panuelo(k, 'Panuelo_Aldea_Flores', f, lambda t: 1.944 - .094 * (1 - np.cos(rad(t))) / 2, .15, 61)


def bandana(k):
    """Herrero: pañuelo de faena, atado detrás."""
    def f(d, m): d.tejido(m, np.array([.40, .11, .07]), 'lino', 0, 1, 0); [d.raya([(x + 30 * (j % 2), y), (x + 30 * (j % 2) + .1, y)], 6, LINO, .8) for j, y in enumerate(range(24, d.AL, 46)) for x in range(20, d.AN, 60)]; d.dobladillo(m, 26, None, 1.0 * (d.F > d.AL - 60), 4, LINO)
    _panuelo(k, 'Panuelo_Aldea_Forja', f, lambda t: 1.944 - .072 * (1 - np.cos(rad(t))) / 2, .12, 62)


def boina(k):
    """Mercader: boina ancha de terciopelo ladeada, con galón, broche y pluma."""
    nv, nu = 80, 150; th = np.arange(nu) * 360 / nu; t = np.linspace(0, 1, nv); s_ = [0, .08, .30, .46, .62, 1]; r0 = CAB(th, 1.940) + .010; R = Pch(s_, [0, .002, .062, .078, .050, -.12])(t); Z = Pch(s_, [1.938, 1.958, 1.966, 1.985, 2.020, 2.052])(t); k_ = np.clip((t - .46) / .54, 0, 1)[:, None]; rr = (r0[None] + R[:, None]) * (1 - k_) + (r0.mean() + .078) * (1 - k_) * 0 + .003 * k_; rr = np.where(k_ > 0, (r0[None] + .078) * (1 - k_)**.8 + .003, rr); P = polar(np.broadcast_to(th, (nv, nu)), rr, np.broadcast_to(Z[:, None], (nv, nu)), CC); P[..., 0] += -.028 * suave(1.955, 2.0, P[..., 2]); P[..., 2] += .16 * P[..., 0] * suave(1.950, 1.985, P[..., 2])
    tt, T_ = t[:, None], np.broadcast_to(th, (nv, nu)); g = np.random.default_rng(63); n = Pano(P[::-1]).n[::-1][:, 3:-3]; pl = sum(a_ * np.sin(rad(T_ * f_) + g.random() * 6 + 3 * tt * s_) for a_, f_, s_ in ((.0016, 23, 1), (.0014, 31, -1), (.0020, 13, .6), (.0022, 7, -.5))); P = P + n * (pl * (suave(.02, .14, tt) * suave(.80, .34, tt) + .35))[..., None] + n * (.0035 * np.sin(rad(T_ * 3) + 9 * tt) * suave(.3, .5, tt))[..., None]; p = Pano(P[::-1]); co = np.array([.26, .035, .050])      # del centro de arriba a la banda
    D = Tela(1800, 1000, 377); m = np.ones((1000, 1800)); D.tejido(m, co, 'terciopelo', 0, 1, 0); D.banda_tela([(-20, 958), (1820, 958)], 76, co * .55, 'terciopelo', 5); [D.trazo([(0, y), (1800, y)], 5, 5, None, LATON, 'oro') for y in (922, 990)]; [D.costura([(x, 20), (x, 530)], 6, co * 1.6, 3) for x in range(0, 1801, 225)]
    k.capa('p', D, m > .5, lambda c, f, h: p(ang(c) / 360., f / 1000., h), 8, 8, 1.12, (0, 0, 1800, 1000), 5600, 4)
    F = Tela(300, 760, 378); e = np.array(bez((150, 740), (150, 500), (120, 250), (190, 40), 60)); n_ = np.gradient(e, axis=0); n_ /= np.hypot(*n_.T)[:, None]; w = 62 * np.sin(np.pi * np.linspace(.06, 1, 60)**.8)**.7; W_ = np.stack([-n_[:, 1], n_[:, 0]], 1); q = F.poli(np.concatenate([e + W_ * w[:, None], (e - W_ * w[:, None])[::-1]]).tolist()); F.placa(q, 0, 12, 6, 'tela', np.array([.78, .72, .60]) * np.ones((760, 300, 1))); g = np.random.default_rng(4)
    for i in range(2, 58): [F.raya([e[i], e[i] + s * W_[i] * w[i] * .98 - n_[i] * -26], [1.6, .6], np.array([.78, .72, .60]) * (.62 + .5 * g.random()), 1.6, q, .5) for s in (1, -1)]
    F.raya(e, np.linspace(4, 1.2, 60), (.85, .78, .62), 4); q = q > .5; z0 = p(290 / 360., .50); d1, d2 = np.array([-.10, .62, .78]), np.array([.35, .75, -.55]); d1 /= np.linalg.norm(d1); d2 = d2 - d1 * (d1 @ d2); d2 /= np.linalg.norm(d2); nn = np.array([-1., 0, 0])
    k.capa('f', F, q, lambda c, f, h: z0 + nn * .012 + d1 * ((740 - f) * .00036)[..., None] + d2 * ((c - 150) * .00036 - .10 * ((740 - f) * .00036)**2 * -8)[..., None] + nn * (h + .02 * np.sin((740 - f) / 740 * np.pi))[..., None], 8, 1160, 1.1, (0, 0, 300, 760), 1500, 3)
    B = Tela(300, 300, 379); b = B.poli([(150 + 120 * np.cos(t), 150 + 120 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 50)[:-1]]); B.placa(b, 0, 20, 14, 'oro', LATON * np.ones((300, 300, 1))); B.ribete(b, 18, 9); B.joya(150, 150, 46, 46, 12); k.capa('b', B, b > .5, lambda c, f, h: z0 + nn * (.014 + h)[..., None] + np.array([0, 1., 0]) * ((150 - c) * .00016)[..., None] + np.array([0, 0, 1.]) * ((150 - f) * .00016)[..., None], 400, 1160, 1.6, (0, 0, 300, 300), 900, 16)
    k.abrir(); k.T.GEMA_R = [(0, '#0a0102'), (.5, '#2c0408'), (.85, '#6b1218'), (1, '#c07068')]; k.cocer('Boina_Aldea_Mercader', exportar_cabeza(), malla_cuerpo(CAB, 1.87, 2.0, CC), ao=.05)


PRENDAS = {q.__name__: q for q in (faldon_tunica, faldon_sayo, falda_aldeana, mandil_forja, delantal, faldon_jubon, faldon_zamarra, faldon_coleto, zapato_media, zapato_azul, vendas, bota_vuelta, bota_cordones, bota_borrego, bota_mercader, soga, cinto_forja, cinto_taberna, cinto_mercader, morral, cinto_monte, faja_aldeana, sombrero_paja, panuelo, bandana, boina)}
