"""La ropa de hoy: camisetas, cazadoras, abrigos y sus mangas (ver costura.py y prendas_aldea.py)."""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch

from prendas_aldea import *  # noqa: F401,F403
from prendas_aldea import _camisa, _capucha_caida, _cuello_vuelto, _espalda, _sisas, _sobre
from costura import _tr

BLANCO, NEGRO, GRIS, ROJO2 = (np.array(c) for c in ((.80, .79, .76), (.055, .055, .06), (.36, .37, .39), (.55, .07, .07)))
MARINO, VAQUERO, CARAMELO = (np.array(c) for c in ((.075, .095, .145), (.115, .19, .31), (.50, .37, .23)))
NARANJA, ACERO = np.array([.70, .42, .14]), np.array([.62, .62, .64])
ENTERA = (1, 1, 330)                               # sin hueco de sisa: la manga va cosida
_cad = cuerpo(N['falda'], True, 1.2)


def cadera(th, y):
    """El tronco hasta la cintura y, más abajo, la cadera con los muslos juntos."""
    y = np.asarray(y, float); k = suave(1.21, 1.15, y); return tronco(th, np.maximum(y, 1.12)) * (1 - k) + np.maximum(_cad(th, y), .1) * k


def tela_hoy(y1=1.13, hol=.014, bajo=None, pecho=None, ancho=1.05, largo=1.07, rigidez=.6, semilla=71, pasos=36, encima=None, suelto=False):
    """Del cuello al bajo (y1). hol: holgura en la cintura; bajo: en el borde; suelto: el borde no va sujeto."""
    bajo = hol if bajo is None else bajo; pecho = hol if pecho is None else pecho; en = lambda y: np.interp(y, [y1, y1 + .05, 1.27, 1.5, 1.62, 1.72], [bajo, (bajo + hol) / 2, hol, pecho, pecho * .8 + .002, min(pecho, .012)]); P = meridianos(170, 118, y1, en, cadera); Y = P[..., 2]; y = Y[:, 0]; th = np.arange(170) * 360 / 170
    s = np.zeros(P.shape[:2]); s[:3] = 1; s[(Y > 1.655) & (np.abs(np.sin(rad(th)))[None] > .72)] = 1; s[Y > 1.705] = 1
    if not suelto: s[Y < y1 + .022] = 1
    cu = solido(meridianos(80, 70, y1 - .05, lambda y: -.001 + 0 * y, cadera))
    if encima is not None: cu = solido(encima.F + encima.n[:, 3:-3] * .001); q = encima(np.arange(170) / 170., np.linspace(0, 1, 118)[:, None]); n = Pano(P).n[:, 3:-3]; f = P - q; P = P + n * np.maximum(.007 - (f * n).sum(-1), 0)[..., None]
    A = np.interp(y, [y1, y1 + .06, 1.45, 1.62], [1.01, ancho, 1 + (ancho - 1) * .8, 1.02]); B = np.interp(y, [y1, y1 + .05, 1.30, 1.62], [1.0, largo, largo, 1.02])
    return Pano(simular(P, A, B, s, [cu], pasos=pasos, rigidez=rigidez, gravedad=.35, meneo=.0026, bulto=4, semilla=semilla))


def cremallera(d, pts, cinta=NEGRO, dientes=ACERO, ancho=26, tirador=None):
    """Cinta con dientes metálicos y su tirador (tirador: 0-1 a lo largo)."""
    P = np.asarray(pts, float); d.banda_tela(P, ancho, cinta, 'sarga', 1); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); en = lambda a: np.array([np.interp(a, L, P[:, k]) for k in (0, 1)])
    for i, a in enumerate(np.arange(5, L[-1] - 4, 7.5)): v = en(a + 1) - en(a - 1); v /= max(np.hypot(*v), 1e-6); n = np.array([-v[1], v[0]]); c = en(a); s = 1 if i % 2 else -1; d.trazo([c - n * 2 * s, c + n * 6.5 * s], 2.6, 4, None, np.asarray(dientes), 'plata', .3)
    if tirador is not None: c = en(tirador * L[-1]); d.trazo([c - (0, 13), c + (0, 13)], 9, 9, None, np.asarray(dientes) * 1.1, 'plata'); d.trazo([c + (0, 16), c + (0, 50)], [4, 7], 8, None, np.asarray(dientes) * 1.05, 'plata')


def botones(d, x, ys, r=11, col=NOGAL):
    """Botón de cuatro agujeros."""
    for y in ys: d.boton(x, y, r, col, 'tela'); [d.raya([(x + a, y + b), (x + a + .1, y + b)], 1.6, np.asarray(col) * .3, -2) for a in (-3, 3) for b in (-3, 3)]


def bolsillo(d, pts, col, clase, tapeta=None, hilo=HILO, nivel=6, boton=None, donde=None):
    m = d.poli(pts) * (1 if donde is None else donde); d.tejido(m, col, clase, nivel, 5, 3); d.hilvan(m, 7, 12, 8, hilo)
    if tapeta: x0, x1, y0, y1 = tapeta; t = d.poli([(x0, y0), (x1, y0), (x1, y1 - 14), ((x0 + x1) / 2, y1), (x0, y1 - 14)]) * (1 if donde is None else donde); d.tejido(t, np.asarray(col) * 1.06, clase, nivel + 8, 6, 4); d.hilvan(t, 6, 12, 8, hilo); boton is not None and d.boton((x0 + x1) / 2, y1 - 18, 9, boton)
    return m


def cuello_solapa(k, letra, dibuja, alto, cae, abre, at, sep=.012, tris=2200, canto=5, pico=1.0, v0=.05):
    """Cuello de camisa o cazadora: tirilla que sube y hoja que cae sobre los hombros. cae(grados): hasta dónde del meridiano; abre: grados abiertos delante."""
    P = Pano(meridianos(170, 160, 1.16, lambda y: sep + 0 * y)); nu, nv = 170, 44; th = np.arange(nu) * 360 / nu; t = np.where(th > 180, 360 - th, th); u = th / 360.; A = P(u, v0 + 0 * u); fin = P(u, cae(t), .008 + 0 * u); fu = A - np.array([0, .0, 0]); fu[:, 2] = 0; fu = fu / np.maximum(np.linalg.norm(fu, axis=1, keepdims=True), 1e-6); z = np.array([0, 0, 1.]); al = np.broadcast_to(np.asarray(alto(t) if callable(alto) else alto, float), (nu,))[:, None]
    T1 = A + z * al - fu * .003; C1 = T1 + fu * .013 + z * .006; q = np.linspace(0, 1, nv); G = np.empty((nv, nu, 3)); w = .34
    for i, v in enumerate(q):
        if v < w: G[i] = A + (T1 - A) * (v / w)
        else: r = (v - w) / (1 - w); G[i] = (1 - r)**2 * T1 + 2 * r * (1 - r) * C1 + r * r * fin
    p = Pano(ndi.gaussian_filter1d(G, 1.0, axis=0, mode='nearest')); D = Tela(1100, 460, 272); m = np.ones((460, 1100)); x = np.abs(((D.C - 550) * 1.014 / 1100 * 360 + 180) % 360 - 180); m = 1.0 * (x > abre + pico * 16 * suave(150, 460, D.F)); dibuja(D, m); k.capa(letra, D, m > .5, lambda c, f, h: p(vu_(c), f / 460., h), *at, (0, 0, 1100, 460), tris, canto); return p


def vu_(c): return (np.asarray(c, float) - 550) * 1.014 / 1100 + 1.0


def cuello_alto(k, letra, dibuja, alto, abre, at, sep=.012, fuera=.004, grueso=0.0, tris=1800, canto=5, v0=.05):
    """Cuello de tira en pie (canalé, plumífero, mao)."""
    P = Pano(meridianos(170, 160, 1.16, lambda y: sep + 0 * y)); u = np.arange(170) / 170.; A = P(u, v0 + 0 * u); fu = A * 1.0; fu[:, 2] = 0; fu /= np.maximum(np.linalg.norm(fu, axis=1, keepdims=True), 1e-6); q = np.linspace(-.25, 1, 26)[:, None, None]; G = A[None] + np.array([0, 0, 1.]) * alto * q + fu[None] * (fuera * q + .008 * np.maximum(-q, 0) * 4 + grueso * np.sin(np.pi * np.clip(q, 0, 1))); p = Pano(G[::-1]); D = Tela(1100, 260, 273); x = np.abs(((D.C - 550) * 1.014 / 1100 * 360 + 180) % 360 - 180); m = 1.0 * (x > abre); dibuja(D, m); k.capa(letra, D, m > .5, lambda c, f, h: p(vu_(c), f / 260., h), *at, (0, 0, 1100, 260), tris, canto); return p


def torso_hoy(k, nombre, capas, extra=None, ao=.05):
    """capas: (letras, delante, detrás, máscara de delante, de detrás, tela, triángulos, canto, escala). La primera es la de debajo."""
    pend = []
    for i, (l, D, E, mf, mb, p, tr, ca) in enumerate(capas):
        interior = i < len(capas) - 1; y, e, xs = (8, 1.03, (8, 1016)) if not interior else (1300, .58, (8, 580))
        for v, d, m, g, x, t in ((l[0], D, mf, 0, xs[0], tr[0]), (l[1], E, mb, 180, xs[1], tr[1])):
            def sup(c, f, h, g=g, p=p): a = (c - CX) / 4.9; return p((a + g) / 360., f / AL, h - (.0018 * suave(84, 90, np.abs(a)) if g else 0))
            k.capa(v, d, np.asarray(m) > .5, sup, x, y, e, MARCO, t, ca)
    if extra: pend = extra(k, capas[-1][5])
    k.abrir(); [q(k) for q in (pend or [])]; k.cocer(nombre, exportar_torso(), CUERPO_TORSO(), ao=ao)


def _debajo(cam, mg, mb, n=44):
    """Lo que se ve de la capa de debajo (más un margen)."""
    D, E, mf, me = cam; q = lambda m: ndi.binary_erosion(m > .5, iterations=n); return D, E, (np.asarray(mf) > .5) & ~q(mg), (np.asarray(me) > .5) & ~q(mb) & (E.F < 260)


def _cuello_redondo(d, ancho, hondo, baja):
    """Escote que además baja por los lados y la nuca, con la esquina redondeada."""
    c = escote(d, ancho, hondo); return c if not baja else 1.0 * (ndi.gaussian_filter(np.maximum(c, d.F < baja).astype(float), 30, mode='nearest') > .5)


def _camiseta(col, clase='jersey', ancho=126, hondo=92, sem=281, cuello=True, sisa=None, detras=36, dibujo=None, baja=0):
    """Camiseta de cuello redondo: (dibujos, máscaras)."""
    D, E = Tela(AN, AL, sem), Tela(AN, AL, sem + 1); m = contorno_torso(D); O, Q = (_cuello_redondo(d, ancho, h, baja) for d, h in ((D, hondo), (E, max(detras, baja + 12)))); co = np.asarray(col); out = []
    for d, c, det in ((D, O, 0), (E, Q, 1)):
        z = m * (c < .5)
        if sisa: z = z * (np.minimum(*(np.hypot((d.C - (CX + s * 441)) / sisa[0], (d.F - sisa[2]) / sisa[1]) for s in (1, -1))) > 1)
        d.tejido(z, co, clase, 0, 3, 0); dibujo and dibujo(d, z, det)
        if cuello: b = 1.0 * (dentro(1 - c) < 25) * z; d.tejido(b, co * .97, 'canale', 3, 4, 2); d.hilvan(1 - c * 1.0, 32, 11, 7, co * .75, z)
        if sisa: d.dobladillo(z, 13, None, 1.0 * (d.F > 60) * (d.F < 620), 2.5, co * .7)
        [d.hilvan(z, w, 11, 7, co * .72, 1.0 * (d.F > AL - 60)) for w in (32, 40)]; out.append(z)
    return D, E, out[0], out[1]


# ---------------------------------------------------------------------------- camisetas y sudadera
def camiseta(k):
    """Camiseta de algodón con cuello de canalé y un ribete de color en el pecho."""
    def f(d, m, det): d.costura([(CX + 300, 520), (CX + 306, 1240)], 4, BLANCO * .7, 2, False)
    D, E, a, b = _camiseta(BLANCO, dibujo=f, hondo=112, baja=46); D.tejido(D.poli([(CX + 130, 420), (CX + 176, 420), (CX + 176, 470), (CX + 153, 484), (CX + 130, 470)]), ROJO2, 'sarga', 3, 3, 2); p = tela_hoy(1.115, .015, .018, .012, 1.05, 1.04, .9, 72, suelto=True); torso_hoy(k, 'Camisa_Aldea_Camiseta', [('fb', D, E, a, b, p, (4800, 3800), 3)])


def tirantes(k):
    """Camiseta sin mangas con vivo de color y rayas en el pecho."""
    def f(d, m, det): [d.tejido(m * (np.abs(d.F - y) < w), c, 'jersey', .5, 2, 0) for y, w, c in ((650, 26, np.array([.06, .36, .55])), (712, 13, np.array([.75, .30, .08])))]
    D, E, a, b = _camiseta(BLANCO, ancho=176, hondo=245, detras=140, cuello=False, sisa=(182, 205, 316), dibujo=f, sem=283, baja=62)
    for d, c in ((D, _cuello_redondo(D, 176, 245, 62)), (E, _cuello_redondo(E, 176, 140, 62))): z = 1.0 * (dentro(1 - c) < 16) * (a if d is D else b); d.tejido(z, np.array([.06, .36, .55]), 'canale', 2, 3, 2)
    p = tela_hoy(1.115, .014, .018, .009, 1.05, 1.04, .9, 73, suelto=True); torso_hoy(k, 'Camisa_Aldea_Tirantes', [('fb', D, E, a, b, p, (4600, 3600), 3)])


def _canale_bajo(d, m, y, col, rayas=()):
    z = m * (d.F > y); d.tejido(z, col, 'canale', 2, 6, 5); [d.tejido(z * (np.abs(d.F - (y + a)) < w), c, 'canale', 2, 2, 0) for a, w, c in rayas]; d.costura([(20, y), (940, y)], 6, np.asarray(col) * .6, 4, False)


def sudadera(k):
    """Sudadera gris jaspeada con bolsillo canguro, capucha caída y cordones."""
    co = np.array([.62, .63, .64]); D, E = Tela(AN, AL, 285), Tela(AN, AL, 286); m = contorno_torso(D); O = escote(D, 124, 78)
    for d in (D, E): d.tejido(m, co, 'jersey', 0, 3, 0); d.col *= (1 + .10 * ruido(d.g, (AL, AN), 2.4))[..., None]; _sisas(d, co * .6); _canale_bajo(d, m, 1130, co * .92)
    b = D.poli(espejar([(0, 770), (150, 770), (232, 905), (232, 1085), (0, 1085)], CX)); D.tejido(b, co * 1.02, 'jersey', 7, 6, 4); D.hilvan(b, 8, 12, 8, co * .55); D.hilvan(b, 17, 12, 8, co * .55)
    t = D.poli([(CX - 176, 470), (CX + 176, 470), (CX + 176, 566), (CX - 176, 566)]); D.tejido(t, ROJO2, 'jersey', 2, 3, 1); [D.trazo([(CX - 150 + 75 * i, 548), (CX - 112 + 75 * i, 488)], 13, 2, None, BLANCO, 'tela', .3) for i in range(5)]
    p = tela_hoy(1.115, .030, .012, .024, 1.14, 1.16, .9, 74)
    def mas(k, p):
        _capucha_caida(k, 'c', co * .96, 'jersey', co * .7, (8, 1300, 1.2), .026)
        def cordones(k):
            R = k.rect((1400, 1300, 500, 60), lambda d, m: d.tejido(m, ROJO2, 'lana', 0, 1, 0))
            for i, s in enumerate((1, -1)): u = s * 13 / 360.; P = [p(u * (1 + .12 * np.sin(3 * a)), .13 + a * .27, .016 + .003 * np.sin(5 * a + i)) for a in np.linspace(0, 1, 12)]; k.tira(f'cordon{i}', cordon(np.array(P), .0036), (13, 8), (81, 25), R); k.tira(f'punta{i}', cordon(np.array([P[-1], P[-1] - np.array([0, 0, .012]), P[-1] - np.array([0, 0, .024])]), [.0040, .0050, .0044]), (4, 8), (21, 25), R)
        return [cordones]
    torso_hoy(k, 'Camisa_Aldea_Sudadera', [('fb', D, E, (O < .5) & (m > .5), m > .5, p, (5400, 4000), 5)], mas)


# ---------------------------------------------------------------------------- cazadoras
def vaquera(k):
    """Cazadora vaquera abierta sobre camiseta: canesú, bolsillos con tapeta y pespunte naranja."""
    CAM = _camiseta(BLANCO, sem=287); G, B = Tela(AN, AL, 289), Tela(AN, AL, 290); co, hi = VAQUERO, NARANJA; M_ = 0 * G.C
    def gasta(d, m): d.tejido(m, co, 'vaquero', 0, 7, 5); d.col *= (1 + .30 * np.clip(ruido(d.g, (AL, AN), 120), -.6, 1.6) * m)[..., None]
    for q in (1, -1):
        m = _sobre(G, q, 74, 92, 120, 0, ENTERA); gasta(G, m); M_ = np.maximum(M_, m); G.costura([(CX + q * 60, 430), (CX + q * 446, 430)], 6, hi); [G.costura([(CX + q * a, 560), (CX + q * b, 1120)], 6, hi) for a, b in ((150, 128), (262, 190))]; G.hilvan(m, 13, 13, 9, hi, 1.0 * (G.F < 1150)); G.hilvan(m, 66, 13, 9, hi, 1.0 * (G.F > 340) * (G.F < 1120) * (np.abs(G.C - CX) < 250))
        x = CX + q * 212; bolsillo(G, [(x - 66, 445), (x + 66, 445), (x + 62, 566), (x, 590), (x - 62, 566)], co * 1.05, 'vaquero', (x - 72, x + 72, 420, 486), hi, 6, LATON * .9)
        z = m * (G.F > 1130); G.tejido(z, co * .95, 'vaquero', 6, 6, 4); G.hilvan(z, 9, 13, 9, hi); [G.boton(CX + q * (92 + 6 * (y - 500) / 600), y, 11, LATON * .85) for y in (500, 640, 780, 920, 1060, 1186)]
    n = contorno_torso(B); gasta(B, n); B.costura([(20, 400)] + bez((20, 400), (300, 440), (660, 440), (940, 400), 20), 6, hi); [B.costura([(CX + q * 210, 432), (CX + q * 120, 1120)], 6, hi) for q in (1, -1)]; z = n * (B.F > 1130); B.tejido(z, co * .95, 'vaquero', 6, 6, 4); B.hilvan(z, 9, 13, 9, hi); [B.tejido(B.poli([(CX + q * 150, 1160), (CX + q * 270, 1160), (CX + q * 270, 1204), (CX + q * 150, 1204)]), co, 'vaquero', 12, 5, 4) for q in (1, -1)]
    D, E, f_, b_ = _debajo(CAM, M_, n); p1 = tela_hoy(1.12, .010, .012, .008, 1.03, 1.02, .9, 75); p2 = tela_hoy(1.125, .024, .020, .022, 1.05, 1.09, 2.2, 76, encima=p1)
    def cu(d, m): d.tejido(m, co * 1.02, 'vaquero', 0, 5, 3); d.hilvan(m, 10, 13, 9, hi, 1.0 * (d.F > 150))
    def mas(k, p): cuello_solapa(k, 'c', cu, .036, lambda t: np.interp(t, [0, 20, 60, 120, 180], [.225, .22, .125, .105, .115]), 17, (1220, 1300, .72), .020)
    torso_hoy(k, 'Camisa_Aldea_Vaquera', [('fb', D, E, f_, b_, p1, (1900, 700), 3), ('gh', G, B, M_, n, p2, (4800, 3800), 8)], mas)


def bomber(k):
    """Cazadora universitaria de paño con letra bordada, corchetes y canalé a rayas."""
    CAM = _camiseta(BLANCO, sem=291); G, B = Tela(AN, AL, 293), Tela(AN, AL, 294); co, am = np.array([.05, .12, .42]), np.array([.72, .52, .08]); M_ = 0 * G.C; ry = ((22, 8, am), (56, 8, am))
    for q in (1, -1):
        m = _sobre(G, q, 26 if q < 0 else 6, 26 if q < 0 else 4, 130, 0, ENTERA); G.tejido(m, co, 'lana', 5 * (q > 0), 7, 5); M_ = np.maximum(M_, m); _canale_bajo(G, m, 1130, co * .85, ry); G.hilvan(m, 12, 12, 8, am, 1.0 * (G.F < 1120) * (np.abs(G.C - CX) < 250)); _r = G.poli([(CX + q * 176, 850), (CX + q * 200, 850), (CX + q * 296, 1010), (CX + q * 272, 1018)]); G.tejido(_r, np.array([.34, .20, .10]), 'cuero', 7, 5, 3); G.hilvan(_r, 5, 11, 7, HILO)
    for y in range(400, 1110, 116): G.boton(CX + 32, y, 12, ACERO * 1.05, 'plata')
    x, y = CX + 214, 520                             # la A de fieltro, con su sombra
    for c, w, nv in ((BLANCO, 38, 2.5), (am, 22, 5)): [G.trazo(s, w, nv, None, c, 'tela', .4) for s in ([(x - 62, y + 74), (x, y - 74), (x + 62, y + 74)], [(x - 38, y + 26), (x + 38, y + 26)])]
    n = contorno_torso(B); B.tejido(n, co, 'lana', 0, 6, 4); _sisas(B, am); _canale_bajo(B, n, 1130, co * .85, ry); [B.trazo(bez((CX - 210, 420 + e), (CX - 90, 330 + e), (CX + 90, 330 + e), (CX + 210, 420 + e), 30), w, 5, None, c, 'tela', .4) for e, w, c in ((0, 34, BLANCO), (0, 20, am))]; [B.trazo([(CX - 60 + 40 * i, 560), (CX - 60 + 40 * i, 640)], 22, 5, None, BLANCO, 'tela', .4) for i in range(4)]
    D, E, f_, b_ = _debajo(CAM, M_, n); p1 = tela_hoy(1.12, .010, .012, .008, 1.03, 1.02, .9, 75); p2 = tela_hoy(1.115, .032, .014, .026, 1.10, 1.15, 1.8, 77, encima=p1)
    def cu(d, m): d.tejido(m, co * .85, 'canale', 0, 6, 4); [d.tejido(m * (np.abs(d.F - y) < 14), am, 'canale', 1, 2, 0) for y in (60, 130)]
    def mas(k, p): cuello_alto(k, 'c', cu, .034, 11, (1220, 1300, .72), .022, .002, .003)
    torso_hoy(k, 'Camisa_Aldea_Bomber', [('fb', D, E, f_, b_, p1, (1900, 700), 3), ('gh', G, B, M_, n, p2, (5000, 3800), 8)], mas)


def motera(k):
    """Chupa de cuero negro: cremallera cruzada, solapas con corchetes, hombreras y cinturón en el bajo."""
    CAM = _camiseta(np.array([.62, .62, .62]), sem=295, ancho=150, hondo=110); G, B = Tela(AN, AL, 297), Tela(AN, AL, 298); co = np.array([.085, .080, .082]); cu_ = lambda d, m, c=co, n=0, b=8, ca=6: d.tejido(m, c, 'cuero', n, b, ca, .25, 'cuero'); hi = co * 2.4
    corte = [(CX + 150, 60)] + bez((CX + 150, 60), (CX + 150, 230), (CX + 140, 340), (CX + 128, 440), 14) + [(CX + 40, 800), (CX - 10, 1249)]
    izq = G.poli([(CX - 150, -20)] + bez((CX - 150, -20), (CX - 146, 190), (CX - 90, 330), (CX + 20, 520), 16) + [(CX + 40, 800), (CX - 10, 1249), (CX - 446, 1249), (CX - 446, -20)]); der = G.poli([(CX + 150, -20)] + [(x + 3, y) for x, y in corte[1:]] + [(CX + 446, 1249), (CX + 446, -20)]); cu_(G, izq); cu_(G, der, co, 8); M_ = np.maximum(izq, der)
    for q, P in ((-1, [(CX - 150, 40), (CX - 262, 200), (CX - 316, 330), (CX - 210, 372), (CX - 60, 520), (CX - 30, 500), (CX - 96, 330), (CX - 140, 190)]), (1, [(CX + 150, 40), (CX + 262, 200), (CX + 330, 330), (CX + 226, 380), (CX + 128, 560), (CX + 112, 520), (CX + 136, 330), (CX + 148, 190)])): l = G.poli(P); cu_(G, l, co * 1.25, 18, 9, 7); G.hilvan(l, 9, 12, 8, hi); [G.boton(CX + q * a, b, 8, ACERO, 'plata') for a, b in ((286, 312), (234, 214))]
    cremallera(G, corte[8:], NEGRO, ACERO * 1.1, 28, .12); cremallera(G, [(CX - 330, 800), (CX - 200, 900)], NEGRO, ACERO, 24, .06); cremallera(G, [(CX + 330, 830), (CX + 200, 930)], NEGRO, ACERO, 24, .06); cremallera(G, [(CX - 330, 560), (CX - 180, 520)], NEGRO, ACERO, 22, .06); [G.costura(bez((CX + q * 330, 480), (CX + q * 290, 700), (CX + q * 280, 900), (CX + q * 300, 1130), 24), 7, hi) for q in (1, -1)]
    G.correa_([(20, 1190), (940, 1190)], 62, co * 1.05, .42, M_, 8, 0, ACERO); [G.correa_([(CX + q * x, 1140), (CX + q * x, 1238)], 24, co * 1.2, None, M_, 14) for q in (1, -1) for x in (130, 330)]
    n = contorno_torso(B); cu_(B, n); B.costura(bez((20, 380), (300, 430), (660, 430), (940, 380), 24), 7, hi); [B.costura(bez((CX + q * 260, 424), (CX + q * 200, 700), (CX + q * 170, 900), (CX + q * 180, 1140), 24), 7, hi) for q in (1, -1)]; B.costura([(CX, 430), (CX, 1140)], 7, hi); B.correa_([(20, 1190), (940, 1190)], 62, co * 1.05, None, n, 8)
    D, E, f_, b_ = _debajo(CAM, M_, n); p1 = tela_hoy(1.13, .010, .010, .008, 1.05, 1.05, .35, 75); p2 = tela_hoy(1.125, .020, .018, .020, 1.04, 1.10, 3.0, 78, encima=p1)
    def cu(d, m): cu_(d, m, co * 1.12, 0, 6, 4); d.hilvan(m, 12, 12, 8, hi, 1.0 * (d.F > 150))
    def mas(k, p):
        cuello_solapa(k, 'c', cu, .040, lambda t: np.interp(t, [0, 24, 60, 120, 180], [.215, .215, .125, .105, .115]), 27, (1220, 1300, .72), .020)
        def hombreras(k):
            R = k.rect((1220, 1660, 500, 160), lambda d, m: (d.tejido(m, co * 1.2, 'cuero', 0, 1, 0, .2, 'cuero'), d.hilvan(m, 14, 12, 8, hi), d.boton(440, 80, 15, ACERO, 'plata')))
            for i, s in enumerate((1, -1)): k.tira(f'charretera{i}', lambda U, V, s=s: p((s * (90 + (V - .5) * 26)) / 360. % 1., .115 + .125 * U, .013 + .004 * np.sin(np.pi * U)), (11, 5), (81, 21), R)
        return [hombreras]
    torso_hoy(k, 'Camisa_Aldea_Motera', [('fb', D, E, f_, b_, p1, (1500, 500), 3), ('gh', G, B, M_, n, p2, (5600, 4000), 8)], mas)


def _acolcha(d, m, y0, paso, col, alto=24, y1=9999):
    """Plumón: rollos cosidos, con arruguitas que salen de la costura."""
    t = np.clip((d.F - y0) / paso, 0, None); f = t - np.floor(t); b = np.sqrt(np.clip(np.sin(np.pi * f), 0, 1)); g = ndi.gaussian_filter(d.g.normal(size=(d.AL, d.AN)), (13, 2.6)) * 15; ar = np.clip(g, -2, 2) * (1 - b)**.8; d.tejido(m, col, 'nailon', 0, 8, 6, 0, 'cuero'); z = (m > .5) * (d.F < y1); d.h += z * (alto * b + 5.5 * ar + 2.0 * ruido(d.g, (d.AL, d.AN), 30) * b); d.col *= (1 - z * (.42 * np.clip(1 - b * 1.5, 0, 1) - .10 * ar * .6))[..., None]


def plumifero(k):
    """Chaquetón de plumas granate, con canesú oscuro, cuello alto y cremallera."""
    co = np.array([.33, .055, .06]); G, B = Tela(AN, AL, 301), Tela(AN, AL, 302); m = contorno_torso(G)
    for d in (G, B):
        _acolcha(d, m, 180, 132, co); z = m * (d.F < 312); _acolcha(d, z, 48, 132, co * .45); d.tejido(m * (np.abs(d.F - 312) < 7), NEGRO, 'sarga', 10, 3, 2)
    for q in (1, -1): cremallera(G, [(CX + q * 300, 905), (CX + q * 206, 1066)], co * .3, NEGRO * 3, 26, .05)
    v = G.poli([(CX - 26, -9), (CX + 26, -9), (CX + 26, 1249), (CX - 26, 1249)]); G.tejido(v, co * .7, 'nailon', 10, 6, 6, 0, 'cuero'); cremallera(G, [(CX, 0), (CX, 1240)], NEGRO, ACERO, 26, .10); t = G.poli([(CX + 150, 470), (CX + 214, 470), (CX + 214, 512), (CX + 150, 512)]); G.tejido(t, BLANCO, 'sarga', 24, 4, 3); G.trazo([(CX + 164, 500), (CX + 182, 482), (CX + 200, 500)], 4, 2, None, co, 'tela')
    p = Pano(tela_hoy(1.085, .036, .026, .036, 1.03, 1.05, 3.0, 79).F, fino=1.5)
    def cu(d, m): _acolcha(d, m, -6, 134, co * .45, 26); d.tejido(1.0 * (np.abs(d.C - 550) < 22) * m, co * .7, 'nailon', 8, 5, 4)
    def mas(k, p): cuello_alto(k, 'c', cu, .064, 3, (8, 1300, 1.2), .030, .010, .006, 2600, 8)
    torso_hoy(k, 'Camisa_Aldea_Plumifero', [('fb', G, B, m > .5, m > .5, p, (7000, 5200), 10)], mas)


# ---------------------------------------------------------------------------- traje, gabardina, bata, chaleco de obra y franela
def _corbata(D, col, rayas=None, largo=880):
    """Nudo y pala de la corbata, dibujados sobre la camisa."""
    p = D.poli(espejar([(16, 176), (30, 420), (43, largo - 40), (0, largo)], CX)); D.tejido(p, col, 'sarga', 9, 8, 6, 0, 'cuero'); n = D.poli(espejar([(27, 104), (17, 180), (0, 188), (0, 104)], CX)); D.tejido(n, np.asarray(col) * 1.08, 'sarga', 17, 9, 7, 0, 'cuero')
    if rayas is not None: z = (((D.C + D.F * .8) % 46) < 9) * 1.0; [D._capa(z * (dentro(q) > 2), np.asarray(rayas) * np.ones((AL, AN, 1)), tela=1.0) for q in (p, n)]


def _camisa_vestir(col=BLANCO, sem=305, corbata=None, rayas=None, clase='jersey'):
    D, E = Tela(AN, AL, sem), Tela(AN, AL, sem + 1); m = contorno_torso(D); O, Q = escote(D, 92, 66), escote(E, 104, 26)
    for d in (D, E): d.tejido(m, col, clase, 0, 3, 0)
    t = D.poli([(CX - 26, 0), (CX + 26, 0), (CX + 26, 1249), (CX - 26, 1249)]); D.tejido(t, col, clase, 4, 3, 2); D.hilvan(t, 6, 12, 7, np.asarray(col) * .7); botones(D, CX, range(150, 1200, 118), 8, np.asarray(col) * .92); corbata is not None and _corbata(D, corbata, rayas); return D, E, (O < .5) & (m > .5), (Q < .5) & (m > .5)


def _cuello_camisa(k, col, at, letra='k', clase='jersey', sep=.008, abre=5, alto=.028):
    def cu(d, m): d.tejido(m, col, clase, 0, 4, 2); d.hilvan(m, 9, 11, 7, np.asarray(col) * .7, 1.0 * (d.F > 160))
    cuello_solapa(k, letra, cu, alto, lambda t: np.interp(t, [0, 14, 40, 90, 180], [.170, .170, .095, .078, .078]), abre, at, sep, 1800, 3, 1.5, .035)


def _solapas(G, q, col, clase, pico, hondo, nivel=14, x0=150, muesca=True, hilo=None):
    """Solapa de sastre: del cuello al botón, con su muesca."""
    P = [(CX + q * x0, 20)] + bez((CX + q * x0, 20), (CX + q * x0 * .98, 200), (CX + q * x0 * .62, hondo * .6), (CX + q * 8, hondo), 20) + bez((CX + q * 14, hondo), (CX + q * pico * .8, hondo * .82), (CX + q * pico * .98, hondo * .64), (CX + q * pico, hondo * .44), 14) + ([(CX + q * (pico - 62), hondo * .425), (CX + q * (pico - 26), hondo * .34), (CX + q * (x0 + 76), 30)] if muesca else [(CX + q * (x0 + 80), 30)]); l = G.poli(P); G.tejido(l, np.asarray(col) * 1.12, clase, nivel, 8, 7); hilo is not None and G.hilvan(l, 9, 12, 8, hilo); return l


def americana(k):
    """Traje: americana entallada de dos botones, camisa blanca, corbata y pañuelo de bolsillo."""
    co = MARINO; CAM = _camisa_vestir(BLANCO, 305, np.array([.38, .045, .06]), np.array([.60, .46, .36])); G, B = Tela(AN, AL, 307), Tela(AN, AL, 308); M_ = 0 * G.C
    for q in (-1, 1):
        x = 12 if q > 0 else -20; m = G.poli([(CX + q * 150, -20)] + bez((CX + q * 150, -20), (CX + q * 146, 200), (CX + q * 96, 380), (CX + q * (-x if q > 0 else 8), 660), 20) + [(CX - (12 if q > 0 else 4), 960)] + bez((CX + q * -8, 960), (CX + q * 4, 1080), (CX + q * 50, 1190), (CX + q * 130, 1249), 14) + [(CX + q * 446, 1249), (CX + q * 446, -20)]); G.tejido(m, co, 'sarga', 6 * (q > 0), 7, 6); M_ = np.maximum(M_, m); _solapas(G, q, co, 'sarga', 236, 660, 15 + 5 * (q > 0), hilo=co * .55)
        G.costura(bez((CX + q * 210, 470), (CX + q * 176, 640), (CX + q * 170, 780), (CX + q * 196, 940), 20), 4, co * .55, 3, False); t = G.poli([(CX + q * 150, 905), (CX + q * 320, 885), (CX + q * 322, 945), (CX + q * 152, 966)]); G.tejido(t, co * 1.08, 'sarga', 10, 6, 5); G.hilvan(t, 6, 11, 7, co * .55)
    botones(G, CX + 6, (712, 866), 13, NOGAL * .8); b = G.poli([(CX + 176, 470), (CX + 282, 455), (CX + 284, 480), (CX + 178, 496)]); G.tejido(b, co * 1.1, 'sarga', 9, 5, 4); pa = G.poli([(CX + 190, 474), (CX + 204, 428), (CX + 226, 452), (CX + 244, 420), (CX + 270, 462)]); G.tejido(pa, BLANCO, 'jersey', 8, 5, 4)
    n = contorno_torso(B); B.tejido(n, co, 'sarga', 0, 6, 4); B.costura([(CX, 40), (CX, 1240)], 4, co * .5, 4, False); [B.costura(bez((CX + q * 300, 480), (CX + q * 210, 700), (CX + q * 200, 900), (CX + q * 230, 1240), 24), 4, co * .55, 3, False) for q in (1, -1)]
    D, E, f_, b_ = _debajo(CAM, M_, n, 40); p1 = tela_hoy(1.12, .008, .008, .007, 1.04, 1.03, .5, 80); p2 = tela_hoy(1.045, .019, .030, .021, 1.02, 1.02, 3.5, 81, encima=None)
    def cu(d, m): d.tejido(m, co * 1.12, 'sarga', 0, 5, 3)
    def mas(k, p): _cuello_camisa(k, BLANCO, (1220, 1300, .72)); cuello_solapa(k, 'c', cu, .024, lambda t: np.interp(t, [0, 40, 60, 90, 180], [.17, .165, .135, .105, .100]), 42, (1220, 1660, .72), .020, 1600, 5, .4)
    torso_hoy(k, 'Camisa_Aldea_Americana', [('fb', D, E, f_, b_, _estira(p1, 1.12, 1.045), (2000, 500), 3), ('gh', G, B, M_, n, p2, (5200, 4000), 8)], mas)


def _estira(p, y0, y1):
    """La tela de dentro acaba más arriba que la de fuera: se alarga hacia abajo para que las filas de ambas coincidan."""
    F = p.F; n = F.shape[0]; d = np.linalg.norm(np.diff(F, axis=0), axis=2).mean(1).cumsum()[-1]; e = max(int(round(n * (y0 - y1) / d)), 1); x = F[-1:] + np.array([0, 0, -1.]) * (np.arange(1, e + 1) * (y0 - y1) / e)[:, None, None]; G = np.concatenate([F, x]); return Pano(np.stack([ndi.zoom(G[..., i], (n / G.shape[0], 1), order=1) for i in range(3)], -1))


def gabardina(k):
    """Gabardina cruzada color arena: doble botonadura, hombreras, tapeta en el pecho y jersey de cuello alto debajo."""
    co, hi = CARAMELO, CARAMELO * .55; CAM = _camisa_vestir(BLANCO, 311); G, B = Tela(AN, AL, 313), Tela(AN, AL, 314); M_ = 0 * G.C; bo = np.array([.16, .09, .05])
    for q in (-1, 1):
        m = G.poli([(CX + q * 140, -20)] + bez((CX + q * 140, -20), (CX + q * 136, 160), (CX + q * 60, 330), (CX - q * 60, 520), 18) + [(CX - q * 118 if q > 0 else CX + 100, 620), (CX - q * 118 if q > 0 else CX + 100, 1249), (CX + q * 446, 1249), (CX + q * 446, -20)]); G.tejido(m, co, 'sarga', 9 * (q > 0), 8, 6); M_ = np.maximum(M_, m); G.hilvan(m, 11, 12, 8, hi, 1.0 * (np.abs(G.C - CX) < 240))
        l = G.poli([(CX + q * 140, 20)] + bez((CX + q * 140, 20), (CX + q * 136, 160), (CX + q * 60, 330), (CX - q * 56, 520), 18) + [(CX + q * 110, 560), (CX + q * 286, 400), (CX + q * 210, 340), (CX + q * 236, 250), (CX + q * 214, 30)]); G.tejido(l, co * 1.08, 'sarga', 16 + 6 * (q > 0), 8, 7); G.hilvan(l, 10, 12, 8, hi); b = G.poli([(CX + q * 190, 905), (CX + q * 226, 885), (CX + q * 292, 1040), (CX + q * 256, 1060)]); G.tejido(b, co * 1.05, 'sarga', 10, 6, 5); G.hilvan(b, 7, 11, 7, hi)
    t = G.poli([(CX - 446, 60), (CX - 230, 60), (CX - 180, 420), (CX - 250, 560), (CX - 446, 560)]); G.tejido(t, co * 1.03, 'sarga', 9, 7, 6); G.hilvan(t, 9, 12, 8, hi)
    for y in (640, 800, 960): [botones(G, CX + x, (y,), 14, bo) for x in (-84, 74)]
    n = contorno_torso(B); B.tejido(n, co, 'sarga', 0, 6, 4); B.costura([(CX, 500), (CX, 1240)], 6, hi); c = B.poli([(-9, -9), (969, -9), (969, 500)] + bez((960, 500), (700, 590), (260, 590), (0, 500), 24)) * n; B.tejido(c, co * 1.03, 'sarga', 9, 8, 7); B.hilvan(c, 10, 12, 8, hi)
    D, E, f_, b_ = _debajo(CAM, M_, n); p1 = tela_hoy(1.175, .008, .008, .007, 1.04, 1.03, .5, 80); p2 = tela_hoy(1.16, .022, .020, .024, 1.04, 1.06, 2.2, 82, encima=p1)
    def cu(d, m): d.tejido(m, co * 1.08, 'sarga', 0, 6, 4); d.hilvan(m, 11, 12, 8, hi, 1.0 * (d.F > 150))
    def mas(k, p):
        cuello_solapa(k, 'c', cu, .044, lambda t: np.interp(t, [0, 26, 60, 120, 180], [.235, .235, .135, .115, .125]), 24, (1220, 1300, .72), .022); _cuello_camisa(k, BLANCO, (1220, 1660, .72))
        def hombreras(k):
            R = k.rect((1220, 1998, 500, 48), lambda d, m: (d.tejido(m, co * 1.05, 'sarga', 0, 1, 0), d.hilvan(m, 7, 12, 8, hi), d.boton(450, 24, 12, bo, 'tela')))
            for i, s in enumerate((1, -1)): k.tira(f'charretera{i}', lambda U, V, s=s: p((s * (90 + (V - .5) * 26)) / 360. % 1., .115 + .125 * U, .013 + .004 * np.sin(np.pi * U)), (11, 5), (81, 21), R)
        return [hombreras]
    torso_hoy(k, 'Camisa_Aldea_Gabardina', [('fb', D, E, f_, b_, p1, (1500, 500), 3), ('gh', G, B, M_, n, p2, (5600, 4000), 8)], mas)


def bata(k):
    """Bata blanca abierta sobre el pijama verde azulado, con bolígrafos, identificación y fonendo."""
    co, pi, hi = BLANCO * 1.02, np.array([.045, .27, .26]), BLANCO * .62; CAM = _camiseta(pi, 'sarga', 150, 200, 317, False); D0 = CAM[0]; v = D0.poli(espejar([(152, -20), (96, 90), (0, 236), (0, 268), (116, 110), (178, -20)], CX)); D0.tejido(v, pi * 1.12, 'sarga', 5, 5, 3); D0.hilvan(v, 6, 11, 7, pi * .6)
    v0 = D0.poli(espejar([(150, -30), (92, 90), (0, 236)], CX)); CAM = (CAM[0], CAM[1], (contorno_torso(D0) > .5) & (v0 < .5), CAM[3]); G, B = Tela(AN, AL, 319), Tela(AN, AL, 320); M_ = 0 * G.C
    for q in (1, -1):
        m = _sobre(G, q, 74, 64, 150, 0, ENTERA); G.tejido(m, co, 'sarga', 0, 7, 5); M_ = np.maximum(M_, m); _solapas(G, q, co * .95, 'sarga', 262, 620, 12, 150, hilo=hi); G.hilvan(m, 11, 12, 8, hi, 1.0 * (G.F > 560) * (np.abs(G.C - CX) < 240)); botones(G, CX + q * 92, (720, 880, 1040) if q > 0 else (), 12, BLANCO * .8)
    b = bolsillo(G, [(CX + 176, 520), (CX + 306, 520), (CX + 306, 660), (CX + 176, 660)], co, 'sarga', None, hi, 6)
    for i, c in enumerate((np.array([.06, .16, .45]), ROJO2, NEGRO)): G.trazo([(CX + 200 + 20 * i, 486), (CX + 200 + 20 * i, 560)], 9, 9, None, c, 'cuero'); G.trazo([(CX + 200 + 20 * i, 492), (CX + 200 + 20 * i, 548)], 3, 5, None, ACERO, 'plata')
    t = G.poli([(CX - 300, 560), (CX - 190, 560), (CX - 190, 690), (CX - 300, 690)]); G.tejido(t, BLANCO, 'nailon', 12, 5, 4, 0, 'cuero'); G._capa(G.poli([(CX - 300, 560), (CX - 190, 560), (CX - 190, 588), (CX - 300, 588)]), np.array([.05, .30, .45]) * np.ones((AL, AN, 1)), cuero=1.0); G._capa(G.poli([(CX - 288, 600), (CX - 248, 600), (CX - 248, 650), (CX - 288, 650)]), np.array([.45, .32, .24]) * np.ones((AL, AN, 1)), cuero=1.0); [G._capa(G.poli([(CX - 238, y), (CX - 200, y), (CX - 200, y + 6), (CX - 238, y + 6)]), NEGRO * np.ones((AL, AN, 1)), cuero=1.0) for y in (608, 626, 644)]; G.trazo([(CX - 245, 536), (CX - 245, 566)], 12, 12, None, ACERO, 'plata')
    n = contorno_torso(B); B.tejido(n, co, 'sarga', 0, 6, 4); B.costura([(CX, 440), (CX, 1240)], 6, hi); B.costura(bez((20, 380), (300, 430), (660, 430), (940, 380), 24), 6, hi)
    D, E, f_, b_ = _debajo(CAM, M_, n); p1 = tela_hoy(1.175, .010, .012, .008, 1.03, 1.02, .9, 75); p2 = tela_hoy(1.16, .024, .022, .022, 1.05, 1.07, 1.4, 83, encima=p1)
    def cu(d, m): d.tejido(m, co * .97, 'sarga', 0, 5, 3); d.hilvan(m, 10, 12, 8, hi, 1.0 * (d.F > 150))
    def mas(k, p):
        cuello_solapa(k, 'c', cu, .028, lambda t: np.interp(t, [0, 40, 60, 90, 180], [.19, .18, .145, .11, .105]), 38, (1220, 1300, .72), .020, 1700, 5, .4)
        def fonendo(k):
            R, H = k.rect((1220, 1660, 500, 80), lambda d, m: d.tejido(m, np.array([.05, .20, .34]), 'nailon', 0, 1, 0, 0, 'cuero')), k.rect((1220, 1760, 300, 200), lambda d, m: d.placa(m, 0, 1, 0, 'plata', ACERO * 1.1 * np.ones((200, 300, 1)))); pt = lambda g, v, h=.030: p(g / 360. % 1., v, h)
            nuca = [pt(g, .075, .036) for g in (100, 130, 160, 180, 200, 230, 260)]; a = [pt(12, .56), pt(17, .48), pt(27, .38), pt(38, .28), pt(54, .17, .032), pt(78, .095, .036)]; b = [pt(-78, .095, .036), pt(-54, .17, .032), pt(-38, .28), pt(-28, .38), pt(-20, .46), pt(-10, .52)]; Q = np.array(a + nuca + b); s = np.linspace(0, 1, len(Q)); C = Pch(s, Q)(np.linspace(0, 1, 60)); k.tira('tubo', cordon(C, .0042), (61, 9), (301, 25), R)
            f0 = pt(12, .575, .032); n = np.array([0, -1., 0.]); k.tira('campana', lambda U, V: f0 + np.stack([np.interp(U, [0, .25, .5, .8, 1], [.002, .021, .021, .013, .004]) * np.cos(2 * np.pi * V), np.interp(U, [0, .25, .5, .8, 1], [-.010, -.010, -.002, .004, .006]), np.interp(U, [0, .25, .5, .8, 1], [.002, .021, .021, .013, .004]) * np.sin(2 * np.pi * V)], -1), (9, 21), (61, 81), H)
            z = pt(-10, .52); [k.tira(f'oliva{i}', cordon(np.array([z, z + np.array([s * .012, -.004, -.035]), z + np.array([s * .026, -.002, -.080]), z + np.array([s * .016, -.002, -.110])]), [.0030, .0030, .0032, .0062]), (10, 8), (61, 21), H) for i, s in enumerate((1, -1))]
        return [fonendo]
    torso_hoy(k, 'Camisa_Aldea_Bata', [('fb', D, E, f_, b_, p1, (2200, 500), 3), ('gh', G, B, M_, n, p2, (4800, 3800), 7)], mas)


def _franela(sem, cierra=True):
    """Camisa de cuadros abotonada: (dibujos, máscaras)."""
    D, E = Tela(AN, AL, sem), Tela(AN, AL, sem + 1); m = contorno_torso(D); O, Q = escote(D, 96, 84), escote(E, 104, 26); cuadros(D, m); cuadros(E, m); [_sisas(d, HILO * .6) for d in (D, E)]; t = D.poli([(CX - 28, 0), (CX + 28, 0), (CX + 28, 1249), (CX - 28, 1249)]); D.h += 5 * suave(0, 5, dentro(t)) * t; D._entintar(np.where(np.abs(D.C - CX) < 60, dentro(t), 0) * 1.0, 1.5, .4); D.hilvan(t, 6, 12, 7, HILO * .8); botones(D, CX, range(150, 1200, 118), 9, HILO)
    for q in (1, -1):
        x = CX + q * 206; b = D.poli([(x - 62, 470), (x + 62, 470), (x + 62, 600), (x, 626), (x - 62, 600)]); D.h += 6 * suave(0, 6, dentro(b)); D.hilvan(b, 6, 12, 7, HILO * .8); a = D.poli([(x - 66, 452), (x + 66, 452), (x + 66, 500), (x, 520), (x - 66, 500)]); D.h += 6 * suave(0, 6, dentro(a)); D.hilvan(a, 6, 12, 7, HILO * .8); botones(D, x, (500,), 8, HILO)
    return D, E, (O < .5) & (m > .5), (Q < .5) & (m > .5)


def _cuello_cuadros(k, at, sep=.012):
    def cu(d, m): cuadros(d, m); d.hilvan(m, 10, 12, 7, HILO * .8, 1.0 * (d.F > 160))
    cuello_solapa(k, 'k', cu, .032, lambda t: np.interp(t, [0, 14, 40, 90, 180], [.225, .225, .145, .115, .115]), 6, at, sep, 1800, 4, 1.4, .040)


def franela(k):
    """Camisa de franela a cuadros con dos bolsillos."""
    D, E, a, b = _franela(323); p = tela_hoy(1.10, .016, .020, .013, 1.10, 1.10, .5, 84, suelto=True); torso_hoy(k, 'Camisa_Aldea_Franela', [('fb', D, E, a, b, p, (5000, 3800), 3)], lambda k, p: _cuello_cuadros(k, (8, 1300, 1.0)))


def chaleco_obra(k):
    """Chaleco amarillo de alta visibilidad con bandas reflectantes, sobre camisa de cuadros."""
    CAM = _franela(325); G, B = Tela(AN, AL, 327), Tela(AN, AL, 328); co, re, vi = np.array([.38, .62, .04]), np.array([.70, .71, .72]), np.array([.75, .26, .03]); M_ = 0 * G.C
    def banda(d, m, P):
        d.banda_tela(P, 92, vi, 'nailon', 5, m); q = d.banda_tela(P, 62, re, 'nailon', 8, m); w = (np.sin((d.C + d.F) * .42) > .55) | (np.sin((d.C - d.F) * .42) > .55); d.col[(q > .5) & w] *= .80
    for q in (1, -1):
        m = _sobre(G, q, 16 if q > 0 else 24, 14 if q > 0 else 22, 178, 0, (96, 180, 330)); G.tejido(m, co, 'nailon', 4 * (q > 0), 7, 5); banda(G, m, [(CX + q * 250, -20), (CX + q * 250, 700)]); [banda(G, m, [(CX, y), (CX + q * 460, y)]) for y in (720, 960)]; G.dobladillo(m, 14, vi, None, 3); M_ = np.maximum(M_, m)
        t = bolsillo(G, [(CX + q * 150, 1040), (CX + q * 320, 1040), (CX + q * 320, 1190), (CX + q * 150, 1190)], co * .95, 'nailon', None, vi, 6)
    cremallera(G, [(CX + 2, 470), (CX + 2, 1240)], NEGRO, BLANCO, 26, .02); r = G.poli([(CX - 330, 400), (CX - 200, 400), (CX - 200, 470), (CX - 330, 470)]); G.tejido(r, BLANCO, 'nailon', 12, 4, 3); [G._capa(G.poli([(CX - 318, y), (CX - 214, y), (CX - 214, y + 9), (CX - 318, y + 9)]), NEGRO * np.ones((AL, AN, 1)), tela=1.0) for y in (416, 434, 452)]
    n = _espalda(B, 178, 70, (96, 180, 330)); B.tejido(n, co, 'nailon', 0, 7, 5); [banda(B, n, [(CX + q * 330, -20), (CX - q * 260, 720)]) for q in (1, -1)]; [banda(B, n, [(-20, y), (980, y)]) for y in (720, 960)]; B.dobladillo(n, 14, vi, None, 3)
    p1 = tela_hoy(1.10, .012, .014, .009, 1.07, 1.06, .4, 85); p2 = tela_hoy(1.12, .026, .032, .024, 1.03, 1.05, 2.2, 86, encima=p1, suelto=True); D, E, a, b = CAM; q = lambda m, i: ndi.binary_erosion(m > .5, iterations=i); D, E, f_, b_ = D, E, a & ~q(M_, 46), b & ~q(n, 46)
    torso_hoy(k, 'Camisa_Aldea_Obra', [('fb', D, E, f_, b_, p1, (3000, 1600), 3), ('gh', G, B, M_, n, p2, (4600, 3600), 6)], lambda k, p: _cuello_cuadros(k, (1220, 1300, .72), .014))


# ---------------------------------------------------------------------------- mangas enteras (brazo y antebrazo en una pieza)
_br, _an = cuerpo(N['brazo'], liso_=1.2), cuerpo(N['antebrazo'], liso_=1.2)


def tela_brazo(hol=.014, hasta=-.298, sobra=.5, rigidez=.6, semilla=91, bajo=None, suelto=False, bajo_codo=0.0, polo=14):
    """Manga de arriba: nace cerrada sobre el hombro y llega hasta donde se diga."""
    bajo = hol if bajo is None else bajo; nv, nu = 80, 110; TH = np.broadcast_to(np.arange(nu) * 360 / nu, (nv, nu)); t = np.linspace(0, 1, nv); ang = rad(polo + (90 - polo) * np.clip(t / .22, 0, 1)); y = np.where(t < .22, .070 * np.cos(ang), np.interp(t, [.22, 1], [0, hasta])); Y = np.broadcast_to(y[:, None], (nv, nu)); f = lambda th, y: np.maximum(np.minimum(_br(th, np.clip(y, -.24, -.02)), .062), .048); h = np.interp(y, [hasta, -.15, -.06, 0, .066], [bajo, hol, .35 * hol + .0065, .009, .007]); fin = np.interp(y, [hasta, hasta + .07], [1, 0])[:, None] * (bajo_codo > 0); P = polar(TH, ((f(TH, Y) + h[:, None]) * (1 - fin) + (.050 + bajo_codo) * fin - (.0055 * suave(hasta + .012, hasta, Y) if bajo_codo else 0)) * np.where(t < .22, np.sin(ang), 1)[:, None], Y)
    s = np.zeros((nv, 1)); s[:20, 0] = 1; s[20:34, 0] = np.linspace(.9, .05, 14); s[-2:] = 0 if suelto else 1; A = np.interp(y, [hasta, 0], [1 + .05 * sobra, 1 + .03 * sobra]); B = np.interp(y, [hasta, min(hasta * .5, -.10), -.05, 0], [1 + .34 * sobra, 1 + .20 * sobra, 1 + .02 * sobra, 1]); TH, Y = np.meshgrid(np.arange(60) * 6., np.linspace(.03, hasta - .03, 60)); return Pano(simular(P, A, B, s, [solido(polar(TH, f(TH, Y), Y))], pasos=42, rigidez=rigidez, gravedad=.12, meneo=.0022, bulto=4, semilla=semilla))


def tela_ante(hol=.012, puno=.007, y1=-.258, sobra=.5, rigidez=.6, semilla=92, codo=.047):
    """Antebrazo: empieza con el codo redondo, que gira dentro de la manga de arriba."""
    nv, nu = 90, 110; TH = np.broadcast_to(np.arange(nu) * 360 / nu, (nv, nu)); t = np.linspace(0, 1, nv); ang = rad(8 + 82 * np.clip(t / .20, 0, 1)); y = np.where(t < .20, codo * np.cos(ang), np.interp(t, [.20, 1], [0, y1])); Y = np.broadcast_to(y[:, None], (nv, nu)); f = lambda th, y: np.maximum(np.minimum(_an(th, np.clip(y, -.27, -.02)), .050), .026 + .024 * suave(-.12, -.01, y)); h = np.interp(y, [y1, y1 + .035, y1 + .09, -.04, 0], [puno, puno + .003, hol, hol, hol * .8]); P = polar(TH, (f(TH, Y) + h[:, None]) * np.where(t < .20, np.sin(ang), 1)[:, None], Y)
    s = np.zeros((nv, 1)); s[:12] = 1; s[-3:] = 1; A = np.full(nv, 1 + .05 * sobra); B = np.interp(y, [y1, y1 + .08, -.10, 0], [1 + .30 * sobra, 1 + .30 * sobra, 1 + .16 * sobra, 1 + .20 * sobra]); TH, Y = np.meshgrid(np.arange(60) * 6., np.linspace(.03, y1 - .03, 60)); return Pano(simular(P, A, B, s, [solido(polar(TH, f(TH, Y), Y))], pasos=42, rigidez=rigidez, gravedad=.12, meneo=.0020, bulto=4, semilla=semilla))


def coloca(k, A):
    """Pone cada grupo de placas en su hueso antes de hornear (así las sombras son las de la prenda puesta)."""
    T = k.T; antes = T.antes
    def gira():
        antes()
        for p in T.piezas:
            M = A.get(p.get('grupo', ''))
            if M is not None:
                for q in ('lo', 'hi'): v = p[q]; p[q] = (v[0] @ M[:3, :3].T + M[:3, 3], v[1], v[2])
    T.antes = gira


def malla_en(f, y0, y1, M):
    a, b = malla_cuerpo(f, y0, y1); return a @ M[:3, :3].T + M[:3, 3], b


def empalma(alto, bajo, A, B, y1, escala=1.0, cae=.075):
    """Codo y rodilla: iguala el borde de la tela de arriba (hueso A, acaba en y1) y el arranque de la de abajo (hueso B) para que se vean como una sola. escala: lo que el estudio agranda la de abajo."""
    F, G = alto.F.copy(), bajo.F.copy(); cil = lambda P: (np.degrees(np.arctan2(P[..., 0], -P[..., 1])) % 360, np.hypot(P[..., 0], P[..., 1]), P[..., 2])
    t, r, y = cil(F); z = (y > y1 + .012) & (y < y1 + .040); q = np.arange(120) * 3.; ordena = lambda T, V: np.interp(q, *(lambda o: (np.concatenate([T[o] - 360, T[o], T[o] + 360]), np.concatenate([V[o]] * 3)))(np.argsort(T))); R = ndi.gaussian_filter1d(np.array([r[z][abs((t[z] - a + 180) % 360 - 180) < 9].mean() for a in q]), 2, mode='wrap'); en = lambda V, T: np.interp(T, np.append(q, 360), np.append(V, V[0]))
    w = 1 - suave(y1 + .018, y1 + .060, y); n = (r * (1 - w) + w * en(R, t)) * (1 - .10 * suave(y1 + .011, y1, y)); F[..., :2] *= (n / np.maximum(r, 1e-6))[..., None]
    M = np.linalg.inv(B) @ A; h = polar(q, R, np.full(120, y1 + .010)); H = h @ M[:3, :3].T + M[:3, 3]; th, rh, yh = cil(H); rh, yh = ordena(th, rh) / escala, ordena(th, yh) / escala
    t, r, y = cil(G); a, b = en(rh, t), en(yh, t); w = suave(b - cae, b - .008, y); n = np.where(y < b, r * (1 - w) + w * (a - .0004), np.minimum(r, a - .0004 - .006 * suave(b, b + .012, y))); G[..., :2] *= (n / np.maximum(r, 1e-6))[..., None]
    return Pano(F), Pano(G)


def _manga(k, nombre, pb, pa, brazo, ante, canto=4, tris=(4000, 3800), extra=None):
    """brazo(D, m) y ante(D, m): dibujos de las dos mitades (1100 columnas; la 550 mira al frente)."""
    pb, pa = empalma(pb, pa, hueso('UpperArm_L'), hueso('Forearm_L'), pb.F[..., 2].min()); D, E = Tela(1100, 800, 341), Tela(1100, 740, 342); m, n = np.ones((800, 1100)), np.ones((740, 1100)); m, n = (lambda r, z: z if r is None else r)(brazo(D, m), m), (lambda r, z: z if r is None else r)(ante(E, n), n)
    k.capa('m', D, m > .5, lambda c, f, h: pb(vu_(c), f / 800., h), 8, 8, 1.2, (0, 0, 1100, 800), tris[0], 2); k.capa('n', E, n > .5, lambda c, f, h: pa(vu_(c), f / 740., h), 8, 1010, 1.2, (0, 0, 1100, 740), tris[1], canto, '_ante'); k.abrir(); extra and extra(k)
    A, B = hueso('UpperArm_L'), hueso('Forearm_L'); coloca(k, {'': A, '_ante': B}); a, b = malla_en(lambda t, y: np.minimum(_br(t, y), .058), -.29, .0, A); k.cocer(nombre, {**par('UpperArm', A, '', np.linalg.inv(A)), **par('Forearm', B, '_ante', np.linalg.inv(B))}, (a, b), ao=.045)


def _sisa(d, hilo): d.costura([(825, 0), (825, d.AL)], 6, hilo, 4)


def manga_sudadera(k):
    co = np.array([.62, .63, .64])
    def a(d, m): d.tejido(m, co, 'jersey', 0, 1, 0); d.col *= (1 + .10 * ruido(d.g, m.shape, 2.4))[..., None]; _sisa(d, co * .6)
    def b(d, m): d.tejido(m, co, 'jersey', 0, 1, 0); d.col *= (1 + .10 * ruido(d.g, m.shape, 2.4))[..., None]; d.costura([(825, 150), (825, 640)], 6, co * .6, 4); z = 1.0 * (d.F > 640); d.tejido(z, co * .92, 'canale', 2, 5, 4); d.costura([(0, 640), (1100, 640)], 6, co * .5, 4, False)
    _manga(k, 'Manga_Aldea_Sudadera', tela_brazo(.022, sobra=1.0, bajo_codo=0.0196), tela_ante(.022, .006, sobra=1.1), a, b)


def manga_vaquera(k):
    co, hi = VAQUERO, NARANJA
    def f(d, m): d.tejido(m, co, 'vaquero', 0, 1, 0); d.col *= (1 + .26 * np.clip(ruido(d.g, m.shape, 110), -.6, 1.6))[..., None]
    def a(d, m): f(d, m); _sisa(d, hi)
    def b(d, m): f(d, m); d.costura([(825, 150), (825, 640)], 6, hi, 4); z = 1.0 * (d.F > 640); d.tejido(z, co * .95, 'vaquero', 6, 5, 4); d.hilvan(z, 9, 13, 9, hi); d.boton(780, 692, 13, LATON * .85)
    _manga(k, 'Manga_Aldea_Vaquera', tela_brazo(.016, sobra=.7, rigidez=1.6, bajo_codo=0.0148), tela_ante(.016, .010, sobra=.7, rigidez=1.6), a, b, 6)


def manga_bomber(k):
    co, am, cr = np.array([.05, .12, .42]), np.array([.72, .52, .08]), np.array([.70, .66, .58])
    def a(d, m): d.tejido(m, cr, 'cuero', 0, 1, 0, 0, 'cuero'); _sisa(d, cr * .6)
    def b(d, m): d.tejido(m, cr, 'cuero', 0, 1, 0, 0, 'cuero'); d.costura([(825, 150), (825, 640)], 6, cr * .6, 4); z = 1.0 * (d.F > 636); d.tejido(z, co * .85, 'canale', 2, 5, 4); [d.tejido(z * (np.abs(d.F - y) < 9), am, 'canale', 2, 2, 0) for y in (666, 706)]
    _manga(k, 'Manga_Aldea_Bomber', tela_brazo(.022, sobra=.9, rigidez=1.6, bajo_codo=0.0196), tela_ante(.022, .006, sobra=.9, rigidez=1.6), a, b, 5)


def manga_motera(k):
    co = np.array([.085, .080, .082]); hi = co * 2.4
    def a(d, m): d.tejido(m, co, 'cuero', 0, 1, 0, .2, 'cuero'); _sisa(d, hi)
    def b(d, m): d.tejido(m, co, 'cuero', 0, 1, 0, .2, 'cuero'); d.costura([(300, 150), (300, 736)], 6, hi, 4); q = d.poli([(420, 60), (690, 60), (690, 200), (420, 200)]); [d.costura([(0, y), (1100, y)], 6, hi, 5, False) for y in (190, 230)]; cremallera(d, [(800, 440), (800, 736)], NEGRO, ACERO, 26, .05); d.dobladillo(m, 16, None, 1.0 * (d.F > 600), 3, hi)
    _manga(k, 'Manga_Aldea_Motera', tela_brazo(.013, sobra=.8, rigidez=2.4, bajo_codo=0.0116), tela_ante(.012, .009, sobra=.9, rigidez=2.4), a, b, 7)


def manga_plumas(k):
    co = np.array([.33, .055, .06])
    def a(d, m): _acolcha(d, m, 40, 126, co, 24); z = 1.0 * (d.F < 166); _acolcha(d, z, 40, 126, co * .45, 24)
    def b(d, m): _acolcha(d, m, 148, 122, co, 24, 636); z = 1.0 * (d.F > 636); d.tejido(z, co * .45, 'canale', 0, 5, 4)
    f = lambda p: Pano(p.F, fino=1.5); _manga(k, 'Manga_Aldea_Plumas', f(tela_brazo(.024, sobra=.2, rigidez=3, bajo_codo=.021)), f(tela_ante(.024, .008, sobra=.25, rigidez=3, codo=.055)), a, b, 9, (5200, 5000))


def _manga_sastre(k, nombre, co, clase, hilo, hol=.012, camisa=True, sobra=.35, rig=2.2, trabilla=None, boton=NOGAL * .8):
    """Manga de chaqueta: cuatro botones en el puño y el puño de la camisa asomando."""
    def a(d, m): d.tejido(m, co, clase, 0, 1, 0); _sisa(d, hilo)
    def b(d, m):
        d.tejido(m, co, clase, 0, 1, 0); d.costura([(825, 150), (825, 740)], 6, hilo, 4); y = 676 if camisa else 740
        if camisa: z = 1.0 * (d.F > y); d.tejido(z, BLANCO, 'jersey', -9, 4, 3); d.costura([(0, y), (1100, y)], 5, co * .5, 5, False)
        if trabilla is not None: d.correa_([(0, 560), (1100, 560)], 44, trabilla, .30, None, 7, 0, NOGAL * 1.2)
        else: botones(d, 790, (520, 556, 592, 628), 9, boton)
    _manga(k, nombre, tela_brazo(hol, sobra=sobra, rigidez=rig, bajo_codo=hol * .8 + .002), tela_ante(hol, .010, -.262, sobra, rig), a, b, 6)


def manga_traje(k): _manga_sastre(k, 'Manga_Aldea_Traje', MARINO, 'sarga', MARINO * .5)
def manga_gabardina(k): _manga_sastre(k, 'Manga_Aldea_Gabardina', CARAMELO, 'sarga', CARAMELO * .55, .018, False, .6, 1.6, CARAMELO * 1.05)
def manga_bata(k): _manga_sastre(k, 'Manga_Aldea_Bata', BLANCO * 1.02, 'sarga', BLANCO * .62, .018, False, .7, 1.0, None, BLANCO * .8)


def manga_corta(k):
    """Manga de camiseta, suelta por encima del codo."""
    p = tela_brazo(.015, -.165, .45, .4, 93, .020, True, polo=3); D = Tela(1100, 520, 343); m = np.ones((520, 1100)); D.tejido(m, BLANCO, 'jersey', 0, 1, 0); _sisa(D, BLANCO * .7); [D.hilvan(m, w, 11, 7, BLANCO * .7, 1.0 * (D.F > 420) * (D.C > 45) * (D.C < 1055)) for w in (26, 34)]
    k.capa('m', D, m > .5, lambda c, f, h: p(vu_(c), f / 520., h), 8, 8, 1.84, (0, 0, 1100, 520), 3200, 3, forro=(8, 1100, 1000, 500)); k.abrir(); k.liso((8, 1100, 1000, 500), BLANCO * .8, 'jersey'); k.cocer('Manga_Aldea_Corta', par('UpperArm', hueso('UpperArm_L')), CUERPO_BRAZO())


def munequera(k):
    """Muñequera de rizo con dos rayas."""
    f = lambda th, y: np.maximum(_an(th, np.clip(y, -.262, -.18)), .025); P, TH, Y = tubo(lambda t, y: f(t, y) + .004 + .006 * np.sin(np.pi * np.clip((-.185 - y) / .075, 0, 1))**.6, -.185, -.260, 24, 110); p = Pano(P); D = Tela(1100, 260, 345); m = np.ones((260, 1100)); co = np.array([.05, .33, .62]); D.tejido(m, co, 'canale', 0, 8, 6); D.h += 1.8 * ruido(D.g, m.shape, 5); [D._capa(1.0 * (np.abs(D.F - y) < 13), BLANCO * D.hebra('canale')[0][..., None], tela=1.0) for y in (96, 164)]
    k.capa('m', D, m > .5, lambda c, f, h: p(vu_(c), f / 260., h), 8, 8, 1.84, (0, 0, 1100, 260), 1400, 6); k.abrir(); k.cocer('Manga_Aldea_Munequera', par('Forearm', hueso('Forearm_L')), CUERPO_ANTE())


PRENDAS = {q.__name__: q for q in (camiseta, tirantes, sudadera, vaquera, bomber, motera, plumifero, americana, gabardina, bata, franela, chaleco_obra, manga_sudadera, manga_vaquera, manga_bomber, manga_motera, manga_plumas, manga_traje, manga_gabardina, manga_bata, manga_corta, munequera)}
