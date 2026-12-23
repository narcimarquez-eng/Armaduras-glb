"""Las prendas de la aldea medieval (ver costura.py)."""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch

from costura import *  # noqa: F401,F403
from costura import _tr
from enrollar import reposo

AN, AL = 960, 1240                                 # delante y detrás del torso: 4,9 píxeles por grado y unos 0,53 mm por fila
CX = 480
MARCO = (6, 0, 954, 1240)
ROJO, VERDE, AZUL, OCRE = (np.array(c) for c in ((.46, .10, .08), (.16, .26, .11), (.10, .17, .32), (.58, .38, .12)))
PAJA = np.array([.74, .55, .24])


# ---------------------------------------------------------------------------- telas simuladas
def tela_torso(hol=((1.16, .012), (1.215, .012), (1.27, .026), (1.5, .016), (1.72, .006)), ancho=((1.16, 1.03), (1.24, 1.14), (1.45, 1.09), (1.62, 1.03)), largo=((1.16, 1), (1.215, 1.05), (1.26, 1.28), (1.42, 1.16), (1.62, 1.04)), rigidez=.4, semilla=1, pasos=40, y1=1.16, baja=1.215, encima=None):
    """Camisa o chaleco: del cuello a la cadera, sujeto en el cuello, los hombros y la cintura."""
    en = lambda t: (lambda y: np.interp(y, *zip(*t))); P = meridianos(170, 118, y1, en(hol)); Y = P[..., 2]; y = Y[:, 0]; th = np.arange(170) * 360 / 170
    s = np.zeros(P.shape[:2]); s[:3] = 1; s[Y < baja] = 1; s[(Y > 1.655) & (np.abs(np.sin(rad(th)))[None] > .72)] = 1; s[Y > 1.705] = 1
    cu = solido(meridianos(80, 70, 1.10, lambda y: -.001 + 0 * y))
    if encima is not None: cu = solido(encima.F + encima.n[:, 3:-3] * .001); n = Pano(P).n[:, 3:-3]; f = P - encima.F; P = P + n * np.maximum(.007 - (f * n).sum(-1), 0)[..., None]      # va por fuera de la camisa
    return Pano(simular(P, en(ancho)(y), en(largo)(y), s, [cu], pasos=pasos, rigidez=rigidez, gravedad=.35, meneo=.003, bulto=4, semilla=semilla))


def tela_manga(hol=.016, sobra=1.0, puno=-.285, semilla=2, rigidez=.25):
    """Brazo: nace cerrada sobre el hombro (así no se abre al levantar el brazo) y se frunce encima del codo."""
    br = cuerpo(N['brazo'], liso_=1.2); nv, nu = 84, 110; TH = np.broadcast_to(np.arange(nu) * 360 / nu, (nv, nu)); t = np.linspace(0, 1, nv); a = np.clip(t / .20, 0, 1); ang = rad(14 + 76 * a); y = np.where(t < .2, .070 * np.cos(ang) * 1.0, np.interp(t, [.2, 1], [0, puno])); Y = np.broadcast_to(y[:, None], (nv, nu))
    r0 = np.minimum(br(TH, np.minimum(Y, -.02)), .062); h = np.interp(y, [puno, puno + .025, puno + .09, -.05, .0, .066], [.006, .010, hol + .012, hol, .010, .008]); r = (r0 + h[:, None]) * np.where(t < .2, np.sin(ang), 1)[:, None]; P = polar(TH, r, Y)
    s = np.zeros((nv, 1)); s[:8] = 1; s[-3:] = 1; A = np.interp(y, [puno, puno + .05, 0], [1.08, 1 + .10 * sobra, 1 + .05 * sobra]); B = np.interp(y, [puno, puno + .10, 0], [1 + .32 * sobra, 1 + .28 * sobra, 1 + .08 * sobra])
    TH, Y = np.meshgrid(np.arange(60) * 6., np.linspace(.03, puno - .02, 60)); cu = solido(polar(TH, np.minimum(br(TH, np.minimum(Y, -.02)), .062), Y)); return Pano(simular(P, A, B, s, [cu], pasos=45, rigidez=rigidez, gravedad=.12, meneo=.0025, bulto=3, semilla=semilla))


def tela_antebrazo(y0=.040, y1=-.255, hol=.012, A=1.08, B=1.25, semilla=3, cierra=.007, nv=84):
    an = cuerpo(N['antebrazo'], liso_=1.2); f = lambda th, y: np.maximum(an(th, np.clip(y, -.275, .02)), .026); P, TH, Y = tubo(lambda t, y: f(t, y) + np.interp(y, [y1, y1 + .02, y1 + .06, y0 - .03, y0], [cierra, cierra + .002, hol, hol, .008]), y0, y1, nv, 110)
    s = np.zeros((nv, 1)); s[:3] = 1; s[-3:] = 1; C, *_ = tubo(f, .05, -.28, 60, 60); return Pano(simular(P, A, B, s, [solido(C)], pasos=45, rigidez=.25, gravedad=.12, meneo=.0022, bulto=3, semilla=semilla))


def tela_pierna(hol=.022, semilla=4, rigidez=.4, y1=-.515, B=1.28):
    mu = cuerpo(N['muslo'], liso_=1.2); f = lambda th, y: mu(th, np.clip(y, -.54, .02)); P, TH, Y = tubo(lambda t, y: f(t, y) + np.interp(y, [y1, y1 + .025, y1 + .08, -.2, .03], [.006, .009, hol + .008, hol, .010]), .030, y1, 104, 130)
    s = np.zeros((104, 1)); s[:3] = 1; s[-4:] = 1; y = Y[:, 0]; C, *_ = tubo(f, .05, -.55, 70, 72); return Pano(simular(P, np.interp(y, [y1, y1 + .06, -.1, .03], [1.08, 1.12, 1.06, 1.02]), np.interp(y, [y1, -.35, -.2, .03], [B + .06, B, 1.12, 1.04]), s, [solido(C)], pasos=45, rigidez=rigidez, gravedad=.2, meneo=.0025, bulto=3, semilla=semilla))


def tela_falda(largo=.90, vuelo=.17, pliegues=18, ancho=1.22, semilla=5, y0=1.232, rigidez=1.2, nu=230):
    """Falda fruncida que cae sobre un cancán; las filas van de la cintura al bajo."""
    B0 = N['falda']; cad = cuerpo(dict(B0), True, 1.2); c = B0['centro']; nv = int(40 + 78 * largo); base = lambda t, y: np.maximum(cad(t, np.maximum(y, .82)), .1) + vuelo * np.maximum(y0 - y, 0)**.9; P, TH, Y = tubo(lambda t, y: base(t, y) + .012 + .05 * (y0 - y) + .012 * np.sin(rad(t * pliegues)) * np.clip((y0 - y) * 8, 0, 1), y0, y0 - largo, nv, nu, c)
    s = np.zeros((nv, 1)); s[:3] = 1; b = y0 - Y[:, 0]; C, *_ = tubo(base, 1.30, y0 - largo - .1, 60, 72, c); return Pano(simular(P, np.interp(b, [0, .05, .3, .9], [1, 1 + (ancho - 1) * .5, 1 + (ancho - 1) * .8, ancho]), 1.0, s, [solido(C)], pasos=36, rigidez=rigidez, sep=.004, meneo=.004, bulto=4, semilla=semilla))


# ---------------------------------------------------------------------------- partes comunes
def cuerpo_torso(k, D, E, Mf, Mb, p, tris=(5600, 4200), canto=4, y=8, letras='fb', dentro_=None, al=AL):
    """Cose los dibujos de delante y detrás en la tela p."""
    for v, d, m, g, x, t in ((letras[0], D, Mf, 0, 8, tris[0]), (letras[1], E, Mb, 180, 1016, tris[1])):
        def sup(c, f, h, g=g): a = (c - CX) / 4.9; return p((a + g) / 360., f / al, h - (.0018 * suave(84, 90, np.abs(a)) if g else 0))
        k.capa(v, d, m, sup, x, y, 1.03, MARCO[:3] + (al,), t, canto, forro=dentro_)


def contorno_torso(D, y0=0): return D.poli([(CX - 446, y0), (CX + 446, y0), (CX + 446, D.AL + 9), (CX - 446, D.AL + 9)])      # algo más de media vuelta


def escote(D, ancho, hondo, raja=None, w=16):
    """Hueco del cuello: medio óvalo y, si se pide, una raja estrecha."""
    P = [(0, hondo)] + bez((0, hondo), (ancho * .62, hondo), (ancho * .96, hondo * .55), (ancho, -30)); m = D.poli(espejar([(ancho, -30)] + bez((ancho, -30), (ancho * .96, hondo * .55), (ancho * .62, hondo), (0, hondo)), CX)); del P
    if raja: m = np.maximum(m, D.poli(espejar([(w + 14, hondo - 24), (w, hondo + 10), (w * .75, raja - 20), (0, raja)], CX)))
    return m


def exportar_torso(): A = hueso('Torso'); return {'Torso': (A, False, '', np.linalg.inv(A))}


CUERPO_TORSO = lambda: solido(meridianos(60, 72, 1.08, lambda y: -.004 + 0 * y))
CUERPO_BRAZO = lambda: malla_cuerpo(lambda t, y: np.minimum(cuerpo(N['brazo'])(t, y), .062), -.29, .03)
CUERPO_ANTE = lambda: malla_cuerpo(cuerpo(N['antebrazo']), -.28, .04)
CUERPO_MUSLO = lambda: malla_cuerpo(cuerpo(N['muslo'], liso_=1.2), -.55, .05)
CUERPO_CADERA = lambda: malla_cuerpo(_tr, 1.08, 1.32, C0)


# ---------------------------------------------------------------------------- torso
def _cuello(D, m, cu, fondo, claro, otro, ancho=43, hasta=9999):
    """Tira cosida alrededor del escote, bordada en punto de cruz."""
    q = dentro(1 - cu); z = 1.0 * (cu < .5) * m * (D.F < hasta); fr = suave(ancho, ancho - 3, q) * z; D._capa(fr, np.asarray(fondo) * D.hebra('lana')[0][..., None], tela=1.0); D.h += 4 * fr; D._entintar(np.where(z > .5, q - ancho + 2, 0), 2.4, .6)
    lin = (np.abs(q - ancho / 2) < .8) & (z > .5); Q = np.argwhere(lin).astype(float); gy, gx = np.gradient(ndi.gaussian_filter(q, 2)); i = 0
    while len(Q):
        y, x = Q[0]; t = np.array([-gy[int(y), int(x)], gx[int(y), int(x)]]); t /= max(np.hypot(*t), 1e-6); n = np.array([-t[1], t[0]]); c = np.array([x, y]); r = 9 if i % 2 == 0 else 5; a = np.asarray(claro if i % 2 == 0 else otro); D.raya([c - t * r - n * r, c + t * r + n * r], 1.7, a, 2); D.raya([c - t * r + n * r, c + t * r - n * r], 1.7, a, 2); e = np.hypot(*(Q - (y, x)).T); Q = Q[e >= 25]; e = e[e >= 25]; i += 1
        if len(Q): j = np.argmin(e); Q = np.concatenate([Q[j:j + 1], np.delete(Q, j, 0)])
    for w in (6, ancho - 7): D.hilvan(1 - cu * 1.0, w, 13, 8, np.asarray(claro), z)


def _sisas(d, col):
    for s in (1, -1): d.costura(bez((CX + s * 286, 180), (CX + s * 262, 300), (CX + s * 300, 470), (CX + s * 452, 560), 40), 8, col)


def _camisa(col=LINO, clase='lino', ancho=140, hondo=110, raja=None, sem=231, cuadros=None):
    """Camisa que asoma bajo un chaleco: (dibujos, máscaras)."""
    D, E = Tela(AN, AL, sem), Tela(AN, AL, sem + 1); m = contorno_torso(D); O, Q = escote(D, ancho, hondo, raja), escote(E, ancho, 40)
    for d, c in ((D, O), (E, Q)): (cuadros or (lambda d, m: d.tejido(m, col, clase, 0, 3, 0)))(d, m); z = m * (c < .5); d.h += 4 * suave(26, 23, dentro(1 - c)) * z; d.hilvan(1 - c * 1.0, 20, 13, 8, np.asarray(col) * .6, z); d.hilvan(1 - c * 1.0, 6, 13, 8, np.asarray(col) * .6, z)
    return D, E, (O < .5) & (m > .5), (Q < .5) & (m > .5)


FINA = dict(hol=((1.16, .008), (1.215, .008), (1.27, .012), (1.5, .010), (1.72, .003)), ancho=((1.16, 1.02), (1.3, 1.07), (1.62, 1.03)), largo=((1.16, 1), (1.26, 1.10), (1.5, 1.10), (1.62, 1.03)), semilla=7)
CHALECO = dict(hol=((1.16, .024), (1.215, .021), (1.30, .021), (1.5, .023), (1.62, .020), (1.72, .013)), ancho=((1.16, 1.0), (1.3, 1.04), (1.62, 1.01)), largo=((1.16, 1), (1.24, 1.06), (1.35, 1.07), (1.62, 1.01)), rigidez=3.0, semilla=8, pasos=32, baja=1.18)


def _sobre(D, s_, abre, abajo, cuello, pico=0, sisa=(118, 165, 330)):
    """Media pieza de chaleco (lado s_ = ±1): abre, distancia al centro en el pecho; cuello, en la nuca; abajo, en el bajo."""
    m = D.poli([(CX + s_ * cuello, -20)] + bez((CX + s_ * cuello, -20), (CX + s_ * cuello * .98, 180), (CX + s_ * abre * 1.5, 320), (CX + s_ * abre, 470)) + [(CX + s_ * abajo, AL - 60 + pico), (CX + s_ * (abajo + 60), AL + 9), (CX + s_ * 446, AL + 9), (CX + s_ * 446, -20)])
    return m * (np.hypot((D.C - (CX + s_ * 441)) / sisa[0], (D.F - sisa[2]) / sisa[1]) > 1)


def _espalda(E, cuello=150, hondo=52, sisa=(118, 165, 330)):
    return contorno_torso(E) * (escote(E, cuello, hondo) < .5) * (np.minimum(*(np.hypot((E.C - (CX + s * 441)) / sisa[0], (E.F - sisa[2]) / sisa[1]) for s in (1, -1))) > 1)


def _dos_capas(k, nombre, camisa, G, B, mg, mb, extra=None, p2=None, canto=9, tris=(4600, 3800)):
    """Camisa fina debajo y chaleco encima."""
    D, E, mf, me = camisa; q = lambda m: ndi.binary_erosion(m > .5, iterations=46); f_, b_ = mf & ~q(mg), me & ~q(mb); p1 = tela_torso(**FINA); p2 = tela_torso(**(p2 or CHALECO), encima=p1); f_ &= D.F < AL - 40; b_ &= E.F < AL - 40
    for v, d, m, g, x in (('f', D, f_, 0, 8), ('b', E, b_, 180, 700)): k.capa(v, d, m, lambda c, f, h, g=g: p1((((c - CX) / 4.9) + g) / 360., f / AL, h), x, 1300, .58, MARCO, 2600 if v == 'f' else 1300, 4)
    cuerpo_torso(k, G, B, mg > .5, mb > .5, p2, tris, canto, letras='gh'); pend = extra(k, p2) if extra else None; k.abrir(); pend and pend(k); k.cocer(nombre, exportar_torso(), CUERPO_TORSO())


def tunica(k):
    """Túnica de lino del campesino: escote acordonado con tira bordada, costuras de sisa y remiendos."""
    p = tela_torso(); D, E = Tela(AN, AL, 201), Tela(AN, AL, 202); m = contorno_torso(D); O, Q = escote(D, 150, 118, 420, 17), escote(E, 150, 40)
    for d, cu in ((D, O), (E, Q)): d.tejido(m, CRUDO, 'lino', 0, 3, 0); _cuello(d, m, cu, ROJO, CRUDO * 1.25, OCRE * 1.3, hasta=470); _sisas(d, CRUDO * .8)
    D.lazada(CX, 392, 176, 33, 5, CRUDO * .75, 4.6); D.remiendo(CX - 226, 760, 150, 170, 7, LANA * 1.5, 'lana', CRUDO * 1.2); E.remiendo(CX + 170, 520, 170, 140, -9, np.array([.25, .235, .17]), 'lana', CRUDO * 1.2); E.costura([(CX, 60), (CX, 1240)], 8, CRUDO * .8)
    cuerpo_torso(k, D, E, (O < .5) & (m > .5), (Q < .5) & (m > .5), p); k.abrir(); k.cocer('Camisa_Aldea_Tunica', exportar_torso(), CUERPO_TORSO())


def peto_forja(k):
    """Mandil del herrero: peto de cuero grueso con correas cruzadas a la espalda, remaches, bolsillo y quemaduras."""
    CAM = _camisa(np.array([.42, .38, .33]), sem=233, raja=330); G, B = Tela(AN, AL, 235), Tela(AN, AL, 236); cu = np.array([.30, .165, .085])
    m = G.poli(espejar([(0, 330), (150, 330), (196, 316), (214, 420), (270, 600), (340, 760), (446, 850), (446, AL + 9), (0, AL + 9)], CX)); G.piel(m, cu, 0, 9, 7, 16, .7); d = dentro(m)
    G.correa_([(CX - 190, 350), (CX + 190, 350)], 54, cu * .75, None, m, 5, 7, HIERRO * 1.2)
    b = G.poli([(CX - 104, 520), (CX + 104, 520), (CX + 104, 650), (CX + 80, 690), (CX - 80, 690), (CX - 104, 650)]); G.piel(b, cu * 1.12, 8, 8, 6, 11, .6); G.costura([(CX + 10, 524), (CX + 10, 684)], 6, HILO * .8); [G.boton(CX + q * 92, 534, 8, HIERRO * 1.3) for q in (1, -1)]
    for x, y, r in ((CX - 210, 820, 34), (CX + 150, 960, 26), (CX + 60, 440, 16), (CX - 60, 1010, 40), (CX + 260, 1060, 30)): z = np.hypot(G.C - x, (G.F - y) * 1.3) + 5 * ruido(G.g, (AL, AN), 12); G.col *= (1 - .55 * suave(r, r * .3, z) * m)[..., None]      # chispazos
    for q in (1, -1):                              # tirantes por el hombro
        t = [(CX + q * 172, 372), (CX + q * 196, 240), (CX + q * 214, 60), (CX + q * 214, -30)]; m = np.maximum(m, G.correa_(t, 58, cu * .8, .16, None, 6)); [G.boton(CX + q * 172 + e, 366, 7, HIERRO * 1.4) for e in (-14, 14)]
    n = 0 * B.C
    for q in (1, -1): n = np.maximum(n, B.correa_([(CX + q * 214, -30), (CX + q * 206, 80), (CX + q * 60, 420), (CX - q * 170, 860), (CX - q * 300, 1060)], 58, cu * .8, None, None, 5 + 5 * (q > 0)))
    n = np.maximum(n, B.correa_([(CX - 470, 1060), (CX + 470, 1060)], 64, cu * .8, .5, None, 8)); [B.boton(CX + q * 300, 1050, 9, HIERRO * 1.4) for q in (1, -1)]
    _dos_capas(k, 'Camisa_Aldea_Forja', CAM, G, B, m, n, canto=10)


def chaleco(k):
    """Tabernero: chaleco de ante verde botella con ojales, solapas y ribete, camisa blanca y pañuelo rojo al cuello."""
    CAM = _camisa(LINO * 1.12, sem=237, raja=300); G, B = Tela(AN, AL, 238), Tela(AN, AL, 239); co, ri = np.array([.20, .25, .13]), NOGAL * 1.7; M_ = 0 * G.C
    for q in (-1, 1):
        m = _sobre(G, q, 26, 34, 170) if q < 0 else _sobre(G, q, -12, 2, 170); G.tejido(m, co, 'ante', 6 * (q > 0), 8, 5, .3); G.dobladillo(m, 15, ri, None, 3.5, HILO); M_ = np.maximum(M_, m)
        s = G.poli([(CX + q * 172, 40)] + bez((CX + q * 172, 40), (CX + q * 160, 220), (CX + q * 90, 330), (CX + q * 34, 440)) + [(CX + q * 150, 380), (CX + q * 180, 330), (CX + q * 236, 330), (CX + q * 250, 120)]) * m; G.tejido(s, co * 1.35, 'ante', 14 + 6 * (q > 0), 8, 6, .3); G.dobladillo(s, 11, ri, None, 3)      # solapa
        b = G.poli([(CX + q * 150, 820), (CX + q * 330, 806), (CX + q * 330, 842), (CX + q * 150, 856)]) * m; G.tejido(b, co * 1.3, 'ante', 14, 6, 4, .3); G.dobladillo(b, 8, ri, None, 2.5)
        G.costura(bez((CX + q * 330, 500), (CX + q * 250, 700), (CX + q * 240, 900), (CX + q * 270, 1240), 30), 7, HILO * .7)
    for y in range(520, 1100, 104): G.boton(CX + 18, y, 15); G.raya([(CX - 26, y), (CX + 2, y)], 3, NOGAL, 3)
    n = _espalda(B, 170, 70); B.tejido(n, co * .9, 'ante', 0, 8, 5, .3); B.dobladillo(n, 15, ri, None, 3.5, HILO); B.costura([(CX, 70), (CX, 1240)], 8, HILO * .7); [B.costura(bez((CX + q * 330, 520), (CX + q * 180, 700), (CX + q * 170, 900), (CX + q * 200, 1240), 30), 7, HILO * .7) for q in (1, -1)]; B.correa_([(CX - 150, 1000), (CX + 150, 1000)], 40, ri, .5, None, 6)
    _dos_capas(k, 'Camisa_Aldea_Chaleco', CAM, G, B, M_, n, lambda k, p: _panuelo_cuello(k, ROJO * 1.05, p))


def _panuelo_cuello(k, col, debajo, topos=True):
    """Pañuelo anudado: un rollo blando de tela alrededor del cuello con dos puntas."""
    P = meridianos(150, 40, 1.16, lambda y: .040 + 0 * y)[:9]; r0 = np.linspace(0, 1, 34); th = np.arange(150) * 2.4; i = np.linspace(0, 8, 34); Q = np.stack([ndi.map_coordinates(P[..., c], [np.repeat(i[:, None], 150, 1), np.repeat(np.arange(150)[None], 34, 0)], order=1) for c in range(3)], -1); n = Q - np.array([0, .0, 1.72]); n[..., 2] = 0; n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6); Q += n * (.012 * np.sin(np.pi * r0))[:, None, None]; Q[..., 2] += (.010 * np.sin(np.pi * r0))[:, None]
    s = np.zeros((34, 1)); s[-2:] = 1; s[:1] = 1; p = Pano(simular(Q, 1.10, 1.7, s, [solido(debajo.F + debajo.n[:, 3:-3] * .007)], pasos=40, rigidez=.2, gravedad=.5, meneo=.003, bulto=3, semilla=11)); D = Tela(1100, 260, 241); m = np.ones((260, 1100)); D.tejido(m, col, 'lino', 0, 1, 0)
    if topos: [D.raya([(x + 22 * (j % 2), y), (x + 22 * (j % 2) + .1, y)], 5, LINO * 1.1, .6) for j, y in enumerate(range(20, 260, 34)) for x in range(10, 1100, 44)]
    k.capa('n', D, m > .5, lambda c, f, h: p((c * 1.014 - 7.7) / 1100., f / 260., h), 1290, 1300, .68, (0, 0, 1100, 260), 2200, 4)
    def despues(k):
        R = k.rect((1290, 1500, 700, 300), lambda d, m: (d.tejido(m, col, 'lino', 0, 1, 0), topos and [d.raya([(x + 20 * (j % 2), y), (x + 20 * (j % 2) + .1, y)], 6, LINO * 1.1, .6) for j, y in enumerate(range(16, 300, 32)) for x in range(10, 700, 42)])); f0 = p(0., .75); z = f0 + np.array([0, -.016, -.004])
        k.tira('nudo', lambda U, V: z + np.stack([.017 * np.sin(np.pi * U) * np.cos(2 * np.pi * V), .013 * np.sin(np.pi * U) * np.sin(2 * np.pi * V), .015 * np.cos(np.pi * U)], -1) * (1 + .10 * np.sin(6 * np.pi * V))[..., None], (11, 17), (61, 91), R)
        for i, q in enumerate((1, -1)): k.tira(f'punta{i}', lambda U, V, q=q: z + np.stack([q * (.010 + .030 * U**.8) + (V - .5) * (.012 + .058 * np.sin(np.pi * U**1.4 * .9)), -.006 - .010 * np.sin(np.pi * U) - .006 * np.cos((V - .5) * 14) * U + .012 * U, -.008 - .085 * U * (1 - .12 * i)], -1), (9, 7), (51, 41), R)
    return despues


def corpino(k):
    """Aldeana: camisa de escote redondo y corpiño entallado con cordones, ballenas cosidas y flores bordadas."""
    CAM = _camisa(LINO * 1.12, ancho=236, hondo=205, sem=243); G, B = Tela(AN, AL, 245), Tela(AN, AL, 246); co, ri = np.array([.33, .075, .085]), np.array([.66, .47, .18])
    def lado(q): return G.poli([(CX + q * 34, 420), (CX + q * 120, 392), (CX + q * 226, 380), (CX + q * 262, 230), (CX + q * 268, -20), (CX + q * 330, -20), (CX + q * 446, -20), (CX + q * 446, AL + 9), (CX + q * 60, AL + 9), (CX + q * 18, AL - 40), (CX + q * 22, 800)]) * (np.hypot((G.C - (CX + q * 441)) / 112, (G.F - 330) / 172) > 1)
    c = G.poli(espejar([(0, 452), (70, 446), (70, AL + 9), (0, AL + 9)], CX)); G.tejido(c, LINO * .9, 'lino', -4, 5, 2); M_ = c.copy()
    for q in (1, -1):
        m = lado(q); G.tejido(m, co, 'lana', 5, 8, 5, .2); I = 1.0 * (dentro(m) > 24); [G.costura(bez((CX + q * x0, 400), (CX + q * x1, 700), (CX + q * x1, 900), (CX + q * x2, 1240), 30), 5, ri * .9, 3) for x0, x1, x2 in ((150, 120, 140), (262, 196, 226), (420, 290, 322))]; G.dobladillo(m, 14, ri, None, 3.5, co * .6); G.rama(CX + q * 178, 1080, -90 - q * 6, 560, q * 26, 5, (.24, .36, .14), I, (.86, .70, .42), 9); G.rama(CX + q * 300, 1090, -90 + q * 4, 360, -q * 30, 4, (.24, .36, .14), I, (.80, .36, .30), 6); M_ = np.maximum(M_, m)
    G.lazada(CX, 470, 1120, 58, 8, LINO * .9, 5, True, ri * 1.3)
    n = B.poli(espejar([(0, 420), (150, 380), (250, 230), (268, -20), (446, -20), (446, AL + 9), (0, AL + 9)], CX)) * (np.minimum(*(np.hypot((B.C - (CX + s * 441)) / 112, (B.F - 330) / 172) for s in (1, -1))) > 1); B.tejido(n, co, 'lana', 0, 8, 5, .2); B.dobladillo(n, 14, ri, None, 3.5, co * .6); [B.costura(bez((CX + x0, 420), (CX + x1, 700), (CX + x1, 900), (CX + x2, 1240), 30), 5, ri * .9, 3) for x0, x1, x2 in ((0, 0, 0), (170, 90, 120), (-170, -90, -120), (330, 200, 240), (-330, -200, -240))]
    [B.rama(CX + q * 60, 1080, -90 + q * 6, 480, -q * 14, 5, (.24, .36, .14), 1.0 * (dentro(n) > 24), (.86, .70, .42), 8) for q in (1, -1)]
    _dos_capas(k, 'Camisa_Aldea_Corpino', CAM, G, B, M_, n, p2={**CHALECO, 'hol': ((1.16, .020), (1.215, .015), (1.30, .015), (1.5, .020), (1.62, .018), (1.72, .013)), 'largo': ((1.16, 1), (1.62, 1.02))})


def _cuello_vuelto(k, letra, prof, B, dibuja, at, tris=3000, A=1.04, rigidez=.4, sep=.014, nombre=None, nv=56, canto=6, gravedad=.9):
    """Prenda que descansa sobre los hombros (capucha caída, esclavina de piel): prof(grados) = hasta dónde baja (0-1 del meridiano)."""
    P = meridianos(170, 160, 1.16, lambda y: sep + 0 * y); th = np.arange(170) * 360 / 170; t = np.linspace(0, 1, nv); v = (.012 + t[:, None] * (prof(np.where(th > 180, 360 - th, th))[None] - .012)) * 159; Q = np.stack([ndi.map_coordinates(P[..., c], [v, np.broadcast_to(np.arange(170), v.shape)], order=1) for c in range(3)], -1); n = Pano(Q).n[:, 3:-3]; Q += n * (.010 * np.sin(np.pi * t))[:, None, None]
    s = np.zeros((nv, 1)); s[-2:] = 1; p = Pano(simular(Q, A, B, s, [solido(meridianos(80, 70, 1.10, lambda y: sep - .006 + 0 * y))], pasos=45, rigidez=rigidez, gravedad=gravedad, meneo=.004, bulto=4, semilla=12)) if B > 1 else Pano(Q)
    D = Tela(1100, 520, 251); m = np.ones((520, 1100)); dibuja(D, m); m = D.al & (m > .5); k.capa(letra, D, m, lambda c, f, h: p((c * 1.014 - 7.7) / 1100., f / 520., h), *at, (0, 0, 1100, 520), tris, canto); return p


def jubon(k):
    """Mercader: jubón de terciopelo burdeos con alamares dorados, brocado y cuello de piel."""
    p = tela_torso(**{**CHALECO, 'hol': ((1.16, .020), (1.215, .016), (1.30, .020), (1.5, .020), (1.72, .010)), 'baja': 1.215}); D, E = Tela(AN, AL, 253), Tela(AN, AL, 254); co, or_ = np.array([.26, .035, .050]), LATON * 1.1; m = contorno_torso(D)
    D.trama = E.trama = lambda du, dv, r, a: suave(.05, -.02, r - (.46 + .20 * np.cos(4 * a) + .10 * np.cos(8 * a))) * suave(.10, .16, r) + suave(.10, .05, np.abs(np.abs(du) + np.abs(dv) - 1.0))
    for d in (D, E): d.pano(m, co, 0, 3, 0, damasco=62, contra=1.55); d.h += d.hebra('terciopelo')[1]; _sisas(d, co * .5)
    D.trazo([(CX, 100), (CX, 1240)], 2.5, -5, None, co * .3, 'tela', .8)
    for i, y in enumerate(range(330, 1130, 96)):   # alamares
        w = 150 - 8 * i
        for q in (1, -1): D.cordon_([(CX + q * 6, y), (CX + q * (w - 30), y - 6)], 5, or_ * .85, 6); D.cordon_(bez((CX + q * (w - 30), y - 6), (CX + q * (w + 24), y - 44), (CX + q * (w + 50), y + 10), (CX + q * (w - 24), y + 2), 18), 4.5, or_ * .85, 6); D.boton(CX + q * (w - 26), y - 3, 8, or_)
        D.boton(CX, y, 14, or_)
    for q in (1, -1): D.trazo(bez((CX + q * 300, 520), (CX + q * 240, 700), (CX + q * 232, 900), (CX + q * 262, 1240), 30), 5, 5, None, or_, 'oro'); E.trazo(bez((CX + q * 330, 520), (CX + q * 130, 700), (CX + q * 110, 900), (CX + q * 130, 1240), 30), 5, 5, None, or_, 'oro')
    cuerpo_torso(k, D, E, (m > .5) & (D.F > 40), (m > .5) & (E.F > 40), p, canto=5)
    prof = lambda t: np.interp(t, [0, 12, 30, 90, 140, 180], [.34, .33, .28, .235, .30, .34])
    def piel(d, m): t = np.abs(((d.C / 1100 * 360) + 180) % 360 - 180); d.pelo(m * (t > 5 + 7 * suave(120, 520, d.F)), (.31, .215, .14))
    _cuello_vuelto(k, 'c', prof, 1.0, piel, (8, 1300, 1.2), 3600, sep=.030, canto=16); k.abrir(); k.cocer('Camisa_Aldea_Jubon', exportar_torso(), CUERPO_TORSO())


def _capucha_caida(k, letra, col, clase, borde, at, sep=.016):
    prof = lambda t: np.interp(t, [0, 40, 90, 140, 180], [.27, .25, .215, .34, .47])
    def pinta(d, m): d.tejido(m, col, clase, 0, 2, 0); b = d.F > 478; d.dobladillo(m, 22, borde, 1.0 * b, 4); d.costura([(550, 60), (550, 480)], 7, HILO * .8, 4); d.costura([(4, 40), (4, 480)], 7, HILO * .8, 4)
    _cuello_vuelto(k, letra, prof, 1.55, pinta, at, 3600, 1.06, .5, sep)


def capucha(k):
    """Capucha suelta echada hacia atrás, para llevar con cualquier prenda."""
    _capucha_caida(k, 'c', np.array([.155, .215, .105]), 'lana', NOGAL * 1.6, (8, 8, 1.8), .034); k.abrir(); k.cocer('Capucha_Aldea', exportar_torso(), CUERPO_TORSO())


def sayo(k):
    """Herbolario: sayo de lana verde con cenefa de hojas bordadas y la capucha echada hacia atrás."""
    p = tela_torso(semilla=13); D, E = Tela(AN, AL, 255), Tela(AN, AL, 256); m = contorno_torso(D); co = np.array([.155, .215, .105]); O = escote(D, 150, 118, 380, 15)
    for d in (D, E): d.tejido(m, co, 'lana', 0, 3, 0); _sisas(d, HILO * .8)
    _cuello(D, m, O, co * .5, HILO, OCRE * 1.2, 40, 440); [D.rama(CX + q * 40, 1100, -90 + q * 3, 640, q * 10, 6, (.42, .46, .20), None, (.82, .66, .30), 11) for q in (1, -1)]; [D.rama(CX + q * 170, 480, -90 + q * 40, 210, q * 50, 5, (.42, .46, .20), None, (.62, .30, .42), 5) for q in (1, -1)]; D.lazada(CX, 356, 190, 30, 4, HILO * .8, 4.4)
    E.costura([(CX, 60), (CX, 1240)], 8, HILO * .7); cuerpo_torso(k, D, E, (O < .5) & (m > .5), m > .5, p, y=8); _capucha_caida(k, 'c', co * .82, 'lana', NOGAL * 1.6, (8, 1300, 1.2)); k.abrir(); k.cocer('Camisa_Aldea_Sayo', exportar_torso(), CUERPO_TORSO())


def cuadros(d, m, col=ROJO, otro=np.array([.075, .065, .07]), paso=74):
    """Franela a cuadros."""
    a, b = (d.C % paso) < paso / 2, (d.F % paso) < paso / 2; w = (d.C + d.F) % 4 < 2; c = np.where((a & b)[..., None], otro, np.where((a ^ b)[..., None], np.asarray(col) * .55 + otro * .45, np.asarray(col))) * (.93 + .14 * w)[..., None]; h = d.hebra('lana'); d.placa(m, 0, 2, 0, 'tela', c * h[0][..., None]); d.h += h[1]; z = (np.abs(d.C % paso - paso * .75) < 1.4) | (np.abs(d.F % paso - paso * .75) < 1.4); d.col[z] = HILO * .75


def zamarra(k):
    """Leñador: camisa a cuadros y zamarra de cuero con el borrego por dentro, que asoma en el cuello, el borde y las sisas."""
    CAM = _camisa(ROJO, sem=257, raja=330, cuadros=cuadros); G, B = Tela(AN, AL, 259), Tela(AN, AL, 260); co, bo = np.array([.34, .19, .10]), (.66, .57, .43); M_ = 0 * G.C
    def acaba(d, m, b): d.piel(m, co, 0, 10, 8, 0, .5, 'ante'); d.rizo(b * m, bo, 6, 15, 10); d.hilvan(m * (1 - b), 12, 16, 10, HILO)
    for q in (1, -1): m = _sobre(G, q, 74, 70, 186); d = np.where(np.abs(G.C - (CX + q * 446)) < 60, 99, dentro(m)); d = dentro(m) + 80 * suave(CX + 380, CX + 420, CX + np.abs(G.C - CX)) * (G.F > 540); w = 46 + 34 * suave(520, 60, G.F) * suave(300, 200, np.abs(G.C - CX)); acaba(G, m, 1.0 * (d < w)); M_ = np.maximum(M_, m)
    for q in (1, -1):
        for y in (640, 800, 960): G.correa_([(CX + q * 150, y), (CX + q * 40, y)], 26, NOGAL * 1.3, None, None, 14); G.boton(CX + q * 142, y, 7)
    for y in (640, 800, 960): G.trazo([(CX - 44, y), (CX + 44, y)], [9, 12, 9][:2], 12, None, np.array([.62, .50, .34]), 'tela')      # trabas de asta
    [G.remiendo(CX + q * 270, 1010, 130, 130, 4 * q, co * .8, 'cuero') for q in (1,)]
    n = _espalda(B, 186, 90); d = dentro(n) + 80 * suave(380, 420, np.abs(B.C - CX)) * (B.F > 540); acaba(B, n, 1.0 * (d < 46 + 34 * suave(260, 60, B.F))); B.costura([(CX, 170), (CX, 1180)], 9, HILO); [B.costura(bez((CX + q * 320, 540), (CX + q * 200, 620), (CX + q * 90, 600), (CX, 560), 20), 8, HILO) for q in (1, -1)]
    _dos_capas(k, 'Camisa_Aldea_Zamarra', CAM, G, B, M_, n, canto=16)


def coleto(k):
    """Cazador: coleto de cuero por paneles, acordonado delante, con la capucha verde echada hacia atrás."""
    CAM = _camisa(np.array([.40, .40, .29]), sem=261, raja=300); G, B = Tela(AN, AL, 263), Tela(AN, AL, 264); co = np.array([.30, .17, .085]); M_ = 0 * G.C
    for q in (1, -1):
        m = _sobre(G, q, 40, 30, 176); G.piel(m, co, 0, 9, 7, 14, .6); M_ = np.maximum(M_, m); a = G.poli([(CX + q * 60, 520), (CX + q * 200, 480), (CX + q * 312, 520), (CX + q * 270, 700), (CX + q * 250, 860), (CX + q * 60, 900)]) * (dentro(m) > 16); G.piel(a, co * 1.22, 9, 8, 6, 11, .6); b = G.poli([(CX + q * 180, 60), (CX + q * 300, 60), (CX + q * 306, 420), (CX + q * 190, 440), (CX + q * 120, 420)]) * m; G.piel(b, co * .82, 8, 8, 6, 11, .6); G.tajos(CX + q * 226, 300, 90 + q * 20, 130, 3, 22, 4, b)
        G.costura(bez((CX + q * 330, 540), (CX + q * 270, 700), (CX + q * 262, 900), (CX + q * 300, 1240), 30), 8, HILO)
    G.lazada(CX, 500, 1130, 62, 8, NOGAL * 1.4, 5.5, True)
    n = _espalda(B, 176, 80); B.piel(n, co, 0, 9, 7, 14, .6); o = B.poli(espejar([(0, 470), (180, 440), (290, 520), (240, 760), (200, 960), (0, 1010)], CX)); B.piel(o, co * 1.22, 9, 8, 6, 11, .6); B.costura([(CX, 474), (CX, 1006)], 8, HILO); B.correa_([(CX - 200, 900), (CX + 200, 900)], 40, NOGAL * 1.3, .5, None, 6)
    def mas(k, p): _capucha_caida(k, 'c', np.array([.115, .165, .085]), 'lana', NOGAL * 1.6, (1290, 1300, .68), .040)
    _dos_capas(k, 'Camisa_Aldea_Coleto', CAM, G, B, M_, n, mas)


# ---------------------------------------------------------------------------- mangas
def vu(c): return (np.asarray(c, float) - 550) * 1.014 / 1100 + 1.0      # la columna 550 mira al frente; la costura queda detrás y se pisa un poco


def _brazo(k, nombre, p, pinta, tris=4200):
    D = Tela(1100, 760, 211); m = np.ones((760, 1100)); pinta(D, m); k.capa('m', D, m > .5, lambda c, f, h: p(vu(c), f / 760., h), 8, 8, 1.84, (0, 0, 1100, 760), tris, 4); k.abrir(); k.cocer(nombre, par('UpperArm', hueso('UpperArm_L')), CUERPO_BRAZO())


def _lisa(col, clase='lino', hilo=.8):
    def f(d, m): d.tejido(m, col, clase, 0, 1, 0); d.costura([(825, 0), (825, 760)], 7, np.asarray(col) * hilo); d.costura([(0, 152), (1100, 152)], 7, np.asarray(col) * hilo, 5)      # costura por debajo del brazo y la de la sisa
    return f


def manga_lino(k): _brazo(k, 'Manga_Aldea_Lino', tela_manga(), _lisa(LINO))
def manga_cuadros(k): _brazo(k, 'Manga_Aldea_Cuadros', tela_manga(), lambda d, m: (cuadros(d, m), d.costura([(0, 152), (1100, 152)], 7, ROJO * .8, 5)))


def manga_mercader(k):
    """Manga abullonada de terciopelo con cuchilladas por las que asoma la seda dorada."""
    co, se = np.array([.26, .035, .050]), np.array([.66, .47, .20]); p = tela_manga(.040, 1.0, semilla=22, rigidez=.5)
    def f(d, m):
        d.tejido(m, co, 'terciopelo', 0, 1, 0)
        for i in range(9): x = 1100 * (i + .5) / 9; q = d.poli(espejar([(0, 170)] + bez((0, 170), (30, 260), (30, 520), (0, 640)), x)); d.tejido(q, se, 'terciopelo', -10, 5, 2); d.trazo(bez((x, 170), (x + 34, 260), (x + 34, 520), (x, 640), 24), 4.5, 6, None, LATON, 'oro'); d.trazo(bez((x, 170), (x - 34, 260), (x - 34, 520), (x, 640), 24), 4.5, 6, None, LATON, 'oro')
        d.trazo([(0, 700), (1100, 700)], 9, 7, None, LATON, 'oro')
    _brazo(k, 'Manga_Aldea_Mercader', p, f)


# ---------------------------------------------------------------------------- antebrazos
def _ante(k, nombre, capas, extra=None, huesos=None):
    """capas: (letra, dibujo, máscara, tela, filas, sitio, triángulos, canto)."""
    for l, d, m, p, al, at, tr, ca in capas: k.capa(l, d, m > .5, lambda c, f, h, p=p, al=al: p(vu(c), f / al, h), *at, (0, 0, 1100, al), tr, ca)
    k.abrir(); extra and extra(k); k.cocer(nombre, huesos or par('Forearm', hueso('Forearm_L')), CUERPO_ANTE())


def _remangada(k, nombre, col, clase='lino', pinta=None):
    """La manga subida: vueltas de tela apretadas encima del codo."""
    p = tela_antebrazo(.045, -.080, .020, 1.10, 1.75, 6, .009, 60); D = Tela(1100, 420, 215); m = np.ones((420, 1100)); pinta(D, m) if pinta else D.tejido(m, col, clase, 0, 1, 0); b = D.F > 330; D.h += np.where(b, 6 * np.sqrt(np.clip(np.sin(np.pi * (D.F - 330) / 90), 0, 1)), 0); D.costura([(0, 330), (1100, 330)], 7, np.asarray(col) * .8, 5, False); _ante(k, nombre, [('m', D, m, p, 420, (8, 8, 1.84), 3000, 6)])


def remangada(k): _remangada(k, 'Manga_Aldea_Remangada', LINO)
def remangada_cuadros(k): _remangada(k, 'Manga_Aldea_RemangadaCuadros', ROJO, pinta=cuadros)


def _larga(col, clase='lino', puno=None, pinta=None, sem=217):
    """Manga hasta la muñeca con puño abotonado."""
    p = tela_antebrazo(); D = Tela(1100, 700, sem); m = np.ones((700, 1100)); pinta(D, m) if pinta else D.tejido(m, col, clase, 0, 1, 0); D.costura([(825, 0), (825, 610)], 7, np.asarray(col) * .8); b = 1.0 * (D.F > 612); D.tejido(b, np.asarray(col) if puno is None else puno, clase, 5, 5, 3); D.hilvan(b, 9, 13, 8, HILO * .9, 1.0 * ((D.C > 20) & (D.C < 1080))); D.boton(500, 655, 12, NOGAL * 2.4, 'tela'); return ('m', D, m, p, 700, (8, 8, 1.84), 3600, 4)


def puno_lino(k): _ante(k, 'Manga_Aldea_PunoLino', [_larga(LINO)])
def puno_cuadros(k): _ante(k, 'Manga_Aldea_PunoCuadros', [_larga(ROJO, pinta=cuadros)])


def puno_mercader(k):
    """Manga ceñida de terciopelo con botonadura y puño de encaje."""
    co = np.array([.26, .035, .050]); p = tela_antebrazo(.040, -.235, .008, 1.05, 1.12, 23, .006); D = Tela(1100, 660, 218); m = np.ones((660, 1100)); D.tejido(m, co, 'terciopelo', 0, 1, 0); [D.boton(470, y, 10, LATON) for y in range(250, 600, 52)]; D.trazo([(0, 632), (1100, 632)], 9, 6, None, LATON, 'oro'); D.trazo([(0, 60), (1100, 60)], 9, 6, None, LATON, 'oro')
    an = cuerpo(N['antebrazo'], liso_=1.2); q, TH, Y = tubo(lambda t, y: np.maximum(an(t, np.clip(y, -.27, 0)), .024) + .007 + .55 * np.maximum(-.222 - y, 0) + .006 * np.sin(rad(t * 11)) * np.clip((-.222 - y) * 40, 0, 1), -.222, -.275, 20, 160); w = Pano(q); E = Tela(1100, 200, 219); n = 1.0 * (E.F < 172 + 22 * np.abs(np.sin(E.C / 1100 * np.pi * 22))); E.tejido(n, LINO * 1.15, 'lino', 0, 3, 1); E.dobladillo(n, 8, None, 1.0 * (E.F > 120)); [E._capa(suave(6, 4.5, np.hypot(E.C - x, E.F - 128)), np.array([.10, .03, .03]), tela=1.0) for x in range(25, 1100, 50)]
    _ante(k, 'Manga_Aldea_PunoMercader', [('m', D, m, p, 660, (8, 8, 1.84), 3200, 4), ('e', E, n, w, 200, (8, 1260, 1.84), 1600, 3)])


def brazal(k):
    """Cazador: brazal de cuero acordonado sobre la manga de lino."""
    p = tela_antebrazo(.040, -.262, .012, 1.08, 1.22, 24); L = _larga(LINO); an = cuerpo(N['antebrazo'], liso_=1.6); w = lambda u, v, h: polar(np.asarray(u) * 360, np.maximum(an(np.asarray(u) * 360, np.clip(-.070 - .165 * v, -.27, 0)), .027) + .014 + .003 * np.cos(np.pi * 2 * np.asarray(v)) + h, -.070 - .165 * v)
    D = Tela(1100, 420, 265); co = np.array([.27, .15, .075]); m = D.poli([(20, 8), (1080, 8), (1080, 412), (20, 412)]) * 1.0; D.piel(m, co, 0, 9, 7, 14, .6); q = D.poli([(300, 60), (760, 60), (700, 210), (760, 360), (300, 360), (360, 210)]); D.piel(q, co * 1.3, 8, 8, 6, 11, .6); D.rama(400, 210, 0, 260, 6, 5, co * .5, q, None, 8); [D.correa_([(20, y), (1080, y)], 34, NOGAL * 1.2, .72, m, 7) for y in (36, 384)]
    k.capa('z', D, m > .5, lambda c, f, h: w(vu(c), f / 420., h), 8, 1300, 1.5, (0, 0, 1100, 420), 2200, 8); _ante(k, 'Manga_Aldea_Brazal', [L])


def _mano_guante(k, col, at):
    """Dorso del guante, que se cuelga de la mano."""
    D = Tela(560, 380, 267); m = D.poli([(90, 10), (470, 10), (480, 200), (430, 330), (280, 366), (130, 330), (80, 200)]); D.piel(m, col, 0, 10, 8, 14, .6); [D.costura([(x, 120), (x + (x - 280) * .12, 330)], 6, HILO * .8, 4) for x in (190, 280, 370)]
    def mano(c, f, h): x = (c - 280) * .00025; y = -.262 - f * .00030; return np.stack([.031 + .006 * suave(-.29, -.345, y) + h * 1.0 - 9.0 * x * x, x + .004, y], -1)
    k.capa('n', D, m > .5, mano, *at, (76, 0, 484, 380), 1700, 10, '_mano')


def guante_forja(k):
    """Herrero: guantelete de cuero gordo con la caña abierta, parches y quemaduras."""
    co = np.array([.27, .15, .08]); an = cuerpo(N['antebrazo'], liso_=1.8); f_ = lambda t, y: np.maximum(an(t, np.clip(y, -.27, 0)), .030) + np.interp(y, [-.275, -.24, -.18, -.09], [.008, .010, .018, .030]); P, TH, Y = tubo(f_, -.090, -.275, 60, 110); s = np.zeros((60, 1)); s[:2] = 1; s[-3:] = 1; C, *_ = tubo(lambda t, y: np.maximum(an(t, np.clip(y, -.27, 0)), .028), -.05, -.285, 40, 60); p = Pano(simular(P, 1.03, 1.16, s, [solido(C)], pasos=40, rigidez=2.5, gravedad=.12, meneo=.002, bulto=4, semilla=25))
    D = Tela(1100, 460, 266); m = np.ones((460, 1100)) * (D.F > 6); D.piel(m, co, 0, 9, 7, 0, .7); D.costura([(825, 0), (825, 460)], 8, HILO * .8); D.dobladillo(m, 26, NOGAL * 1.5, 1.0 * (D.F < 60), 5); q = D.poli([(300, 90), (720, 90), (690, 400), (330, 400)]); D.piel(q, co * 1.25, 7, 8, 6, 12, .7); D.correa_([(0, 400), (1100, 400)], 40, NOGAL * 1.3, .30, None, 6); [D._capa(.6 * suave(r, r * .3, np.hypot(D.C - x, D.F - y) + 5 * ruido(D.g, (460, 1100), 10)), co * .25, tela=1.0) for x, y, r in ((420, 200, 30), (610, 300, 22), (200, 240, 34), (900, 150, 30))]
    _mano_guante(k, co, (1000, 1000, 1.9)); L = Tela(1100, 420, 215); n = np.ones((420, 1100)); g_ = LINO; L.tejido(n, g_, 'lino', 0, 1, 0); L.h += np.where(L.F > 330, 6, 0); L.costura([(0, 330), (1100, 330)], 7, g_ * .8, 5, False); r = tela_antebrazo(.045, -.080, .020, 1.10, 1.75, 6, .009, 60)
    A, B = hueso('Forearm_L'), hueso('hand_L'); _ante(k, 'Guantelete_Aldea_Forja', [('m', D, m, p, 460, (8, 8, 1.84), 3000, 9), ('r', L, n, r, 420, (8, 1000, .88), 2400, 5)], None, {**par('Forearm', A), **par('hand', B, '_mano', np.linalg.inv(B) @ A)})


# ---------------------------------------------------------------------------- piernas
def _calzon(k, nombre, col, clase='lana', hilo=2.2, tira=.72, extra=None, p=None):
    """Calzón hasta la rodilla, fruncido con una tira y un botón."""
    p = p or tela_pierna(); D = Tela(1100, 1000, 221); m = np.ones((1000, 1100)); D.tejido(m, col, clase, 0, 1, 0); co = np.asarray(col); [D.costura([(x, 0), (x, 1000)], 7, co * hilo) for x in (275, 825)]; extra and extra(D, m); b = D.F > 945; D.col[b] *= tira; D.h += np.where(b, 5, 0); D.hilvan(m, 12, 14, 8, HILO, 1.0 * (D.F > 960)); D.boton(330, 972, 13, NOGAL * 2, 'tela')
    k.capa('m', D, m > .5, lambda c, f, h: p(vu(c), f / 1000., h), 8, 8, 1.84, (0, 0, 1100, 1000), 4600, 4); k.abrir(); k.cocer(nombre, par('Thigh', hueso('Thigh_L')), CUERPO_MUSLO())


def calzon(k): _calzon(k, 'Calzon_Aldea_Lana', LANA * 1.25, extra=lambda D, m: D.remiendo(60, 760, 190, 170, 5, np.array([.25, .235, .17]), 'lana', HILO))
def calzon_gris(k): _calzon(k, 'Calzon_Aldea_Gris', np.array([.17, .165, .17]), hilo=2.6, extra=lambda D, m: D.piel(D.poli([(-10, 690), (150, 690), (150, 900), (-10, 900)]) + D.poli([(980, 690), (1110, 690), (1110, 900), (980, 900)]), CUERO, 5, 7, 5, 11))


def calzon_cuero(k):
    def f(D, m):
        for x in (275, 825): D.lazada(x, 200, 860, 26, 9, HILO * .55, 4, False)
    _calzon(k, 'Calzon_Aldea_Cuero', np.array([.235, .145, .08]), 'ante', 2.4, .75, f, tela_pierna(.014, 31, 1.4, B=1.18))


def calzon_burdeos(k): _calzon(k, 'Calzon_Aldea_Burdeos', np.array([.13, .10, .11]), 'terciopelo', 2.2, .8, lambda D, m: [D.trazo([(x, 0), (x, 1000)], 6, 5, None, LATON, 'oro') for x in (262, 288)], tela_pierna(.030, 32, .6))


PRENDAS = {q.__name__: q for q in (tunica, peto_forja, chaleco, corpino, jubon, sayo, zamarra, coleto, capucha, manga_lino, manga_cuadros, manga_mercader, remangada, remangada_cuadros, puno_lino, puno_cuadros, puno_mercader, brazal, guante_forja, calzon, calzon_gris, calzon_cuero, calzon_burdeos)}
