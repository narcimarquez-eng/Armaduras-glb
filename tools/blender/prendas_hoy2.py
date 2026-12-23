"""Pantalones, faldas, calzado, gorros y complementos de hoy (ver prendas_hoy.py)."""
import numpy as np
from scipy.interpolate import PchipInterpolator as Pch

from prendas_aldea2 import *  # noqa: F401,F403
from prendas_aldea2 import _aro, _bulto, _caja, _calzado, _cierra, _cinto, _en, _falda, _palo, _paneles, _r_cuero, _r_madera, _r_metal, _suelas, _tela_cabeza, S0, X0
from prendas_hoy import *  # noqa: F401,F403
from prendas_hoy import _acolcha, _canale_bajo, cadera
from costura import REF, REFV, _tr

A_M = hueso('Thigh_L')
_mu = cuerpo(N['muslo'], liso_=1.2)
CREMA = np.array([.60, .52, .40])


def _metal(k, R, col=ACERO): return k.rect(R, lambda d, m: d.placa(m, 0, 1, 0, 'plata' if col is ACERO else 'oro', np.asarray(col) * 1.05 * np.ones((d.AL, d.AN, 1))))


# ---------------------------------------------------------------------------- pantalones: cadera, muslo y pernera, cada parte en su hueso
def tela_muslo(hol=.014, y1=-.565, B=1.12, sobra=1.04, rigidez=1.0, semilla=101, rodilla=.012, suelto=None):
    """Muslo; abajo tapa la rodilla con la misma boca que la pernera. suelto: pantalón corto (radio de la boca)."""
    f = lambda th, y: np.maximum(_mu(th, np.clip(y, -.54, .02)), .050); P, TH, Y = tubo(lambda t, y: f(t, y) + np.interp(y, [y1, -.35, -.15, -.05, .03], [hol, hol, hol * .9, .005, -.004]), .030, y1, 104, 130)
    if suelto: P = polar(TH, f(TH, Y) + np.interp(Y, [y1, -.13, -.05, .03], [suelto, hol, .006, -.004]), Y)
    else:
        w = rad(TH[-1]); r = (np.maximum(PI(TH[-1], 0 * TH[-1]), .050) + rodilla + .0025) * 1.035; Q = np.stack([r * np.sin(w), -r * np.cos(w), np.full(130, .018), np.ones(130)]); R = (np.linalg.inv(A_M) @ A_PIE @ Q)[:3].T; k_ = suave(y1 + .13, y1 + .01, Y)[..., None]; z = P[..., 2:]; P = P * (1 - k_) + np.concatenate([np.broadcast_to(R[None, :, :2], P[..., :2].shape) * (1 - .085 * suave(y1 + .014, y1, Y))[..., None], z], -1) * k_
    s = np.zeros((104, 1)); s[:3] = 1; s[-3:] = 0 if suelto else 1; y = Y[:, 0]; C, *_ = tubo(lambda t, y: f(t, y) - .010 * suave(-.09, -.02, y), .05, y1 - .03, 70, 72); return Pano(simular(P, sobra, np.interp(y, [y1, y1 + .05, y1 * .75, y1 * .6, -.05, .03], [1.0 if not suelto else B, 1.02 if not suelto else B, B + .04, B, 1.05, 1.0]), s, [solido(C)], pasos=42, rigidez=rigidez, gravedad=.2, meneo=.0025, bulto=4, semilla=semilla))


def tela_pernera(hol=.012, boca=.070, y1=-.478, B=1.20, rigidez=1.0, semilla=102, ciñe=False):
    """De la rodilla (redonda, gira dentro del muslo) al bajo, que hace pliegues sobre el zapato."""
    nv, nu = 110, 130; TH = np.broadcast_to(np.arange(nu) * 360 / nu, (nv, nu)); t = np.linspace(0, 1, nv); a = rad(8 + 82 * np.clip(t / .14, 0, 1)); y = np.where(t < .14, .058 * np.cos(a), np.interp(t, [.14, 1], [0, y1])); Y = np.broadcast_to(y[:, None], (nv, nu)); f = lambda th, y: np.maximum(PI(th, np.clip(y, -.50, 0)), .050 * suave(-.20, 0, y) + .040 * suave(-.02, -.20, y)); w = suave(-.10, y1 + (.03 if ciñe else .10), Y); r = (f(TH, Y) + hol) * (1 - w) + w * (boca + .003 * np.cos(rad(TH))); r = np.maximum(r, f(TH, Y) + .006); P = polar(TH, r * np.where(t < .14, np.sin(a), 1)[:, None], Y)
    s = np.zeros((nv, 1)); s[:16] = 1; s[-3:] = 1; C, *_ = tubo(lambda t, y: f(t, y) + .002, .03, y1 - .04, 70, 72); return Pano(simular(P, np.interp(y, [y1, y1 + .12, 0], [1.05, 1.05, 1.02]), np.interp(y, [y1, y1 + .06, y1 + .22, -.05, 0], [B + .14, B + .12, B - .04, 1.06, 1.0]), s, [solido(C)], pasos=46, rigidez=rigidez, gravedad=.25, meneo=.0025, bulto=4, semilla=semilla))


def _pantalon(k, nombre, pel, mus, per, pm, pp, canto=5):
    """pel, mus, per: dibujos de la cadera (1800x400), el muslo (1100x1180) y la pernera (1100x1060)."""
    D, E = Tela(1800, 400, 401), Tela(1100, 1180, 402); m, n = np.ones((400, 1800)), np.ones((1180, 1100)); pel(D, m); mus(E, n)
    Y = np.linspace(1.240, 1.050, 60); TH = np.arange(150) * 360 / 150; T_, YY = np.meshgrid(TH, Y); g = np.random.default_rng(7); r = cadera(T_, np.maximum(YY, 1.095)) + .0085 + .0015 * ndi.gaussian_filter(g.normal(size=T_.shape), (3, 6), mode=('nearest', 'wrap')) * 8; r = r * np.interp(YY, [1.050, 1.062, 1.082, 1.110, 1.135], [.50, .82, .94, .982, 1.0]); q = Pano(polar(T_, r, YY, C0))
    k.capa('p', D, m > .5, lambda c, f, h: q(ang(c) / 360., f / 400., h), 8, 8, 1.12, (0, 0, 1800, 400), 3400, canto, '_cadera'); k.capa('m', E, n > .5, lambda c, f, h: pm(vu(c), f / 1180., h), 8, 480, .90, (0, 0, 1100, 1180), 3800, 2 if per else canto)
    if per: pm, pp = empalma(pm, pp, A_M, A_PIE, pm.F[..., 2].min(), 1.035, .09)
    if per: F = Tela(1100, 1060, 403); o = np.ones((1060, 1100)); per(F, o); k.capa('b', F, o > .5, lambda c, f, h: pp(vu(c), f / 1060., h), 1030, 480, .90, (0, 0, 1100, 1060), 3800, canto, '_pernera')
    k.abrir(); coloca(k, {'': A_M, '_pernera': A_PIE}); a, b = malla_en(_mu, -.54, .0, A_M); c, d = malla_en(PI, -.50, 0, A_PIE); V = np.concatenate([a, c]); Q = np.concatenate([b, d + len(a)]); V = np.concatenate([V, V * [-1, 1, 1]]); Q = np.concatenate([Q, Q[:, ::-1] + len(V) // 2]); T = hueso('Torso')
    k.cocer(nombre, {'Torso': (T, False, '_cadera', np.linalg.inv(T)), **par('Thigh', A_M, '', np.linalg.inv(A_M)), **(par('Shin', A_PIE, '_pernera', np.linalg.inv(A_PIE)) if per else {})}, (V, Q), lambda h: REFV if h.startswith('Shin') else REF, ao=.035)


def _trabillas(d, m, col, clase, hilo, alto=64, boton=LATON * .9, bragueta=True):
    """Pretina con trabillas, botón y bragueta."""
    z = m * (d.F < alto); d.tejido(z, col, clase, 6, 5, 4); [d.hilvan(z, w, 12, 8, hilo) for w in (7,)]
    for x in (560, 1240, 250, 1550, 0, 1800): t = d.poli([(x - 14, 2), (x + 14, 2), (x + 14, alto + 12), (x - 14, alto + 12)]); d.tejido(t, np.asarray(col) * 1.05, clase, 13, 4, 3)
    if bragueta: d.boton(900, alto / 2, 14, boton); d.costura([(900, alto), (900, 400)], 0, hilo, 4, False); [d.raya(bez((900 + w, alto + 8), (900 + w, 250), (900 + w * .8, 300), (900, 330), 16), 1.6, hilo, 2) for w in (44, 52)]


def _desgaste(d, m, cx, cy, rx, ry, f=.55): d.col *= (1 + f * np.exp(-((d.C - cx) / rx)**2 - ((d.F - cy) / ry)**2) * (1 + .25 * ruido(d.g, m.shape, 20)) * m)[..., None]


def vaqueros(k):
    """Vaqueros rectos: cinco bolsillos, pespunte naranja, remaches y desgaste en muslos y rodillas."""
    co, hi = VAQUERO * .92, NARANJA
    def a(d, m):
        d.tejido(m, co, 'vaquero', 0, 1, 0); [_desgaste(d, m, x, 420, 160, 200, .5) for x in (640, 1160)]; _trabillas(d, m, co, 'vaquero', hi)
        for q in (1, -1):
            X = lambda x: 900 + q * x; P = bez((X(180), 60), (X(190), 150), (X(280), 200), (X(420), 190), 20); d.costura(P, 6, hi); [d.boton(*p, 7, LATON) for p in ((X(186), 76), (X(404), 186))]; d.costura([(X(450), 60), (X(450), 400)], 6, hi)
            b = d.poli([(X(560), 120), (X(780), 105), (X(778), 280), (X(672), 330), (X(566), 292)]); d.tejido(b, co * 1.06, 'vaquero', 7, 6, 5); [d.hilvan(b, w, 12, 8, hi) for w in (7, 14)]; [d.raya(bez((X(562), 190 + e), (X(620), 170 + e), (X(640), 240 + e), (X(672), 236 + e), 14) + bez((X(672), 236 + e), (X(704), 240 + e), (X(724), 166 + e), (X(779), 182 + e), 14), 1.8, hi, 2) for e in (0, 9)]
        t = d.poli([(1500, 8), (1600, 8), (1600, 78), (1500, 78)]); d.tejido(t, np.array([.42, .22, .10]), 'cuero', 12, 5, 4, 0, 'cuero'); d.hilvan(t, 6, 10, 7, hi); d.costura([(4, 60), (4, 400)], 6, hi)
    def b(d, m): d.tejido(m, co, 'vaquero', 0, 1, 0); _desgaste(d, m, 550, 380, 190, 330, .75); _desgaste(d, m, 550, 1040, 200, 150, .6); [d.costura([(x, 0), (x, 1180)], 7, hi) for x in (275, 825)]; [d.raya([(420 + 30 * i, 120 + 46 * i), (690 - 20 * i, 150 + 46 * i)], 7, co * 1.75, .6, m, 0) for i in range(4)]
    def c(d, m): d.tejido(m, co, 'vaquero', 0, 1, 0); _desgaste(d, m, 550, 120, 190, 190, .6); [d.costura([(x, 0), (x, 1060)], 7, hi) for x in (275, 825)]; d.dobladillo(m, 26, None, 1.0 * (d.F > 900), 5, hi)
    _pantalon(k, 'Calzon_Aldea_Vaqueros', a, b, c, tela_muslo(.010, rigidez=1.4), tela_pernera(.012, .072, B=1.24, rigidez=1.4), 6)


def cargo(k):
    """Pantalón de faena con bolsillos de fuelle a los lados, rodilleras y bajo ceñido."""
    co = np.array([.25, .26, .16]); hi = co * .55; G = lambda d, m: d.tejido(m, co, 'sarga', 0, 1, 0)
    def a(d, m):
        G(d, m); _trabillas(d, m, co, 'sarga', hi, boton=co * .5)
        for q in (1, -1): X = lambda x: 900 + q * x; d.costura([(X(210), 64), (X(400), 290)], 6, hi); d.costura([(X(450), 60), (X(450), 400)], 6, hi); bolsillo(d, [(X(560), 130), (X(780), 120), (X(778), 320), (X(566), 330)], co * 1.04, 'sarga', (min(X(552), X(788)), max(X(552), X(788)), 100, 178), hi, 7, co * .45)
    def b(d, m):
        G(d, m); [d.costura([(x, 0), (x, 1180)], 7, hi) for x in (275, 825)]; p = d.poli([(676, 520), (974, 520), (974, 900), (676, 900)]); d.tejido(p, co * 1.02, 'sarga', 20, 9, 9); d.hilvan(p, 9, 12, 8, hi); [d.costura([(x, 610), (x, 890)], 7, hi, 6) for x in (770, 880)]; t = d.poli([(664, 490), (986, 490), (986, 590), (960, 626), (690, 626), (664, 590)]); d.tejido(t, co * 1.10, 'sarga', 30, 9, 8); d.hilvan(t, 9, 12, 8, hi); [d.boton(x, 592, 11, co * .4, 'tela') for x in (710, 940)]
        r = d.poli([(400, 880), (700, 880), (720, 1190), (380, 1190)]); d.tejido(r * (d.C < 660), co * 1.06, 'sarga', 6, 6, 5); d.costura([(400, 890), (664, 890)], 7, hi)
    def c(d, m): G(d, m); [d.costura([(x, 0), (x, 1060)], 7, hi) for x in (275, 825)]; r = d.poli([(400, -9), (700, -9), (670, 190), (430, 190)]); d.tejido(r, co * 1.06, 'sarga', 6, 6, 5); d.hilvan(r, 8, 12, 8, hi); z = m * (d.F > 976); d.tejido(z, co * .92, 'canale', 2, 5, 4); d.costura([(0, 976), (1100, 976)], 6, hi, 5, False); [d.cordon_([(825 + e * 12, 976), (825 + e * 30, 1050)], 6, NEGRO, 6) for e in (1, -1)]
    _pantalon(k, 'Calzon_Aldea_Cargo', a, b, c, tela_muslo(.020, B=1.18, rodilla=.017, rigidez=1.2, sobra=1.06), tela_pernera(.017, .058, B=1.30, rigidez=1.1, ciñe=True), 5)


def chinos(k):
    """Pantalón de vestir con raya planchada, bolsillos al bies y vuelta en el bajo."""
    co = np.array([.40, .33, .24]); hi = co * .6; G = lambda d, m: d.tejido(m, co, 'sarga', 0, 1, 0)
    def raya(d, m, x=550): d.h += 5 * np.exp(-((d.C - x) / 5.)**2) + 3 * np.exp(-np.abs(d.C - x) / 30.); d.col *= (1 + .10 * np.exp(-((d.C - x) / 4.)**2))[..., None]
    def a(d, m):
        G(d, m); _trabillas(d, m, co, 'sarga', hi, boton=NOGAL * .8)
        for q in (1, -1): X = lambda x: 900 + q * x; d.costura([(X(230), 64), (X(390), 330)], 5, hi, 5, False); d.costura([(X(450), 60), (X(450), 400)], 5, hi, 4, False); d.trazo([(X(570), 190), (X(770), 190)], 10, 5, None, co * .8, 'tela'); d.trazo([(X(570), 190), (X(770), 190)], 2, -4, None, co * .2, 'tela'); d.boton(X(670), 214, 8, NOGAL * .8, 'tela'); d.costura([(X(240), 70), (X(232), 260)], 4, hi, 5, False)
    def b(d, m): G(d, m); raya(d, m); [d.costura([(x, 0), (x, 1180)], 5, hi, 4, False) for x in (275, 825)]
    def c(d, m): G(d, m); raya(d, m); [d.costura([(x, 0), (x, 1060)], 5, hi, 4, False) for x in (275, 825)]; z = m * (d.F > 960); d.tejido(z, co * 1.04, 'sarga', 9, 6, 5)
    _pantalon(k, 'Calzon_Aldea_Chinos', a, b, c, tela_muslo(.011, B=1.05, rigidez=2.0, sobra=1.02), tela_pernera(.012, .070, B=1.10, rigidez=2.0), 5)


def joggers(k):
    """Pantalón de chándal: cordón, dos rayas a los lados y puño de canalé en el tobillo."""
    co = np.array([.085, .095, .13]); hi = co * 2.4; G = lambda d, m: d.tejido(m, co, 'jersey', 0, 1, 0); R = lambda d, xs, y=9999: [d.tejido(1.0 * (np.abs(d.C - x) < 11) * (d.F < y), BLANCO, 'jersey', 2, 3, 2) for x in xs]
    def a(d, m): G(d, m); R(d, (434, 466, 1334, 1366)); z = m * (d.F < 76); d.tejido(z, co * .95, 'canale', 3, 5, 4); [d.costura([(900 + q * 240, 90), (900 + q * 380, 330)], 5, hi, 5) for q in (1, -1)]; [d.cordon_(bez((900 + q * 14, 40), (900 + q * 40, 120), (900 + q * 24, 180), (900 + q * 40, 250), 14), 9, BLANCO, 7) for q in (1, -1)]; [d.ojete(900 + q * 16, 40, 8, ACERO) for q in (1, -1)]
    def b(d, m): G(d, m); R(d, (809, 841)); d.costura([(275, 0), (275, 1180)], 5, hi)
    def c(d, m): G(d, m); R(d, (809, 841), 960); d.costura([(275, 0), (275, 960)], 5, hi); z = m * (d.F > 960); d.tejido(z, co * .95, 'canale', 2, 5, 4); d.costura([(0, 960), (1100, 960)], 5, co * .5, 5, False)
    _pantalon(k, 'Calzon_Aldea_Joggers', a, b, c, tela_muslo(.016, B=1.16, rodilla=.014, rigidez=.8, sobra=1.05), tela_pernera(.014, .050, B=1.26, rigidez=.8, ciñe=True), 5)


def bermudas(k):
    """Bermudas de algodón con cordón, bolsillos y vuelta."""
    co = np.array([.46, .37, .25]); hi = co * .6; G = lambda d, m: d.tejido(m, co, 'sarga', 0, 1, 0)
    def a(d, m): G(d, m); z = m * (d.F < 72); d.tejido(z, co * .97, 'canale', 3, 5, 4); [(d.costura([(900 + q * 220, 80), (900 + q * 390, 310)], 6, hi), d.costura([(900 + q * 450, 72), (900 + q * 450, 400)], 6, hi), bolsillo(d, [(900 + q * 570, 140), (900 + q * 770, 130), (900 + q * 768, 320), (900 + q * 574, 330)], co * 1.03, 'sarga', None, hi, 6)) for q in (1, -1)]; [d.cordon_(bez((900 + q * 14, 40), (900 + q * 44, 120), (900 + q * 24, 170), (900 + q * 44, 240), 14), 9, BLANCO, 7) for q in (1, -1)]
    def b(d, m): G(d, m); [d.costura([(x, 0), (x, 1180)], 6, hi) for x in (275, 825)]; d.dobladillo(m, 40, None, 1.0 * (d.F > 900), 6, hi)
    _pantalon(k, 'Calzon_Aldea_Bermudas', a, b, None, tela_muslo(.018, -.450, B=1.06, rigidez=.9, sobra=1.04, suelto=.030), None, 6)


# ---------------------------------------------------------------------------- faldas
def _tablas(D, m, col, clase, n, x0=0.0, y0=70):
    """Tablas planchadas: cada una pisa a la siguiente."""
    t = ((D.C - x0) / (1800 / n)) % 1; k = suave(y0 * .6, y0 * 2.2, D.F); D.tejido(m, col, clase, 0, 3, 1); D.h += k * (15 * t**1.2) - k * 7 * np.exp(-((t - .02) / .03)**2); D.col *= (1 - k * (.34 * suave(.20, 0, t)) + k * .10 * suave(.6, 1, t))[..., None]


def falda_plisada(k):
    """Falda plisada por la pantorrilla."""
    co = np.array([.42, .10, .14]); p = tela_falda(.66, .24, 30, 1.05, 111, rigidez=3.0); D = Tela(1800, 1120, 411); m = 1.0 * (D.F < 1108); _tablas(D, m, co, 'jersey', 30); z = 1.0 * (D.F < 62); D.tejido(z, co * 1.05, 'jersey', 7, 5, 4); D.hilvan(z, 7, 12, 8, co * .6); D.dobladillo(m, 14, None, 1.0 * (D.F > 1040), 3, co * .6); _falda(k, 'Falda_Aldea_Plisada', [('s', D, m, p, 0, (8, 8, 1.12), 8000, 3)])


def minifalda(k):
    """Minifalda plisada a cuadros."""
    p = tela_falda(.34, .28, 24, 1.05, 112, rigidez=3.0); co = np.array([.30, .30, .33]); D = Tela(1800, 600, 413); m = 1.0 * (D.F < 588); cuadros(D, m, np.array([.40, .39, .40]), np.array([.10, .10, .12]), 90); c, h = D.col.copy(), D.h.copy(); _tablas(D, m, BLANCO, 'jersey', 24); D.col = D.col / BLANCO * c * .95; z = 1.0 * (D.F < 62); D.tejido(z, co, 'sarga', 7, 5, 4); D.hilvan(z, 7, 12, 8, HILO); [D.boton(900 + e, 31, 11, LATON) for e in (-30, 30)]; D.dobladillo(m, 14, None, 1.0 * (D.F > 520), 3, HILO * .6); _falda(k, 'Falda_Aldea_Mini', [('s', D, m, p, 0, (8, 8, 1.12), 7000, 3)])


def falda_vaquera(k):
    """Falda vaquera por medio muslo, abotonada por delante."""
    co, hi = VAQUERO, NARANJA; D = Tela(1800, 720, 415); m = 1.0 * (D.F < 706); D.tejido(m, co, 'vaquero', 0, 4, 2); [_desgaste(D, m, x, 380, 170, 240, .55) for x in (620, 1180)]; _trabillas(D, m, co, 'vaquero', hi, 62, bragueta=False); [D.costura([(900 + q * 40, 62), (900 + q * 40, 720)], 6, hi) for q in (1, -1)]; [D.boton(900, y, 14, LATON * .9) for y in (32, 140, 250, 360, 470, 580)]
    for q in (1, -1): X = lambda x: 900 + q * x; D.costura(bez((X(170), 62), (X(190), 170), (X(280), 220), (X(430), 200), 20), 6, hi); D.costura([(X(450), 62), (X(450), 720)], 6, hi); b = D.poli([(X(560), 130), (X(780), 120), (X(778), 300), (X(672), 350), (X(566), 310)]); D.tejido(b, co * 1.06, 'vaquero', 7, 6, 5); [D.hilvan(b, w, 12, 8, hi) for w in (7, 14)]
    D.dobladillo(m, 24, None, 1.0 * (D.F > 600), 5, hi); p = tela_falda(.42, .10, 6, 1.05, 113, rigidez=3.0); _falda(k, 'Falda_Aldea_Vaquera', [('s', D, m, p, .002, (8, 8, 1.12), 6500, 6)])


def faldon_gabardina(k):
    """Lo que cuelga de la gabardina: cruzada delante, abierta detrás y con el cinturón de hebilla."""
    co, hi = CARAMELO, CARAMELO * .55; D = Tela(1800, 1100, 417); m = 1.0 * (D.F < 1088) * (1 - D.poli([(1000, 360), (1016, 360), (1130, 1110), (930, 1110)])); D.tejido(m, co, 'sarga', 0, 5, 3); t = D.poli([(-9, 520), (12, 520), (60, 1110), (-9, 1110)]) + D.poli([(1788, 520), (1809, 520), (1809, 1110), (1740, 1110)]); m = m * (1 - np.clip(t, 0, 1)); D.costura([(1006, 60), (1006, 380)], 9, hi, 6); D.hilvan(m, 11, 12, 8, hi, 1.0 * (D.F > 300)); [botones(D, x, (190, 330), 14, np.array([.16, .09, .05])) for x in (800, 960)]; [D.costura([(900 + q * 450, 60), (900 + q * 450, 1090)], 6, hi) for q in (1, -1)]
    for q in (1, -1): b = D.poli([(900 + q * 270, 170), (900 + q * 310, 160), (900 + q * 370, 340), (900 + q * 330, 356)]); D.tejido(b, co * 1.05, 'sarga', 9, 6, 5); D.hilvan(b, 7, 11, 7, hi)
    D.correa_([(-20, 44), (1820, 44)], 66, co * .92, .47, 1.0 * (D.F < 90), 12, 0, NOGAL * 1.3); [D.tejido(D.poli([(x - 13, 0), (x + 13, 0), (x + 13, 92), (x - 13, 92)]), co, 'sarga', 20, 4, 3) for x in (450, 1350)]; D.tejido(D.poli([(1010, 60), (1062, 60), (1080, 330), (1052, 352), (1022, 336)]), co * .92, 'sarga', 14, 6, 5)
    m = np.maximum(m, 1.0 * (D.F < 80)); p = tela_falda(.62, .16, 10, 1.10, 114, rigidez=2.2); _falda(k, 'Falda_Aldea_Gabardina', [('s', D, m, p, .012, (8, 8, 1.12), 7500, 7)])


def faldon_bata(k):
    """Faldón de la bata: abierto, con dos bolsillos grandes."""
    co, hi = BLANCO * 1.02, BLANCO * .62; D = Tela(1800, 920, 419); m = 1.0 * (D.F < 908) * (np.abs(D.C - 900) > 70 + .13 * D.F); m = m * (1 - np.clip(D.poli([(-9, 420), (10, 420), (50, 930), (-9, 930)]) + D.poli([(1790, 420), (1809, 420), (1809, 930), (1750, 930)]), 0, 1)); D.tejido(m, co, 'sarga', 0, 5, 3); D.hilvan(m, 11, 12, 8, hi, 1.0 * (D.F > 40)); [D.costura([(900 + q * 450, 0), (900 + q * 450, 900)], 6, hi) for q in (1, -1)]; [bolsillo(D, [(900 + q * 220, 190), (900 + q * 410, 190), (900 + q * 410, 450), (900 + q * 220, 450)], co, 'sarga', None, hi, 8) for q in (1, -1)]
    p = tela_falda(.52, .13, 8, 1.05, 115, rigidez=2.6); _falda(k, 'Falda_Aldea_Bata', [('s', D, m, p, .010, (8, 8, 1.12), 6500, 6)])


# ---------------------------------------------------------------------------- calzado
def _planta(k, R, y0=-.0115, y1=.020, fuera=.004, punta=.010, talon=0.0, arco=0.0, onda=0.0):
    """Suela gorda con el canto a la vista. talon: cuánto sube el canto atrás; arco: hueco del puente (tacón)."""
    def pon(k_, fan, S, T_):
        a = np.linspace(0, 2 * np.pi, 240); zz = .0600 - .1505 * np.cos(a); w = np.where(zz < 0, .058 * np.sqrt(np.clip(1 - (np.minimum(zz, 0) / -.0915)**2, 0, 1)), (fan(np.clip(zz, 0, .206)) + .004) * np.sqrt(np.clip((.2115 - zz) / .012, 0, 1))); x = w * np.sign(np.sin(a)); e = np.stack([x, zz], 1); e = ndi.gaussian_filter1d(e[:-1], 1.5, axis=0, mode='wrap'); d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([e, e[:1]]), axis=0).T))]); e = np.vstack([e, e[:1]]); u = d / d[-1]
        V_, O_ = np.array([0, .16, .22, .40, .62, .78, .86, 1.0]), None
        def g(U, V):
            q = np.stack([np.interp(U, u, e[:, i]) for i in (0, 1)], -1); t = np.stack([np.interp((U + .004) % 1, u, e[:, i]) - np.interp((U - .004) % 1, u, e[:, i]) for i in (0, 1)], -1); t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9); n = np.stack([t[..., 1], -t[..., 0]], -1); n = n * np.sign((n * (q - np.array([0, .06]))).sum(-1, keepdims=True) + 1e-9); z = q[..., 1]
            alto = y1 + punta * suave(.15, .20, z) + talon * suave(-.02, -.08, z) + onda * np.sin((z + .09) * 48); suelo = y0 + arco * suave(-.030, -.024, z) * suave(.075, .035, z) + .006 * suave(.17, .21, z); r = np.interp(V, V_, [0, .96, 1, 1, 1, 1, 1, 1]); o = np.interp(V, V_, [0, 0, fuera * .8, fuera, fuera, fuera * .8, 0, -.012]); y = np.interp(V, V_, [0, 0, .06, .35, .70, .94, 1.0, .97]); P = np.array([0, .06]) + 0 * q; P = np.stack([0 * z, z], -1) * (1 - r[..., None]) + q * r[..., None] + n * o[..., None]; return np.stack([X0 + P[..., 0] - .004 * suave(.05, .20, P[..., 1]), -P[..., 1], S0 + suelo + (alto - suelo) * y], -1)
        k_.tira('suela', g, (81, 9), (241, 81), S, '_pie')
        if T_: k_.tira('tobillo', lambda U, V: polar(360 * U, .036 + .008 * V**.6, .172 - .100 * V, (X0, -.016)), (29, 4), (161, 41), T_, '_pie')
    return pon


def _pinta_suela(col, dibuja=None):
    def f(d, m): d.tejido(m, col, 'nailon', 0, 1, 0, 0, 'cuero'); dibuja and dibuja(d)
    return f


def _calza_hoy(k, nombre, col, estilo, suela, planta, calcetin=BLANCO, top=-.385, capas=None, ancho=1.0, tobillo=None, alto=.084, atras=None, ribete=None):
    """Zapato entero: empeine y talón casados, ribete del cuello, suela y calcetín (o su caña, en capas). alto: del borde; atras: dibujo del talón."""
    if capas is None:
        F_ = tela_cana(top, .004, 1.12, 1.02, .4, 121).F; ra = np.hypot(F_[..., 0], F_[..., 1]); F_ = F_ * np.stack([np.minimum(1, np.interp(F_[..., 2], [-.52, -.47, -.42], [.042, .047, .08]) / ra)] * 2 + [np.ones_like(ra)], -1); p = Pano(F_, fino=.8); D = Tela(1100, 420, 421); m = np.ones((420, 1100)); D.tejido(m, calcetin, 'punto', 0, 5, 3); capas = [('m', D, m, p, 420, (8, 8, 1.3), 2200, 3)]
    for l, d, m, p, al, at, tr, ca in capas: k.capa(l, d, m > .5, lambda c, f, h, p=p, al=al: p(vu(c), f / al, h), *at, (0, 0, 1100, al), tr, ca)
    zz = np.array([-.10, -.06, 0, .04, .08, .12, .15, .180, .206]); an = np.array([.046, .048, .050, .053, .058, .060, .056, .043, .003]) * ancho; hh = np.array([.112, .124, .128, .100, .072, .056, .046, .034, .003]); fan, fal = Pch(zz, an), Pch(zz, hh)
    D = Tela(480, 700, 331); m = np.ones((700, 480)); D.tejido(m, col, 'nailon', 0, 1, 0, 0, 'cuero'); estilo(D, m)
    def pie(c, f, h):
        t = np.clip((c - 240) / 232., -1.02, 1.02) * np.pi / 2; z = .008 + (f - 6) * (.198 / 690); w, a = fan(z), fal(z); q = .72; sx, cx_ = np.sign(np.sin(t)) * np.abs(np.sin(t))**q, np.abs(np.cos(t))**q; n = h * suave(.206, .188, z); return np.stack([X0 + (w + n) * sx - .004 * suave(.05, .20, z), -(z + n * .25), S0 + (a - S0 + n) * cx_], -1)
    k.capa('e', D, m > .5, pie, 1460, 8, 1.2, (0, 0, 480, 700), 3400, 5, '_pie')
    E = Tela(720, 260, 332); n = np.ones((260, 720)); E.tejido(n, col, 'nailon', 0, 1, 0, 0, 'cuero'); atras and atras(E, n); w0 = float(fan(.008)); borde = lambda s_: alto + .012 * s_**2; pared = lambda y: np.clip(1 - np.clip(y / .131, 0, .97)**2.78, 0, 1)**.36
    def talon(c, f, h): q = rad(-14 + 208 * c / 720.); s_ = np.maximum(np.sin(q), 0); y = borde(s_) * (1 - f / 260.); r = pared(y); b = .006 * np.sin(np.pi * np.clip(y / .075, 0, 1)); return np.stack([X0 + ((w0 + .0015) * r + h) * np.cos(q), -(.010 - ((.092 + b) * (.55 + .45 * r) + h) * np.sin(q)), S0 + y], -1)
    k.capa('t', E, n > .5, talon, 1460, 870, .78, (0, 0, 720, 260), 1500, 5, '_pie'); k.abrir()
    S = k.rect((1460, 1300, 560, 120), suela); Tb = k.rect((1460, 1450, 560, 200), tobillo or (lambda d, m: d.tejido(m, calcetin, 'punto', 0, 1, 0))); planta(k, fan, S, Tb)
    if ribete: g, co_ = ribete; C = k.rect((1460, 1690, 560, 100), lambda d, m: d.tejido(m, co_, 'nailon', 0, 1, 0, 0, 'cuero')); c = np.linspace(20, 700, 40); k.tira('ribete', cordon(talon(c, np.full(40, 2.), np.full(40, -g * .45)), np.interp(np.arange(40), [0, 5, 34, 39], [g * .4, g, g, g * .4])), (39, 9), (161, 33), C, '_pie')
    T = k.T; A, K = A_PIE, K_PIE; coloca(k, {'': A}); a, b = malla_en(PI, -.52, .1, A); k.cocer(nombre, {**par('Shin', A, '', np.linalg.inv(A)), **par('Ankle', K, '_pie', np.linalg.inv(K))}, (a, b), REFV, ao=.035)


def _cordones(d, y0, y1, n, ancho, col, base, lazo=True):
    """Lengüeta, dos tiras de ojales y los cordones."""
    d.tejido(d.poli([(240 - ancho * .8, -9), (240 + ancho * .8, -9), (240 + ancho * .55, y1 + 12), (240 - ancho * .55, y1 + 12)]), np.asarray(base) * .9, 'nailon', -3, 5, 3, 0, 'cuero')
    for q in (1, -1): t = d.poli([(240 + q * ancho * .72, -9), (240 + q * (ancho + 34), -9), (240 + q * (ancho * .6 + 32), y1 + 26), (240, y1 + 34), (240 + q * ancho * .40, y1)]); d.tejido(t, np.asarray(base), 'nailon', 7, 7, 5, 0, 'cuero'); d.hilvan(t, 6, 10, 7, np.asarray(base) * .6)
    h = d.h.copy(); d.lazada(240, y0, y1, ancho, n, col, 8.5, lazo); d.h = h + (d.h - h) * .42


def zapatillas(k):
    """Zapatillas de calle blancas, con franja y talón de color."""
    co, ac = BLANCO, ROJO2
    def f(d, m):
        d.tejido(m, co, 'nailon', 0, 1, 0, 0, 'cuero'); t = d.poli(espejar([(0, 470), (100, 450), (240, 380), (240, 709), (0, 709)], 240)); d.tejido(t, co * .96, 'nailon', 5, 7, 5, 0, 'cuero'); d.hilvan(t, 7, 10, 7, co * .6); [d.trazo([(240 + q * x, 500 + 34 * j), (240 + q * x + .1, 500 + 34 * j)], 5, -4, None, co * .2, 'tela', 0) for q in (1, -1) for j in range(4) for x in (22, 62)]
        for q in (1, -1): s = d.poli([(240 + q * 120, 150), (240 + q * 160, 130), (240 + q * 239, 330), (240 + q * 239, 420), (240 + q * 200, 400)]); d.tejido(s, ac, 'nailon', 6, 6, 4, 0, 'cuero'); d.hilvan(s, 6, 10, 7, BLANCO * .8)
        _cordones(d, 60, 360, 6, 46, BLANCO * 1.05, co * .98)
    su = _pinta_suela(BLANCO * 1.0, lambda d: (d.raya([(0, d.AL * .62), (d.AN, d.AL * .62)], 5, ac, 2), [d.raya([(0, d.AL * y), (d.AN, d.AL * y)], 2, BLANCO * .5, -3) for y in (.42, .76)]))
    _calza_hoy(k, 'Bota_Aldea_Zapatillas', co, f, su, _planta(k, None, y1=.026, fuera=.004, punta=.008) , ribete=(.0088, ac), atras=lambda d, m: (d.tejido(d.poli([(300, 0), (420, 0), (440, 150), (280, 150)]), ac, 'nailon', 6, 6, 5, 0, 'cuero'), [d.costura([(x, 0), (x, 260)], 5, BLANCO * .6, 4) for x in (190, 530)]))


def deportivas(k):
    """Zapatillas de correr: malla, refuerzos y suela de espuma en cuña."""
    co, ac = np.array([.05, .33, .62]), np.array([.80, .42, .06])
    def f(d, m):
        d.tejido(m, co, 'nailon', 0, 1, 0); r = ((d.C // 6 + d.F // 6) % 2) < 1; d.h -= 1.4 * r; d.col *= (1 - .16 * r)[..., None]; t = d.poli(espejar([(0, 610), (120, 590), (240, 470), (240, 709), (0, 709)], 240)); d.tejido(t, co * .5, 'nailon', 5, 7, 5, 0, 'cuero')
        for q in (1, -1): [d.trazo(bez((240 + q * (96 + 30 * i), 60 + 90 * i), (240 + q * (150 + 20 * i), 160 + 90 * i), (240 + q * 200, 220 + 80 * i), (240 + q * 239, 230 + 80 * i), 16), np.linspace(17, 9, 16), 6, None, BLANCO if i < 3 else ac, 'cuero') for i in range(4)]
        _cordones(d, 60, 330, 6, 42, ac, co * .8)
    su = _pinta_suela(BLANCO, lambda d: (d.tejido(1.0 * (d.F < d.AL * .30), NEGRO * 1.6, 'nailon', 0, 3, 2, 0, 'cuero'), [d.raya([(x, d.AL * .20), (x + 10, d.AL * .34)], 5, NEGRO, -5) for x in range(0, d.AN, 26)], d.raya([(0, d.AL * .58), (d.AN, d.AL * .58)], 9, ac, 2)))
    _calza_hoy(k, 'Bota_Aldea_Deportivas', co, f, su, _planta(k, None, y1=.028, fuera=.007, punta=.004, talon=.016, onda=.002), alto=.088, ribete=(.0095, co * .5), atras=lambda d, m: (d.tejido(d.poli([(230, 60), (490, 60), (560, 270), (160, 270)]), co * .5, 'nailon', 7, 7, 6, 0, 'cuero'), d.tejido(d.poli([(330, -9), (390, -9), (390, 90), (330, 90)]), ac, 'sarga', 10, 5, 4)))


def _tacon(col): return _pinta_suela(np.asarray(col) * .6, lambda d: [d.raya([(0, d.AL * y), (d.AN, d.AL * y)], 2, np.asarray(col) * .25, -3) for y in (.40, .62)])


def oxford(k):
    """Zapato de cordones con puntera recta y picado."""
    co = np.array([.15, .070, .035])
    def f(d, m):
        d.tejido(m, co, 'nailon', 0, 1, 0, 0, 'cuero'); d.costura([(0, 500), (120, 486), (240, 482), (360, 486), (480, 500)], 7, co * 2, 5); [d.trazo([(x, 470 + .0006 * (x - 240)**2), (x + .1, 470 + .0006 * (x - 240)**2)], 5, -4, None, co * .2, 'tela', 0) for x in range(12, 480, 18)]; d.col *= (1 + .5 * np.exp(-((d.C - 240) / 90)**2 - ((d.F - 600) / 50)**2))[..., None]
        [d.costura(bez((240 + q * 70, 20), (240 + q * 90, 220), (240 + q * 150, 330), (240 + q * 239, 380), 20), 6, co * 2, 5) for q in (1, -1)]; _cordones(d, 60, 290, 5, 34, NEGRO * 1.5, co * 1.05)
    _calza_hoy(k, 'Bota_Aldea_Oxford', co, f, _tacon(co), _planta(k, None, y1=.010, fuera=.004, punta=.002, arco=.010), NEGRO * 2.2, ancho=.93, alto=.070, ribete=(.0035, co), atras=lambda d, m: d.costura([(360, 0), (360, 260)], 6, co * 2, 4))


def _bota_hoy(k, nombre, co, top, dibuja, estilo, suela, planta, hol=.007, ancho=.96, B=1.12):
    p = tela_cana(top, hol, B, 1.02, 2.4, 124); D = Tela(1100, 700, 423); m = np.ones((700, 1100)); D.tejido(m, co, 'nailon', 0, 1, 0, 0, 'cuero'); dibuja(D, m); q, *_ = tubo(lambda t, y: np.maximum(PI(t, np.clip(y, -.5, .06)), .04) + .004, top + .045, top - .03, 24, 90); F_ = Tela(1100, 200, 424); o = np.ones((200, 1100)); F_.tejido(o, NEGRO * 3, 'canale', 0, 1, 0)
    _calza_hoy(k, nombre, co, estilo, suela, planta, ancho=ancho, alto=.112, capas=[('m', D, m, p, 700, (8, 8, 1.3), 4000, 7), ('d', F_, o, Pano(q), 200, (8, 1100, 1.2), 900, 2)], tobillo=lambda d, m: d.tejido(m, co, 'nailon', 0, 1, 0, 0, 'cuero'))


def botines(k):
    """Botín Chelsea: elástico a los lados, tirador detrás y tacón bajo."""
    co = np.array([.20, .105, .055])
    def f(d, m): [(d.tejido(z, co * .35, 'canale', -4, 5, 3), d.costura(P, 7, co * 2, 4, False)) for x in (275, 825) for P in ([(x - 74, 0), (x - 66, 300), (x - 30, 480), (x + 30, 480), (x + 66, 300), (x + 74, 0)],) for z in (d.poli(P),)]; t = d.poli([(-9, 0), (26, 0), (26, 170), (-9, 170)]) + d.poli([(1074, 0), (1109, 0), (1109, 170), (1074, 170)]); d.tejido(t, co * 1.4, 'sarga', 9, 5, 4); d.dobladillo(m, 12, None, 1.0 * (d.F < 40), 3, co * 2)
    def e(d, m): d.tejido(m, co, 'nailon', 0, 1, 0, 0, 'cuero'); d.col *= (1 + .4 * np.exp(-((d.C - 240) / 90)**2 - ((d.F - 600) / 60)**2))[..., None]; [d.costura(bez((240 + q * 120, 0), (240 + q * 130, 120), (240 + q * 190, 230), (240 + q * 239, 260), 16), 6, co * 2, 4) for q in (1, -1)]
    _bota_hoy(k, 'Bota_Aldea_Botines', co, -.300, f, e, _tacon(co), _planta(k, None, y1=.011, fuera=.004, punta=.003, arco=.011), .005, .93)


def botas_militares(k):
    """Bota de cordones con puntera reforzada y suela de tacos."""
    co = np.array([.065, .058, .052]); hi = co * 3
    def f(d, m):
        d.tejido(d.poli([(490, -9), (610, -9), (610, 709), (490, 709)]), co * .8, 'nailon', -5, 5, 3, 0, 'cuero'); [(d.tejido(t, co * 1.1, 'nailon', 7, 7, 5, 0, 'cuero'), d.hilvan(t, 7, 11, 7, hi)) for q in (1, -1) for t in (d.poli([(550 + q * 58, -9), (550 + q * 128, -9), (550 + q * 128, 709), (550 + q * 58, 709)]),)]; d.lazada(550, 40, 680, 62, 8, NEGRO * 2.6, 9, False, ACERO); z = 1.0 * (d.F < 74); d.tejido(z * (np.abs(d.C - 550) > 128), co * .9, 'sarga', 9, 9, 8); [d.costura([(x, 74), (x, 700)], 7, hi) for x in (275, 825)]; d.costura([(0, 430), (420, 430)], 7, hi); d.costura([(680, 430), (1100, 430)], 7, hi)
    def e(d, m): d.tejido(m, co, 'nailon', 0, 1, 0, 0, 'cuero'); t = d.poli(espejar([(0, 470), (120, 446), (240, 390), (240, 709), (0, 709)], 240)); d.tejido(t, co * 1.25, 'nailon', 7, 8, 6, 0, 'cuero'); [d.hilvan(t, w, 10, 7, hi) for w in (7, 14)]; _cordones(d, 40, 330, 5, 46, NEGRO * 2.6, co * 1.1, False)
    su = _pinta_suela(NEGRO * 1.3, lambda d: ([d.trazo([(x, d.AL * .16), (x, d.AL * .52)], 9, -9, None, NEGRO * .5, 'cuero', 0) for x in range(0, d.AN, 24)], d.hilvan(1.0 * (d.F < d.AL * .80), 5, 10, 7, HILO * .9, 1.0 * (d.F > d.AL * .6))))
    _bota_hoy(k, 'Bota_Aldea_Militar', co, -.215, f, e, su, _planta(k, None, y1=.022, fuera=.007, punta=.004, arco=.007), .008, 1.0)


# ---------------------------------------------------------------------------- cabeza
def _cierra_cabeza(k, nombre): k.cocer(nombre, exportar_cabeza(), malla_cuerpo(CAB, 1.87, 2.0, CC), ao=.05)


def _copa(r0, z0, alto, hombro=.80, S=((0, .25, .5, .72, .88, 1), (1, .995, .93, .76, .47, .012), (0, .30, .60, .83, .96, 1))):
    """Copa de gorra o casco: r0(grados) radio de abajo, z0(grados) altura del borde; devuelve f(grados, s, h)."""
    Rk, Zk = Pch(S[0], S[1]), Pch(S[0], S[2])
    def f(t, s, h=0.0): a, b = (Rk(np.minimum(s + .01, 1)) - Rk(np.maximum(s - .01, 0))) * .10, (Zk(np.minimum(s + .01, 1)) - Zk(np.maximum(s - .01, 0))) * alto; l = np.maximum(np.hypot(a, b), 1e-9); return polar(t, r0(t) * Rk(s) + b / l * h, z0(t) + (alto + (1.945 - z0(t)) * 1.0) * Zk(s) - a / l * h, CC)
    return f


def _visera(k, D, m, r0, z0, L=.080, G=66., at=(8, 8, 1), cae=.024, tris=1500, letra='v', col=None):
    def sup(c, f, h, e=0.0):
        t = (c - D.AN / 2) / (D.AN / 2) * G; q = np.clip(f / D.AL, 0, 1); B = polar(t, r0(t) - .004, z0(t) + .004, CC); l = L * np.sqrt(np.clip(1 - (t / G)**2, 0, 1))**.75; x = B[..., 0]; y = B[..., 1] - l * q; z = B[..., 2] - .012 * q - cae * (x / .075)**2 * (.35 + .65 * q) + h + e; return np.stack([x * (1 + .06 * q), y, z], -1)
    k.capa(letra, D, m > .5, sup, *at, (0, 0, D.AN, D.AL), tris, 5); E = Tela(D.AN, D.AL, 433); n = np.ones((D.AL, D.AN)); E.tejido(n, col, 'sarga', 0, 1, 0); [E.hilvan(n, w, 11, 7, np.asarray(col) * .5, 1.0 * (E.F > 60)) for w in (30, 60, 90)]; k.capa(letra + 'i', E, m > .5, lambda c, f, h: sup(c, f, -h * .5, -.0045), at[0] + int(D.AN * at[2]) + 10, at[1], at[2], (0, 0, D.AN, D.AL), tris // 2, 0)


def gorra(k):
    """Gorra de béisbol de seis gajos con visera curva y parche bordado."""
    co, ac = np.array([.075, .10, .15]), ROJO2; r0, z0 = lambda t: CAB(t, 1.945) + .013, lambda t: 1.930 - .012 * (1 - np.cos(rad(t))); g = _copa(r0, z0, .118); D = Tela(1800, 700, 431); m = np.ones((700, 1800)); D.tejido(m, co, 'sarga', 0, 1, 0)
    for i in range(6): x = 150 + 300 * i; D.costura([(x, 0), (x, 700)], 8, co * 2.2, 6); D.ojete(300 * i + 1e-3, 330, 9, co * 2) if i else None
    D.tejido(1.0 * (D.F < 26), co * .9, 'sarga', 6, 9, 8); D.hilvan(m, 10, 12, 8, co * 2.2, 1.0 * (D.F > 600)); p = D.poli([(780, 380), (1020, 380), (1020, 590), (900, 640), (780, 590)]); D.tejido(p, ac, 'lana', 9, 8, 6); D.hilvan(p, 7, 9, 6, BLANCO); D.trazo([(820, 580), (900, 420), (980, 580)], 24, 2.5, None, BLANCO, 'tela'); D.trazo([(856, 532), (944, 532)], 18, 2.5, None, BLANCO, 'tela')
    k.capa('c', D, m > .5, lambda c, f, h: g(ang(c), np.clip(1 - f / 700, 0, 1), h), 8, 8, 1.12, (0, 0, 1800, 700), 4200, 3); V = Tela(800, 420, 432); v = np.ones((420, 800)); V.tejido(v, ac, 'sarga', 0, 5, 3); [V.hilvan(v, w, 12, 8, ac * .5, 1.0 * (V.F > 40)) for w in (12, 40, 68, 96, 124)]; _visera(k, V, v, r0, z0, .078, 58., (8, 820, 1.1), .024, 1600, col=ac * .9); k.abrir(); R = k.rect((8, 1400, 200, 200), lambda d, m: d.tejido(m, ac, 'sarga', 0, 1, 0)); _caja(k, 'boton', g(np.array(0.), np.array(1.)) + np.array([0, 0, .001]), np.eye(3), (.018, .018, .010), R, 2.4); _cierra_cabeza(k, 'Sombrero_Aldea_Gorra')


def gorro(k):
    """Gorro de lana de canalé con vuelta y pompón."""
    co = np.array([.62, .64, .67]); baja = lambda t: 1.928 - .040 * (1 - np.cos(rad(t))) / 2; p = _tela_cabeza(baja, .015, 1.04, 1.06, 131, 2.058); D = Tela(1800, 900, 435); m = np.ones((900, 1800)); D.tejido(m, co, 'canale', 0, 1, 0); D.h += 3.0 * np.cos(D.F * 2 * np.pi / 15); z = 1.0 * (D.F > 640); D.tejido(z, co * 1.02, 'canale', 17, 12, 13); D.h += z * 2.5 * np.cos(D.F * 2 * np.pi / 15); e = D.poli([(850, 720), (950, 720), (950, 800), (850, 800)]); D.tejido(e, np.array([.33, .20, .11]), 'nailon', 24, 5, 4, 0, 'cuero'); D.hilvan(e, 6, 9, 6, HILO)
    k.capa('p', D, m > .5, lambda c, f, h: p(ang(c) / 360., f / 900., h), 8, 8, 1.12, (0, 0, 1800, 900), 5600, 8); k.abrir(); R = k.rect((8, 1100, 900, 500), lambda d, m: d.rizo(m, (.70, .71, .74), 0, 15, 16)); _caja(k, 'pompon', p(.0, .0) + np.array([0, 0, .024]), np.eye(3), (.062, .062, .056), R, 2.05); _cierra_cabeza(k, 'Sombrero_Aldea_Gorro')


def pescador(k):
    """Sombrero de pescador, de lona con el ala pespunteada."""
    co = np.array([.44, .42, .33]); r0, z0 = lambda t: CAB(t, 1.945) + .014, lambda t: 1.945 + 0 * t; g = _copa(r0, z0, .084, S=((0, .3, .6, .74, .84, 1), (1, .98, .93, .84, .62, .012), (0, .42, .84, .955, .985, 1))); D, E, F = Tela(1800, 520, 437), Tela(1800, 420, 438), Tela(1800, 420, 438); m, n = np.ones((520, 1800)), 1.0 * (E.F < 404); D.tejido(m, co, 'sarga', 0, 1, 0); [D.costura([(x, 150), (x, 520)], 8, co * .55, 5) for x in (450, 1350)]; D.costura([(0, 170), (1800, 170)], 8, co * .55, 5); [D.ojete(x + e, 420, 9, ACERO) for x in (450, 1350) for e in (-50, 50)]
    for d in (E, F): d.tejido(n, co * (1 if d is E else .8), 'sarga', 0, 5, 3); [d.hilvan(n, w, 12, 8, co * .55, 1.0 * (d.F > 30)) for w in range(12, 390, 34)]
    ala = lambda c, f, h: polar(ang(c), r0(ang(c)) + .058 * np.clip(f / 404, 0, 1) + .55 * h, 1.949 - .040 * np.clip(f / 404, 0, 1)**1.1 + .006 * np.sin(rad(3 * ang(c) + 40)) * f / 404 + .8 * h, CC); k.capa('c', D, m > .5, lambda c, f, h: g(ang(c), np.clip(1 - f / 520, 0, 1), h), 8, 8, 1.12, (0, 0, 1800, 520), 3600, 3); k.capa('a', E, n > .5, ala, 8, 610, 1.12, (0, 0, 1800, 420), 3000, 5); k.capa('i', F, n > .5, lambda c, f, h: ala(c, f, -.0045 - .6 * h), 8, 1100, 1.12, (0, 0, 1800, 420), 1600, 0); k.abrir(); _cierra_cabeza(k, 'Sombrero_Aldea_Pescador')


def casco_obra(k):
    """Casco de seguridad amarillo, con nervios, visera y barboquejo."""
    co = np.array([.80, .58, .03]); r0, z0 = lambda t: CAB(t, 1.945) + .026, lambda t: 1.944 + 0 * t; g = _copa(r0, z0, .124); pl = lambda d, m, n=0, c=co, b=6, a=4: d.tejido(m, c, 'nailon', n, b, a, 0, 'cuero'); D = Tela(1800, 700, 441); m = np.ones((700, 1800)); pl(D, m)
    for a, w in ((900, 74), (0, 60), (1800, 60)): z = 1.0 * (np.abs(D.C - a) < w * (1 + 1.4 * (1 - D.F / 700))) * (D.F < 560); pl(D, z, 13, co, 16, 14)
    for q in (1, -1): [pl(D, D.poli([(900 + q * (300 + 120 * i), 170), (900 + q * (340 + 120 * i), 170), (900 + q * (322 + 120 * i), 470), (900 + q * (306 + 120 * i), 470)]), 8, co, 9, 8) for i in range(3)]
    p = D.poli([(826, 560), (974, 560), (974, 660), (826, 660)]); pl(D, p, 5, BLANCO, 5, 4); D.trazo([(850, 640), (880, 590), (900, 625), (922, 590), (950, 640)], 9, 3, None, np.array([.05, .16, .40]), 'cuero'); k.capa('c', D, m > .5, lambda c, f, h: g(ang(c), np.clip(1 - f / 700, 0, 1), h), 8, 8, 1.12, (0, 0, 1800, 700), 4400, 6)
    E, F = Tela(1800, 200, 442), Tela(1800, 200, 442); n = np.ones((200, 1800)); pl(E, n, 0, co, 9, 7); pl(F, n, 0, co * .6); L = lambda t: .014 + .040 * np.exp(-(((t + 180) % 360 - 180) / 48)**4); ala = lambda c, f, h: polar(ang(c), r0(ang(c)) - .004 + (L(ang(c)) + .004) * f / 200, 1.947 - .012 * (f / 200)**1.4 * (1 + np.cos(rad(ang(c)))) + h, CC); k.capa('a', E, n > .5, ala, 8, 820, 1.12, (0, 0, 1800, 200), 2400, 7); k.capa('i', F, n > .5, lambda c, f, h: ala(c, f, -.005 - .5 * h), 8, 1060, 1.12, (0, 0, 1800, 200), 1200, 0)
    k.abrir(); R = k.rect((8, 1320, 500, 60), lambda d, m: d.tejido(m, NEGRO * 1.4, 'sarga', 0, 1, 0)); a = np.arange(0, 361, 10.); k.tira('banda', lambda U, V: polar(360 * U, CAB(360 * U, 1.94) + .010, 1.946 - .020 * V, CC), (61, 4), (201, 9), R); _cierra_cabeza(k, 'Sombrero_Aldea_Casco')


Y_OJO, X_OJO, Z_OJO = 1.888, .0335, -.128      # altura, separación y hueco delante de los ojos (en ejes de Blender)


def _montura(k, nombre, w, h, forma, R, a, L=None, puente=.004, patilla=(1.0, .0035)):
    """Dos aros, puente y patillas; L: cristales oscuros."""
    s = np.linspace(0, 2 * np.pi, 49); sq = lambda x, p: np.sign(x) * np.abs(x)**p; X, Z = w / 2 * sq(np.cos(s), forma), h / 2 * sq(np.sin(s), forma); Z = np.where(Z < 0, Z * 1.08, Z); X = X * (1 + .10 * np.sin(s)); curva = lambda x: Z_OJO + 5.2 * x**2; pt = lambda x, z: np.stack([x, curva(x), Y_OJO + z], -1)
    for i, q in enumerate((1, -1)):
        k.tira(f'aro{i}', cordon(pt(q * (X_OJO + X), Z), a), (48, 8), (161, 25), R)
        if L: k.tira(f'cristal{i}', lambda U, V, q=q: pt(q * (X_OJO + np.interp(U, s / (2 * np.pi), X) * V), np.interp(U, s / (2 * np.pi), Z) * V) - np.array([0, 1., 0]) * (.0028 * (1 - V**2))[..., None], (33, 5), (121, 41), L)
        x1 = X_OJO + w / 2 * 1.02; P = np.array([[q * x1, curva(x1), Y_OJO + h * .30], [q * .076, -.082, Y_OJO + h * .28], [q * .0835, -.030, Y_OJO + .006], [q * .083, .000, Y_OJO + .002], [q * .080, .012, Y_OJO - .016]]); t = np.linspace(0, 1, 5); k.tira(f'patilla{i}', cordon(Pch(t, P)(np.linspace(0, 1, 26)), a * patilla[0]), (25, 7), (121, 17), R)
    x0 = X_OJO - w / 2 + .001; k.tira('puente', cordon(np.array([[-x0, curva(x0), Y_OJO + h * .14], [0, Z_OJO - .004, Y_OJO + h * .14 + puente], [x0, curva(x0), Y_OJO + h * .14]]), a), (9, 8), (41, 25), R); _cierra_cabeza(k, nombre)


def _abre_vacio(k): D = Tela(400, 60, 451); k.vistas['x'] = (D, np.zeros((60, 400)) > 1); k.abrir()


def gafas(k):
    """Gafas de pasta."""
    _abre_vacio(k); R = k.rect((8, 8, 900, 200), lambda d, m: d.tejido(m, NEGRO * 1.2, 'nailon', 0, 1, 0, 0, 'cuero')); _montura(k, 'Gafas_Aldea_Ver', .046, .036, .62, R, .0023)


def gafas_sol(k):
    """Gafas de sol con montura negra y cristal ahumado."""
    _abre_vacio(k); R = k.rect((8, 8, 900, 200), lambda d, m: d.tejido(m, NEGRO, 'nailon', 0, 1, 0, 0, 'cuero')); L = k.rect((8, 260, 600, 400), lambda d, m: (d.tejido(m, np.array([.05, .045, .05]), 'nailon', 0, 1, 0, 0, 'cuero'),)); _montura(k, 'Gafas_Aldea_Sol', .052, .043, .60, R, .0028, L)


def auriculares(k):
    """Auriculares de diadema acolchada."""
    _abre_vacio(k); ac = np.array([.72, .52, .08]); R, A_, H = k.rect((8, 8, 900, 200), lambda d, m: (d.tejido(m, NEGRO * 1.5, 'cuero', 0, 1, 0, 0, 'cuero'), [d.costura([(x, 0), (x, 200)], 5, NEGRO * 4, 6) for x in range(60, 900, 90)])), k.rect((8, 260, 500, 300), lambda d, m: (d.tejido(m, ac, 'nailon', 0, 1, 0, 0, 'cuero'), d.tejido(1.0 * (d.F < 110), NEGRO * 1.6, 'nailon', 0, 3, 2, 0, 'cuero'))), _metal(k, (560, 260, 300, 200), ACERO)
    a = np.linspace(-100, 100, 41); C = np.array([0, .004, 1.925]); r = lambda q: np.stack([.108 * np.sin(rad(q)), 0 * q, .150 * np.cos(rad(q))], -1); k.tira('diadema', lambda U, V: C + r(-100 + 200 * U) * (1 + (.09 * np.cos(2 * np.pi * V) * (.5 + .5 * np.cos(rad(-100 + 200 * U) * .9)))[..., None]) + np.array([0, 1., 0]) * (.014 * np.sin(2 * np.pi * V) * (.45 + .55 * np.cos(rad(-100 + 200 * U) * .8)))[..., None], (41, 9), (201, 41), R)
    for i, q in enumerate((1, -1)):
        c = np.array([q * .094, .004, 1.888]); f = lambda x_, r_, q=q, c=c: (lambda U, V: c + np.stack([q * np.interp(U, np.linspace(0, 1, len(x_)), x_), np.interp(U, np.linspace(0, 1, len(r_)), r_) * .86 * np.cos(2 * np.pi * V * q), np.interp(U, np.linspace(0, 1, len(r_)), r_) * np.sin(2 * np.pi * V * q)], -1))
        k.tira(f'almohadilla{i}', f([.004, -.006, -.011, -.008, .002], [.034, .037, .030, .021, .017]), (9, 21), (61, 81), R); k.tira(f'copa{i}', f([.022, .021, .017, .008, .000], [.001, .020, .031, .035, .034]), (9, 21), (61, 81), A_); k.tira(f'aro{i}', f([.0225, .0245, .0225], [.013, .016, .019]), (5, 21), (31, 81), H); k.tira(f'brazo{i}', cordon(np.array([c + np.array([q * .013, 0, .030]), c + np.array([q * .014, 0, .050]), C + r(np.array(q * 78.)) * 1.0]), .0055), (7, 8), (41, 25), H)
    _cierra_cabeza(k, 'Auriculares_Aldea')


# ---------------------------------------------------------------------------- complementos (van fijos al tronco)
_BUL = [None]


def _superficie(hol=.030):
    if _BUL[0] is None: _BUL[0] = Pano(meridianos(240, 260, 1.06, lambda y: hol + 0 * y, cadera)).F.reshape(-1, 3)
    return _BUL[0]


def corte(p0, n, centro, sep=.004, fino=3.0, N_=240):
    """Vuelta cerrada donde un plano corta la ropa: puntos y normales hacia fuera (para correas)."""
    F = _superficie(); n = np.asarray(n, float) / np.linalg.norm(n); p0, c = np.asarray(p0, float), np.asarray(centro, float); c = c - n * ((c - p0) @ n); d = (F - p0) @ n; q = F[np.abs(d) < .008]; e1 = np.cross(n, [0, 0, 1.]); e1 = e1 / np.linalg.norm(e1); e2 = np.cross(e1, n); e2 *= np.sign(e2[2]); v = q - c; a, r = np.arctan2(v @ e1, v @ e2), np.hypot(v @ e1, v @ e2); A = np.linspace(-np.pi, np.pi, N_, endpoint=False); R = np.full(N_, np.nan)
    for i, x in enumerate(A): z = np.abs((a - x + np.pi) % (2 * np.pi) - np.pi) < .05; R[i] = r[z].max() if z.any() else np.nan
    g = np.isnan(R); R[g] = np.interp(A[g], A[~g], R[~g], period=2 * np.pi); R = ndi.gaussian_filter1d(ndi.maximum_filter1d(R, 5, mode='wrap'), fino, mode='wrap') + sep; o = np.sin(A)[:, None] * e1 + np.cos(A)[:, None] * e2; return A, c + o * R[:, None], o, n, e1


def correa_cuerpo(k, nombre, P, o, n, ancho, R, grueso=.0035, lo=(61, 6), cerrada=True):
    """Tira plana que sigue los puntos P. o: hacia fuera; n: a lo ancho (uno o por punto)."""
    n = np.broadcast_to(n, np.shape(P)); W_ = np.vstack([n, n[:1]]) if cerrada else n
    P, o = np.asarray(P), np.asarray(o); s = np.linspace(0, 1, len(P) + (1 if cerrada else 0)); Q, O_ = (np.vstack([x, x[:1]]) if cerrada else x for x in (P, o)); i3 = lambda A, U: np.stack([np.interp(U, s, A[:, i]) for i in range(3)], -1)
    def g(U, V): q = 2 * np.pi * V; sq = lambda x, p: np.sign(x) * np.abs(x)**p; return i3(Q, U) + i3(W_, U) * (ancho / 2 * sq(np.cos(q), .55))[..., None] + i3(O_, U) * (grueso * sq(np.sin(q), .8))[..., None]
    k.tira(nombre, g, lo, (301, 33), R)


def mochila(k):
    """Mochila escolar con bolsillo, asa y tirantes acolchados."""
    _abre_vacio(k); co, cu = np.array([.10, .17, .19]), np.array([.36, .20, .10]); hi = co * 2.2
    B = k.rect((8, 8, 1300, 900), lambda d, m: (d.tejido(m, co, 'sarga', 0, 1, 0), [d.costura([(x, 0), (x, d.AL)], 8, hi, 5) for x in (330, 1040)], d.tejido(1.0 * (d.C < 330), cu, 'cuero', 0, 1, 0, 0, 'cuero'), cremallera(d, [(960, -9), (960, 909)], NEGRO, LATON, 30)))
    F = k.rect((8, 940, 900, 500), lambda d, m: (d.tejido(m, co * 1.08, 'sarga', 0, 1, 0), cremallera(d, [(640, -9), (640, 509)], NEGRO, LATON, 28), [d.costura([(x, 0), (x, d.AL)], 7, hi, 4) for x in (180, 720)])); R = k.rect((940, 940, 900, 160), lambda d, m: (d.tejido(m, co * .8, 'sarga', 0, 1, 0), [d.costura([(0, y), (900, y)], 6, hi, 5) for y in (20, 60, 100, 140)])); L = _r_cuero(k, (940, 1130, 700, 200), cu); H = _metal(k, (1660, 1130, 300, 200), LATON); X, Y, Z = np.eye(3)
    y0 = .142; _caja(k, 'cuerpo', (0, y0 + .068, 1.415), (X, Y, Z), (.285, .150, .390), B, 5.2); _caja(k, 'bolsillo', (0, y0 + .150, 1.335), (X, Y, Z), (.215, .060, .190), F, 4.6); _caja(k, 'parche', (0, y0 + .180, 1.390), (X, Y, Z), (.060, .012, .040), L, 6); [_caja(k, f'red{i}', (q * .150, y0 + .070, 1.315), (Y, X, Z), (.110, .034, .150), F, 4) for i, q in enumerate((1, -1))]
    k.tira('asa', cordon(np.array([[-.035, y0 + .030, 1.605], [-.030, y0 + .030, 1.640], [0, y0 + .030, 1.652], [.030, y0 + .030, 1.640], [.035, y0 + .030, 1.605]]), .0075), (17, 8), (81, 25), L)
    for i, q in enumerate((1, -1)):
        A, P, o, n, e1 = corte((q * .112, 0, 1.4), (1, 0, 0), (0, -.02, 1.42), .004); f = -np.sign(e1[1]); a = A * f; z = np.argsort(a); a, P, o = a[z], P[z], o[z]; m = (a > -1.05) & (a < 2.05); P, o = P[m], o[m]; W = np.broadcast_to(X * q, P.shape)
        g0 = np.degrees(np.arctan2(P[-1, 0], -(P[-1, 1] + C0[1]))); g = np.linspace(g0 + q * 8, q * 158, 26); y = np.interp(np.arange(26), [0, 8, 25], [P[-1, 2] - .035, P[-1, 2] - .070, 1.245]); B_ = polar(g, cadera(g, y) + .036, y, C0); ob = np.stack([np.sin(rad(g)), -np.cos(rad(g)), 0 * g], -1); v = suave(0, 9, np.arange(26))[:, None]; wb = X * q * (1 - v) + Z * v; P, o, W = np.vstack([P, B_]), np.vstack([o, ob]), np.vstack([W, wb]); P = ndi.gaussian_filter1d(P, 3, axis=0, mode='nearest'); W = W - o * (W * o).sum(1, keepdims=True); W = W / np.linalg.norm(W, axis=1, keepdims=True); correa_cuerpo(k, f'tirante{i}', P, o, W, .046, R, .0065, (61, 8), False); j = int(len(P) * .56); _caja(k, f'hebilla{i}', P[j] + o[j] * .008, (X, np.cross(X, o[j]), o[j]), (.044, .022, .010), H, 6)
    k.cocer('Mochila_Aldea', exportar_torso(), CUERPO_TORSO(), ao=.05)


def _bolso_cruzado(k, nombre, bolsa, correa, medidas, eslabon=None, tapa=True, cierre=LATON):
    """Bolso con la correa cruzada: del hombro izquierdo a la cadera derecha."""
    _abre_vacio(k); X, Y, Z = np.eye(3); B = k.rect((8, 8, 1200, 800), bolsa); R = k.rect((8, 840, 1200, 110), correa); H = _metal(k, (1240, 8, 300, 200), cierre); a, b = np.array([.108, 0, 1.690]), np.array([-.205, 0, 1.115]); n = np.cross(b - a, Y); A, P, o, n, _ = corte(a, n, (0, -.02, 1.42), .004, 4)
    if eslabon: L = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1).sum(); m = int(L / .026); s = np.linspace(0, 1, len(P) + 1); C = np.vstack([P, P[:1]]); O_ = np.vstack([o, o[:1]]); c = np.stack([np.interp((np.arange(m * 14) / (m * 14)), s, C[:, i]) for i in range(3)], -1); w = np.arange(m * 14) * 2 * np.pi / 14; oo = np.stack([np.interp((np.arange(m * 14) / (m * 14)), s, O_[:, i]) for i in range(3)], -1); [k.tira(f'cadena{i}', cordon(c + n * (.0060 * np.sin(w / 1 + i * np.pi))[:, None] + oo * (.0055 * np.cos(w + i * np.pi))[:, None], .0034), (m * 5, 5), (m * 10, 9), H) for i in (0, 1)]
    else: correa_cuerpo(k, 'correa', P, o, n, .036, R, .0032, (71, 6)); j = int(np.argmin(np.linalg.norm(P - np.array([.02, -.16, 1.52]), axis=1))); _caja(k, 'hebilla', P[j] + o[j] * .005, (n, np.cross(n, o[j]), o[j]), (.050, .030, .010), H, 6)
    g = -58.; q = rad(g); N_ = np.array([np.sin(q), -np.cos(q), 0]); T_ = np.array([np.cos(q), np.sin(q), 0]); w, d, h = medidas; r = float(cadera(np.array([g]), 1.13)[0]) + .034 + d / 2; c = np.array([0, -.03, 1.095]) + N_ * r; _caja(k, 'bolso', c, (T_, N_, Z), (w, d, h), B, 5.5)
    if tapa: _caja(k, 'tapa', c + N_ * (d * .16) + Z * h * .16, (T_, N_, Z), (w * 1.03, d * .82, h * .72), B, 6)
    _caja(k, 'cierre', c + N_ * (d * .60) - Z * h * .12, (T_, N_, Z), (.030, .010, .022), H, 5); [_caja(k, f'anilla{i}', c + T_ * (s * w * .50) + Z * h * .42, (T_, N_, Z), (.012, .014, .024), H, 4) for i, s in enumerate((1, -1))]; k.cocer(nombre, exportar_torso(), CUERPO_TORSO(), ao=.05)


def bandolera(k):
    """Bandolera de lona negra."""
    co = np.array([.07, .075, .085]); _bolso_cruzado(k, 'Bandolera_Aldea', lambda d, m: (d.tejido(m, co, 'sarga', 0, 1, 0), [d.costura([(x, 0), (x, d.AL)], 8, co * 3, 5) for x in (240, 1000)], cremallera(d, [(860, -9), (860, 809)], NEGRO, ACERO, 32)), lambda d, m: (d.tejido(m, co * 1.2, 'sarga', 0, 1, 0), [d.raya([(0, y), (1200, y)], 5, ROJO2, 1) for y in (28, 82)]), (.200, .070, .145), tapa=False, cierre=ACERO)


def bolso(k):
    """Bolso acolchado con cadena dorada."""
    co = np.array([.40, .22, .11])
    def b(d, m): d.tejido(m, co, 'nailon', 0, 1, 0, 0, 'cuero'); u, v = (d.C + d.F) / 74, (d.C - d.F) / 74; q = np.minimum(np.abs(u - np.round(u)), np.abs(v - np.round(v))); d.h += 9 * np.sqrt(np.clip(q * 2, 0, 1)); d.col *= (1 - .35 * suave(.06, 0, q))[..., None]
    _bolso_cruzado(k, 'Bolso_Aldea', b, lambda d, m: d.tejido(m, co, 'cuero', 0, 1, 0, 0, 'cuero'), (.185, .062, .125), True)


def bufanda(k):
    """Bufanda de punto gordo, con dos vueltas y flecos."""
    _abre_vacio(k); co = np.array([.58, .60, .64])
    def p(d, m): d.tejido(m, co, 'canale', 0, 1, 0); d.h += 3 * np.cos(d.F * 2 * np.pi / 16)
    R = k.rect((8, 8, 1900, 360), lambda d, m: (d.tejido(m, co, 'lana', 0, 1, 0), d.__setattr__('h', d.h + 6 * np.abs(np.sin(d.F * np.pi / 24)) + 2.5 * np.cos(d.C * 2 * np.pi / 12)), d.__setattr__('col', d.col * (.70 + .36 * np.abs(np.sin(d.F * np.pi / 24)))[..., None]))); E = k.rect((8, 400, 1100, 500), lambda d, m: (d.tejido(m, co, 'lana', 0, 1, 0), d.__setattr__('h', d.h + 6 * np.abs(np.sin(d.F * np.pi / 26)) + 2.5 * np.cos(d.C * 2 * np.pi / 12)), d.__setattr__('col', d.col * (.70 + .36 * np.abs(np.sin(d.F * np.pi / 26)))[..., None]), [d.tejido(1.0 * (np.abs(d.C - x) < 26), co * .45, 'lana', 0, 3, 1) for x in (820, 900)]))
    s = np.linspace(0, 2 * np.pi, 60); Y, Z = np.array([0, 1., 0]), np.array([0, 0, 1.])
    def aro(r, z, incl, a, g, arr): 
        def f(U, V): q = 2 * np.pi * U + np.pi; v = 2 * np.pi * V; c = np.stack([(r + .004) * np.sin(q), -(-.004 + r * .98 * np.cos(q)), z + incl * -np.cos(q) + .006 * np.sin(3 * q + g)], -1); n = np.stack([np.sin(q), -np.cos(q), 0 * q], -1); ar = 1 + arr * np.sin(5 * v + 6 * np.sin(q + g)) + .05 * np.sin(4 * q + g); return c + n * (a * .80 * np.cos(v) * ar)[..., None] + Z * (a * 1.25 * np.sin(v) * ar)[..., None]
        return f
    k.tira('vuelta0', aro(.108, 1.712, .026, .026, 0, .07), (49, 13), (301, 81), R); k.tira('vuelta1', aro(.126, 1.678, .030, .027, 2, .07), (49, 13), (301, 81), R)
    for i, (x, l) in enumerate(((.052, .40), (-.030, .30))):
        A, P, o, n, e1 = corte((x, 0, 1.4), (1, 0, 0), (0, -.02, 1.42), .008 + .006 * i); a = -A * np.sign(e1[1]) * -1; f = P[:, 1] < -.02; z = f & (P[:, 2] < 1.675) & (P[:, 2] > 1.672 - l); j = np.argsort(-P[z][:, 2]); Q, O_ = P[z][j], o[z][j]; O_ = O_ * [1, 1, .3]; O_ /= np.linalg.norm(O_, axis=1, keepdims=True); iq = lambda A_, U: np.stack([np.interp(U, np.linspace(0, 1, len(A_)), A_[:, m]) for m in range(3)], -1)
        def g(U, V, Q=Q, O_=O_, i=i): v = 2 * np.pi * V; w = .046 * (.72 + .28 * suave(0, .4, U)); return iq(Q, U) + np.array([1., 0, 0]) * (w * np.sign(np.cos(v)) * np.abs(np.cos(v))**.6 + .010 * np.sin(3 * U + 2 * i) * U)[..., None] + iq(O_, U) * (.008 + .008 * np.sin(v) + .004 * np.sin(np.cos(v) * 5 + 4 * U))[..., None]
        k.tira(f'cabo{i}', g, (25, 11), (161, 61), E); [k.tira(f'fleco{i}{j}', cordon(np.array([Q[-1] + O_[-1] * .008 + np.array([u, 0, .004]), Q[-1] + O_[-1] * .012 + np.array([u * 1.05, 0, -.022]), Q[-1] + O_[-1] * .008 + np.array([u * 1.10, 0, -.052])]), [.0045, .0040, .0050]), (4, 6), (17, 13), R) for j, u in enumerate(np.linspace(-.038, .038, 9))]
    k.cocer('Bufanda_Aldea', exportar_torso(), CUERPO_TORSO(), ao=.05)


def cinto_piel(k):
    """Cinturón de cuero liso con hebilla."""
    D = Tela(1800, 110, 461); m = _cinto(D, np.array([.13, .070, .040]), 66, .5, ACERO); D.correa_([(985, 55), (1015, 55)], 82, np.array([.13, .070, .040]), None, None, 9); _aro(k, D, m, 66, 1.200, .008, u=.00052); k.abrir(); _cierra(k, 'Cinturon_Aldea_Piel')


def cinto_obra(k):
    """Cinturón de herramientas: martillo, cinta métrica, destornilladores y bolsas."""
    ro = np.array([.42, .25, .12]); D = Tela(1800, 150, 463); m = _cinto(D, NEGRO * 2, 100, .5, ACERO); [D.raya([(0, y), (1800, y)], 3, np.array([.70, .42, .04]), 2, m) for y in (44, 106)]; y = 1.165; _aro(k, D, m, 100, y); k.abrir(); z = np.array([0, 0, 1.]); R = _r_cuero(k, (8, 200, 900, 500), ro); H = _metal(k, (940, 200, 400, 300), ACERO); G = k.rect((1380, 200, 300, 200), lambda d, m: (d.tejido(m, np.array([.55, .06, .05]), 'nailon', 0, 1, 0, 0, 'cuero'), [d.tejido(1.0 * (np.abs(d.F - f) < 12), NEGRO, 'nailon', 0, 2, 1, 0, 'cuero') for f in (50, 100, 150)])); A_ = k.rect((1380, 430, 300, 200), lambda d, m: (d.tejido(m, np.array([.74, .47, .03]), 'nailon', 0, 1, 0, 0, 'cuero'), d.tejido(1.0 * (np.abs(d.F - 100) < 26), NEGRO, 'nailon', 0, 3, 2, 0, 'cuero')))
    _bulto(k, 'bolsa', 62, y - .010, .130, .150, .060, R, .012, ((0, .92), (.04, .98), (.3, 1), (.75, .96), (.94, .86), (1, .10))); _bulto(k, 'bolsillo', 62, y - .070, .095, .085, .100, R, .012, ((0, .92), (.04, .98), (.3, 1), (.75, .96), (.94, .86), (1, .10)))
    for i, (g, dx) in enumerate(((50, 0), (58, 0), (68, 0))): p, n, t = _en(g, y, .050); _palo(k, f'mango{i}', [p + z * .004, p + z * .03, p + z * .060], [.009, .0105, .008], G if i != 1 else A_, 9, 6)
    p, n, t = _en(-62, y, .034); _palo(k, 'mango', [p + z * .050, p - z * .05, p - z * .15, p - z * .22], [.0095, .010, .0125, .0135], G, 10, 12); _palo(k, 'cabeza', [p + z * .060 - t * .050, p + z * .060 - t * .032, p + z * .060, p + z * .060 + t * .030, p + z * .052 + t * .066], [.0135, .0135, .011, .010, .003], H, 9, 12); k.tira('aro', cordon([p - n * .012 + t * .020 * np.cos(b) + n * (.022 * np.sin(b)) + z * .020 for b in np.linspace(0, 2 * np.pi, 16)], .0045), (15, 7), (61, 17), H)
    p, n, t = _en(-34, y, .034); _caja(k, 'metro', p - z * .012, (t, n, z), (.066, .036, .064), A_, 5); _caja(k, 'botonm', p + n * .019 - z * .012, (t, n, z), (.036, .006, .036), H, 2.4); _cierra(k, 'Cinturon_Aldea_Obra')


PRENDAS = {q.__name__: q for q in (vaqueros, cargo, chinos, joggers, bermudas, falda_plisada, minifalda, falda_vaquera, faldon_gabardina, faldon_bata, zapatillas, deportivas, oxford, botines, botas_militares, gorra, gorro, pescador, casco_obra, gafas, gafas_sol, auriculares, mochila, bandolera, bolso, bufanda, cinto_piel, cinto_obra)}
