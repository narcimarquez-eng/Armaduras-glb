"""Tema «lobo» (★ Cazador del Lobo Gris, ligera de grado D): cuero curtido, piel de lobo, hueso, y una cabeza de lobo por capucha. Con arco."""
import numpy as np
from scipy import ndimage as ndi

import formas
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import PIEL
from laminas_asesino import Sombra as Base
from temas import copia

SUF = 'Lobo'
GRIS, PARDO, GRANATE = (np.array(c) for c in ((.200, .190, .185), (.085, .055, .036), (.16, .085, .040)))


class Sombra(Base):
    def pelo(s, m, nivel=0.0, col=GRIS, p=30, largo=62, claro=1.0):
        """Piel: mechones que se pisan de arriba abajo, oscuros en la raíz y claros en la punta."""
        yy, xx = np.nonzero(m > .02); Z = np.s_[yy.min():yy.max() + 1, xx.min():xx.max() + 1]     # sólo la zona que ocupa
        g = np.random.default_rng(12); F, C = s.F[Z].astype(np.float32), s.C[Z].astype(np.float32); C = C + 9 * np.sin(F / 47 + C / 61) + 5 * np.sin(F / 19 + C / 33); z = np.full_like(F, -1.0); T = np.zeros_like(F); X = np.zeros_like(F); R = np.zeros_like(F)
        j0 = np.floor(F / (largo * .42)).astype(int)
        o = g.permutation(4096)
        for k in range(0, 7):                     # las puntas de cada fila caen por encima de las raíces de la siguiente
            j = j0 - k + 1; u = C / p + .5 * (j % 2) + .37 * np.sin(j * 7.1); i = np.round(u).astype(int); q = o[(i * 131 + j * 17) % 4096] / 4096.; x = (u - i) * 2 + .5 * (q - .5); t = (F - (j + .9 * ((q * 7.3) % 1 - .5)) * largo * .42) / (largo * (.85 + .65 * q)); b = (t > 0) & (t < 1) & (np.abs(x) < 1.25 * (1 - np.clip(t, 0, 1)**1.7))
            z = np.where(b, 1 - k, z); T = np.where(b, t, T); X = np.where(b, x, X); R = np.where(b, q, R)
        hebra = np.sin(C * 1.15 + 9 * R + 2.0 * X * T) * .5 + np.sin(C * 2.3 + 5 * R) * .25; v = ndi.gaussian_filter(g.random(F.shape), 34); v = (v - v.mean()) / v.std(); luz = (.34 + .95 * T**.8 + .22 * hebra * (.3 + T) + .35 * (R - .5) + .10 * v) * claro
        L = np.zeros((s.AL, s.AN)); L[Z] = np.clip(luz, .12, 2.2); s.placa(m, nivel, 9, 5, 'tela', np.asarray(col) * L[..., None]); s.h[Z] += np.where(m[Z] > .5, 5.5 * np.sqrt(np.clip(1 - X * X, 0, 1)) * (.35 + T) + 1.2 * hebra, 0)

    def pano(s, m, col, nivel=0.0, bisel=6, caida=2.0, damasco=0, pliegue=0, contra=1.5):
        if col is GRIS: return s.pelo(m, nivel)
        Base.pano(s, m, col, nivel, bisel, caida, damasco, pliegue, contra)

    def vuelos(s, m, onda, hondo=9.0): Base.vuelos(s, m, onda, hondo * .5)

    def acero_(s, m, nivel=0.0, bisel=9, caida=6, ribete=6, tono=.42):
        """En vez de acero, cuero cocido con el canto cosido en crudo."""
        s.cuero_(m, nivel, bisel, caida, 1.55, (ribete or 0) + 6 if ribete and ribete > 5 else 0, 0)

    def emblema(s, x, y, r, donde=None, alas=2):
        """Huella de lobo en hueso."""
        z = s.h[int(y), int(x)]; el = lambda cx, cy, a, b, g: s.poli([(cx + a * np.cos(t) * np.cos(g) - b * np.sin(t) * np.sin(g), cy + a * np.cos(t) * np.sin(g) + b * np.sin(t) * np.cos(g)) for t in np.linspace(0, 2 * np.pi, 40)[:-1]]) * (1 if donde is None else donde)
        q = s.poli(espejar([(0, y - r * .10), (r * .34, y + r * .08), (r * .62, y + r * .55), (r * .40, y + r * .86), (0, y + r * .70)], x)) * (1 if donde is None else donde); s.placa(q, z + 7, r * .22, r * .16, 'oro', ORO * .85)
        for a, d, g in ((-.72, .02, -.45), (-.27, -.52, -.12), (.27, -.52, .12), (.72, .02, .45)): s.placa(el(x + r * a, y + r * d, r * .21, r * .33, g), z + 7, r * .16, r * .13, 'oro', ORO * .85); b = np.radians(-90 + np.degrees(g)); s.garra(x + r * a + r * .30 * np.cos(b), y + r * d + r * .30 * np.sin(b), np.degrees(b), r * .42, 14 * np.sign(a), r * .08, z + 6, donde=donde)

    def joya(s, x, y, rx, ry, marco=8): s.remache(x, y, max(rx * .75, 4))


B = copia('laminas_asesino', Sombra=Sombra, CARMESI=GRIS, SOMBRA=PARDO, GRANATE=GRANATE); SOMBRA = PARDO
B.__dict__['PIEL'] = PIEL * 1.25


def bufanda():
    """Cuello de piel."""
    D = Sombra(1100, 420, 93); P = D.poli([(0, 0), (1100, 0), (1100, 400), (0, 400)]); D.pelo(P, 0, GRIS, 27, 70, 1.15); D.h += 9 * np.sin(D.F / 400 * np.pi) + 4 * np.sin(D.C / 1100 * 2 * np.pi * 9 + np.sin(D.F / 60)); return {'m': D}, {'m': P > .5}


def capucha():
    """Piel de la cabeza del lobo: fila 0, el borde sobre la frente; la columna 550, el lomo. Más la oreja («o»)."""
    V, M = {}, {}; cx = 550; D = Sombra(1100, 520, 112); g = np.random.default_rng(3); x = np.linspace(24, 1076, 130); y = 9 + 15 * g.random(130) + 10 * (np.arange(130) % 2); y[(np.abs(x - cx) < 110)] = 0; P = D.poli([(a, b) for a, b in zip(x, y)] + [(1076, 500), (24, 500)]); D.pelo(P, 0, GRIS, 26, 64, 1.0); lomo = suave(90, 20, np.abs(D.C - cx)) * suave(180, 240, D.F); D.col *= (1 - .50 * lomo)[..., None]
    H = D.poli(espejar([(0, -10), (64, -4), (76, 60), (88, 130), (136, 196), (120, 270), (0, 300)], cx)) * P; lum = .75 + .5 * suave(30, 90, np.abs(D.C - cx)); D.pelo(H, 10, GRIS * 1.15, 15, 34, 1.0); D.col = np.where((H > .5)[..., None], D.col * lum[..., None], D.col); D.h += np.where(H > .5, 34 * np.clip(1 - (np.abs(D.C - cx) / (72 + .22 * D.F))**2, 0, 1) * suave(330, 170, D.F), 0)
    N = D.poli(espejar([(0, -10), (40, -10), (44, 16), (28, 40), (0, 50)], cx)); D.placa(N, 44, 16, 10, 'cuero', np.array([.10, .09, .09])); [D.trazo([(cx + s * 20, 8), (cx + s * 27, 20)], 7, -7, N, np.array([.02, .02, .02]), 'cuero', 0) for s in (1, -1)]; D.trazo([(cx, 50), (cx, 150)], [3, 1], -4, H, np.array([.05, .045, .04]), 'tela', 0)
    for s in (1, -1):                              # ojos rasgados, con el párpado oscuro
        o = D.poli([(cx + s * (58 + 78 * u), 176 - 30 * u + q * 17 * np.sin(np.pi * u)) for q, U in ((-1, np.linspace(0, 1, 16)), (1, np.linspace(1, 0, 16))) for u in U]); D._capa(np.clip(suave(16, 5, ndi.distance_transform_edt(o < .5)), 0, 1), np.array([.03, .025, .025]), tela=1.0); D._capa(o, np.array([1.0, .75, .2]) * (.6 + .5 * suave(150, 180, D.F))[..., None], gema=1.0); D.h += 7 * o; D.trazo([(cx + s * 98, 148), (cx + s * 98, 172)], 5, 0, o, np.array([.02, .02, .02]), 'tela', 0); D.trazo(bez((cx + s * 46, 168), (cx + s * 70, 130), (cx + s * 110, 118), (cx + s * 156, 134)), np.linspace(10, 3, 20), 9, None, GRIS * .5, 'tela', .3)
    V['k'], M['k'] = D, P > .5
    E = Sombra(1100, 520, 113); o = E.poli(espejar([(0, 10), (34, 80), (72, 190), (80, 280), (0, 300)], 110)); E.pelo(o, 0, GRIS * .9, 16, 40); i = E.poli(espejar([(0, 60), (22, 120), (46, 210), (44, 280), (0, 290)], 110)); E.placa(i, 1, 26, 12, 'tela', np.array([.20, .12, .10]) * (.5 + .6 * suave(60, 280, E.F))[..., None]); V['o'], M['o'] = E, o > .5; return V, M


TODAS = {**B.TODAS, 'bufanda': bufanda, 'capucha': capucha}


def _arco():
    """Arco de caza: madera a la vista, cuero en el puño, huesos en las puntas y plumas colgando."""
    from laminas_orco import Hierro
    K = 1.62; d = Hierro(520, 1330, 91); f = lambda T: [(x * K, y * K) for x, y in T]; from laminas_arquero import curva; u = np.array(curva([(70, 8), (50, 70), (44, 140), (52, 210), (78, 280), (112, 350), (150, 430), (178, 510), (194, 600), (196, 700), (192, 822)])); w = np.interp(u[:, 1], [8, 60, 140, 320, 560, 700, 822], [3, 10, 12, 15, 19, 20, 19]); N = np.stack([-np.gradient(u[:, 1]), np.gradient(u[:, 0])], 1); N /= np.linalg.norm(N, axis=1, keepdims=True)
    def pala(a, b, k=1.0): z = (u[:, 1] >= a) & (u[:, 1] <= b); return d.poli(f(np.concatenate([(u + N * (w * k)[:, None])[z], (u - N * (w * k)[:, None])[z][::-1]]).tolist()))
    m = pala(0, 830); v = np.sin(d.C / 4.6 + 2.4 * np.sin(d.F / 70) + 1.2 * np.sin(d.F / 21)); d.placa(m, 0, 18, 15, 'cuero', np.array([.40, .27, .16]) * (.80 + .24 * v)[..., None]); d.h += np.where(m > .5, 1.8 * v, 0)
    for a, b in ((190, 262), (440, 500), (640, 740)): q = pala(a, b, 1.12); d.placa(q, 5, 14, 11, 'cuero', np.array([.22, .15, .11]) * np.ones((1330, 520, 1))); [d.trazo(f([(x - 34, y + 10), (x + 34, y - 10)]), 2.0, -3, q, np.array([.06, .04, .03]), 'cuero', 0) for y in range(a, b, 9) for x in [np.interp(y, u[:, 1], u[:, 0])]]; m = np.maximum(m, q)
    q = d.poli(f(curva([(92, 2), (58, 40), (30, 110), (34, 180)], [(34, 180), (54, 176), (56, 110), (74, 60), (92, 2)]))); d.placa(q, 8, 13, 11, 'oro', ORO * .85); m = np.maximum(m, q)                      # punta de cuerno
    for y, g, l in ((250, 120, 96), (256, 98, 120), (262, 78, 104)):                          # plumas atadas, pegadas a la pala
        a = np.radians(g); x0 = np.interp(y, u[:, 1], u[:, 0]); C = np.array([(x0 + l * t * np.cos(a), y + l * t * np.sin(a)) for t in np.linspace(0, 1, 20)]); n = np.array([-np.sin(a), np.cos(a)]); ww = 13 * np.sin(np.pi * np.clip(np.linspace(.08, .98, 20), 0, 1))**.6; p = d.poli(f(np.concatenate([C + n * ww[:, None], (C - n * ww[:, None])[::-1]]).tolist())); d.placa(p, 14, 7, 4, 'tela', (GRIS * 2.0) * (.55 + .7 * suave(l * K, 0, np.hypot(d.C - x0 * K, d.F - y * K)))[..., None]); d.trazo(f(C.tolist()), [2.4, .8], 3, p, np.array([.5, .46, .4]), 'tela'); m = np.maximum(m, p)
    d.trazo(f([(66, 246), (84, 262)]), 9, 9, None, np.array([.30, .20, .13]), 'cuero'); s = m > .5; s = ndi.binary_closing(np.pad(s, 9), iterations=2)[9:-9, 9:-9]; o = s & ~d.al; d.cuero[o] = 1; d.col[o] = np.array([.2, .13, .08]); e = dentro(s * 1.0); d.h = np.where(s, 2 + np.clip(d.h - np.percentile(d.h[s], 3), 0, None) * np.sqrt(np.clip(e / 9, 0, 1)) + 13 * np.sqrt(np.clip(e / 30, 0, 1)), 0); d.al |= s; return dict(a=d), dict(a=s)


def _carcaj():
    """Carcaj de cuero con la boca de piel."""
    H = copia('laminas_halcon'); f = lambda T: [((x - 372) * 1.16 + 14, (y - 436) * 1.14 + 6) for x, y in T]; V, M = H.carcaj(); d = Sombra(400, 1360, 92); m = M['v'] * 1.0; d.cuero_(m, 0, 14, 8, 1.35, 16, 0)
    b = d.poli([(0, 0), (400, 0), (400, 250)] + [(x, np.interp(x, [0, 400], [190, 260]) + 34 * (i % 2)) for i, x in enumerate(range(400, -1, -22))]) * m; d.pelo(b, 10, GRIS, 24, 60)
    for y in (520, 980): d.banda([(-10, y - 20), (200, y + 6), (410, y)], 58, 1.0, None, m, 9, 5)
    for i in range(6): d.trazo([(200 + 34 * (-1)**i, 600 + 56 * i), (200 - 34 * (-1)**i, 656 + 56 * i)], 4, 5, m, np.array([.55, .47, .36]), 'tela')
    d.emblema(200, 1110, 62, m); return dict(v=d, p=V['p']), dict(v=M['v'], p=M['p'])


if __import__('sys').argv[0].endswith('halcon.py'): TODAS = dict(arco=_arco, carcaj=_carcaj)
else: TODAS = {**TODAS, 'arco': _arco, 'carcaj': _carcaj}
from laminas_halcon import CREMA, NOCHE, colcha  # noqa: E402,F401  (para el patrón del arco y el carcaj)


def rampas(T):
    T.ORO_R = [(0, '#1c130a'), (.3, '#57432b'), (.58, '#957d58'), (.8, '#c9b48a'), (.94, '#ebdcb8'), (1, '#fbf4e0')]                       # hueso
    T.ACERO_R = [(0, '#0a0b0d'), (.35, '#1b1d20'), (.62, '#383b40'), (.84, '#62666c'), (1, '#a9adb2')]
    T.CUERO_R = [(0, '#050302'), (.35, '#130b06'), (.65, '#2d1b10'), (.88, '#523520'), (1, '#8d6a48')]
    T.GEMA_R = [(0, '#2a1200'), (.5, '#a85c04'), (.85, '#f2b01e'), (1, '#fff0a0')]


def _cabeza_lobo(k):
    from enrollar import N, cuerpo, hueso, malla_cuerpo
    T, M, H = k.T, k.M, k.H; T.unidad = u = .0005; T.colocar('k', 8, 8, 1.84, (0, 0, 1100, 510)); T.colocar('o', 8, 980, 2.6, (24, 0, 196, 310)); TEL, HUE, PEL = k.r4(520, 980, 900, 130), k.r4(520, 1130, 400, 160), k.r4(520, 1310, 700, 500); k.cuero(TEL, .8); k.metal(HUE); k.rect_de(PEL, lambda d, m: d.pelo(m, 0, GRIS, 26, 60))
    base = formas.tela_capucha(u)
    def cap(c, f, h):                              # el hocico se adelanta y baja sobre la frente
        P = base(c, f, h); q = np.exp(-((c - 550) / 78.)**2) * suave(150, 0, f); P = P.copy(); P[..., 1] -= .030 * q; P[..., 2] -= .010 * q; return P
    T.mapas['k'] = cap; k.cara('k', 'k', M['k'], 6500, canto=6); uv = lambda c, f: ((TEL[0] + 4 + c / 1100 * (TEL[2] - 8)) / T.TAM, 1 - (TEL[1] + 4 + f / 520 * (TEL[3] - 8)) / T.TAM); k.cara('dentro', 'k', ndi.binary_erosion(M['k'], iterations=3), 1500, h=H['k'] * 0 - 20, uv=uv, voltear=True)
    pt = lambda c, f, h=0.: cap(np.array([[float(c)]]), np.array([[float(f)]]), np.array([[float(h)]]))[0, 0]
    for i, s in enumerate((1, -1)):
        p = pt(550 + s * 158, 262, 0); e = .00034; A = np.array([.86, s * .30, 0.]); Bv = np.array([s * .34, .10, 1.]); A /= np.linalg.norm(A); Bv /= np.linalg.norm(Bv); n = np.cross(A, Bv); n = n * (1 if n[1] < 0 else -1)      # la oreja mira hacia delante
        for d_, sg in (('a', 1), ('b', -1)):
            T.mapas['o'] = lambda c, f, h, sg=sg: p - Bv * .012 + A * ((c - 110) * e)[..., None] + Bv * ((290 - f) * e)[..., None] + n * (sg * (.003 + np.asarray(h) * e * .5) - .55 * ((c - 110) * e)**2 / .06 - .10 * ((290 - f) * e)**2 / .06)[..., None]; k.cara(f'oreja{d_}{i}', 'o', M['o'], 700, canto=5)
        for j, (dc, l) in enumerate(((66, .034), (92, .022), (40, .020))): q = pt(550 + s * dc, 6, -4); formas.rama(T, f'colmillo{i}{j}', [q + (0, .004, .006), q + (0, -.004, -l * .45), q + (-s * .002, .004, -l)], (.0062 if j == 0 else .0045, .0006), HUE, lados=8, n=7)
        for j, (th, z0, l) in enumerate(((34, 1.752, .16), (64, 1.752, .15), (100, 1.756, .15), (140, 1.752, .16))):      # flecos de piel que caen sobre los hombros
            a = np.radians(th) * s; c0 = np.array([.092 * np.sin(a), .012 - .092 * np.cos(a), z0 + .010]); f_ = np.array([np.sin(a), -np.cos(a), 0]); formas.rama(T, f'fleco{i}{j}', [c0, c0 + f_ * .040 + (0, 0, -.018), c0 + f_ * .074 + (0, 0, -.050), c0 + f_ * .092 + (0, 0, -.090)], (.030, .004), PEL, lados=10, n=9)
    T.montar('Capucha_Asesino' + SUF, k.igual, distancia_ao=.07, cuerpo=malla_cuerpo(cuerpo(N['craneo']), 1.69, 1.99), px=u * 2.2); T.pintar(tinta=k.TINTAS); A = hueso('Head'); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})


FORMAS = {'capucha': _cabeza_lobo}
