"""Tema «vibora» (★ Víbora del Pantano, ligera de grado C): escamas verdes, vientre claro, bronce viejo y veneno; caperuza de cobra, serpiente al hombro y arco. """
import sys

import numpy as np
from scipy import ndimage as ndi

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import Sombra as Base
from temas import copia

SUF = 'Vibora'
SIN_CUCHILLAS = True
MUSGO, FANGO, VIENTRE, OLIVA = (np.array(c) for c in ((.070, .115, .035), (.060, .048, .026), (.520, .480, .250), (.115, .185, .050)))


class Sombra(Base):
    def reticula(s, m, col=OLIVA, w=30, alto=34, nivel=None, capa='tela'):
        """Escamas de serpiente en rombos abombados, con manchas oscuras en zigzag."""
        a, b = s.C / w + s.F / alto, s.C / w - s.F / alto; fa, fb = np.abs((a % 1) - .5) * 2, np.abs((b % 1) - .5) * 2; d = np.maximum(fa, fb); z = np.sin((np.floor(a) + np.floor(b)) * .52 + 2.2 * np.sin((np.floor(a) - np.floor(b)) * .45)); k = suave(.25, .55, z); c = np.asarray(col) * (.62 + .62 * (1 - d**3))[..., None] * (1 - .62 * k)[..., None]
        if nivel is not None: s.placa(m, nivel, 9, 5, capa, c)
        else: s.col = np.where((m > .5)[..., None], c, s.col)
        s.h += np.where(m > .5, 4.5 * (1 - d**3) - 2, 0)

    def cuero_(s, m, nivel=0.0, bisel=8, caida=4.0, tono=1.0, cosido=11, ribete=0):
        """Las piezas grandes de encima son de piel de víbora."""
        if tono < 1.1: return Base.cuero_(s, m, nivel, bisel, caida, tono * 1.05, cosido, ribete)
        s.placa(m, nivel, bisel, caida, 'tela', OLIVA); s.reticula(m)
        if ribete: s.ribete(m, ribete * .8, ribete * .5)
        if cosido: s.pespunte(m, cosido + ribete)

    def pano(s, m, col, nivel=0.0, bisel=6, caida=2.0, damasco=0, pliegue=0, contra=1.5): Base.pano(s, m, col, nivel, bisel, caida, 0, pliegue, contra)

    def acero_(s, m, nivel=0.0, bisel=9, caida=6, ribete=6, tono=.42):
        """Escudo ventral: placa clara con surcos."""
        s.placa(m, nivel, bisel, caida, 'tela', (VIENTRE * (tono / .42))[None, None] * (.80 + .20 * suave(-1, 1, np.sin(s.F / 5.5)))[..., None]); s.ribete(m, ribete * .7, ribete * .5) if ribete else None

    def tajos(s, x, y, ang, largo, n=3, sep=16, w=5, donde=None): s.colmillos(x, y, largo * .34, donde)

    def colmillos(s, x, y, r, donde=None):
        z = float(s.h[int(y), int(x)])
        for k in (1, -1): s.garra(x + k * r * .32, y - r * .7, 90 + k * 10, r * 1.6, k * 26, r * .17, z + 6, donde=donde)
        s.trazo([(x - r * .6, y - r * .72), (x + r * .6, y - r * .72)], r * .12, 8, donde)

    def emblema(s, x, y, r, donde=None, alas=2):
        """Cobra erguida, con la caperuza abierta."""
        q = 1 if donde is None else donde; z = float(s.h[int(y), int(x)]); t = np.linspace(0, 1, 46); s.trazo(np.stack([x + r * (.95 - .55 * t) * np.sin(t * 11) * (1 - t**4), y + r * (1.25 - .55 * t)], 1), r * np.linspace(.05, .15, 46), 7, donde)
        c = s.poli(espejar([(0, y - r * .92), (r * .34, y - r * .84), (r * .74, y - r * .40), (r * .70, y + r * .06), (r * .34, y + r * .52), (r * .16, y + r * .86), (0, y + r * .90)], x)) * q; s.placa(c, z + 9, r * .22, r * .16, 'oro', ORO * .82); [s.trazo([(x - r * .26, y - r * .10 + r * .17 * i), (x + r * .26, y - r * .10 + r * .17 * i)], [r * .02, r * .045, r * .02][:2], -4, c, ORO * .3) for i in range(5)]
        h = s.poli(espejar([(0, y - r * 1.02), (r * .24, y - r * .94), (r * .30, y - r * .66), (r * .14, y - r * .34), (0, y - r * .26)], x)) * q; s.placa(h, z + 16, r * .15, r * .12, 'oro', ORO * .95); [s.trazo([(x + k * r * .16, y - r * .72), (x + k * r * .13, y - r * .62)], r * .05, 3, h, np.array([.75, .95, .25]), 'gema') for k in (1, -1)]
        for k in (1, -1): s.trazo([(x, y - r * .28), (x, y - r * .10), (x + k * r * .10, y + r * .02)], [r * .03, r * .025, r * .01], 5, donde, np.array([.45, .05, .04]), 'tela', .5)


B = copia('laminas_asesino', Sombra=Sombra, CARMESI=MUSGO, SOMBRA=FANGO, GRANATE=np.array([.09, .085, .035]))
GRANATE, SOMBRA = np.array([.09, .085, .035]), FANGO


def bufanda():
    """Anillos de serpiente alrededor del cuello."""
    D = Sombra(1100, 420, 93); P = D.poli([(0, 0), (1100, 0), (1100, 400), (0, 400)]); D.reticula(P, OLIVA, 26, 30, 0); q = (D.F + D.C * .12) / 136; b = q % 1; f = np.sqrt(np.clip(1 - (2 * b - 1)**2, 0, 1)); D.h += 26 * f; D.col *= (.35 + .75 * f)[..., None]; v = suave(.70, .80, b); D.col = D.col * (1 - v[..., None]) + VIENTRE * (.6 + .3 * np.sin(D.C / 5))[..., None] * v[..., None] * f[..., None]; return {'m': D}, {'m': P > .5}


def capucha():
    """Piel de cobra: vientre claro en la boca y las «gafas» en la nuca."""
    D = Sombra(1100, 520, 112); P = D.poli([(24, 0), (1076, 0), (1076, 516), (24, 516)]); D.reticula(P, OLIVA * 1.1, 30, 36, 0); d = D.F; b = suave(52, 44, d); D.col = D.col * (1 - b[..., None]) + VIENTRE * (.72 + .28 * np.sin(D.C / 6))[..., None] * b[..., None]; D.h += 3 * np.sin(D.C / 6) * b; D.trazo([(24, 54), (1076, 54)], 5, 4, P)
    for s in (1, -1): D.trazo([(550 + s * (180 + 60 * np.cos(a)), 250 + 60 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40)], 13, 2, P, VIENTRE * 1.1, 'tela'); D.trazo([(550 + s * 180, 250), (550 + s * 180.1, 250)], 26, 2, P, np.array([.03, .035, .015]), 'tela')
    return {'k': D}, {'k': P > .5}


def jubon():
    """Piel de víbora con el vientre de placas claras y un collar de colmillos."""
    def f(D, C, cx):
        D.cuero_(C, 0, 8, 4, 1.2, 0)
        for i in range(17)[::-1]:                  # escudos del vientre, de abajo arriba
            y = 150 + 52 * i; w = np.interp(i, [0, 5, 11, 16], [70, 118, 96, 150]); q = D.poli(espejar([(0, y - 10), (w, y - 22), (w + 12, y + 14), (w - 4, y + 46), (0, y + 66)], cx)) * C; D.acero_(q, 8 + .4 * (17 - i), 13, 9, 5, .42)
        for s in (1, -1):
            H = D.poli([(cx + s * 100, 60), (cx + s * 250, 8), (cx + s * 304, 60)] + bez((cx + s * 304, 60), (cx + s * 300, 230), (cx + s * 350, 330), (cx + s * 470, 352)) + [(cx + s * 470, 430), (cx + s * 330, 500), (cx + s * 180, 440), (cx + s * 130, 300)]) * C; Base.cuero_(D, H, 16, 12, 9, 1.0, 14, 9); q = D.poli([(cx + s * 160, 120), (cx + s * 262, 76), (cx + s * 276, 270), (cx + s * 330, 390), (cx + s * 200, 400)]) * H; D.placa(q, 25, 10, 7, 'tela', OLIVA); D.reticula(q, OLIVA * 1.3, 22, 26); D.ribete(q, 6, 4)
            D.banda([(cx + s * 160, 640), (cx + s * 480, 600)], 40, .9, .5, C, 12, 5); D.banda([(cx + s * 170, 800), (cx + s * 480, 770)], 40, .9, .5, C, 12, 5)
            for i in range(5): u = i / 4; D.garra(cx + s * (40 + 150 * u), 226 - 120 * u, 90 - s * 16 * u, 74 - 16 * u, -s * 20, 10, 32, donde=C)
        D.trazo(bez((cx - 210, 84), (cx - 70, 250), (cx + 70, 250), (cx + 210, 84), 30), 6, 9, C, FANGO * 2, 'cuero'); D.emblema(cx, 372, 56, C)
    def b(D, C, cx):
        D.cuero_(C, 0, 8, 4, 1.2, 0); t = np.linspace(0, 1, 160); x, y = cx + (40 + 105 * t) * np.sin(t * 15), 330 + 640 * t; w = np.interp(t, [0, .1, .8, 1], [24, 33, 30, 6])
        P, _ = pt.contorno(np.stack([x, y], 1), w); q = D.poli(P) * C; D.placa(q, 12, 30, 22, 'oro', ORO * .8); D.ribete(q, 5, 3); [D.trazo([(x[i] - 20 * np.cos(i), y[i] - 20 * np.sin(i)), (x[i] + 20 * np.cos(i), y[i] + 20 * np.sin(i))], [.5, 3, .5][:2], -3, q, ORO * .3) for i in range(6, 156, 6)]; D.emblema(cx, 230, 120, C)
        for s in (1, -1): D.banda([(cx + s * 230, 640), (cx + s * 480, 600)], 40, .9, .5, C, 12, 5); D.banda([(cx + s * 240, 800), (cx + s * 480, 770)], 40, .9, .5, C, 12, 5)
    return pt.jubon(Sombra, f, b)


TODAS = {**B.TODAS, 'jubon': jubon, 'bufanda': bufanda, 'capucha': capucha}


def _arco():
    """Arco vivo: el cuerpo de la serpiente es la pala y su cabeza, la punta."""
    from laminas_arquero import curva
    K = 1.62; d = Sombra(520, 1330, 91); f = lambda T: [(x * K, y * K) for x, y in T]; u = np.array(curva([(70, 8), (50, 70), (44, 140), (52, 210), (78, 280), (112, 350), (150, 430), (178, 510), (194, 600), (196, 700), (192, 822)])); w = np.interp(u[:, 1], [8, 60, 140, 320, 560, 700, 822], [6, 11, 13, 16, 21, 21, 19]); N = np.stack([-np.gradient(u[:, 1]), np.gradient(u[:, 0])], 1); N /= np.linalg.norm(N, axis=1, keepdims=True)
    def pala(a, b, k=1.0, l=(1, -1)): z = (u[:, 1] >= a) & (u[:, 1] <= b); return d.poli(f(np.concatenate([(u + N * (w * k * l[0])[:, None])[z], (u + N * (w * k * l[1])[:, None])[z][::-1]]).tolist()))
    m = pala(0, 830); d.reticula(m, OLIVA * 1.25, 17, 20, 0); v = pala(0, 830, 1.0, (-.35, -1)); d._capa(v, VIENTRE * (.75 + .25 * np.sin(d.F / 5))[..., None], tela=1.0); d.trazo(f((u - N * (w * .35)[:, None]).tolist()), 2.2, 3, m)
    for a, b in ((640, 760), (430, 470)): q = pala(a, b, 1.12); d.placa(q, 5, 14, 11, 'cuero', np.array([.20, .16, .09]) * np.ones((1330, 520, 1))); [d.trazo(f([(x - 34, y + 10), (x + 34, y - 10)]), 2.0, -3, q, np.array([.05, .04, .02]), 'cuero', 0) for y in range(a, b, 9) for x in [np.interp(y, u[:, 1], u[:, 0])]]; m = np.maximum(m, q)
    h = d.poli(f(curva([(66, 118), (84, 84), (96, 52), (92, 20), (78, 2)], [(78, 2), (58, 6), (36, 26), (22, 60), (28, 92), (42, 122)]))); d.placa(h, 14, 24, 16, 'tela', OLIVA * 1.5); d.reticula(h, OLIVA * 1.5, 13, 15); d.trazo(f([(56, 40), (62, 54)]), 9, 8, h, np.array([.75, .95, .25]), 'gema'); d.trazo(f([(88, 26), (74, 60), (70, 92)]), 2.6, -4, h, np.array([.03, .03, .01]), 'tela', 0); m = np.maximum(m, h)
    for y in (300, 555): q = pala(y, y + 26, 1.2); d.placa(q, 8, 10, 8, 'oro', ORO * .85); m = np.maximum(m, q)
    s = ndi.binary_closing(np.pad(m > .5, 9), iterations=2)[9:-9, 9:-9]; o = s & ~d.al; d.cuero[o] = 1; d.col[o] = np.array([.12, .10, .05]); e = dentro(s * 1.0); d.h = np.where(s, 2 + np.clip(d.h - np.percentile(d.h[s], 3), 0, None) * np.sqrt(np.clip(e / 9, 0, 1)) + 13 * np.sqrt(np.clip(e / 30, 0, 1)), 0); d.al |= s; return dict(a=d), dict(a=s)


def _carcaj():
    H = copia('laminas_halcon'); V, M = H.carcaj(); d = Sombra(400, 1360, 92); m = M['v'] * 1.0; Base.cuero_(d, m, 0, 14, 8, 1.45, 16, 0); d.reticula(d.poli([(0, 0), (400, 0), (400, 230), (200, 300), (0, 230)]) * m, OLIVA * 1.4, 34, 40, 0)
    # cuerpo de cuero pardo para que destaque sobre la escama verde de la espalda
    for y in (150, 620, 1060): d.banda([(-10, y - 20), (200, y + 6), (410, y)], 62, 1.0, None, m, 9, 5)
    d.emblema(200, 390, 74, m); d.colmillos(200, 850, 60, m); d.trazo([(0, 60), (400, 60)], 14, 9, m); return dict(v=d, p=V['p']), dict(v=M['v'], p=M['p'])


if sys.argv[0].endswith('halcon.py'): TODAS = dict(arco=_arco, carcaj=_carcaj)
else: TODAS = {**TODAS, 'arco': _arco, 'carcaj': _carcaj}
from laminas_halcon import CREMA, NOCHE, colcha  # noqa: E402,F401  (para el patrón del arco y el carcaj)


def sierpe(T, n, P, a, PI, VE, OJ, OR_, grupo='', cabeza=1.0):
    """Serpiente en volumen por los puntos P, de la cola a la cabeza, con colmillos y ojos."""
    P = vo.curva3(P, 60); vo._anade(T, n, vo.cordon(P, a * np.interp(np.linspace(0, 1, 60), [0, .12, .5, .86, .93, 1], [.15, .45, 1, .80, .62, .55])), (46, 9), (241, 41), PI, grupo); p = P[-1]; d = P[-1] - P[-4]; d /= np.linalg.norm(d); l = np.cross(d, [0, 0, 1.]); l /= max(np.linalg.norm(l), 1e-6); up = np.cross(l, d); g = a * cabeza
    vo.hoja(T, n + 'craneo', [p - d * g * .8, p + d * g * .9 + up * g * .25, p + d * g * 2.6, p + d * g * 3.6 - up * g * .25], [g * .5, g * 1.25, g * .95, g * .30], [g * .5, g * .72, g * .50, g * .22], PI, l, grupo, 12, 12, 0, 1.2); vo.hoja(T, n + 'boca', [p + d * g * .2 - up * g * .5, p + d * g * 1.7 - up * g * .85, p + d * g * 2.9 - up * g * 1.15], [g * .5, g * .80, g * .30], [g * .22, g * .20, g * .10], VE, l, grupo, 8, 10, 0, 1.2)
    for s in (1, -1): formas.esfera(T, f'{n}ojo{s}', p + d * g * 1.5 + l * s * g * .86 + up * g * .42, g * .24, OJ, grupo, (7, 9)); vo.cuerno(T, f'{n}colmillo{s}', [p + d * g * 2.9 + l * s * g * .40 - up * g * .15, p + d * g * 2.9 + l * s * g * .40 - up * g * .62, p + d * g * 2.7 + l * s * g * .40 - up * g * 1.05], g * .13, OR_, grupo, 6, 6)


def rampas(T):
    T.BRASA = True
    T.ORO_R = [(0, '#140f04'), (.3, '#483a14'), (.58, '#83702f'), (.8, '#b8a45a'), (.94, '#e3d598'), (1, '#f8f2d2')]                       # bronce viejo
    T.ACERO_R = [(0, '#060a04'), (.35, '#15210d'), (.62, '#2c431b'), (.84, '#537735'), (1, '#98bf6b')]
    T.CUERO_R = [(0, '#050402'), (.35, '#141008'), (.65, '#2e2612'), (.88, '#55482a'), (1, '#94835a')]
    T.GEMA_R = [(0, '#1d3300'), (.4, '#5f9a04'), (.75, '#b6ee1e'), (.95, '#e8ff8c'), (1, '#fbffe0')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':                     # la víbora se enrosca al hombro y se asoma por delante
            PI, VE, OR_, OJ = vo.zonas(T, 'hombrera_asesino', 4); vo.pinta(T, PI, 'escama', OLIVA * 1.9); vo.pinta(T, VE, 'laca', VIENTRE); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, OJ, 'brillo', (.9, 1., .6)); a = np.linspace(np.radians(-150), np.radians(330), 9)
            P = [np.array([.078 + .066 * np.cos(q), .072 * np.sin(q), .052 + .030 * i / 8 - .030 * np.cos(q)]) for i, q in enumerate(a)]; sierpe(T, 'sierpe', P + [(.135, -.070, .115), (.120, -.085, .160), (.128, -.125, .180)], .0165, PI, VE, OR_ and OJ, OR_, '', 1.05)
    T.antes = antes


def _cobra(k):
    """Caperuza de cobra: se ensancha a los lados del cuello y la cabeza asoma sobre la frente."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; T.colocar('k', 8, 8, 1.84, (0, 0, 1100, 518)); PI, VE, OR_, OJ = vo.zonas(T, (8, 985, 1960, 880), 4); vo.pinta(T, PI, 'escama', OLIVA * 1.7); vo.pinta(T, VE, 'laca', VIENTRE); vo.pinta(T, OR_, 'metal', ORO * 1.05); vo.pinta(T, OJ, 'brillo', (.9, 1., .6))
    def ancho(P, c, f): w = np.exp(-((P[..., 2] - 1.775) / .052)**2); s = np.sign(P[..., 0]) * suave(.02, .07, np.abs(P[..., 0])); P[..., 0] += .062 * w * s; P[..., 1] += .030 * w * np.abs(s) - .034 * w * np.abs(s) * suave(.05, -.02, P[..., 1]); return P
    pto = vo.capucha(k, 'k', col=FANGO * .8, abre=.010, deforma=ancho); p = pto(550, 26, 6); g = .036
    vo.hoja(T, 'craneo', [p + (0, .085, .040), p + (0, .035, .036), p + (0, -.018, .020), p + (0, -.056, -.004)], [.020, .046, .040, .018], [.012, .026, .021, .010], PI, (1, 0, 0), '', 14, 14, 0, 1.2); vo.hoja(T, 'belfo', [p + (0, .020, .006), p + (0, -.022, .000), p + (0, -.050, -.016)], [.034, .034, .016], [.010, .009, .006], VE, (1, 0, 0), '', 8, 12, 0, 1.2)
    for s in (1, -1): formas.esfera(T, f'ojo{s}', p + (s * .033, -.012, .030), .0100, OJ, '', (9, 13)); vo.cuerno(T, f'ceja{s}', [p + (s * .036, .020, .044), p + (s * .037, -.008, .046), p + (s * .026, -.036, .030)], .0075, PI); vo.cuerno(T, f'colmillo{s}', [p + (s * .017, -.044, -.010), p + (s * .018, -.050, -.034), p + (s * .016, -.040, -.060)], .0062, OR_)
    vo.a_la_cabeza(k, 'Capucha_Asesino' + SUF, .06, 2.2)


FORMAS = {'capucha': _cobra}
