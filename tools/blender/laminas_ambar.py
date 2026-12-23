"""Tema «ámbar» (★ Escriba de Ámbar, mago de grado C): lana ciruela, pergamino escrito, latón, un sombrero de ala ancha con pluma y ámbar encendido."""
import numpy as np
from scipy import ndimage as ndi

import formas
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_mago import Lienzo as Base
from temas import copia

SUF = 'Ambar'; CRISTAL = False
CIRUELA, TINTA, PERGAMINO, OCRE = (np.array(c) for c in ((.115, .022, .060), (.045, .012, .026), (.58, .42, .235), (.42, .20, .045)))


class Lienzo(Base):
    def trama(s, du, dv, r, a):                    # lana cruzada con un punto
        return suave(.10, .05, np.abs(np.abs(du) - np.abs(dv))) * (np.maximum(np.abs(du), np.abs(dv)) > .55) * .8 + suave(.16, .10, r)

    def pergamino(s, m, nivel=6, renglones=None, seed=5, margen=24, letra=9, paso=22):
        """Hoja de pergamino con renglones escritos: renglones = (x0, x1, y0, y1)."""
        g = np.random.default_rng(seed); v = ndi.gaussian_filter(g.random(s.h.shape), 18); v = (v - v.mean()) / v.std(); d = dentro(m); s.pano(m, PERGAMINO, nivel, 6, 3); b = m > .5; s.col = np.where(b[..., None], s.col * (1 + .10 * v - .50 * suave(16, 0, d))[..., None], s.col)
        if renglones:
            x0, x1, y0, y1 = renglones
            for j, y in enumerate(np.arange(y0, y1, paso)):
                x = x0 + g.random() * 8
                while x < x1 - 14:
                    l = 14 + g.random() * 40; e = min(x + l, x1); n = max(int((e - x) / 4), 2); P = [(x + (e - x) * k / n, y + (letra * .5) * np.sin(k * 2.3 + j) * (1.5 if g.random() < .18 else .75)) for k in range(n + 1)]; s.trazo(P, 1.3, .5, m, np.array([.10, .035, .03]), 'tela', 0); x = e + 9
        return m

    def capitular(s, x, y, r, donde=None):
        """Letra iluminada: cuadro de latón y ciruela con una espiral."""
        q = s.poli([(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]) * (1 if donde is None else donde); s.pano(q, CIRUELA * 1.6, s.h[int(y), int(x)] + 5, 4, 2); s.ribete(q, r * .16, 4); Base.voluta(s, x - r * .5, y + r * .45, -80, r * 3.0, 400, r * .13, 4, donde=q); s.joya(x + r * .05, y - r * .05, r * .16, r * .22, r * .06)

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """Libro abierto con una llama de ámbar encima y rayos."""
        z = s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))]
        for i in range(9): t = np.pi * (1.0 + i / 8.0); l = 1.50 if i % 2 == 0 else 1.22; s.trazo([(x + r * .82 * np.cos(t), y - r * .10 + r * .82 * np.sin(t)), (x + r * l * np.cos(t), y - r * .10 + r * l * np.sin(t))], [r * .055, r * .015], 4, donde)
        for q in (1, -1):
            P = [(x, y + r * .30)] + bez((x, y + r * .30), (x + q * r * .3, y + r * .02), (x + q * r * .7, y + r * .05), (x + q * r * 1.05, y + r * .22)) + [(x + q * r * 1.05, y + r * .86)] + bez((x + q * r * 1.05, y + r * .86), (x + q * r * .7, y + r * .70), (x + q * r * .3, y + r * .70), (x, y + r * .96)); m = s.poli(P) * (1 if donde is None else donde); s.pano(m, PERGAMINO * 1.15, z + 6, r * .1, 4); s.ribete(m, max(r * .06, 2), 3)
            for k in range(4): s.trazo([(x + q * r * .16, y + r * (.42 + .12 * k)), (x + q * r * .52, y + r * (.26 + .12 * k)), (x + q * r * .90, y + r * (.32 + .12 * k))], max(r * .016, .9), .5, m, np.array([.12, .04, .03]), 'tela', 0)
        s.trazo([(x, y + r * .28), (x, y + r * .98)], max(r * .06, 2), 5, donde); s.joya(x, y - r * .34, r * .24, r * .44, r * .09)


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=CIRUELA, NOCHE=TINTA, MARFIL=OCRE, LARGO=.93)
VIOLETA, NOCHE, MARFIL = CIRUELA, TINTA, OCRE


def tunica():
    """Sobretodo cruzado con botones de latón y dos rollos en el pecho."""
    V, M = B.tunica(); cx = 480; D = V['f']; C = M['f'] * 1.0
    A = D.poli([(cx - 128, 60), (cx + 40, 330), (cx + 96, 560), (cx + 120, 1006), (cx - 480, 1006), (cx - 480, 352), (cx - 330, 330), (cx - 300, 60), (cx - 150, 14)]) * C; D.pano(A, CIRUELA, 12, 9, 5, damasco=74); D.cenefa(A, 10, 26, 6, TINTA, 1.0 * (D.C > cx - 160) * (D.F > 40), 44)
    for y in range(400, 980, 88): x = np.interp(y, [330, 560, 1006], [40, 96, 120]) + cx - 74; D.remache(x, y, 13); D.remache(x, y, 6)
    S = D.poli([(cx - 330, 470), (cx - 170, 470), (cx - 176, 610), (cx - 250, 640), (cx - 324, 610)]) * C; D.pano(S, OCRE, 20, 10, 8); D.ribete(S, 7, 4); D.joya(cx - 250, 560, 13, 24, 6)      # bolsillo con pluma
    D.trazo(bez((cx - 268, 480), (cx - 262, 420), (cx - 250, 370), (cx - 214, 316)), np.linspace(5, 2, 20), 8, C, np.array([.72, .66, .54]), 'tela')
    for i in range(12): t = i / 11; x, y = cx - 262 + 44 * t**1.4, 430 - 108 * t; [D.trazo([(x, y), (x + q * (20 - 9 * t), y - 26)], [2.6, .7], 3, C, np.array([.80, .74, .60]), 'tela', .3) for q in (1, -1)]
    D.media_luna(cx + 226, 300, 62, C * (1 - (A > .5))); D.runas([(cx + 176, 700), (cx + 176, 960)], 24, w=2, donde=C); D.ribete(C, 10, 5, D.F > 300)
    e = D.poli(espejar([(0, 150), (60, 118), (150, 20), (196, 14), (186, 60), (86, 150), (0, 196)], cx)) * C; D.placa(e, 24, 8, 5, 'oro', ORO * .9); D.ribete(e, 7, 4); return V, M


def esclavina():
    """Una sola capa corta y lisa, de borde recto, y una estola de pergamino que cae por delante y por detrás."""
    V, M = B.esclavina(); g = 6.0; D = Lienzo(1100, 700, 63); th = lambda x: x * g; largo = lambda t: np.interp(t, [0, 14, 45, 90, 135, 180], [230, 240, 280, 320, 330, 340]); t = np.linspace(16, 182, 200); P = D.poli([(1400, 0), (th(16), 0)] + [(th(a), largo(a)) for a in t]); D.pano(P, CIRUELA, 0, damasco=60); D.cenefa(P, 11, 34, 6, TINTA, None, 44)
    S = D.poli([(th(12), 0), (th(40), 0), (th(44), 420), (th(37), 408), (th(30), 432), (th(23), 408), (th(14), 424)]); D.pergamino(S, 14, (th(18), th(39), 90, 390), 5, paso=25); D.ribete(S, 6, 4); D.capitular(th(24), 70, 26, S)
    E = D.poli([(th(160), 0), (1400, 0), (1400, 470), (th(176), 486), (th(166), 470), (th(158), 484)]); D.pergamino(E, 14, (th(164), th(182), 130, 440), 7, paso=25); D.ribete(E, 6, 4); D.capitular(th(180), 90, 34, E)
    D.joya(th(100), 130, 14, 26, 7); [D.voluta(th(100) + s * 24, 130, 90 - s * 90, 220, s * 320, 6, 4, donde=P) for s in (1, -1)]; D.trazo([(th(12), 20), (th(181), 20)], 7, 6); V['m'], M['m'] = D, D.al & (D.F < 690) & (D.C < th(180.2)); return V, M


def hombrera():
    """Rollos: una charretera de latón y dos faldones de tela con sello."""
    V, M = {}, {}; cx = 480
    for n, col, fila, an, sem in (('c', CIRUELA, 540, 410, 65), ('q', OCRE, 400, 400, 66), ('a', None, 250, 380, 67)):
        D = Lienzo(960, 640, sem); P = D.poli(espejar([(0, 0), (an, 0)] + bez((an, 0), (an + 10, fila * .5), (an - 20, fila * .86), (an * .70, fila * .90)) + bez((an * .70, fila * .90), (an * .4, fila * .93), (60, fila * .97), (0, fila)), cx))
        if col is None:
            D.placa(P, 0, 14, 9, 'oro', ORO * .72); D.ribete(P, 13, 8); I = 1.0 * (dentro(P) > 16); D.media_luna(cx, 104, 56, I); [D.voluta(cx + s * 110, 150, 90 - s * 100, 300, s * 340, 8, 5, donde=I) for s in (1, -1)]; [D.voluta(cx + s * 130, 60, 90 - s * 80, 240, -s * 330, 6, 4, donde=I) for s in (1, -1)]
        else: D.pano(P, col, 0, 10, 4, damasco=56); D.cenefa(P, 13, 30, 7, TINTA, None, 44); D.joya(cx, fila * .74, 17, 30, 8); [D.voluta(cx + s * 34, fila * .74, 90 - s * 90, 260, s * 330, 7, 4, donde=1.0 * (dentro(P) > 48)) for s in (1, -1)]
        V[n], M[n] = D, P > .5
    return V, M


def falda():
    """Delantal hecho con un rollo de pergamino."""
    V, M = B.falda(); H = V['d']; cx = 260; K = H.poli(espejar([(0, 30), (120, 30), (132, 400), (160, 700), (184, 960), (120, 1010), (0, 1060)], cx)); H.pergamino(K, 9, (cx - 104, cx + 112, 330, 960), 9, letra=11, paso=32); H.ribete(K, 7, 4); H.capitular(cx - 62, 270, 40, K); H.pergamino(K * (np.abs(H.F - 262) < 40) * (H.C > cx - 8), 9, (cx + 4, cx + 104, 246, 300), 3, letra=11, paso=32); H.media_luna(cx, 130, 58, K)
    q = H.poli([(cx + 70 + 40 * np.cos(t) * (1 + .08 * np.cos(9 * t)), 930 + 40 * np.sin(t) * (1 + .08 * np.cos(9 * t))) for t in np.linspace(0, 2 * np.pi, 80)[:-1]]) * K; H.placa(q, 18, 14, 8, 'gema', np.array([.7, .5, .2])); return V, M      # sello de lacre


def tiara():
    """Sombrero: copa (fila 0, la punta), ala por encima y por debajo, y la pluma."""
    V, M = {}, {}; D = Lienzo(1100, 700, 79); P = np.ones((700, 1100)); D.pano(P, CIRUELA, 0, 1, 0, damasco=72); D.h += 7 * np.sin(D.F / 26 + 2.2 * np.sin(D.C / 1100 * 2 * np.pi)) * suave(620, 430, D.F); D.col *= (1 + .16 * np.sin(D.F / 26 + 2.2 * np.sin(D.C / 1100 * 2 * np.pi)) * suave(620, 430, D.F))[..., None]
    q = 1.0 * (D.F > 596); D.placa(q, 8, 10, 6, 'cuero', np.array([.30, .20, .13])); [D.trazo([(-10, y), (1110, y)], 6, 6) for y in (604, 692)]
    for x in range(0, 1101, 110): D.joya(x, 648, 13, 22, 6) if x != 550 else None
    z = D.poli([(490, 588), (610, 588), (610, 699), (490, 699)]); D.placa(z, 18, 12, 8, 'oro', ORO * .85); D.ribete(z, 8, 5); D.joya(550, 646, 26, 38, 8)
    for x, y in ((180, 470), (420, 350), (760, 430), (930, 300), (620, 520), (320, 540)): D.media_luna(x, y, 26, P) if y > 400 else D.joya(x, y, 8, 13, 4)
    V['c'], M['c'] = D, P > .5
    for v in 'fb':
        E = Lienzo(1100, 430, 80); m = E.poli([(-5, 0), (1105, 0), (1105, 420), (-5, 420)]); E.pano(m, CIRUELA, 0, 5, 2, damasco=72); d = 420 - E.F; E._capa(suave(17, 15, d), ORO * .8, oro=1.0); E.h += 6 * suave(17, 12, d); [E.trazo([(-10, y), (1110, y)], w, 4, m) for y, w in ((330, 5), (314, 2))]; E.runas([(20, 366), (1080, 366)], 34, 1.6, 2.6, m); V[v], M[v] = E, m > .5
    W = Lienzo(900, 260, 81); t = np.linspace(0, 1, 60); x = 40 + 800 * t; y = 190 - 150 * np.sin(1.9 * t) + 40 * t; w = 62 * np.sin(np.pi * np.clip(t * .93 + .06, 0, 1))**.6 + 2; n = np.stack([-np.gradient(y), np.gradient(x)], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); C = np.stack([x, y], 1); g = np.random.default_rng(4)
    m = W.poli(np.concatenate([C + n * (w * .8)[:, None], (C - n * w[:, None])[::-1]]).tolist())
    for i in range(9, 56, 9): p = C[i] + n[i] * w[i] * .8; m = m * (1 - W.poli([tuple(p + n[i] * 8), tuple(p - n[i] * w[i] * .5 + [-14, 0]), tuple(p + n[i] * 8 + [16, 0])]))
    W.placa(m, 0, 6, 3, 'tela', np.array([.78, .66, .44]))
    for i in range(2, 58):
        for s, k in ((1, .8), (-1, 1)): W.trazo([C[i], C[min(i + 5, 59)] + s * n[i] * w[i] * k], [1.8, .8], 1.5, m, np.array([.55, .40, .22]) if i % 3 else np.array([.90, .80, .60]), 'tela', .2)
    W.trazo(C, np.linspace(6, 1.5, 60), 6, None); W.al &= m > .02; V['w'], M['w'] = W, m > .5; return V, M


def baculo():
    """Cayado de madera que se enrosca alrededor de la esfera de ámbar."""
    D = Lienzo(1100, 1100, 81); cx, cy = 550, 520; t = np.linspace(0, 1, 90); a = np.radians(48 - 372 * t); r = 270 - 95 * t**1.6; P = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1); P = np.concatenate([np.array(bez((cx, 1060), (cx, 910), (P[0, 0] - 118, P[0, 1] + 108), tuple(P[0]), 26))[:-1], P]); w = np.interp(np.linspace(0, 1, len(P)), [0, .15, .4, .8, 1], [40, 46, 42, 28, 10]); n = np.stack([-np.gradient(P[:, 1]), np.gradient(P[:, 0])], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    for i in range(0, len(P) - 1, 1):
        q = D.poli([tuple(P[i] + n[i] * w[i]), tuple(P[i + 1] + n[i + 1] * w[i + 1]), tuple(P[i + 1] - n[i + 1] * w[i + 1]), tuple(P[i] - n[i] * w[i])]); D.al |= q > .02
    m = ndi.binary_closing(D.al, iterations=3) * 1.0; d = dentro(m); D.placa(m, 0, 40, 26, 'cuero', np.array([.40, .27, .17]))
    for o in (-.55, -.15, .3, .65): D.trazo(P[2:-6] + n[2:-6] * (w[2:-6] * o)[:, None] + 3 * np.sin(np.arange(len(P) - 8) * .6 + o * 9)[:, None] * n[2:-6], 2.0, -4, m, np.array([.16, .09, .05]), 'cuero', .3)
    for i in (5, 36, 66, 96): D.trazo([P[i] + n[i] * w[i] * 1.05, P[i] - n[i] * w[i] * 1.05], 15, 10); D.joya(*P[i], 9, 13, 4)
    m = D.al; return {'c': D}, {'c': m}


TODAS = {**B.TODAS, 'tunica': tunica, 'esclavina': esclavina, 'hombrera': hombrera, 'falda': falda, 'tiara': tiara, 'baculo': baculo}


def palo(T, R): formas.madera(T, R, (.40, .27, .17))


def rampas(T):
    T.ORO_R = [(0, '#160a02'), (.3, '#43260b'), (.58, '#7d4f1a'), (.8, '#b8843a'), (.94, '#e6bd70'), (1, '#fff0c0')]                       # latón
    T.CUERO_R = [(0, '#080402'), (.35, '#1c0f08'), (.65, '#3f2413'), (.88, '#6e4526'), (1, '#b08558')]
    T.GEMA_R = [(0, '#2a0f00'), (.4, '#8a3a02'), (.75, '#e07a0a'), (.92, '#ffb53a'), (1, '#fff0b0')]
    import sys
    cual = next(a for a in sys.argv[1:] if a in TODAS); r4 = lambda *q: tuple(int(v * T.ESC) for v in q)
    def antes():
        if cual == 'baculo':
            R = r4(1420, 1670, 600, 360); formas.esfera(T, 'ambar', (0, 0, .455), .046, R); O = r4(1420, 1350, 600, 300)
            for i in range(3): q = np.pi * i / 3; formas.rama(T, f'aro{i}', [(.050 * np.sin(t) * np.cos(q), .050 * np.sin(t) * np.sin(q), .455 + .050 * np.cos(t)) for t in np.linspace(0, 2 * np.pi, 33)], (.0032, .0032), O, n=33, lados=7)
            formas.rama(T, 'sujeta', [(0, 0, .345), (0, 0, .380), (0, 0, .410)], (.011, .008), O)
    T.antes = antes


def _sombrero(k):
    from enrollar import N, cuerpo, hueso, malla_cuerpo
    T, M, H = k.T, k.M, k.H; T.unidad = u = .00040; cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']; T.colocar('c', 8, 8, 1.40, (0, 0, 1100, 700)); T.colocar('f', 8, 1000, 1.10, (0, 0, 1100, 430)); T.colocar('b', 8, 1490, 1.10, (0, 0, 1100, 430)); T.colocar('w', 1250, 1000, .84, (0, 0, 900, 260)); INT = k.r4(1250, 1240, 780, 700); k.damasco(INT, TINTA * 1.6, 60)
    copa, ala = formas.sombrero(T, lambda th, y: np.maximum(cab(th, y), .080), C0, u); T.mapas['c'] = copa; k.cara('c', 'c', M['c'], 3600)
    uv = lambda c, f: ((INT[0] + 4 + c / 1100 * (INT[2] - 8)) / T.TAM, 1 - (INT[1] + 4 + f / 430 * (INT[3] - 8)) / T.TAM)
    for v, g in (('f', 0), ('b', 180)): T.mapas[v] = ala(g); k.cara(v, v, M[v], 1800, canto=8); T.anadir('bajo_' + v, lambda p, v=v: T.lamina(v, M[v], H[v] * 0 - 8, uv, p, True), 700)
    e = .00042; p = np.array([.092, -C0[1] - .010, 1.985])
    for s in (1, -1):                              # pluma: nace en la cinta y se va hacia atrás
        def pluma(c, f, h, s=s): a, b = (c - 40) * e, (190 - f) * e; t = a / .34; return np.stack([p[0] + .030 + .075 * t + s * h * e * .7 + .02 * t * t, p[1] + a * .86, p[2] + b + .16 * a + .05 * t * t], -1)
        T.mapas['w'] = pluma; T.anadir(f'pluma{s}', lambda q: T.lamina('w', M['w'], H['w'], T.uv('w'), q, canto=-.1), 700)
    T.montar('Sombrero_Mago' + SUF, k.igual, distancia_ao=.05, cuerpo=malla_cuerpo(cab, 1.89, 2.02, C0), px=u * 1.4); T.pintar(tinta=k.TINTAS); A = hueso('Head'); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})


FORMAS = {'tiara': _sombrero}
