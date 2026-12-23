"""Tema «vitral» (★ Tejedor de Vitral, mago de grado B): terciopelo azul noche con ventanales de cristal emplomado, plomo plateado y un rosetón como halo."""
import numpy as np
from scipy import ndimage as ndi

import formas
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_mago import Lienzo as Base
from temas import copia, herramientas  # noqa: F401

SUF = 'Vitral'
AZUL, NOCHE, CIRUELA = (np.array(c) for c in ((.022, .038, .110), (.010, .012, .034), (.090, .020, .110)))
RUBI, AMBAR, ZAFIRO, ESMERALDA, AMATISTA, CLARO = (np.array(c) for c in ((.40, .010, .026), (.62, .27, .018), (.012, .060, .36), (.008, .17, .20), (.170, .022, .30), (.30, .42, .56)))


def ojiva(v, i=0): return .80 + .20 * np.clip(1 - np.abs(2 * v - 1)**1.9, 0, 1)


class Lienzo(Base):
    def cristales(s, m, P, colores, nivel=0.0, plomo=4.0, orden=1):
        """Vidriera: cada punto de P es una pieza de cristal de su color; entre pieza y pieza, plomo."""
        P = np.asarray(P, float); f, c = np.nonzero(m > .5)
        if not len(f): return
        q = (slice(f.min(), f.max() + 1), slice(c.min(), c.max() + 1)); X, Y = s.C[q], s.F[q]; from scipy.spatial import cKDTree
        d, i = cKDTree(P).query(np.stack([X, Y], -1), k=2); a, b = P[i[..., 0]], P[i[..., 1]]; e = np.zeros_like(s.h) + 99; L = np.maximum(np.hypot(*(a - b).transpose(2, 0, 1)), 1); e[q] = (d[..., 1]**2 - d[..., 0]**2) / (2 * L)      # distancia al plomo
        C = np.zeros_like(s.col); g = np.random.default_rng(8); tono = .80 + .40 * g.random(len(P)); C[q] = np.asarray(colores)[i[..., 0]] * tono[i[..., 0]][..., None]; luz = ndi.gaussian_filter(np.random.default_rng(2).random(s.h.shape), 7); luz = (luz - luz.mean()) / luz.std()
        e = np.minimum(e, dentro(m)); C *= (.62 + .55 * suave(0, 26, e) + .10 * luz)[..., None]; s.placa(m, nivel, 5, 2, 'tela', C); b = m > .5; s.h += np.where(b, 3.0 * suave(plomo, plomo + 9, e), 0)
        k = suave(plomo + .8, plomo - .8, e) * b; s._entintar(np.where(b, e - plomo, 0), 2.2, .6); s._capa(k, ORO * .8, oro=1.0); s.h += 4.0 * k

    def roseton(s, x, y, r, donde=None, nivel=8, plomo=3.2, petalos=8, marco=True):
        """Rosetón: centro ámbar, pétalos, corona y piezas de fuera."""
        a = np.linspace(0, 2 * np.pi, 81)[:-1]; m = s.poli([(x + r * np.cos(t), y + r * np.sin(t)) for t in a]) * (1 if donde is None else donde); n = petalos; P, C = [(x, y)], [AMBAR]
        for k, (q, paso, cols) in enumerate(((.34, 0, (RUBI, RUBI)), (.60, .5, (ZAFIRO, ZAFIRO)), (.88, 0, (AMATISTA, CLARO)), (.92, .5, (ESMERALDA, AMBAR)))):
            for i in range(n): t = 2 * np.pi * (i + paso) / n - np.pi / 2; P.append((x + r * q * np.cos(t), y + r * q * np.sin(t))); C.append(cols[i % 2])
        s.cristales(m, P, C, nivel, plomo)
        if marco: s.ribete(m, max(r * .10, 4), 5)

    def ventanal(s, m, cx, y0, y1, w, nivel=4, rosa=True, plomo=3.2, paso=62):
        """Ventana gótica llena de rombos, con un rosetón en lo alto."""
        P, C = [], []; cols = (ZAFIRO, AMATISTA, ZAFIRO, ZAFIRO * .7, ESMERALDA); nf = int((y1 - y0) / (paso * .8)) + 2; nc = int(w / paso) + 1
        for j in range(-1, nf):
            for i in range(-nc, nc + 1): P.append((cx + (i + .5 * (j % 2)) * paso, y0 + j * paso * .8)); C.append((AMBAR if j % 4 == 2 else RUBI) if abs(i + .5 * (j % 2)) < .1 else cols[(j + 2 * int(abs(2 * i + (j % 2)))) % 5])
        s.cristales(m, P, C, nivel, plomo); s.ribete(m, 9, 5)
        if rosa: s.roseton(cx, y0 + w * .50, w * .46, m, nivel + 6, plomo * .9)

    def trama(s, du, dv, r, a):                    # cuadrifolios góticos
        q = np.minimum(np.hypot(np.abs(du) - .26, dv), np.hypot(du, np.abs(dv) - .26)); return suave(.05, .01, np.abs(q - .22) - .02) * (r < .62) + suave(.05, .01, np.abs(np.abs(du) + np.abs(dv) - 1.0) - .01)

    def media_luna(s, x, y, r, donde=None, giro=0.0): s.roseton(x, y, r * 1.12, donde, s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))] + 5, max(r * .035, 1.6))

    def hojas(s, P, i, lado, largo, w=4.0, donde=None): pass

    def voluta(s, x, y, ang, largo, giro, w=6.0, alto=4.5, cola=.30, donde=None, bola=True):
        """Tracería: dos arcos góticos que se cierran en punta y un trébol en el remate."""
        t = np.linspace(0, 1, 40); a = np.radians(ang + np.sign(giro) * 150 * t**1.4); L = largo * .62; P = np.stack([x + np.cumsum(np.cos(a)) * L / 39, y + np.cumsum(np.sin(a)) * L / 39], 1); s.trazo(P, w * .62, alto, donde); e = P[-1]
        for k in (-1, 0, 1): b = a[-1] + k * 1.75; s.trazo([e + w * 1.5 * np.array([np.cos(b), np.sin(b)])] * 2 + [e + w * 1.6 * np.array([np.cos(b), np.sin(b)])], w * .95, alto, donde)
        return P


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=AZUL, NOCHE=NOCHE, MARFIL=CIRUELA, BAJO=lambda t: 1225 * (.70 + .30 * ojiva(((t - 42) / 23) % 1)) + (t - 180) * .4)
VIOLETA, MARFIL = AZUL, CIRUELA


def arco(cx, y0, y1, w):
    """Contorno de una ventana ojival con el pico hacia abajo en y1."""
    h = min(w * 1.5, (y1 - y0) * .8); return espejar([(0, y0), (w, y0), (w, y1 - h)] + bez((w, y1 - h), (w, y1 - h * .45), (w * .45, y1 - h * .12), (0, y1)), cx)


def tunica():
    V, M = B.tunica(); cx = 480; D = V['f']; S = D.poli(espejar([(0, 210), (86, 160), (128, 90), (150, 180)] + bez((150, 180), (156, 320), (140, 460), (92, 640)) + bez((92, 640), (78, 760), (80, 860), (0, 985)), cx))
    P, C = [], []
    for j in range(16):
        for i in range(-3, 4): x = (abs(i) + .5 * (j % 2)) * 58 * (1 if i >= 0 else -1); P.append((cx + x, 120 + j * 56)); C.append((ZAFIRO, AMATISTA, ZAFIRO * .7, ESMERALDA)[(j + abs(i)) % 4] if abs(x) > 5 or j % 3 else RUBI)
    D.cristales(S, P, C, 14, 3.4); D.ribete(S, 9, 6); D.roseton(cx, 330, 104, None, 26, 3.6, 8); D.roseton(cx, 640, 52, None, 24, 2.4, 6); D.joya(cx, 820, 16, 34, 7)
    e = D.poli(espejar([(0, 150), (60, 118), (150, 20), (196, 14), (186, 60), (86, 150), (0, 196)], cx)); D.placa(e, 28, 8, 5, 'oro', ORO * .9); D.ribete(e, 7, 4); return V, M


def esclavina():
    V, M = B.esclavina(); g = 6.0; D = Lienzo(1100, 700, 63); th = lambda x: x * g; largo = lambda t: np.interp(t, [0, 14, 45, 90, 135, 180], [270, 285, 320, 350, 420, 500])
    def capa(k, n, corte): t = np.linspace(corte, 182, 500); v = (180 - t) / (180 - corte) * n + .5; return D.poli([(1400, 0), (th(corte), 0)] + [(th(a), largo(a) * k * ojiva(b % 1)) for a, b in zip(t, v)] + [(1400, largo(180) * k)])
    A = capa(1.04, 8, 17); D.pano(A, CIRUELA, 0, damasco=52); D.cenefa(A, 10, 0, 6); Q = capa(.80, 6, 15); D.pano(Q, AZUL, 12, damasco=60); D.cenefa(Q, 12, 0, 7); I = 1.0 * (dentro(Q) > 8)
    for i in range(6): t = 180 - (180 - 15) / 6 * i; w = 60; m = D.poli(arco(th(t), 74, largo(t) * .80 - 34, w)) * I; D.ventanal(m, th(t), 74, largo(t) * .8, w * 1.25, 18, True, 2.4, 40)
    D.trazo([(th(15), 34), (th(181), 34)], 6, 6, Q); D.trazo([(th(15), 52), (th(181), 52)], 2.4, 3, Q); V['m'], M['m'] = D, D.al & (D.F < 690) & (D.C < th(180.2)); return V, M


def hombrera():
    """Tres hileras de ventanales; la de arriba, un rosetón partido."""
    V, M = {}, {}; cx = 480
    for n, fila, an, k, sem in (('c', 620, 435, 5, 65), ('q', 470, 420, 4, 66), ('a', 330, 400, 1, 67)):
        D = Lienzo(960, 640, sem); x = np.linspace(-an, an, 400); v = (x + an) / (2 * an) * k; hem = fila * (1 - .20 * (x / an)**2) * (ojiva(v % 1) if k > 1 else ojiva(v) + .0); P = D.poli([(cx + an, 0), (cx - an, 0)] + [(cx + a, y) for a, y in zip(x, hem)]); D.placa(P, 0, 12, 7, 'plata', np.array([.42, .46, .54])); D.ribete(P, 11, 7); I = 1.0 * (dentro(P) > 13)
        if k == 1:
            Pt, Co = [(cx, 60)], [AMBAR]
            for r_, m_, cols in ((84, 10, (RUBI, AMBAR)), (150, 14, (ZAFIRO, ZAFIRO)), (222, 18, (AMATISTA, ESMERALDA)), (300, 22, (ZAFIRO, RUBI)), (380, 24, (AMATISTA, ZAFIRO))):
                for i in range(m_): t = 2 * np.pi * (i + .5) / m_ + np.pi / 2; Pt.append((cx + r_ * np.cos(t), 60 + r_ * np.sin(t))); Co.append(cols[i % 2])
            D.cristales(I, Pt, Co, 6, 3.6); D.ribete(P, 14, 7); D.joya(cx, 62, 24, 38, 9)
        else:
            for i in range(k): xx = cx - an + 2 * an * (i + .5) / k; y1 = fila * (1 - .20 * ((xx - cx) / an)**2) - 20; w = an / k * .80; m = D.poli(arco(xx, 0, y1, w)) * I; D.ventanal(m, xx, 0, y1, w * 1.3, 5, False, 3, 50); D.roseton(xx, y1 - w * 1.5, w * .74, m, 12, 2.6, 6)
        V[n], M[n] = D, P > .5
    return V, M


def falda():
    """Además de los colores, un ventanal alto en el delantal y rosetón en cada pico."""
    V, M = B.falda(); H = V['d']; cx = 260; K = H.poli(espejar([(0, 40), (112, 40), (122, 400), (148, 700), (166, 905), (100, 960), (0, 1050)], cx)); H.ventanal(K, cx, 90, 1050, 150, 10, False, 3.6, 66); H.roseton(cx, 250, 112, K, 18, 3.6); H.roseton(cx, 700, 92, K, 18, 3.2, 6)
    c2 = 760; L = H.poli(arco(c2, 40, 490, 96)); H.ventanal(L, c2, 60, 490, 104, 8, True, 3, 48); return V, M


def tiara():
    """Aro de plata con rosetón y, detrás de la cabeza, el halo («w», medio: se repite en espejo)."""
    V, M = {}, {}; cx = 550
    for v in 'fb':
        D = Lienzo(1100, 420, 79); y0, y1 = 326, 380
        C = D.poli(espejar([(0, 200)] + bez((0, 200), (40, 216), (70, 250), (82, 300)) + [(120, 312), (150, 270), (182, 316), (220, y0), (551, y0), (551, y1), (260, y1), (110, 396), (0, 419)], cx)) if v == 'f' else D.poli([(0, y0), (1100, y0), (1100, y1), (0, y1)])
        D.placa(C, 0, 9, 5, 'oro', ORO * .86); D.ribete(C, 8, 5, 1.0 * (np.abs(D.C - cx) < 545))
        if v == 'f': D.roseton(cx, 312, 62, C, 8, 2.6, 6); [D.joya(cx + s * x, 352, 9, 13, 5) for s in (1, -1) for x in (150, 230, 320, 410, 500)]
        else: [D.joya(x, 353, 9, 13, 5) for x in range(100, 1100, 150)]
        V[v], M[v] = D, C > .5
    W = Lienzo(1000, 1000, 80); c = 500; a = np.linspace(0, 2 * np.pi, 181)[:-1]; R = 400 + 40 * np.abs(np.cos(6 * a)); m = W.poli([(c + r * np.sin(t), c - r * np.cos(t)) for r, t in zip(R, a)])
    for i in range(12): t = 2 * np.pi * i / 12; l = 494 if i % 3 == 0 else 470; q = W.poli([(c + r * np.sin(t + d), c - r * np.cos(t + d)) for r, d in ((400, -.07), (l, 0), (400, .07))]); m = np.maximum(m, q)
    P, C = [], []
    for r_, n, f, cols in ((150, 12, .5, (AMBAR, AMBAR)), (222, 12, 0, (RUBI, AMATISTA)), (300, 24, .5, (ZAFIRO, ZAFIRO)), (372, 24, 0, (AMATISTA, CLARO, ESMERALDA, CLARO)), (440, 12, .5, (AMBAR, RUBI))):
        for i in range(n): t = 2 * np.pi * (i + f) / n; P.append((c + r_ * np.sin(t), c - r_ * np.cos(t))); C.append(cols[i % len(cols)])
    W.placa(m, 0, 8, 4, 'oro', ORO * .85); W.cristales(m * (np.hypot(W.C - c, W.F - c) < 404), P, C, 3, 4.2); W.ribete(m, 10, 6)
    for i in range(12): t = 2 * np.pi * i / 12; W.trazo([(c + r * np.sin(t), c - r * np.cos(t)) for r in (130, 398)], 6, 7, m)
    for r in (188, 262, 398): W.trazo([(c + r * np.cos(t), c + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 121)], 6, 7, m)
    m = m * (np.hypot(W.C - c, W.F - c) > 118); W.trazo([(c + 126 * np.cos(t), c + 126 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 121)], 9, 7); [W.joya(c + 418 * np.sin(2 * np.pi * i / 4), c - 418 * np.cos(2 * np.pi * i / 4), 14, 24, 6) for i in range(4)]
    V['w'], M['w'] = W, m > .5; return V, M


def baculo():
    """Rosetón con el cristal en el centro, dentro de un arco gótico con pináculos."""
    D = Lienzo(1100, 1100, 81); cx, cy = 550, 520
    A = D.poli(espejar([(0, 172)] + bez((0, 172), (120, 250), (300, 360), (312, 560)) + bez((312, 560), (300, 720), (160, 800), (70, 830)) + [(0, 830)], cx)); D.placa(A, 0, 20, 12, 'oro', ORO * .82)
    for s in (1, -1):
        for x, y, h, w in ((318, 600, 370, 26), (356, 680, 250, 20)): p = D.poli([(cx + s * (x - w), y + 90), (cx + s * (x - w), y - h * .55), (cx + s * x, y - h), (cx + s * (x + w), y - h * .55), (cx + s * (x + w), y + 60), (cx + s * x, y + 130)]); D.placa(p, 6, 14, 9, 'oro', ORO * .85); D.ribete(p, 6, 4); D.joya(cx + s * x, y - h * .38, 9, 20, 5)
        D.trazo(bez((cx + s * 60, 840), (cx + s * 240, 850), (cx + s * 330, 760), (cx + s * 400, 720)), 14, 10)
    n = 12; P, C = [], []
    for r_, k, f, cols in ((130, 12, .5, (AMBAR, AMBAR)), (190, 12, 0, (RUBI, ZAFIRO)), (246, 12, .5, (AMATISTA, ESMERALDA)), (330, 12, 0, (ZAFIRO, CLARO))):
        for i in range(k): t = 2 * np.pi * (i + f) / k; P.append((cx + r_ * np.sin(t), 540 - r_ * np.cos(t))); C.append(cols[i % 2])
    D.cristales(A * (dentro(A) > 20), P, C, 8, 4); D.ribete(A, 18, 8); D.trazo([(cx + 104 * np.cos(t), 520 + 118 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 81)], 13, 10); h = D.poli([(cx + 96 * np.cos(t), 520 + 110 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 60)[:-1]])
    b = D.poli(espejar([(0, 800), (70, 830), (92, 880), (60, 930), (54, 1010), (0, 1060)], cx)); D.placa(b, 22, 20, 14, 'oro', ORO * .9); D.ribete(b, 10, 6); D.joya(cx, 900, 24, 40, 9); m = D.al & (h < .5); m = ndi.binary_opening(m, iterations=2); lab, n = ndi.label(m); m = lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))); return {'c': D}, {'c': m}


TODAS = {**B.TODAS, 'tunica': tunica, 'esclavina': esclavina, 'hombrera': hombrera, 'falda': falda, 'tiara': tiara, 'baculo': baculo}


def rampas(T):
    T.ORO_R = [(0, '#08090d'), (.3, '#23262f'), (.58, '#555b69'), (.8, '#949cab'), (.94, '#d3d9e2'), (1, '#f8fafc')]                       # plomo y plata
    T.PLATA_R = [(0, '#06070c'), (.35, '#181b26'), (.62, '#343a4c'), (.84, '#6a7288'), (1, '#c3cad8')]
    T.GEMA_R = [(0, '#1a0f02'), (.5, '#7a4204'), (.85, '#e08a14'), (1, '#ffdc8a')]


def _tocado(k):
    """Aro alrededor de la frente y halo de cristal detrás de la cabeza."""
    from enrollar import N, cuerpo, hueso, malla_cuerpo, polar
    T, M, H = k.T, k.M, k.H; T.unidad = u = .000295; cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']; Y0 = 1.936 + 386 * u; W = 545.0
    T.colocar('f', 8, 8, 1.84, (0, 150, 1100, 420)); T.colocar('b', 8, 520, 1.84, (0, 320, 1100, 386)); T.colocar('w', 8, 660, 1.36, (0, 0, 1000, 1000)); INT = k.r4(1420, 660, 580, 500); k.liso(INT, ORO * .8, oro=1); r = lambda th, y: cab(th, 1.935) + .0090 + .10 * np.clip(y - 1.962, 0, 1); baja = lambda th: -.012 * (1 - np.cos(np.radians(th))) / 2
    for v, g0 in (('f', 0), ('b', 180)): T.mapas[v] = lambda c, f, h, g0=g0: polar(g0 + (c - 550) / W * 90, r(g0 + (c - 550) / W * 90, Y0 - f * u) + h * u, Y0 - f * u + baja(g0 + (c - 550) / W * 90), C0)
    dentro_uv = lambda c, f: ((INT[0] + 4 + c / 1100 * (INT[2] - 8)) / T.TAM, 1 - (INT[1] + 4 + f / 1000 * (INT[3] - 8)) / T.TAM)
    for v in 'fb': k.cara(v, v, M[v], 3000 if v == 'f' else 1000, canto=8); T.anadir('dentro_' + v, lambda p, v=v: T.lamina(v, M[v], H[v] * 0 - 7, dentro_uv, p, True), 500)
    e = .00036; P0 = np.array([0, -C0[1] + .128, 2.010]); incl = np.radians(8)
    for i, s in enumerate((1, -1)):
        T.mapas['w'] = lambda c, f, h, s=s: P0 + np.stack([(c - 500) * e, (500 - f) * e * np.sin(incl) - s * (.0025 + h * e * .8), (500 - f) * e * np.cos(incl)], -1); k.T.anadir(f'halo{i}', lambda p: T.lamina('w', M['w'], H['w'], T.uv('w'), p, canto=6), 5200)
    OR_ = k.r4(1420, 1200, 580, 200); k.liso(OR_, ORO, oro=1)
    for s in (1, -1): p = polar(np.array([s * 150.]), cab(s * 150., 1.935) + .010, 1.930, C0)[0]; formas.rama(T, f'brazo{s}', [p, p + (s * .004, .018, .012), P0 + (s * .046, -.004, -.020)], (.0050, .0040), OR_)
    T.montar('Tiara_Mago' + SUF, k.igual, distancia_ao=.025, cuerpo=malla_cuerpo(cab, 1.89, 2.02, C0), px=u); T.pintar(tinta=k.TINTAS); A = hueso('Head'); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})


FORMAS = {'tiara': _tocado}
