"""Taller de costura: ropa de tela simulada (tela.py) con sus costuras, bordados y remates dibujados y horneados (hoja_placas.py).

Una prenda es una función que recibe la Costura, le añade capas (dibujo + superficie donde va cosido) y acaba con cocer().
Se trabaja en metros y en ejes de Blender (x a la izquierda del personaje, -y delante, z arriba).
"""
import numpy as np
from scipy import ndimage as ndi

from dibujo import bez, dentro, espejar
from enrollar import N, REF, REFV, VIEJO, cordon, cuerpo, hueso, malla_cuerpo, par, polar, rad
from hoja_placas import Taller, suave
from laminas_bruma import Lienzo as Base
from tela import Pano, simular

LINO, CRUDO, LANA, CUERO, NOGAL, LATON, HIERRO = (np.array(c) for c in ((.70, .64, .53), (.60, .52, .39), (.30, .22, .15), (.36, .20, .10), (.19, .105, .055), (.72, .52, .22), (.30, .30, .32)))
HILO = np.array([.80, .72, .56])


def ruido(g, forma, s):
    """Manchas suaves de media 0 y desviación 1 (s: tamaño en píxeles)."""
    k = max(1, int(s / 2)); a = ndi.gaussian_filter(g.normal(size=(forma[0] // k + 4, forma[1] // k + 4)), s / k); a = (a - a.mean()) / a.std()
    return a[:forma[0], :forma[1]] if k == 1 else ndi.zoom(a, k, order=1)[:forma[0], :forma[1]]


class Tela(Base):
    """Dibujo con tejidos: lino, lana, ante, cuero, terciopelo, punto y borrego."""

    def hebra(s, clase):
        """(color que multiplica, relieve en píxeles) del tejido."""
        F, C, g, f = s.F, s.C, s.g, (s.AL, s.AN); m = ruido(g, f, 60)
        if clase == 'lino':
            t, u = ruido(g, f, 3), ndi.gaussian_filter(g.normal(size=f), (.5, 9)) * 3.4; v = ndi.gaussian_filter(g.normal(size=f), (9, .5)) * 3.4; w = np.sin(C * 1.9) * np.sin(F * 1.9); return 1 + .07 * u + .07 * v + .05 * w + .05 * m + .03 * t, .5 * w + .35 * u + .35 * v
        if clase == 'lana':
            w = np.sin((C + F) * .85); t = ruido(g, f, 1.4); return 1 + .10 * w + .08 * t + .07 * m, .7 * w + .5 * t
        if clase == 'ante': t, u = ruido(g, f, 1.6), ruido(g, f, 14); return 1 + .05 * t + .10 * u + .10 * m, .35 * t + .5 * u
        if clase == 'cuero':
            t, u = ruido(g, f, 2.2), ruido(g, f, 22); p = np.clip(t, -1.5, 1.5); return 1 + .06 * p + .12 * u + .16 * m, .55 * p + 1.0 * u
        if clase == 'terciopelo': t = ruido(g, f, 1.2); return 1 + .05 * t + .12 * m, .25 * t
        if clase == 'punto': k = 9.0; q = np.abs(((C / k) % 1) - .5) * 2; w = np.sin((F + q * 6) / k * 2 * np.pi * .9); return .82 + .22 * w * (1 - .3 * q) + .25 * (1 - q) + .04 * m, 2.6 * (1 - q)**.7 + 1.2 * w
        if clase == 'vaquero':
            w, u = np.sin((C - F * .9) * 1.05), ndi.gaussian_filter(g.normal(size=f), (14, .6)) * 5; t = ruido(g, f, 1.3); return 1 + .15 * w + .11 * u + .10 * t + .10 * m, .55 * w + .3 * u
        if clase == 'jersey': u = ndi.gaussian_filter(g.normal(size=f), (7, .6)) * 3; return 1 + .035 * u + .025 * ruido(g, f, 1.5) + .04 * m, .22 * u
        if clase == 'sarga': w = np.sin((C + F * 1.5) * 1.3); return 1 + .06 * w + .05 * ruido(g, f, 1.5) + .04 * m, .28 * w
        if clase == 'nailon': u = ruido(g, f, 26); return 1 + .05 * u + .03 * m, .9 * u
        if clase == 'canale': w = np.cos(C * 2 * np.pi / 13); return .84 + .24 * w + .05 * ruido(g, f, 2) + .04 * m, 3.0 * w
        raise ValueError(clase)

    def tejido(s, m, col, clase='lino', nivel=0.0, bisel=5, caida=3.0, gasto=.0, capa='tela'):
        c, h = s.hebra(clase); d = dentro(m); c = np.asarray(col) * c[..., None]
        if gasto: c = c * (1 + gasto * suave(9, 0, d))[..., None]
        s.placa(m, nivel, bisel, caida, capa, c); s.h += np.where(m > .5, h, 0); return m

    def raya(s, pts, w=2.4, col=HILO, alto=2.0, donde=None, tinta=.5): s.trazo(pts, w, alto, donde, np.asarray(col), 'tela', tinta)

    def hilvan(s, m, d0, paso=15, largo=9, col=HILO, donde=None, w=1.5):
        """Pespunte del color que se quiera, a d0 píxeles del borde."""
        d = dentro(m); gy, gx = np.gradient(ndi.gaussian_filter(d, 2)); z = np.abs(d - d0) < .8
        if donde is not None: z &= donde > .5
        Q = np.argwhere(z).astype(float); q = Q[0] if len(Q) else None
        while len(Q):
            y, x = q; t = np.array([-gy[int(y), int(x)], gx[int(y), int(x)]]); t /= max(np.hypot(*t), 1e-6); p = np.array([x, y]); s.raya([p - t * largo / 2, p + t * largo / 2], w, col, 1.8, None, .6)
            e = np.hypot(*(Q - q).T); Q = Q[e >= paso]; e = e[e >= paso]
            if len(Q): q = Q[np.argmin(e)]

    def dobladillo(s, m, w=16, col=None, donde=None, alto=3.0, hilo=HILO):
        """Borde vuelto y cosido; col: ribete de otro color."""
        d = dentro(m); z = (m > .5) * (1.0 if donde is None else donde > .5); k = suave(w + 1, w - 1, d) * z
        if col is not None: s._capa(k, np.asarray(col) * s.hebra('lana')[0][..., None], tela=1.0)
        s.h += alto * np.sqrt(np.clip(np.sin(np.pi * np.clip(d / w, 0, 1)), 0, 1)) * z * (d < w); s._entintar(np.where(z > .5, d - w, 0), 2.0, .55); s.hilvan(m, w * .55 if col is None else w + 7, 14, 8, hilo, donde)

    def costura(s, pts, lado=7, col=HILO, hondo=4.0, doble=True):
        """Unión de dos paños: surco y pespunte a los lados."""
        P = np.asarray(pts, float); z, d, _ = s._sdf(P, 2.0); k = suave(3.5, -.5, d); s.col[z] *= (1 - .50 * k)[..., None]; s.h[z] -= hondo * k; L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); T = np.gradient(P, axis=0); T /= np.maximum(np.hypot(*T.T), 1e-6)[:, None]; W = np.stack([-T[:, 1], T[:, 0]], 1)
        for q in ((1, -1) if doble else (1,)):
            for a in np.arange(4, L[-1] - 10, 15): f = lambda u: np.array([np.interp(u, L, (P + W * q * lado)[:, k]) for k in (0, 1)]); s.raya([f(a), f(a + 9)], 1.4, col, 1.6, None, .25)

    def boton(s, x, y, r=11, col=LATON, capa='oro'):
        z = s.h[int(np.clip(y, 0, s.AL - 1)), int(np.clip(x, 0, s.AN - 1))]; q = np.hypot(s.C - x, s.F - y); k = suave(r + .7, r - .7, q); s.col *= (1 - .55 * suave(r + 6, r, q) * (1 - k))[..., None]; p = np.sqrt(np.clip(1 - (q / r)**2, 0, 1)); s._capa(k, np.asarray(col) * (.62 + .45 * p)[..., None], **{capa: 1.0}); s.h = np.where(q < r, z + 5 + 4 * p + 1.4 * (np.abs(q - r * .62) < 1.6), s.h)

    def ojete(s, x, y, r=6, col=LATON):
        q = np.hypot(s.C - x, s.F - y); s._capa(suave(r + .7, r - .7, q), np.asarray(col) * .9, oro=1.0); s._capa(suave(r * .55 + .6, r * .55 - .6, q), np.array([.02, .015, .01]), tela=1.0); s.h += np.where(q < r, 3 * np.sin(np.pi * np.clip(q / r, 0, 1)), 0)

    def cordon_(s, pts, w=5, col=HILO, alto=7):
        """Cordón trenzado."""
        P = np.asarray(pts, float); s.trazo(P, w, alto, None, np.asarray(col), 'tela', .8); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); f = lambda u: np.array([np.interp(u, L, P[:, k]) for k in (0, 1)])
        for a in np.arange(w, L[-1] - w, w * 1.5): v = f(a + 1) - f(a - 1); v /= max(np.hypot(*v), 1e-6); n = np.array([-v[1], v[0]]); s.trazo([f(a) - n * w * .8 - v * w * .5, f(a) + n * w * .8 + v * w * .5], .9, -1.5, None, np.asarray(col) * .55, 'tela', 0)

    def lazada(s, cx, y0, y1, ancho, n=6, col=HILO, w=4.6, lazo=True, ojal=LATON, abre=0.0):
        """Cordones cruzados entre dos filas de ojetes y, abajo o arriba, el lazo. abre: cuánto se separan arriba."""
        Y = np.linspace(y0, y1, n); A = ancho + abre * np.linspace(1, 0, n)
        for y, a in zip(Y, A): [s.ojete(cx + q * a, y, 7, ojal) for q in (1, -1)]
        for i in range(n - 1): s.cordon_([(cx - A[i], Y[i]), (cx, (Y[i] + Y[i + 1]) / 2 + 3), (cx + A[i + 1], Y[i + 1])], w, col); s.cordon_([(cx + A[i], Y[i]), (cx, (Y[i] + Y[i + 1]) / 2 - 3), (cx - A[i + 1], Y[i + 1])], w, col)
        s.cordon_([(cx - A[0], Y[0]), (cx + A[0], Y[0])], w, col)
        if lazo:
            for q in (1, -1): s.cordon_(bez((cx, y0), (cx + q * 44, y0 - 46), (cx + q * 78, y0 + 4), (cx + q * 4, y0 + 8), 22), w, col); s.cordon_(bez((cx, y0 + 4), (cx + q * 14, y0 + 34), (cx + q * 34, y0 + 60), (cx + q * 26, y0 + 118), 16), w, col); s.trazo([(cx + q * 26, y0 + 112), (cx + q * 26, y0 + 128)], [w * 1.2, w * .8], 7, None, np.asarray(col) * .7, 'tela')
            s.trazo([(cx - 7, y0 + 3), (cx + 7, y0 + 3)], w * 1.7, 11, None, np.asarray(col), 'tela')

    def remiendo(s, x, y, w, h, giro, col, clase='lana', hilo=HILO):
        a = np.radians(giro); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); m = s.poli([tuple(np.array([x, y]) + R @ np.array(p)) for p in ((-w / 2, -h / 2 + 4), (w / 2 - 6, -h / 2), (w / 2, h / 2 - 5), (-w / 2 + 5, h / 2))]) * s.al
        s.tejido(m, col, clase, ndi.gaussian_filter(np.where(s.al, s.h, 0), 5) + 4, 4, 3); d = dentro(m); gy, gx = np.gradient(ndi.gaussian_filter(d, 2)); Q = np.argwhere(np.abs(d - 3) < .8).astype(float)
        while len(Q): q = Q[0]; v = np.array([gx[int(q[0]), int(q[1])], gy[int(q[0]), int(q[1])]]); v /= max(np.hypot(*v), 1e-6); p = q[::-1]; s.raya([p - v * 8, p + v * 8], 1.6, hilo, 2.4, None, .7); Q = Q[np.hypot(*(Q - q).T) >= 17]

    def banda_tela(s, pts, ancho, col, clase='lana', nivel=6, donde=None):
        q, d, _ = s._sdf(np.asarray(pts, float), ancho / 2); m = np.zeros((s.AL, s.AN)); m[q] = np.clip(.5 - d, 0, 1); m = m if donde is None else m * donde; s.tejido(m, col, clase, ndi.gaussian_filter(np.where(s.al, s.h, 0), 6) + nivel, 5, 3); return m

    def correa_(s, pts, ancho=40, col=CUERO, hebilla=None, donde=None, nivel=8, remaches=0, metal=LATON):
        """Correa de cuero con pespunte, canto claro y hebilla (hebilla: 0-1 a lo largo)."""
        P = np.asarray(pts, float); q, d, _ = s._sdf(P, ancho / 2); m = np.zeros((s.AL, s.AN)); m[q] = np.clip(.5 - d, 0, 1); m = m if donde is None else m * donde; s.piel(m, col, ndi.gaussian_filter(np.where(s.al, s.h, 0), 6) + nivel, 5, 5, 7)
        L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); en = lambda u: np.array([np.interp(u * L[-1], L, P[:, k]) for k in (0, 1)])
        for i in range(remaches): s.boton(*en((i + .5) / remaches), 5, metal)
        if hebilla is not None:
            c = en(hebilla); v = en(min(hebilla + .02, 1)) - en(max(hebilla - .02, 0)); v /= np.hypot(*v); w = np.array([-v[1], v[0]]); a, b = ancho * .62, ancho * .74; f = lambda x, y: c + v * x + w * y; me = np.asarray(metal)
            s.trazo([f(-a, -b), f(a, -b), f(a, b), f(-a, b), f(-a, -b)], 5, 10, None, me); s.trazo([f(-a, 0), f(a * 1.15, 0)], 3.4, 12, None, me)
            for i in range(1, 5): s.trazo([f(a + 17 * i, 0), f(a + 17 * i + .1, 0)], 2.8, -3, None, np.array([.02, .015, .01]), 'tela', 0)
        return m

    def piel(s, m, col=CUERO, nivel=0.0, bisel=7, caida=5.0, cosido=12, gasto=.55, clase='cuero', hilo=HILO):
        """Pieza de cuero con el canto gastado y pespunte."""
        s.tejido(m, col, clase, nivel, bisel, caida, gasto)
        if cosido: s.hilvan(m, cosido, 15, 9, np.asarray(hilo) * .9)
        return m

    def rizo(s, m, col=(.66, .58, .46), nivel=0.0, r=15, alto=9):
        """Borrego: vedijas redondas que se pisan."""
        s.placa(m, nivel, 14, 9, 'tela', np.asarray(col) * .62 * np.ones((s.AL, s.AN, 1))); b = np.argwhere(m > .5); n = int(len(b) / (r * r * 1.05)); P = b[s.g.integers(len(b), size=n)][:, ::-1] + s.g.random((n, 2)); P = P[np.argsort(P[:, 1])]; H = np.zeros((s.AL, s.AN)); K = np.ones((s.AL, s.AN))
        for x, y in P:
            q = r * (.8 + .5 * s.g.random()); x0, x1, y0, y1 = (int(np.clip(v, 0, l)) for v, l in ((x - q, s.AN), (x + q + 1, s.AN), (y - q, s.AL), (y + q + 1, s.AL)))
            if x1 <= x0 or y1 <= y0: continue
            z = (slice(y0, y1), slice(x0, x1)); dx, dy = s.C[z] - x, s.F[z] - y; e = np.hypot(dx, dy) / q; a = np.arctan2(dy, dx) + s.g.random() * 6; w = (e < 1) & (m[z] > .5); esp = .5 + .5 * np.cos(a * 1 + e * 9); H[z] = np.where(w, .35 * H[z] + alto * np.sqrt(np.clip(1 - e * e, 0, 1)) * (.65 + .35 * esp), H[z]); K[z] = np.where(w, (.62 + .50 * (1 - e**2)) * (.80 + .28 * esp), K[z])
        k = m * K * 1.0; s._capa(m, np.asarray(col) * K[..., None], tela=1.0); s.h += np.where(m > .5, H, 0)

    def pelo(s, m, col=(.30, .21, .14), nivel=0.0, largo=74, alto=13):
        """Piel de pelo largo: mechones que caen y se pisan."""
        fo = (s.AL, s.AN); lento = ruido(s.g, fo, 60); fila = s.F / largo + .85 * ruido(s.g, fo, 26) + .35 * lento; t = fila - np.floor(fila); q = s.g.normal(size=fo); fino = ndi.gaussian_filter(q, (16, .8)) * 7; medio = ndi.gaussian_filter(s.g.normal(size=fo), (26, 3)) * 16; dx = 9 * lento + 5 * np.sin(s.F / 31 + lento * 4)
        lee = lambda A: ndi.map_coordinates(A, [s.F, s.C + dx], order=1, mode='reflect'); fino, medio = lee(fino), lee(medio); K = (.50 + .62 * t**.8) * (1 + .22 * np.clip(fino, -2, 2)) * (1 + .16 * np.clip(medio, -2, 2)); punta = suave(.55, 1.0, t + .12 * medio)[..., None]
        s.placa(m, nivel, 16, 9, 'tela', np.clip(np.asarray(col) * K[..., None] * (1 - punta) + np.asarray(col) * 1.55 * K[..., None] * punta, .01, 1)); s.h += np.where(m > .5, alto * np.sin(np.pi * np.clip(t * .8 + .1, 0, 1)) + 1.6 * np.clip(fino, -2, 2) + 2.6 * np.clip(medio, -2, 2), 0)

    def flor(s, x, y, r, col=(.62, .16, .13), centro=(.85, .62, .2), n=5, donde=None):
        z = np.ones((s.AL, s.AN)) if donde is None else donde
        for i in range(n): a = 2 * np.pi * (i + .25) / n; c = (x + r * .55 * np.cos(a), y + r * .55 * np.sin(a)); s.raya([c, (c[0] + r * .28 * np.cos(a), c[1] + r * .28 * np.sin(a))], [r * .30, r * .24], col, 2.6, z)
        s.raya([(x, y), (x + .1, y)], r * .24, centro, 3.4, z)

    def rama(s, x, y, ang, largo, giro, w=4, col=(.20, .32, .12), donde=None, flores=None, hojas=6):
        """Tallo bordado con hojas alternas y, si se quiere, una flor en la punta."""
        t = np.linspace(0, 1, 40); a = np.radians(ang + giro * t); P = np.stack([x + np.cumsum(np.cos(a)) * largo / 39, y + np.cumsum(np.sin(a)) * largo / 39], 1); s.raya(P, w * (1 - .5 * t), np.asarray(col) * .8, 2.4, donde)
        for j in range(hojas): i = int(5 + j * 32 / hojas); s.hoja(*P[i], np.degrees(a[i]) + (50 if j % 2 else -50), w * 7 * (1 - .4 * t[i]), np.asarray(col) * (1 + .3 * (j % 2)), donde, 1.5)
        if flores is not None: s.flor(*P[-1], w * 4.2, flores, donde=donde)
        return P


def ajusta(c):
    """El estudio ilumina más que Blender: tonos algo más apagados y oscuros, de tinte natural."""
    l = (c * np.array([.30, .59, .11])).sum(-1, keepdims=True); return np.clip((l + (c - l) * .80) * (.62 + .10 * l), 0, 1)


class Costura:
    """Reúne las capas de una prenda y la hornea."""

    def __init__(s, salida, rapido=False, u=.0005):
        s.salida, s.rapido, s.media, s.u, s.vistas, s.pend, s.tinte = salida, rapido, False, u, {}, [], False

    def capa(s, k, D, M, sup, x, y, e, caja, tris, canto=4, grupo='', forro=None, espejo=False):
        """k: letra; sup(c, f, h) → metros (h en metros); x, y, e, caja: sitio en el atlas (a 2048). forro: rectángulo del atlas para la cara de dentro."""
        s.vistas[k] = (D, np.asarray(M, bool)); s.pend.append((k, sup, (x, y, e, caja), tris, canto, grupo, forro, espejo))

    def tira(s, nombre, f, lo, hi, R, grupo=''): s.pend.append((nombre, f, lo, hi, R, grupo))

    def abrir(s):
        """Crea el taller con todas las vistas al mismo tamaño."""
        AL, AN = max(d.AL for d, _ in s.vistas.values()), max(d.AN for d, _ in s.vistas.values()); cr = lambda A: np.pad(A, [(0, AL - A.shape[0]), (0, AN - A.shape[1])] + [(0, 0)] * (A.ndim - 2), mode='edge' if A.dtype != bool else 'constant')
        V, s.H, s.M = {}, {}, {}
        for k, (d, m) in s.vistas.items(): v = d.V(); v['col'] = ajusta(v['col']); v['al'] = v['al'].astype(bool) & m; V[k] = ({c: (cr(q) if isinstance(q, np.ndarray) and q.ndim >= 2 else q) for c, q in v.items()}, 0); s.H[k], s.M[k] = cr(d.h), cr(m & d.al.astype(bool))
        T = s.T = Taller('', V, 0, s.salida, s.rapido or s.media); T.rapido = s.rapido; T.puentes = True; T.METAL = .7; T.TINTE = s.tinte
        T.ORO_R = [(0, '#1c0f05'), (.3, '#4f3312'), (.58, '#8d6426'), (.8, '#c79a48'), (.94, '#f0d08a'), (1, '#fff3cf')]; T.GEMA_R = [(0, '#021a0c'), (.5, '#0d6a36'), (.85, '#36c877'), (1, '#c8ffdc')]; return T

    def rect(s, R, dibujar):
        """Rectángulo del atlas (a 2048) pintado con las herramientas de dibujo; devuelve su sitio real."""
        T = s.T; R = tuple(int(v * T.ESC) for v in R); x, y, w, h = R; d = Tela(int(R[2] / T.ESC), int(R[3] / T.ESC), 90); dibujar(d, np.ones((d.AL, d.AN))); z = lambda A: ndi.zoom(A, (h / d.AL, w / d.AN) + (1,) * (A.ndim - 2), order=1) if A.shape[:2] != (h, w) else A
        T.pegar(x, y, z(ajusta(np.clip(d.col, 0, 1))), **{k: z(getattr(d, k)) for k in ('oro', 'cuero', 'tela', 'malla', 'gema')}); T.ALTURA[y:y + h, x:x + w] = z(d.h) * .8; return R

    def liso(s, R, col, clase='lino'): return s.rect(R, lambda d, m: d.tejido(m, col, clase, 0, 1, 0))

    def cocer(s, nombre, huesos, cuerpo_=None, extra=REF, ao=.05, px=1.7, nombres=None):
        T, u = s.T, s.u; T.unidad = u
        for p in s.pend:
            if len(p) == 6: n, f, lo, hi, R, g = p; T.anadir_tira(n, f, lo, hi, R); T.piezas[-1]['grupo'] = g; continue
            k, sup, (x, y, e, caja), tris, canto, g, forro, esp = p; T.colocar(k, x, y, e, caja); T.mapas[k] = lambda c, f, h, sup=sup: sup(c, f, np.asarray(h, float) * u)
            T.anadir(k, lambda q, k=k, canto=canto: T.lamina(k, s.M[k], s.H[k], T.uv(k), q, canto=canto), tris); T.piezas[-1]['grupo'] = g
            if forro is not None:
                c0, f0, c1, f1 = caja; uv = lambda c, f, R=forro, B=(c0, f0, c1, f1): ((R[0] + 4 + np.clip((c - B[0]) / (B[2] - B[0]), 0, 1) * (R[2] - 8)) / T.TAM, 1 - (R[1] + 4 + np.clip((f - B[1]) / (B[3] - B[1]), 0, 1) * (R[3] - 8)) / T.TAM)
                T.anadir(k + '_dentro', lambda q, k=k: T.lamina(k, ndi.binary_erosion(s.M[k], iterations=3), s.H[k] * 0 - max(canto, 3) - 2, uv, q, True), max(tris // 3, 300)); T.piezas[-1]['grupo'] = g
        if nombres: T.nombres.update(nombres)
        T.montar(nombre, lambda q: q, distancia_ao=ao, cuerpo=cuerpo_, px=u * px); T.pintar(tinta=(.05, .5)); T.exportar(huesos, extra)


# ---------------------------------------------------------------------------- superficies del cuerpo
_s = np.array([0, .34, .52, .76, 1]); _F = np.array([[.073, 1.750], [.077, 1.732], [.084, 1.702], [.098, 1.668], [.114, 1.632]]); _L = np.array([[.079, 1.774], [.087, 1.750], [.112, 1.742], [.148, 1.729], [.196, 1.700]]); _B = np.array([[.075, 1.772], [.079, 1.750], [.088, 1.716], [.100, 1.682], [.112, 1.648]])
C0 = tuple(N['tronco']['centro'])
_tr = cuerpo(N['tronco'], liso_=1.6)


def tope(y): return .188 + .020 * suave(1.50, 1.57, y) * suave(1.735, 1.70, y)      # el canesú llega hasta dentro de la manga


def tronco(th, y): return np.minimum(_tr(th, np.minimum(y, 1.70)), tope(np.asarray(y, float)))


def meridianos(nu, nv, y1=1.16, holgura=lambda y: .012 + 0 * y, base=tronco):
    """Superficie que baja del cuello, pasa por el hombro y cae por el tronco: (nv, nu, 3) y su altura media por fila."""
    from scipy.interpolate import PchipInterpolator as Pch
    th = np.arange(nu) * 360 / nu; w = np.cos(rad(th)); a, b = np.clip(w, 0, 1)**1.6, np.clip(-w, 0, 1)**1.6; l = 1 - a - b; s = np.linspace(0, .92, 24); G = sum(Pch(_s, q)(s)[:, None, :] * k[None, :, None] for q, k in ((_F, a), (_B, b), (_L, l)))
    P = polar(th[None], G[..., 0] + holgura(G[..., 1]) * .55, G[..., 1] + holgura(G[..., 1]) * .4, (0, .004)); q = P[..., :2] - np.array([0, -C0[1]]); l = np.maximum(np.linalg.norm(q, axis=-1), 1e-6); t_ = np.degrees(np.arctan2(q[..., 0], -q[..., 1])); mi = (np.minimum(_tr(t_, P[..., 2]), tope(P[..., 2])) + holgura(P[..., 2])) * suave(1.735, 1.70, P[..., 2]); P[..., :2] = np.array([0, -C0[1]]) + q * (np.maximum(l, mi) / l)[..., None]; fin = P[-1, :, 2]; Y = fin[None] + (y1 - fin[None]) * np.linspace(.03, 1, 90)[:, None]; Q = polar(np.broadcast_to(th, Y.shape), base(np.broadcast_to(th, Y.shape), Y) + holgura(Y), Y, C0)
    A = np.concatenate([P, Q]); A = ndi.gaussian_filter1d(A, 2.2, axis=0, mode='nearest'); A[-1] = Q[-1]; d = np.concatenate([np.zeros((1, nu)), np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=2), 0)]); d /= d[-1:]; v = np.linspace(0, 1, nv)
    return np.stack([np.stack([np.interp(v, d[:, i], A[:, i, k]) for i in range(nu)], 1) for k in range(3)], -1)


def solido(P):
    """Malla cerrada alrededor (para que la tela choque) a partir de una rejilla."""
    from tela import caras
    return P.reshape(-1, 3), caras(*P.shape[:2], True)


def tubo(r, y0, y1, nv, nu, centro=(0, 0)):
    TH, Y = np.meshgrid(np.arange(nu) * 360 / nu, np.linspace(y0, y1, nv)); return polar(TH, r(TH, Y), Y, centro), TH, Y


def grado(p, cx, g0, k): return lambda c, f, h, AL: p(((c - cx) / k + g0) / 360., f / AL, h)
