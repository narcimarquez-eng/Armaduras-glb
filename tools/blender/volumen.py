"""Herramientas en volumen que comparten los temas: materiales, plumas, hojas, llamas, pétalos, cascos, astas y armas de mano.

Metros y ejes de Blender (x a la izquierda del personaje, -y delante, z arriba). T es el Taller; k, las herramientas del conjunto.
"""
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator as Pch

from enrollar import C4, N, cuerpo, espejo, hueso, malla_cuerpo, polar, rad
from hoja_placas import suave

g_ = np.radians
# sitio que el patrón deja libre en el atlas de cada pieza (x, y, ancho y alto, a 2048)
LIBRE = {'tunica': (1500, 1720, 500, 320), 'hombrera_mago': (1210, 1120, 820, 910), 'tiara': (1100, 1840, 900, 190), 'baculo': (1420, 1670, 600, 360), 'jubon': (920, 1885, 1100, 150), 'hombrera_asesino': (560, 1545, 460, 490),
         'peto': (920, 1950, 1110, 90), 'hombrera_dragon': (1110, 830, 900, 300), 'brazal_dragon': (520, 1880, 900, 160), 'bota_dragon': (1110, 1810, 900, 160)}


def cordon(P, a):
    """Tubo de radio a (número o uno por punto) que sigue los puntos P; el marco viaja con la curva, así vale para aros y para tramos verticales."""
    P = np.asarray(P, float); t = np.gradient(P, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); n = [np.cross(t[0], np.eye(3)[np.argmin(np.abs(t[0]))])]
    for q in t[1:]: v = n[-1] - q * (n[-1] @ q); n.append(v / max(np.linalg.norm(v), 1e-9))
    n = np.array(n); n[0] /= np.linalg.norm(n[0]); b = np.cross(t, n); s = np.linspace(0, 1, len(P))
    def f(U, V):
        g = lambda A: np.stack([np.interp(U, s, A[:, i]) for i in range(3)], -1); q = 2 * np.pi * V; return g(P) + (np.interp(U, s, a)[..., None] if np.ndim(a) else a) * (g(n) * np.cos(q)[..., None] + g(b) * np.sin(q)[..., None])
    return f


def pieza(TODAS): return next(a for a in sys.argv[1:] if a in TODAS)


def zonas(T, R, n):
    """Parte un rectángulo del atlas (a 2048) en n franjas."""
    if isinstance(R, str): R = LIBRE[R]
    x, y, w, h = R; a = h / n; return [tuple(int(q * T.ESC) for q in (x, y + a * i, w, a - 4)) for i in range(n)]


def pinta(T, R, tipo, col=(.6, .6, .6), alto=1.0):
    """Material para tiras: la columna va de la raíz a la punta y la fila da la vuelta."""
    T.FUNDIR = True; x, y, w, h = R; F, C = np.mgrid[0:h, 0:w]; u, v = C / w, F / h; r = np.random.default_rng(x + y + 1).random((h, w)); col = np.asarray(col, float); H = np.zeros((h, w)); q = .96 + .08 * r; capa = tipo
    if tipo == 'cuerno': k = (u**.8 * 16) % 1; q = np.interp(u, [0, .4, 1], [.30, .62, 1.15]) * (1 - .40 * suave(.8, 1, k) * suave(.92, .7, u)); H = 6 * k**1.6 * suave(.92, .7, u); capa = 'tela'
    elif tipo == 'pluma':                          # raquis en v = .25 y .75, barbas hacia la punta
        d = np.minimum(np.abs(v - .25), np.abs(v - .75)) * 4; b = np.sin((u * 34 - d * 5) * 2 * np.pi * .8 + 1.2 * np.sin(u * 23)); q = (.80 + .16 * b) * (1 - .25 * suave(.75, 1, u)) + .45 * suave(.10, .03, d); H = 1.6 * b + 5 * suave(.12, .02, d); capa = 'tela'
    elif tipo == 'plumon':                         # para plumas largas: barbas finas, oscura en la raíz y encendida en la punta
        d = np.minimum(np.abs(v - .25), np.abs(v - .75)) * 4; b = np.sin((u * 84 - d * 9) * 2 * np.pi * .8 + 1.6 * np.sin(u * 31)); q = np.interp(u, [0, .35, .8, 1], [.38, .72, 1.12, 1.45]) * (1 + .09 * b) * (1 - .30 * suave(.55, 1, d)) + .55 * suave(.12, .03, d); H = 1.1 * b + 5 * suave(.14, .03, d); capa = 'tela'
    elif tipo == 'petalo': d = np.minimum(np.abs(v - .25), np.abs(v - .75)) * 4; q = np.interp(u, [0, .35, 1], [.55, .95, 1.15]) * (1 - .10 * np.abs(np.sin(d * 14))); capa = 'tela'
    elif tipo == 'llama': q = np.interp(u, [0, .25, .7, 1], [.50, .44, .32, .20]); capa = 'gema'
    elif tipo == 'brillo': q = .40 + .15 * np.abs(np.sin(v * 6 * np.pi)); capa = 'gema'
    elif tipo == 'piel': s = np.sin(v * 90 + 5 * np.sin(u * 9 + v * 30)) * .5 + .5; q = .55 + .55 * s * (.6 + .4 * r); H = 7 * s; capa = 'tela'
    elif tipo == 'cera': q = .90 + .12 * np.sin(v * 25 + 2 * np.sin(u * 7)); H = 4 * np.sin(v * 25 + 2 * np.sin(u * 7)); capa = 'tela'
    elif tipo == 'cuerda': b = np.sin((u * 26 + v * 2) * 2 * np.pi); q = .75 + .30 * b; H = 4 * b; capa = 'tela'
    elif tipo == 'trenza': a = np.maximum(np.abs(((u * 9 + v * 2) % 1) - .5), np.abs(((u * 9 - v * 2) % 1) - .5)) * 2; q = .45 + .70 * (1 - a**4); H = 5 * (1 - a**3); capa = 'tela'
    elif tipo == 'escama':
        a, b = u * 22, v * 14; j = np.floor(b); du = np.abs(((a - .5 * (j % 2)) % 1) - .5) * 2; e = (b - j) - (1 - du**2) * .35; q = .55 + .55 * np.clip(e, 0, 1); H = 5 * np.clip(e, 0, 1); capa = 'tela'
    elif tipo == 'laca': q = .90 + .10 * r; capa = 'tela'
    elif tipo == 'hierro': capa = None
    capa = {'metal': 'oro', 'acero': 'plata'}.get(capa, capa); T.pegar(x, y, col * np.asarray(q)[..., None], **({capa: np.ones((h, w))} if capa else {})); T.ALTURA[y:y + h, x:x + w] = H * T.ESC * alto; return R


def _anade(T, nombre, f, lo, hi, R, grupo): T.anadir_tira(nombre, f, lo, hi, R); T.piezas[-1]['grupo'] = grupo


def curva3(P, n=30):
    P = np.asarray(P, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); return np.stack([Pch(L, P[:, i])(np.linspace(0, L[-1], n)) for i in range(3)], 1)


def tubo(T, nombre, P, a, R, grupo='', lados=9, n=16):
    """Tubo por los puntos P con grosor a (lista repartida a lo largo)."""
    Q = curva3(P); _anade(T, nombre, cordon(Q, np.interp(np.linspace(0, 1, 30), np.linspace(0, 1, len(a)), a) if np.ndim(a) else a), (n, lados), (121, 41), R, grupo)


def cuerno(T, nombre, P, a, R, grupo='', lados=10, n=14):
    Q = curva3(P); u = np.linspace(0, 1, 30); _anade(T, nombre, cordon(Q, a * np.maximum(1 - u, 0)**.8 * (1 + .1 * np.sin(np.pi * u)) + .0006), (n, lados), (121, 41), R, grupo)


def hoja(T, nombre, P, w, g, R, lado, grupo='', n=12, lados=8, comba=0.0, pico=2.0):
    """Hoja, pluma, pétalo o cuchilla: sigue los puntos P; w y g, medio ancho y medio grueso a lo largo; lado, hacia dónde ensancha; comba, cuánto se ahueca."""
    Q = curva3(P); t = np.gradient(Q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); l = np.asarray(lado, float) - t * (t @ np.asarray(lado, float))[:, None]; l /= np.maximum(np.linalg.norm(l, axis=1, keepdims=True), 1e-6); nn = np.cross(t, l); s = np.linspace(0, 1, 30)
    I = lambda A, U: np.interp(U, np.linspace(0, 1, len(A)), A) if np.ndim(A) else A
    def f(U, V):
        G = lambda A: np.stack([np.interp(U, s, A[:, i]) for i in range(3)], -1); q = 2 * np.pi * V; c, z = np.cos(q), np.sin(q); x = np.sign(c) * np.abs(c)**pico; y = np.sign(z) * np.abs(z)**pico; W = I(w, U); return G(Q) + G(l) * (W * x)[..., None] + G(nn) * (I(g, U) * y - comba * W * x * x)[..., None]
    _anade(T, nombre, f, (n, lados + 1), (91, 49), R, grupo)


PLUMA = [.25, .80, 1.0, 1.0, .92, .70, .04]
PETALO = [.15, .55, .95, 1.05, .85, .10]
LLAMA = [.35, .85, 1.0, .75, .42, .16, .01]


def pluma(T, nombre, p, d, largo, w, R, lado, grupo='', caida=(0, 0, 0), g=.0016, comba=.25):
    """Pluma recta de p hacia d, que cae hacia `caida` al llegar a la punta."""
    p, d, c = (np.asarray(q, float) for q in (p, d, caida)); d = d / np.linalg.norm(d); hoja(T, nombre, [p + d * largo * q + c * q * q for q in (0, .35, .7, 1)], [w * q for q in PLUMA], [g * 1.4, g, g, g * .3], R, lado, grupo, 10, 8, comba)


def llama(T, nombre, p, largo, r, R, grupo='', dob=(.004, .002)):
    """Llama de vela o de antorcha: gota que se afina hacia arriba."""
    p = np.asarray(p, float); tubo(T, nombre, [p, p + (dob[0] * .4, 0, largo * .3), p + (dob[0], dob[1], largo * .65), p + (0, dob[1], largo)], [r * q for q in LLAMA], R, grupo, 8, 10)


def vela(T, i, p, alto, r, Rcera, Rllama, grupo='', fuego=1.0):
    """Vela con chorreones, su mecha y su llama."""
    p = np.asarray(p, float); z = np.array([0, 0, 1.]); tubo(T, f'vela{i}', [p, p + z * alto * .5, p + z * alto * .96, p + z * alto, p + z * (alto - .003)], [r * 1.12, r, r * .98, r * 1.04, r * .95, r * .1], Rcera, grupo, 10, 8)
    for j in range(3): a = 2.1 * j + i; q = np.array([np.cos(a), np.sin(a), 0]) * r * .96; l = alto * (.35 + .2 * ((i + j) % 3)); tubo(T, f'gota{i}{j}', [p + q + z * alto * 1.0, p + q * 1.12 + z * (alto - l * .6), p + q * 1.14 + z * (alto - l)], [r * .16, r * .22, r * .34, r * .06], Rcera, grupo, 6, 6)
    llama(T, f'llama{i}', p + z * (alto + .001), (.034 + r) * fuego, r * .62, Rllama, grupo, (.003 * (-1)**i, .002))


def flor(T, i, c, n, r, Rp, Rc, grupo='', petalos=5, abre=.35):
    """Flor abierta en c, mirando hacia n."""
    c, n = np.asarray(c, float), np.asarray(n, float); n = n / np.linalg.norm(n); a = np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(n, a)
    for j in range(petalos): t = 2 * np.pi * j / petalos + i; d = a * np.cos(t) + b * np.sin(t); l = np.cross(n, d); hoja(T, f'petalo{i}_{j}', [c + d * r * .10, c + d * r * .55 + n * r * abre * .55, c + d * r + n * r * abre], [r * .46 * q for q in PETALO], [r * .03, r * .03, r * .01], Rp, l, grupo, 6, 6, -.22)
    for j in range(5): t = 1.26 * j; tubo(T, f'estambre{i}_{j}', [c, c + n * r * .22 + (a * np.cos(t) + b * np.sin(t)) * r * .10, c + n * r * .42 + (a * np.cos(t) + b * np.sin(t)) * r * .2], [r * .035, r * .02, r * .06, r * .01], Rc, grupo, 5, 5)


def aro(T, nombre, c, r, a, R, grupo='', eje='y', n=33, lados=8, desde=0.0, hasta=2 * np.pi):
    """Anillo de radio r y grosor a alrededor de c; eje: hacia dónde mira."""
    c = np.asarray(c, float); t = np.linspace(desde, hasta, 41); P = np.stack([r * np.cos(t), 0 * t, r * np.sin(t)], 1) if eje == 'y' else np.stack([r * np.cos(t), r * np.sin(t), 0 * t], 1) if eje == 'z' else np.stack([0 * t, r * np.cos(t), r * np.sin(t)], 1); _anade(T, nombre, cordon(c + P, a), (n, lados), (161, 33), R, grupo)


# ------------------------------------------------------------------ cabeza
def cabeza():
    """Medida del contorno de la cabeza y su centro."""
    return cuerpo(N['cabeza']), N['cabeza']['centro']


def en_cabeza(th, y, sep=.012, y0=1.945): cab, C0 = cabeza(); t = np.array([[float(th)]]); return polar(t, cab(t, y0) + sep, y, C0)[0, 0]


def afuera(th): return np.array([np.sin(rad(th)), -np.cos(rad(th)), 0.])


def cupula(k, v, filas, perfil, y0=1.945, sep=.022, tris=4600, baja=None, nombre=None):
    """Casco de revolución sobre la cabeza: columna 0-1100 da la vuelta (550, delante); fila 0, el borde; perfil: [(parte de la fila, radio relativo, altura)]."""
    T, M = k.T, k.M; cab, C0 = cabeza(); q = np.array(perfil, float); Rr, Zz = Pch(q[:, 0], q[:, 1]), Pch(q[:, 0], q[:, 2]); u = T.unidad; ov = lambda th: .5 * cab(th, y0) + .25 * (cab(th, y0) + cab(-np.asarray(th), y0)) + sep; b = baja or (lambda th, v: 0 * th)
    def f(c, q_, h):
        th = (c - 550) / 550 * 180.4; w = np.clip(q_ / filas, 0, 1); p = lambda w: (Rr(w) * ov(th), y0 + Zz(w) + b(th, w)); (a, z), (a1, z1), (a2, z2) = p(w), p(np.clip(w + .01, 0, 1)), p(np.clip(w - .01, 0, 1)); dr, dz = a1 - a2, z1 - z2; n = np.maximum(np.hypot(dr, dz), 1e-6); d = np.asarray(h) * u * suave(1.0, .93, w); return polar(th, np.maximum(a + dz / n * d, .0003), z - dr / n * d, C0)
    T.mapas[v] = f; k.cara(nombre or v, v, M[v], tris); return f


def cubre_nuca(k, v, filas, ancho=150, y0=1.950, sep=.018, caida=.13, vuelo=.05, centro=180, tris=2600, canto=6):
    """Faldón que cuelga del casco alrededor de la nuca: columna 550, su centro; fila 0, arriba."""
    T, M = k.T, k.M; cab, C0 = cabeza(); u = T.unidad
    def f(c, q, h): a = (c - 550) / 550; th = centro + a * ancho; t = np.clip(q / filas, 0, 1.05); return polar(th, cab(th, 1.945) + sep + vuelo * t**1.3 + np.asarray(h) * u, y0 - caida * t, C0)
    T.mapas[v] = f; k.cara(v, v, M[v], tris, canto=canto); return f


def mascara(k, v, m=None, tris=3000, canto=7, y0=1.880, sep=.006, e=.00027, nombre=None):
    """Placa sobre la cara, como la máscara del asesino: 550 = la nariz, fila 0 = 1,880 m."""
    T = k.T; B = N['craneo']; cr = cuerpo(dict(y=B['y'], r=np.maximum(np.array(B['r']), 0).tolist()), True, 1.4)
    def f(c, q, h): th = (c - 550) / 470 * 102; y = y0 - q * e - .004 * (1 - np.cos(rad(th))); return polar(th, np.maximum(cr(th, y), .066) + sep - .034 * suave(1.800, 1.752, y) + np.asarray(h) * .00042, y)
    T.mapas[v] = f; k.cara(nombre or v, v, k.M[v] if m is None else m, tris, canto=canto); return f


def capucha(k, v='k', tela=(8, 1900, 900, 130), col=(.03, .03, .03), abre=0.0, deforma=None, tris=5200):
    """Capucha de tela con su forro; deforma(P, c, f) la cambia de forma."""
    import formas
    T, M, H = k.T, k.M, k.H; base = formas.tela_capucha(T.unidad); TEL = pinta(T, tuple(int(q * T.ESC) for q in tela), 'laca', col)
    def f(c, q, h):
        P = base(c, q, h).copy(); n = np.stack([P[..., 0], P[..., 1] - .02], -1); l = np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), .02); w = suave(1.885, 1.795, P[..., 2]) * suave(-.02, .05, P[..., 1]); P[..., :2] += n / l * (abre * w)[..., None]
        if abre: P[..., 0] -= np.sign(c - 550) * .0012 * np.clip((q - 497) / 12, 0, 1.2)
        return P if deforma is None else deforma(P, c, q)
    T.mapas[v] = f; k.cara(v, v, M[v], tris, canto=6); uv = lambda c, q: ((TEL[0] + 4 + c / 1100 * (TEL[2] - 8)) / T.TAM, 1 - (TEL[1] + 4 + q / 520 * (TEL[3] - 8)) / T.TAM); m = ndi.binary_erosion(M[v], iterations=3)
    T.anadir('dentro', lambda p: T.lamina(v, m, H[v] * 0 - 20, uv, p, True), 1500); T.piezas[-1]['grupo'] = ''; return lambda c, q, h=0.: f(np.array([[float(c)]]), np.array([[float(q)]]), np.array([[float(h)]]))[0, 0]


def caras(k):
    """El patrón de mago llama de otra forma a `cara`: aquí se iguala."""
    if hasattr(k, 'al_hueso'): return k
    T, H = k.T, k.H
    def cara(nombre, v, m, tris, h=None, uv=None, grupo='', **q): T.anadir(nombre, lambda p: T.lamina(v, m, H[v] if h is None else h, uv or T.uv(v), p, **q), tris); T.piezas[-1]['grupo'] = grupo
    k.cara = cara; return k


def a_la_cabeza(k, nombre, ao=.05, px=2.0):
    T = k.T; T.montar(nombre, k.igual, distancia_ao=ao, cuerpo=malla_cuerpo(cuerpo(N['craneo']), 1.69, 1.99), px=T.unidad * px); T.pintar(tinta=k.TINTAS); A = hueso('Head'); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})


# ------------------------------------------------------------------ armas: z hacia la punta, 0 en el puño
def a_la_mano(k, nombre, izquierda=False, px=1.0, ao=.03):
    T = k.T; A = N['agarre']['espada']; mano, loc = C4 @ np.array(A['mano']) @ C4.T, C4 @ np.array(A['local']) @ C4.T; n = 'Mano_Escudo' if izquierda else 'Mano_Espada'; T.padres[n] = ('hand_L', espejo(mano)) if izquierda else ('hand_R', mano)
    T.montar(nombre + ('_I' if izquierda else ''), k.igual, distancia_ao=ao, px=T.unidad * px); T.pintar(tinta=k.TINTAS); T.exportar({n: (espejo(loc), True) if izquierda else (loc, False)})


def al_brazo(k, nombre, px=1.0):
    T = k.T; A = N['agarre']['escudo']; T.padres['Mano_Escudo'] = (A['hueso'], C4 @ np.array(A['mano']) @ C4.T); T.montar(nombre, k.igual, distancia_ao=.06, px=T.unidad * px); T.pintar(tinta=k.TINTAS); T.exportar({'Mano_Escudo': (C4 @ np.array(A['local']) @ C4.T, False)})


def mango(T, z0, z1, a, Rpuno, Rmetal, virolas=()):
    """Puño entre z0 y z1 (de abajo arriba) con sus anillas."""
    z = np.linspace(z1, z0, 13); _anade(T, 'mango', cordon([(0, 0, q) for q in z], a + .10 * a * np.sin(np.linspace(0, 2 * np.pi, 13))**2), (13, 13), (161, 65), Rpuno, '')
    for i, q in enumerate(virolas): _anade(T, f'virola{i}', cordon([(0, 0, q + d) for d in (-.008, -.004, 0, .004, .008)], [.8 * a, 1.25 * a, 1.38 * a, 1.25 * a, .8 * a]), (5, 13), (31, 49), Rmetal, '')


def asta(T, z0, z1, a, R, Rmetal, anillas=(), puno=None):
    """Asta larga de lanza o báculo."""
    z = np.linspace(z1, z0, 26); _anade(T, 'asta', cordon([(0, 0, q) for q in z], a), (26, 12), (241, 49), R, '')
    if puno: _anade(T, 'puno', cordon([(0, 0, q) for q in np.linspace(.13, -.13, 11)], a * 1.28), (11, 13), (161, 65), puno, '')
    for i, (q, b) in enumerate(anillas): _anade(T, f'anilla{i}', cordon([(0, 0, q + d) for d in np.linspace(-.012, .012, 7)], [.9 * a, .8 * b, b, .85 * b, b, .8 * b, .9 * a]), (7, 14), (51, 57), Rmetal, '')


def chapa_plana(k, v, x0, f0, e, z0=0.0, alto=1.0, tris=4000, canto=10, nombre=None):
    """Dibujo de dos caras en el plano del arma: (x0, f0) cae en (0, z0)."""
    T = k.T; T.mapas[v] = lambda c, f, h: np.stack([(c - x0) * e, -(.0010 + np.asarray(h) * e * alto), z0 + (f0 - f) * e], -1); k.cara(nombre or v, v, k.M[v], tris, canto=canto); T.piezas[-1]['doble'] = 1


def filos(D, m, ancho=26, alto=12, vaceo=True):
    """Acero de una hoja: bisel hasta el canto y mesa central algo más oscura."""
    from dibujo import dentro
    d = dentro(m); D.placa(m, 0, ancho, alto, 'plata', np.array([.62, .65, .70]) * (.94 + .12 * D.g.random((D.AL, D.AN)))[..., None])
    if vaceo: q = suave(ancho + 1, ancho + 4, d) * (m > .5); D.col *= (1 - .45 * q)[..., None]; D.h -= 3 * q
    a = d * (m > .5); D.h = np.where(m > .5, D.h * np.clip(a / 6, 0, 1), D.h)


def solo_grande(m):
    m = ndi.binary_opening(np.asarray(m) > .5, iterations=1); lab, n = ndi.label(m); return lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))


def dorso(T, v, m, H, k, R, prof=-18, tris=1300):
    """Cara de dentro de una lámina, lisa y con otro material."""
    al, an = m.shape; T.anadir('dentro_' + v, lambda p: T.lamina(v, ndi.binary_erosion(m, iterations=3), H * 0 + prof, lambda c, f: ((R[0] + 4 + c / an * (R[2] - 8)) / T.TAM, 1 - (R[1] + 4 + f / al * (R[3] - 8)) / T.TAM), p, True), tris); T.piezas[-1]['grupo'] = ''


def yelmo_pesado(k, perfil, filas=520, y0=1.950, sep=.026, nuca=None, tris=5200, baja=None):
    """Casco «c» de revolución y, si hay, faldón de nuca «n» y carrilleras «m» que cuelgan. Devuelve punto(columna, fila, altura) sobre la copa."""
    f = cupula(k, 'c', filas, perfil, y0, sep, tris, baja); return lambda c, q, h=0.: f(np.array([[float(c)]]), np.array([[float(q)]]), np.array([[float(h)]]))[0, 0]
