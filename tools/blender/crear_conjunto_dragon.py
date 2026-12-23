#!/usr/bin/env python3
"""★ Caballero Dragón: coraza de alas plegadas con el corazón de brasa, hombreras de cabeza de dragón con cuernos, brazales con espolones, cinto del ojo, faldar de escamas, quijotes, grebas con espolón, corona de cuernos y mandoble.

Los dibujos están en laminas_dragon.py (diseño propio); aquí se enrollan sobre el cuerpo, se les ponen los cuernos en volumen, se
hornean y se cuelgan de los huesos. Se trabaja en metros y en ejes de Blender (x a la izquierda del personaje, -y delante, z arriba).

Uso: python tools/blender/crear_conjunto_dragon.py peto|hombrera|brazal|cinturon|falda|muslera|bota|corona|espada salida.glb [--rapido]
"""
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator as Pch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dibujo import ORO
from enrollar import C4, N, REF, REFV, VIEJO, cordon, cuerpo, hueso, malla_cuerpo, par, polar, rad, reposo
from hoja_placas import Taller, suave
from temas import elegir, herramientas

L = elegir('laminas_dragon'); NOCHE, SANGRE, TODAS, Dragon = L.NOCHE, L.SANGRE, L.TODAS, L.Dragon

CUAL = [a for a in sys.argv[1:] if a in TODAS][0]
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
D, M = TODAS[CUAL]()
if CUAL == 'peto': d_, m_ = TODAS['gola'](); D.update(d_); M.update(m_)
AL, AN = max(d.AL for d in D.values()), max(d.AN for d in D.values())
crece = lambda A: np.pad(A, [(0, AL - A.shape[0]), (0, AN - A.shape[1])] + [(0, 0)] * (A.ndim - 2), mode='edge' if A.dtype != bool else 'constant')
VISTAS, H = {}, {}
for k, d in D.items():
    v = d.V(); v['al'] = v['al'].astype(bool) & M[k]; VISTAS[k] = {c: (crece(q) if isinstance(q, np.ndarray) and q.ndim >= 2 else q) for c, q in v.items()}; H[k] = crece(d.h); M[k] = crece(np.asarray(M[k], bool))
T = Taller('', {k: (v, 0) for k, v in VISTAS.items()}, 0, SALIDA, '--rapido' in sys.argv)
T.puentes = True; T.BRASA = True; T.METAL = .55
T.ACERO_R = [(0, '#030304'), (.35, '#09090b'), (.62, '#131316'), (.84, '#26252b'), (1, '#5a555c')]                      # obsidiana
T.PLATA_R = [(0, '#050506'), (.35, '#100f12'), (.62, '#232126'), (.84, '#4c484f'), (1, '#a8a0a2')]
T.ORO_R = [(0, '#140703'), (.3, '#3a1a0a'), (.58, '#743c18'), (.8, '#a8672e'), (.94, '#dda05a'), (1, '#f8dca8')]           # bronce viejo
T.CUERO_R = [(0, '#080504'), (.35, '#231711'), (.65, '#5a4433'), (.88, '#a58a6c'), (1, '#ead9ba')]                        # asta y hueso
T.GEMA_R = [(0, '#160100'), (.25, '#4a0701'), (.55, '#9c2001'), (.85, '#d64a04'), (1, '#ff8c1e')]                                          # brasa
L.rampas(T)
r4 = lambda *q: tuple(int(v * T.ESC) for v in q)
igual = lambda q: q
TINTAS = (.08, .60)


def rect_de(R, dibujar):
    """Rectángulo del atlas pintado con las mismas herramientas de las láminas."""
    x, y, w, h = R; d = Dragon(w, h, 90); dibujar(d, np.ones((h, w))); c = {k: d.V()[k] * 1.0 for k in ('oro', 'cuero', 'tela', 'malla', 'gema')}; T.pegar(x, y, d.col, **c); T.ALTURA[y:y + h, x:x + w] = d.h * .8


def escama(R, paso=40): rect_de(R, lambda d, m: d.malla_(m) if hasattr(d, 'malla_') else d.escamas(m, max(paso * T.ESC, 9), alto=6 * T.ESC, tono=.8))
def cuero(R, tono=.8): rect_de(R, lambda d, m: d.cuero_(m, 0, 1, 0, tono, 0))
def tela(R, col): rect_de(R, lambda d, m: d.pano(m, col, 0, 1, 0))
def metal(R): rect_de(R, lambda d, m: d.placa(m, 0, 1, 0, 'oro', ORO * .92))


def asta(R, anillos=16):
    """Cuerno: negro en la raíz y hueso en la punta, con anillos cada vez más juntos (la columna va de la raíz a la punta)."""
    def f(d, m):
        t = d.C / d.AN; g = np.interp(t, [0, .35, .75, 1], [.03, .07, .22, .34]) * (1 + .5 * (ndi.zoom(d.g.random((d.AL // 6 + 3, d.AN // 40 + 3)), (6, 40), order=1)[:d.AL, :d.AN] - .5)); d.placa(m, 0, 1, 0, 'cuero', g[..., None] * np.array([1.05, 1.0, .92]))
        k = (t**.8 * anillos) % 1; w = suave(.92, .70, t); d.h += 9 * T.ESC * k**1.6 * w; d.col *= (1 - .55 * suave(.80, 1, k) * w)[..., None]
    rect_de(R, f)


def cuerno(nombre, P, a, R, grupo='', lados=14):
    """Cuerno en volumen por los puntos P; a: grosor en la raíz."""
    P = np.asarray(P, float); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); t = np.linspace(0, L[-1], 26); Q = np.stack([Pch(L, P[:, i])(t) for i in range(3)], 1); u = t / L[-1]
    tira(nombre, cordon(Q, a * np.maximum(1 - u, 0)**.80 * (1 + .10 * np.sin(np.pi * u)) + .0006), (18, lados), (141, 49), R, grupo)


def cara(nombre, v, m, tris, h=None, uv=None, grupo='', **k):
    T.anadir(nombre, lambda p: T.lamina(v, m, H[v] if h is None else h, uv or T.uv(v), p, **k), tris); T.piezas[-1]['grupo'] = grupo


def tira(nombre, f, lo, hi, R, grupo=''): T.anadir_tira(nombre, f, lo, hi, R); T.piezas[-1]['grupo'] = grupo


def aleta(nombre, v, c0, f0, p, A, B, e, tris, grupo='', grueso=1.0, comba=0.0):
    """Dibujo suelto (ala) clavado en el punto p: las columnas siguen A, las filas -B; se ve igual por los dos lados. comba: cuánto se curva hacia fuera."""
    p, A, B = (np.asarray(q, float) for q in (p, A, B)); A = A / np.linalg.norm(A); B = B - A * (A @ B); B /= np.linalg.norm(B); n = np.cross(A, B)
    for s in (1, -1):
        def f(c, q, h, s=s): a, b = (c - c0) * e, (f0 - q) * e; return p + A * a[..., None] + B * b[..., None] + n * (s * np.asarray(h) * e * grueso + comba * (a * a + b * b))[..., None]
        T.mapas[v] = f; T.anadir(f'{nombre}{s}', lambda q: T.lamina(v, M[v], H[v], T.uv(v), q, canto=-.1), tris); T.piezas[-1]['grupo'] = grupo


def al_hueso(n): A = hueso(n); T.exportar({n: (A, False, '', np.linalg.inv(A))}, REF if n == 'Torso' else None)


if getattr(L, 'SIN_CUERNOS', False):               # temas sin cuernos ni aletas: ni ellos ni sus aros
    _tira = tira
    def cuerno(*a, **k): pass
    def _nada(*a, **k): pass
    if not getattr(L, 'CON_ALETAS', False): aleta = _nada
    def tira(nombre, *a, **k): None if nombre.startswith('aro') else _tira(nombre, *a, **k)

if CUAL in L.FORMAS: L.FORMAS[CUAL](herramientas(globals()))     # piezas con forma propia del tema

elif CUAL == 'peto':
    T.unidad = u = .0005; tr, C0 = cuerpo(N['tronco'], liso_=1.4), N['tronco']['centro']; Y0 = 1.712
    liso = lambda th, y: sum(tr(np.asarray(th) + g, np.minimum(np.asarray(y) + d, 1.70)) * w for g, w in ((-4, .25), (0, .5), (4, .25)) for d in (-.012, -.007, -.0025, .0025, .007, .012)) / 6      # el cuerpo está medido cada centímetro: sin esto el acero sale a bandas
    r = lambda th, y: np.minimum(liso(th, y), .186) + .008 + .004 * suave(1.30, 1.22, y) + .007 * suave(1.55, 1.64, y); ang = lambda c: (c - 480) / 4.9
    T.colocar('f', 8, 8, 1.03, (6, 0, 954, 1010)); T.colocar('b', 1010, 8, 1.03, (6, 0, 954, 1010)); T.colocar('g', 8, 1100, 1.80, (0, 0, 1100, 460)); TEL = r4(8, 1950, 900, 90); tela(TEL, NOCHE)
    T.mapas['f'] = lambda c, f, h: polar(ang(c), r(ang(c), Y0 - f * u) + h * u, Y0 - f * u, C0); T.mapas['b'] = lambda c, f, h: polar(180 + ang(c), r(180 + ang(c), Y0 - f * u) - .0025 * suave(82, 90, np.abs(ang(c))) + h * u, Y0 - f * u, C0)
    cara('f', 'f', M['f'], 6200, canto=6); cara('b', 'b', M['b'], 4400, canto=6)
    s_ = np.array([0, .34, .52, .76, 1]); PF = np.array([[.083, 1.762], [.089, 1.736], [.114, 1.724], [.150, 1.696], [.176, 1.655]]); PL = np.array([[.080, 1.774], [.088, 1.750], [.114, 1.744], [.146, 1.730], [.184, 1.700]]); PB = np.array([[.080, 1.774], [.086, 1.750], [.112, 1.740], [.148, 1.718], [.178, 1.674]])      # (radio, altura) de arriba abajo: delante, al lado y detrás
    F_, L_, B_ = (Pch(s_, q) for q in (PF, PL, PB))
    def gola(c, f, h):
        th = (c - 550) / 550 * 180.8; w = np.cos(rad(th)); a, b = np.clip(w, 0, 1)**1.6, np.clip(-w, 0, 1)**1.6; l = 1 - a - b; s = np.clip(f / 460., 0, 1); q = lambda s: F_(s) * a[..., None] + B_(s) * b[..., None] + L_(s) * l[..., None]
        P, d = q(s), q(np.clip(s + .02, 0, 1)) - q(np.clip(s - .02, 0, 1)); d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9); k = h * u; return polar(th, P[..., 0] - d[..., 1] * k, P[..., 1] + d[..., 0] * k, (0, .004))
    T.mapas['g'] = gola; cara('g', 'g', M['g'], 4600, canto=6)
    tira('forro', lambda U, V: polar(360 * U, r(360 * U, 1.70 - .20 * V) - .008, 1.70 - .20 * V, C0), (41, 6), (161, 31), TEL)
    T.montar('Peto_Dragon' + L.SUF, igual, distancia_ao=.05, cuerpo=malla_cuerpo(tr, 1.08, 1.74, C0), px=u * 1.7); T.pintar(tinta=TINTAS); al_hueso('Torso')

elif CUAL == 'hombrera':
    T.unidad = u = .00042; br = cuerpo(N['brazo'], liso_=1.2); S_ = [0, .035, .075, .12, .165, .21, .235, .26, .36]
    perf = lambda s: (Pch(S_, [.030, .064, .094, .115, .124, .126, .123, .121, .119])(s), Pch(S_, [.112, .100, .074, .035, -.010, -.055, -.080, -.105, -.205])(s))
    def chapa(s0, vuelo, cx, gx, e):
        def f(c, q, h):
            th = 90 + (c - cx) / gx; s = np.clip(s0 + q * e, 0, .357); a, y = perf(s); a2, y2 = perf(s + .003); dr, dy = a2 - a, y2 - y; k = np.maximum(np.hypot(dr, dy), 1e-6); n = h * u + vuelo(s, th); return polar(th, a - dy / k * n, y + dr / k * n - .004)
        return f
    T.colocar('a', 8, 8, 1.75, (0, 0, 620, 560)); T.colocar('l', 1110, 8, 1.9, (18, 0, 402, 420)); TEL, AST, BOR = r4(8, 1010, 1080, 900), r4(1110, 830, 900, 300), r4(1110, 1150, 900, 70); escama(TEL); asta(AST); metal(BOR)
    T.mapas['a'] = chapa(.004, lambda s, th: .006 + .020 * suave(.15, .235, s), 310, 3.2, .00042); cara('a', 'a', M['a'], 8000, canto=12)
    T.mapas['l'] = chapa(.196, lambda s, th: .003 + .003 * suave(.24, .33, s), 210, 2.7, .00034); cara('l', 'l', M['l'], 2400, canto=10)
    raiz = lambda c, q, h=0.: T.mapas['a'](np.array([[float(c)]]), np.array([[float(q)]]), np.array([[float(h)]]))[0, 0]
    for i, s in enumerate((1, -1)):                # cuernos: nacen tras la ceja y suben abriéndose
        p = raiz(310 + s * 134, 74, 30); y_ = -1 if p[1] < 0 else 1
        cuerno(f'cuerno{i}', [p + (-.012, -y_ * .012, -.018), p + (.030, y_ * .018, .026), p + (.078, y_ * .036, .062), p + (.118, y_ * .038, .112), p + (.132, y_ * .022, .172)], .0235, AST)
        tira(f'aro{i}', cordon([p + (-.004, -y_ * .002, -.004) + np.array([.034, y_ * .021, .034]) * k for k in np.linspace(0, .55, 6)], [.0245, .0275, .0265, .0270, .0265, .0235]), (6, 14), (31, 49), BOR)
        p = raiz(310 + s * 190, 178, 10); cuerno(f'pua{i}', [p + (-.010, 0, -.006), p + (.022, y_ * .020, .018), p + (.034, y_ * .036, .052)], .0135, AST)
    for i, (q, l) in enumerate(((30, .075), (92, .066), (150, .050))): p = raiz(310, q, 40); cuerno(f'cresta{i}', [p + (-.010, 0, -.012), p + (l * .42, 0, l * .50), p + (l * .50, 0, l)], .0145 - .002 * i, AST)
    def manga(U, V): th, y = 360 * U, .050 - .345 * V; k = suave(-.030, -.105, y); base = np.maximum(br(th, y), .040) * k + (np.sqrt(np.clip(.066**2 - np.maximum(y, 0)**2, 1e-6, 1)) - .016) * (1 - k); return polar(th, base + .008 - .007 * suave(.95, 1, V), y)
    tira('manga', manga, (25, 17), (161, 141), TEL)
    T.montar('Hombrera_Dragon' + L.SUF, igual, distancia_ao=.045, cuerpo=malla_cuerpo(br, -.29, .08), px=u * 1.6); T.pintar(tinta=TINTAS); T.exportar(par('UpperArm', hueso('UpperArm_L')), REF)

elif CUAL == 'brazal':
    T.unidad = u = .0004; an = cuerpo(N['antebrazo'], liso_=1.2); E_ = .00047; Y0 = -.006; r = lambda th, y: np.maximum(an(th, np.maximum(y, -.275)), .026) + .007 + .008 * suave(-.045, -.004, y) + .003 * suave(-.24, -.27, y)
    T.colocar('g', 8, 8, 1.84, (0, 0, 1100, 560)); T.colocar('p', 8, 1060, 1.28, (10, 0, 390, 760)); T.colocar('n', 520, 1060, 1.9, (76, 0, 484, 380))
    T.mapas['g'] = lambda c, f, h: polar(90 + (c - 550) / 550 * 180.5, r(90 + (c - 550) / 550 * 180.5, Y0 - f * E_) + h * u * .8, Y0 - f * E_); cara('g', 'g', M['g'], 3400, canto=8)
    def placa(c, f, h): y = .056 - f * .000425; x = (c - 200) * .00046; th = 90 + np.degrees(x / .064); return polar(th, r(90 + (th - 90) * .8, np.minimum(y, -.004)) + .010 + .034 * suave(-.04, .06, y) + .008 * suave(-.20, -.27, y) + .008 * np.cos(rad(np.clip((th - 90) * 1.5, -90, 90))) + h * u, y)
    T.mapas['p'] = placa; cara('p', 'p', M['p'], 3800, canto=16)
    def mano(c, f, h): x = (c - 280) * .00025; y = -.262 - f * .00030; return np.stack([.031 + .006 * suave(-.29, -.345, y) + h * u * 1.1 - 9.0 * x * x, x + .004, y], -1)
    T.mapas['n'] = mano; cara('n', 'n', M['n'], 1700, canto=10, grupo='_mano')
    AST = r4(520, 1880, 900, 160); asta(AST)
    q0 = lambda c, q, h=0.: T.mapas['p'](np.array([[float(c)]]), np.array([[float(q)]]), np.array([[float(h)]]))[0, 0]
    for i, (q, l) in enumerate(((150, .100), (330, .080), (520, .060))): p = q0(200, q, 30); cuerno(f'espolon{i}', [p + (-.012, 0, -.004), p + (l * .50, 0, l * .16), p + (l * .86, 0, l * .62)], .0165 - .003 * i, AST)      # espolones que apuntan al codo
    T.montar('Guantelete_Dragon' + L.SUF, igual, distancia_ao=.04, cuerpo=malla_cuerpo(an, -.28, .04), px=u * 1.6); T.pintar(tinta=TINTAS); A, B = hueso('Forearm_L'), hueso('hand_L'); T.exportar({**par('Forearm', A), **par('hand', B, '_mano', np.linalg.inv(B) @ A)}, REF)

elif CUAL == 'cinturon':
    T.unidad = u = .0005; cad, C0 = cuerpo(N['tronco'], liso_=1.5), N['tronco']['centro']; Y0 = 1.297
    def r(th, y): t = np.clip((1.300 - y) / .115, 0, 1.6); a, b = cad(th, 1.300) + .022, np.maximum(cad(th, 1.185), cad(th, 1.150)) + .016; return np.maximum(a + (b - a) * t, cad(th, np.clip(y, 1.13, 1.30)) + .016)      # recto de la cintura a la cadera, sin seguir la curva
    for i, v in enumerate('fb'): T.colocar(v, 8, 8 + 320 * i, 1.58, (0, 20, 1280, 216)); T.mapas[v] = lambda c, f, h, g=180 * i: polar(g + (c - 640) / 640 * 90.4, r(g + (c - 640) / 640 * 90.4, Y0 - f * u) - .003 * (g > 0) + h * u, Y0 - f * u, C0); cara(v, v, M[v], 5200, canto=9)
    T.colocar('m', 8, 660, 1.75, (0, 0, 480, 480)); T.colocar('v', 880, 660, 1.9, (0, 0, 560, 300)); T.colocar('z', 880, 1250, 1.7, (10, 0, 510, 420))
    def chapa(g, x0, y0, ex, ey, sep, vuelo=0.0, plano=0.0):
        def f(c, q, h): x = (c - x0) * ex; y = y0 - q * ey; R = r(g, 1.23); th = g + np.degrees(x / (R + sep)); return polar(th, r(g + (th - g) * (1 - plano), np.clip(y, 1.17, 1.29)) + sep + vuelo * np.maximum(1.20 - y, 0) + h * u, y, C0)
        return f
    T.mapas['v'] = chapa(0, 280, 1.216, .00046, .00050, .036, .16, .4); cara('v', 'v', M['v'], 1500, canto=9)
    T.mapas['z'] = chapa(180, 260, 1.208, .00047, .00043, .034, .24); cara('z', 'z', M['z'], 1800, canto=10)
    e = .00031; frente = C0[1] + float(r(0, 1.238)[0]); T.mapas['m'] = lambda c, f, h: np.stack([(c - 240) * e, -(frente + .010 + h * e * 1.1 - 1.4 * ((c - 240) * e)**2), 1.230 - (f - 240) * e], -1); cara('m', 'm', M['m'], 5200, canto=34)
    T.montar('Cinturon_Dragon' + L.SUF, igual, distancia_ao=.03, cuerpo=malla_cuerpo(cad, 1.08, 1.35, C0), px=u * 1.8); T.pintar(tinta=TINTAS); al_hueso('Torso')

elif CUAL == 'falda':                              # ------------------------------ tela (la mueve el estudio) y, en cada muslo, la malla y las escarcelas
    T.unidad = u = .0005; B = dict(N['falda']); cad, C0 = cuerpo(B, True, 1.2), B['centro']
    def r(th, y, s, k=.07): b = np.maximum(1.205 - y, 0); return np.maximum(cad(th, np.maximum(y, .82)), .10) + s + k * b**1.12
    T.colocar('d', 8, 8, 1.15, (0, 0, 400, 900)); T.colocar('b', 480, 8, 1.15, (0, 0, 660, 760)); T.colocar('q', 480, 900, 1.6, (645, 0, 1113, 560)); T.colocar('p', 1250, 8, 1.3, (50, 0, 550, 380)); T.colocar('t', 1250, 520, 1.3, (30, 0, 570, 380)); T.colocar('k', 1250, 1032, 1.3, (20, 0, 580, 380))
    an_ = lambda c: (c - 590) / 590 * 180.5; T.mapas['q'] = lambda c, f, h: polar(an_(c), r(an_(c), 1.222 - f * .00072, .005) - .017 * np.maximum(suave(122, 138, an_(c)), 1 - suave(33, 46, an_(c))) + .005 * suave(.05, .25, f * .00072) * np.sin(rad(an_(c) * 9)) + h * u, 1.222 - f * .00072, C0); cara('q', 'q', M['q'] & (np.abs(np.arange(AN)[None] - 872 + 14) < 172 + 14 * np.clip(np.arange(AL)[:, None] / 520 - .3, 0, 1) - 4), 1900, canto=4, grupo='_esc')      # media faldilla en cada muslo, abierta donde caen los paños y metida hacia dentro bajo sus bordes
    def pano(g, cx, y0, ex, ey, sep, k):
        def f(c, q, h): y = y0 - q * ey; x = (c - cx) * ex; R = r(g, y, sep, k); return polar(g + np.degrees(x / R), R + .004 * np.sin(x * 60) * suave(1.1, .7, y) + h * u, y, C0)
        return f
    T.mapas['d'] = pano(0, 200, 1.215, .00050, .00073, .034, .15); cara('d', 'd', M['d'], 3600, canto=4)
    T.mapas['b'] = pano(180, 330, 1.212, .00041, .00086, .036, .15); cara('b', 'b', M['b'], 4200, canto=4)
    def placa(y0, ey, sep):
        def f(c, q, h): y = y0 - q * ey; x = (c - 300) * .00047; th = 90 - np.degrees(x / .165); return polar(th, r(90 + (th - 90) * .9, np.minimum(y, 1.21), sep, .13) + .012 * np.cos(rad(np.clip((th - 90) * 1.6, -90, 90))) + h * u, y, C0)
        return f
    for k, y0, ey, sep in (('k', .995, .00053, .014), ('t', 1.090, .00054, .023), ('p', 1.188, .00055, .031)): T.mapas[k] = placa(y0, ey, sep); cara(k, k, M[k], 2400, canto=11, grupo='_esc')
    T.nombres['_esc'] = 'Escarcela_Dragon' + L.SUF; T.montar('Falda_Dragon' + L.SUF, igual, distancia_ao=.05, cuerpo=malla_cuerpo(cuerpo(B), .10, 1.3, C0, 40), px=u * 1.7); T.pintar(tinta=TINTAS); A, Q = hueso('Torso'), hueso('Thigh_L')
    T.exportar({'Torso': (A, False, '', np.linalg.inv(A)), **par('Thigh', Q, '_esc', np.linalg.inv(Q))}, REF)

elif CUAL == 'muslera':
    T.unidad = u = .0005; mu = cuerpo(N['muslo'], liso_=1.2); E_ = .00074; Y0 = .010; r = lambda th, y: mu(th, np.clip(y, -.54, .02)) + .0070 + .004 * suave(-.40, -.44, y)
    T.colocar('m', 8, 8, 1.84, (0, 0, 1100, 660)); an_ = lambda c: 90 - (c - 550) / 550 * 180.5; T.mapas['m'] = lambda c, f, h: polar(an_(c), r(an_(c), Y0 - f * E_) + h * u, Y0 - f * E_); cara('m', 'm', M['m'], 4400, canto=7)
    T.montar('Muslera_Dragon' + L.SUF, igual, distancia_ao=.04, cuerpo=malla_cuerpo(mu, -.54, .05), px=u * 1.4); T.pintar(tinta=TINTAS); T.exportar(par('Thigh', hueso('Thigh_L')), REF)

elif CUAL == 'bota':
    T.unidad = u = .0005; pi = cuerpo(VIEJO['pierna']); E_ = .00053; Y0 = -.070; TOP = 94.0
    r = lambda th, y: np.maximum(pi(th, y), .043) + .008 + .014 * suave(-.42, -.52, y) + .006 * suave(-.13, -.08, y); gir = lambda c, W: (c - 230) / W * TOP
    T.colocar('f', 8, 8, 1.45, (14, 0, 446, 860)); T.colocar('b', 650, 8, 1.45, (0, 20, 460, 860)); T.colocar('e', 1330, 8, 1.50, (424, 10, 896, 652)); T.colocar('t', 1330, 990, 1.45, (414, 30, 906, 308)); T.colocar('r', 8, 1270, .96, (10, 0, 390, 800)); T.colocar('w', 390, 1270, 1.6, (0, 0, 330, 440))
    TEL, SUE, AST = r4(1330, 1410, 700, 220), r4(1330, 1650, 700, 140), r4(1110, 1810, 900, 160); escama(TEL); tela(SUE, NOCHE); asta(AST)
    T.mapas['f'] = lambda c, f, h: polar(gir(c, 206), r(gir(c, 206), Y0 - f * E_) + .004 + h * u, Y0 - f * E_); T.mapas['b'] = lambda c, f, h: polar(180 - gir(c, 206), r(180 - gir(c, 206), Y0 - f * E_) - .0015 + h * u, Y0 - f * E_)
    cara('f', 'f', M['f'], 3800, canto=9); cara('b', 'b', M['b'], 2800, canto=8)
    def rodilla(c, f, h):
        x, y = (c - 200) * .00043, .108 - (f - 6) * .00040; th = np.degrees(np.arctan2(x, .062)); return polar(th * 1.05, np.maximum(pi(th, np.clip(y, -.5, .02)), .050) + .008 + .010 * np.cos(rad(np.clip(th * 1.6, -90, 90))) + .010 * suave(.01, .10, y) + .004 * suave(-.09, -.14, y) + h * u, y)
    T.mapas['r'] = rodilla; cara('r', 'r', M['r'], 6500, canto=14)
    q0 = lambda v, c, q, h=0.: T.mapas[v](np.array([[float(c)]]), np.array([[float(q)]]), np.array([[float(h)]]))[0, 0]
    for i, s in enumerate((1, -1)): p = q0('r', 200 + s * 142, 84, 20); cuerno(f'cuerno{i}', [p + (-s * .004, .014, -.014), p + (s * .012, -.012, .020), p + (s * .030, -.010, .060), p + (s * .030, .012, .100)], .0135, AST)
    aleta('ala', 'w', 58, 232, (.078, -.026, -.012), (.30, 1, 0), (.14, 0, 1), .00043, 1500, '', 1.2, .6)
    X0 = .1392; zz = np.array([-.10, -.06, 0, .04, .08, .12, .15, .175, .200]); an = np.array([.046, .048, .050, .054, .060, .062, .054, .034, .002]); al = np.array([.118, .128, .134, .106, .079, .066, .054, .036, .003]); S0 = -.004; fan, fal = Pch(zz, an), Pch(zz, al)
    def pie(c, f, h):
        t = np.clip((c - 660) / 226., -1.02, 1.02) * np.pi / 2; z = .012 + (f - 20) * (.186 / 620); w, a = fan(z), fal(z); k = .66; sx, cx_ = np.sign(np.sin(t)) * np.abs(np.sin(t))**k, np.abs(np.cos(t))**k
        n = h * .00042 * suave(.198, .183, z); return np.stack([X0 + (w + n) * sx - .004 * suave(.05, .20, z), -(z + n * .25), S0 + (a - S0 + n) * cx_], -1)
    T.mapas['e'] = pie; cara('e', 'e', M['e'], 3200, canto=8, grupo='_pie')
    def talon(c, f, h): t = np.pi + (c - 660) / 236 * 2.35; y = S0 + (300 - f) * .00047; rr = .056 + .006 * suave(.05, 0, y) + h * .00042; return np.stack([X0 + rr * np.sin(t) * 1.02, -(-.022 + rr * 1.22 * np.cos(t)), y], -1)
    T.mapas['t'] = talon; cara('t', 't', M['t'], 1300, canto=7, grupo='_pie')
    for i, x in enumerate((-.034, 0, .034)):       # garras de la puntera
        z = .186 - 5.5 * x * x; p = np.array([X0 + x, -z, .030]); cuerno(f'garra{i}', [p + (0, .026, .004), p + (x * .10, -.012, .010), p + (x * .22, -.036, -.004), p + (x * .26, -.050, -.026)], .0135, AST, '_pie')
    p = np.array([X0, .078, .066]); cuerno('espuela', [p + (0, -.020, -.004), p + (0, .022, .010), p + (0, .052, .036)], .0140, AST, '_pie')
    def suela(U, V): z = -.082 + .281 * U; w = np.where(z < 0, .055 * np.sqrt(np.clip(1 - (np.minimum(z, 0) / -.084)**2, 0, 1)), fan(np.maximum(z, 0)) + .005); return np.stack([X0 + (2 * V - 1) * w - .004 * suave(.05, .20, z), -z, S0 - .004 * np.sin(np.pi * V)**.3], -1)
    tira('suela', suela, (25, 5), (101, 21), SUE, '_pie'); tira('tobillo', lambda U, V: polar(360 * U, .033 + .022 * V**.6, .172 - .102 * V, (X0, -.016)), (29, 4), (161, 41), TEL, '_pie')
    A = reposo([.9992, .04, 0], [-.04, .9984, .04], [.0016, -.04, .9992], [.117, .6031, 0]); K = reposo([.9992, .04, 0], [-.04, .9992, 0], [0, 0, 1], [.1378, .0817, -.0209])
    for p in T.piezas:
        if p.get('grupo') != '_pie':
            for k in ('lo', 'hi'): q = p[k]; p[k] = (q[0] @ A[:3, :3].T + A[:3, 3], q[1], q[2])
    a, b = malla_cuerpo(pi, -.52, .1); T.montar('Bota_Dragon' + L.SUF, igual, distancia_ao=.04, cuerpo=(a @ A[:3, :3].T + A[:3, 3], b), px=u * 1.7); T.pintar(tinta=TINTAS)
    T.exportar({**par('Shin', A, '', np.linalg.inv(A)), **par('Ankle', K, '_pie', np.linalg.inv(K))}, REFV)

elif CUAL == 'corona':
    T.unidad = u = .000295; cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']; Y0 = 1.936 + 386 * u; W = 545.0
    T.colocar('f', 8, 8, 1.84, (0, 0, 1100, 420)); T.colocar('b', 8, 790, 1.84, (0, 320, 1100, 386)); INT, AST, MET = r4(8, 1500, 900, 400), r4(8, 960, 1300, 260), r4(8, 1260, 900, 90); rect_de(INT, lambda d, m: d.placa(m, 0, 1, 0, 'oro', ORO * .4)); asta(AST, 20); metal(MET)
    def r(th, y): return cab(th, 1.935) + .0100 + .02 * np.clip(y - 1.962, 0, 1)
    baja = lambda th: -.012 * (1 - np.cos(rad(th))) / 2
    for v, g0 in (('f', 0), ('b', 180)): T.mapas[v] = lambda c, f, h, g0=g0: polar(g0 + (c - 550) / W * 90, r(g0 + (c - 550) / W * 90, Y0 - f * u) + h * u, Y0 - f * u + baja(g0 + (c - 550) / W * 90), C0)
    dentro_uv = lambda c, f: ((INT[0] + 4 + c / 1100 * (INT[2] - 8)) / T.TAM, 1 - (INT[1] + 4 + f / 420 * (INT[3] - 8)) / T.TAM)
    for v in 'fb': cara(v, v, M[v], 3600 if v == 'f' else 1200, canto=8); T.anadir('dentro_' + v, lambda p, v=v: T.lamina(v, M[v], H[v] * 0 - 7, dentro_uv, p, True), 500); T.piezas[-1]['grupo'] = ''
    for i, s in enumerate((1, -1)):                # cuernos grandes: salen de la sien, van hacia atrás y suben
        p = polar(np.array([[s * 64.]]), r(np.array([[s * 64.]]), 1.945), 1.945, C0)[0, 0]; Q = [p + (-s * .012, .006, -.002), p + (s * .022, .006, .010), p + (s * .046, .040, .036), p + (s * .052, .092, .082), p + (s * .036, .124, .146), p + (s * .010, .122, .200)]
        cuerno(f'cuerno{i}', Q, .0200, AST); a, b = np.array(Q[0]), np.array(Q[1]); tira(f'aro{i}', cordon([a + (b - a) * k for k in np.linspace(.42, 1.05, 6)], [.0208, .0240, .0226, .0236, .0226, .0204]), (6, 14), (31, 49), MET)
        p = polar(np.array([[s * 86.]]), r(np.array([[s * 86.]]), 1.940), 1.940, C0)[0, 0]; cuerno(f'pua{i}', [p + (-s * .010, 0, 0), p + (s * .016, .012, .004), p + (s * .026, .040, .018)], .0105, AST)
    T.montar('Corona_Dragon' + L.SUF, igual, distancia_ao=.025, cuerpo=malla_cuerpo(cab, 1.89, 2.02, C0), px=u * 1.6); T.pintar(tinta=TINTAS); A = hueso('Head'); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})

elif CUAL == 'espada':                             # ------------------------------ ejes del mango: z hacia la punta, 0 en la mano de arriba
    P = .00105; zh = lambda v: (v - 902) * P; T.unidad = u = .0005; e = P / 1.9; k = P / 3.8; A_, B_ = .064, -.172
    T.colocar('h', 8, 8, 1.235, (10, 0, 250, 1640)); T.colocar('g', 330, 8, 1.46, (0, 0, 1160, 480)); T.colocar('q', 330, 740, 1.9, (20, 0, 280, 330)); CUE, MET, AST = r4(860, 740, 700, 700), r4(860, 1480, 700, 100), r4(860, 1620, 1100, 260); metal(MET); asta(AST, 18)
    T.mapas['h'] = lambda c, f, h: np.stack([(c - 130) * e, -h * .00048, zh(1855 - (f - 10) / 1.9)], -1); T.mapas['g'] = lambda c, f, h: np.stack([(580 - c) * k, -(.003 + h * .00040), zh(962 + (f - 6) / 3.8)], -1); T.mapas['q'] = lambda c, f, h: np.stack([(150 - c) * .00027, -(.002 + h * .00042), B_ + .002 - (322 - f) * .00028], -1)
    def dos(): T.piezas[-1]['doble'] = 1
    cara('hoja', 'h', M['h'], 2800); dos(); cara('guarda', 'g', M['g'], 6200, canto=10); dos(); 
    for i, s in enumerate((1, -1)):                # gavilanes: dos cuernos que se abren y se curvan hacia la hoja
        z0 = zh(985); cuerno(f'gavilan{i}', [(s * .010, 0, z0), (s * .062, 0, z0 - .006), (s * .118, 0, z0 + .010), (s * .158, 0, z0 + .050), (s * .172, 0, z0 + .104)], .0150, AST); tira(f'aro{i}', cordon([(s * (.050 + .020 * k), 0, z0 - .004) for k in np.linspace(0, 1, 6)], [.0145, .0190, .0172, .0186, .0172, .0145]), (6, 14), (31, 49), MET)
    cara('pomo', 'q', M['q'], 1300, canto=12); dos()
    def trenza(d, m):
        d.pano(m, SANGRE * 1.6, 0, 1, 0); b = np.maximum(np.abs(((d.C / d.AN * 2 + d.F / d.AL * 5) % 1) - .5), np.abs(((d.C / d.AN * 2 - d.F / d.AL * 5) % 1) - .5)) * 2; d.h += 7 * (1 - b**4); d.col *= (.35 + .85 * (1 - b**5))[..., None]
    rect_de((CUE[0], CUE[1], CUE[2], CUE[3]), trenza); zz = np.linspace(A_, B_, 15); gr = .0148 + .0016 * np.sin(np.linspace(0, 2 * np.pi, 15))**2
    T.anadir_tira('mango', cordon([(0, 0, z) for z in zz], gr), (15, 15), (201, 65), CUE)
    for i, z in enumerate((A_ - .002, -.054, B_ + .004)): T.anadir_tira(f'virola{i}', cordon([(0, 0, z + d) for d in np.linspace(-.008, .008, 7)], [.012, .0195, .0205, .0185, .0205, .0195, .012]), (7, 17), (41, 65), MET)
    A = N['agarre']['espada']; mano, loc = C4 @ np.array(A['mano']) @ C4.T, C4 @ np.array(A['local']) @ C4.T; T.padres['Mano_Espada'] = ('hand_R', mano)
    T.montar('Espada_Dragon' + L.SUF, igual, distancia_ao=.03, px=u); T.pintar(tinta=TINTAS); T.exportar({'Mano_Espada': (loc, False)})
