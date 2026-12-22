#!/usr/bin/env python3
"""Las piezas del león que no tenían hoja: escarcelas, cinturón, rodillera, bota, corona, escudo y espada.

Los dibujos están en laminas_leon.py; aquí se enrollan sobre el maniquí (referencias/cuerpo_base.json), se hornean y se
cuelgan de los huesos. Se trabaja en metros y en ejes de Blender (x a la izquierda del personaje, -y delante, z arriba).

Uso: python tools/blender/crear_conjunto_leon.py escarcela|cinturon|rodillera|bota|corona|escudo|espada salida.glb [--rapido]
"""
import json
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dibujo import CUERO, ORO, cota_acolchada
from hoja_placas import TINTA, Taller, suave
from laminas_leon import TODAS

AQUI = os.path.dirname(os.path.abspath(__file__))
CUAL = [a for a in sys.argv[1:] if a in TODAS][0]
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
D, M = TODAS[CUAL]()
T = Taller('', {k: (d.V(), 0) for k, d in D.items()}, 0, SALIDA, '--rapido' in sys.argv)
T.puentes = True
CB = json.load(open(os.path.join(AQUI, 'referencias', 'cuerpo_base.json')))
CN = json.load(open(os.path.join(AQUI, 'referencias', 'cuerpo_nuevo.json')))      # el cuerpo actual: cinturón y escarcelas se ciñen a él
if CUAL in ('escarcela', 'cinturon'): CB = {**CB, 'cadera': {**CN['falda'], 'r': np.maximum(np.array(CN['falda']['r']), .06)}}
REF = {'caja_torso': json.load(open(os.path.join(AQUI, 'referencias', 'torso_base.json')))['caja_torso']}
if CUAL in ('escarcela', 'cinturon'): REF = {'caja_torso': CN['caja_torso']}
rad = np.radians
r4 = lambda *q: tuple(int(v * T.ESC) for v in q)


def cuerpo(k, colgar=False):
    """Radio del cuerpo alrededor de su eje: f(ángulo en grados, 0 = delante; altura). colgar: nunca se mete hacia dentro al bajar."""
    B = CB[k]; Y, R = np.array(B['y']), np.array(B['r'])
    if colgar: R = np.maximum.accumulate(R[::-1], 0)[::-1]
    def f(th, y):
        th, y = np.broadcast_arrays(np.atleast_1d(np.asarray(th, float)), np.asarray(y, float)); t = (th + 180) % 360 / 7.5
        return ndi.map_coordinates(R[:, :-1], [np.clip((y - Y[0]) / (Y[1] - Y[0]), 0, len(Y) - 1), t], order=1, mode='grid-wrap')
    return f


def polar(th, r, y, centro=(0, 0)):
    q = rad(th); return np.stack(np.broadcast_arrays(centro[0] + r * np.sin(q), -(centro[1] + r * np.cos(q)), y), -1)


def malla_cuerpo(f, y0, y1, centro=(0, 0), n=24):
    """Tubo del cuerpo, para que la sombra de contacto lo tenga en cuenta."""
    th, y = np.meshgrid(np.linspace(-180, 180, 49), np.linspace(y0, y1, n)); P = polar(th, f(th, y), y, centro).reshape(-1, 3); i = np.arange(len(P)).reshape(th.shape)
    return P, np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


def liso(R, col, **capas):
    """Rectángulo del atlas de un material liso, con algo de grano."""
    x, y, w, h = R; g = T.acero(w, h, np.ones(3)); T.pegar(x, y, np.asarray(col) * g, **{k: np.ones((h, w)) * v for k, v in capas.items()})


def ribete_atlas(R):
    x, y, w, h = R; v = np.abs(np.linspace(-1, 1, h))[:, None] * np.ones((1, w)); t = ORO * np.ones((h, w, 3)); t[v > .86] = TINTA; T.pegar(x, y, t, (v <= .86) * 1.0)


def cordon(P, a, vueltas=1.0):
    """Tubo de radio a que sigue los puntos P (n, 3): superficie f(u, v)."""
    P = np.asarray(P, float); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); ref = np.array([0, 0, 1.0]) if abs(t[:, 2]).mean() < .8 else np.array([0, 1.0, 0])
    n = np.cross(t, ref); n /= np.linalg.norm(n, axis=1, keepdims=True); b = np.cross(t, n); s = np.linspace(0, 1, len(P))
    def f(U, V):
        g = lambda A: np.stack([np.interp(U, s, A[:, i]) for i in range(3)], -1); q = 2 * np.pi * V * vueltas; return g(P) + (np.interp(U, s, a)[..., None] if np.ndim(a) else a) * (g(n) * np.cos(q)[..., None] + g(b) * np.sin(q)[..., None])
    return f


def reposo(X, Y, Z, t):
    """Matriz de un hueso del estudio (columnas; ejes y arriba) en ejes de Blender."""
    A = np.eye(4); A[:3, 0], A[:3, 1], A[:3, 2], A[:3, 3] = X, Y, Z, t; C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]); return C @ A @ C.T


def en_mano(cual, nombre):
    """Cuelga la pieza de la mano, tal como la sujeta el estudio. Devuelve los huesos para exportar."""
    A = CB['agarre'][cual]; C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]); T.padres[nombre] = (A['hueso'], C @ np.array(A['mano']) @ C.T); return {nombre: (C @ np.array(A['local']) @ C.T, False)}


def espejo(A):
    S = np.diag([-1., 1, 1, 1]); return S @ A @ S


def par(hueso, A, grupo='', L=None):
    """El hueso izquierdo y su reflejo derecho."""
    return {hueso + '_L': (A, False, grupo, L), hueso + '_R': (espejo(A), True, grupo, None)}


igual = lambda q: q
FIL, COL = T.FIL.astype(float), T.COL.astype(float)

if CUAL == 'escarcela':                            # ------------------------------ placas, cota y faldilla, media por pierna
    T.unidad = u = .0005; cad, C0 = cuerpo('cadera', True), CB['cadera']['centro']; Y0 = 1.222; g = 1256 / 180
    # arriba las capas van apretadas bajo el cinturón; al bajar se separan y se abren
    r = lambda th, y, s: cad(th, np.maximum(y, 1.03)) + s * (.50 + .50 * suave(.03, .10, Y0 - np.asarray(y))) + .10 * np.clip(Y0 - .03 - y, 0, 1) + .018 * suave(1.095, 1.035, y)
    T.colocar('e', 8, 8, 1.58); T.mapas['e'] = lambda c, f, h: polar(c / g, r(c / g, Y0 - f * u, .0185) + h * u, Y0 - f * u, C0)
    TEL, MAL = r4(8, 700, 2032, 640), r4(8, 1360, 2032, 400); col, tela, oro, alt = cota_acolchada(TEL[2], TEL[3], 92 * T.ESC * 2, orla=int(58 * T.ESC)); T.pegar(TEL[0], TEL[1], col, oro=oro, tela=tela); T.ALTURA[TEL[1]:TEL[1] + TEL[3], TEL[0]:TEL[0] + TEL[2]] = alt * .9; T.dibujar_malla(MAL, 62, 12)
    for n, t in (('delante', 3400), ('lado', 2700), ('detras', 3400)): T.anadir(n, lambda p, m=M[n]: T.lamina('e', m, D['e'].h, T.uv('e'), p, canto=7), t)
    onda = lambda th, y: .004 * np.sin(rad(th * 9)) * np.clip((Y0 - y) / .2, 0, 1)
    T.anadir_tira('tela', lambda U, V: polar(180 * U, r(180 * U, Y0 - .005 - .215 * V, .004) + onda(180 * U, Y0 - .215 * V), Y0 - .005 - .215 * V, C0), (73, 9), (561, 161), TEL)
    T.anadir_tira('cota', lambda U, V: polar(180 * U, r(180 * U, Y0 - .150 * V, .0105), Y0 - .150 * V, C0), (61, 6), (361, 61), MAL)
    T.montar('Escarcela_Leon', igual, distancia_ao=.05, cuerpo=malla_cuerpo(cad, .9, 1.3, C0), px=u); T.pintar(tinta=(.02, .22))
    A = reposo(*np.array(CN['huesos']['Thigh_L'])[:3].T); T.exportar(par('Thigh', A, '', np.linalg.inv(A)), REF)

elif CUAL == 'cinturon':                           # ------------------------------ banda con placas y medallón del león
    T.unidad = u = .0005; cad, C0 = cuerpo('cadera', True), CB['cadera']['centro']; Y0 = 1.274; r = lambda th, y, s: cad(th, 1.225) + s - .022 + .012 * suave(1.262, 1.222, y)      # arriba toca la cintura; abajo monta sobre las escarcelas
    for i, v in enumerate('fb'): T.colocar(v, 8, 8 + 200 * i, 1.58, (0, 16, 1280, 144))
    T.colocar('m', 8, 420, 2.9, (0, 0, 420, 420)); LIS = r4(1300, 420, 700, 200); ribete_atlas(LIS)
    T.mapas['f'] = lambda c, f, h: polar((c - 640) / 640 * 90.4, r((c - 640) / 640 * 90.4, Y0 - f * u, .030) + h * u, Y0 - f * u, C0)
    T.mapas['b'] = lambda c, f, h: polar(180 + (c - 640) / 640 * 90.4, r(180 + (c - 640) / 640 * 90.4, Y0 - f * u, .030) + h * u, Y0 - f * u, C0)
    for v in 'fb': T.anadir('banda_' + v, lambda p, v=v: T.lamina(v, M[v], D[v].h, T.uv(v), p, canto=9), 2300)
    e = .00031; frente = C0[1] + float(r(0, 1.215, .030)[0]); T.mapas['m'] = lambda c, f, h: np.stack([(c - 210) * e, -(frente + .011 + h * e * 1.15 - 2.2 * ((c - 210) * e)**2), 1.232 - (f - 210) * e], -1)
    T.anadir('hebilla', lambda p: T.lamina('m', M['m'], D['m'].h, T.uv('m'), p, canto=22), 3400)
    T.montar('Cinturon_Leon', igual, distancia_ao=.03, cuerpo=malla_cuerpo(cad, 1.1, 1.33, C0), px=u); T.pintar(tinta=(.02, .22));
    A = reposo(*np.array(CN['huesos']['Torso'])[:3].T); T.exportar({'Torso': (A, False, '', np.linalg.inv(A))}, REF)

elif CUAL == 'rodillera':                          # ------------------------------ copa con cresta, láminas, ala y correa
    T.unidad = u = .0004; pi = cuerpo('pierna'); Y0 = 330 * u
    def r(th, y):
        """La copa abomba por delante; arriba y abajo se ciñe a la pierna."""
        b = np.exp(-(np.asarray(th) / 62)**4) * np.exp(-((y - .005) / .062)**2); return np.maximum(pi(th, y), .058) + .015 + .020 * b + .06 * np.clip(y - .03, 0, 1) + .013 * suave(-.055, -.085, y)
    ang = lambda c, y: np.degrees((c - 330) * u / .088)
    T.colocar('f', 8, 8, 2.05, (20, 30, 640, 700)); T.colocar('a', 1290, 8, 1.96, (40, 150, 420, 540)); T.V['z'] = T.V['a']; T.EJE['z'] = 0; T.colocar('z', 1290, 1080, 1.4, (40, 150, 420, 540)); COR, RIB = r4(1290, 800, 740, 150), r4(1290, 960, 740, 90); liso(COR, CUERO, cuero=1); ribete_atlas(RIB)
    T.mapas['f'] = lambda c, f, h: polar(ang(c, 0), r(ang(c, 0), Y0 - f * u) + h * u, Y0 - f * u); T.anadir('copa', lambda p: T.lamina('f', M['copa'], D['f'].h, T.uv('f'), p, canto=9), 5200)
    e = .00036; th0 = rad(62.0); p0 = polar(62.0, float(r(62.0, .01)[0]) - .002, .004).ravel()          # el ala nace en el costado de fuera y se abre hacia atrás
    def ala(c, f, h):
        s = (c - 60) * e; w = (420 - f) * e; a = th0 + .62 + 2.4 * s; x = p0[0] + s * np.sin(a) + h * e * np.cos(a) * 1.0; y = p0[1] - s * np.cos(a) + h * e * np.sin(a); return np.stack([x, y, p0[2] + w * .92], -1)
    T.mapas['a'] = ala; ma = M['ala']; gr = 9 * np.sqrt(np.clip(ndi.distance_transform_edt(ma) / 26, 0, 1)); V = T.V['a']; V['oro'] = V['oro'] * 1.0
    fino = np.where(ma, D['a'].h - ndi.gaussian_filter(np.where(ma, D['a'].h, 0), 14) / np.maximum(ndi.gaussian_filter(ma * 1.0, 14), 1e-3), 0)
    T.anadir('ala', lambda p: T.lamina('a', ma, np.clip(fino, -4, 6) * .8 + gr, T.uv('a'), p), 1100); T.anadir('ala_detras', lambda p: T.lamina('a', ma, -gr * .9 - .5, T.uv('z'), p, True), 420)
    T.anadir_tira('correa', lambda U, V: polar(70 + 220 * U, pi(70 + 220 * U, -.03 - .032 * (V - .5)) + .006 + .003 * np.sin(np.pi * V), -.03 - .032 * (V - .5)), (25, 4), (121, 21), COR)
    T.montar('Rodillera_Leon', igual, distancia_ao=.04, cuerpo=malla_cuerpo(pi, -.2, .14), px=u); T.pintar(tinta=(.02, .22))
    A = reposo([.9992, .04, 0], [-.04, .9984, .04], [.0016, -.04, .9992], [.117, .6031, 0]); T.exportar(par('Shin', A), REF)

elif CUAL == 'bota':                               # ------------------------------ greba en la espinilla y escarpe en el pie
    T.unidad = u = .0005; pi = cuerpo('pierna'); E_ = .00047; Y0 = -.094; TOP = 94.0
    r = lambda th, y: np.maximum(pi(th, y), .043) + .0115 + .010 * suave(-.44, -.52, y) + .007 * suave(-.15, -.10, y); gir = lambda c, W: (c - 230) / W * TOP
    T.colocar('f', 8, 8, 1.45, (24, 16, 436, 886)); T.colocar('b', 620, 8, 1.45, (14, 50, 446, 890)); T.colocar('e', 1260, 8, 1.66, (428, 14, 892, 648)); T.colocar('t', 1260, 1080, 1.6, (418, 34, 900, 304))
    MAL, SUE, RIB = r4(1260, 1530, 760, 240), r4(1260, 1790, 760, 150), r4(1260, 1950, 760, 80); T.dibujar_malla(MAL, 22, 7); liso(SUE, CUERO * .55, cuero=1); ribete_atlas(RIB)
    T.mapas['f'] = lambda c, f, h: polar(gir(c, 198), r(gir(c, 198), Y0 - f * E_) + h * u, Y0 - f * E_); T.mapas['b'] = lambda c, f, h: polar(180 - gir(c, 202), r(180 - gir(c, 202), Y0 - f * E_) - .0015 + h * u, Y0 - f * E_)
    T.anadir('greba', lambda p: T.lamina('f', M['f'], D['f'].h, T.uv('f'), p, canto=8), 4600); T.anadir('pantorrilla', lambda p: T.lamina('b', M['b'], D['b'].h, T.uv('b'), p, canto=8), 2600)
    for s in (1, -1): T.anadir_tira(f'ribete{s}', lambda U, V, s=s: polar(s * (TOP - 3 + 5 * np.sin(np.pi * (V - .5))), r(s * TOP, Y0 - .034 - .353 * U) + .0055 * np.cos(np.pi * (V - .5)) + .001, Y0 - .034 - .353 * U), (24, 5), (201, 25), RIB)
    # pie, en ejes del mundo: sección en arco a lo largo de z
    P = np.array(CB['pie']); X0 = .1392; zz = np.array([-.10, -.06, 0, .04, .08, .12, .15, .175, .200]); an = np.array([.046, .049, .050, .053, .061, .070, .066, .044, .002]); al = np.array([.118, .128, .134, .110, .089, .081, .069, .044, .003]); S0 = -.004
    from scipy.interpolate import PchipInterpolator as Pch
    fan, fal = Pch(zz, an), Pch(zz, al); G2 = 226.0
    def pie(c, f, h):
        """Columna → vuelta de la suela de fuera a la de dentro; fila → del tobillo a la punta."""
        t = np.clip((c - 660) / G2, -1.02, 1.02) * np.pi / 2; z = .012 + (f - 20) * (.186 / 620); w, a = fan(z), fal(z); k = .66; sx, cx_ = np.sign(np.sin(t)) * np.abs(np.sin(t))**k, np.abs(np.cos(t))**k
        n = h * .00042 * suave(.198, .183, z); return np.stack([X0 + (w + n) * sx - .004 * suave(.05, .20, z), -(z + n * .25), S0 + (a - S0 + n) * cx_], -1)
    T.mapas['e'] = pie; T.anadir('escarpe', lambda p: T.lamina('e', M['e'], D['e'].h, T.uv('e'), p, canto=8), 4200); T.piezas[-1]['grupo'] = '_pie'
    def talon(c, f, h):
        t = np.pi + (c - 660) / 236 * 2.35; y = S0 + (300 - f) * .00047; rr = .050 + .010 * suave(.05, 0, y) + h * .00042; return np.stack([X0 + rr * np.sin(t) * 1.02, -(-.022 + rr * 1.22 * np.cos(t)), y], -1)
    T.mapas['t'] = talon; T.anadir('talon', lambda p: T.lamina('t', M['t'], D['t'].h, T.uv('t'), p, canto=7), 1500); T.piezas[-1]['grupo'] = '_pie'
    def suela(U, V):
        z = -.082 + .281 * U; w = np.where(z < 0, .055 * np.sqrt(np.clip(1 - (np.minimum(z, 0) / -.084)**2, 0, 1)), fan(np.maximum(z, 0)) + .005); return np.stack([X0 + (2 * V - 1) * w - .004 * suave(.05, .20, z), -z, S0 - .004 * np.sin(np.pi * V)**.3], -1)
    T.anadir_tira('suela', suela, (25, 5), (101, 21), SUE); T.piezas[-1]['grupo'] = '_pie'
    T.anadir_tira('cota', lambda U, V: polar(360 * U, .043 + .015 * V, .150 - .072 * V, (X0, -.016)), (29, 4), (161, 41), MAL); T.piezas[-1]['grupo'] = '_pie'
    # las piezas del pie ya están en su sitio; la greba se dibujó en ejes de la espinilla
    A = reposo([.9992, .04, 0], [-.04, .9984, .04], [.0016, -.04, .9992], [.117, .6031, 0]); K = reposo([.9992, .04, 0], [-.04, .9992, 0], [0, 0, 1], [.1378, .0817, -.0209])
    for p in T.piezas:
        if p.get('grupo') != '_pie':
            for k in ('lo', 'hi'): q = p[k]; p[k] = (q[0] @ A[:3, :3].T + A[:3, 3], q[1], q[2])
    a, b = malla_cuerpo(pi, -.52, .1); T.montar('Bota_Leon', igual, distancia_ao=.04, cuerpo=(a @ A[:3, :3].T + A[:3, 3], b), px=u); T.pintar(tinta=(.02, .22))
    T.exportar({**par('Shin', A, '', np.linalg.inv(A)), **par('Ankle', K, '_pie', np.linalg.inv(K))}, REF)

elif CUAL == 'corona':
    T.unidad = u = .000295; cab, C0 = cuerpo('cabeza'), CB['cabeza']['centro']; Y0 = 1.922 + 386 * u; W = 545.0
    for i, v in enumerate('fb'): T.colocar(v, 8, 8 + 760 * i, 1.84, (0, 0, 1100, 420))
    def r(th, y): return cab(th, 1.925) + .0075 + .10 * np.clip(y - 1.95, 0, 1)
    baja = lambda th: -.010 * (1 - np.cos(rad(th))) / 2
    T.mapas['f'] = lambda c, f, h: polar((c - 550) / W * 90, r((c - 550) / W * 90, Y0 - f * u) + h * u, Y0 - f * u + baja((c - 550) / W * 90), C0)
    T.mapas['b'] = lambda c, f, h: polar(180 + (c - 550) / W * 90, r(180 + (c - 550) / W * 90, Y0 - f * u) + h * u, Y0 - f * u + baja(180 + (c - 550) / W * 90), C0)
    INT = r4(8, 1540, 2000, 480); liso(INT, ORO * .8, oro=1)
    for v in 'fb': T.anadir('aro_' + v, lambda p, v=v: T.lamina(v, M[v], D[v].h, T.uv(v), p, canto=9), 3000)
    for v in 'fb': T.anadir('dentro_' + v, lambda p, v=v: T.lamina(v, M[v], D[v].h * 0 - 8, lambda c, f, i='fb'.index(v): ((INT[0] + 4 + c / 1100 * (INT[2] - 8)) / T.TAM, 1 - (INT[1] + 4 + (f / 420 + i) / 2 * (INT[3] - 8)) / T.TAM), p, True), 700)
    T.montar('Corona_Leon', igual, distancia_ao=.025, cuerpo=malla_cuerpo(cab, 1.89, 1.99, C0), px=u); T.pintar(tinta=(.02, .22))
    A = reposo([.9, 0, 0], [0, .9, 0], [0, 0, .9], [0, 1.7749, .023]); T.exportar({'Head': (A, False, '', np.linalg.inv(A))})

elif CUAL == 'escudo':                             # ------------------------------ ejes del asa: y arriba, z hacia fuera
    T.unidad = u = .00083; f = lambda c, q, h, s: np.stack([(c - 310) * u, -(.128 - ((c - 310) * u)**2 / .62 - ((q - 400) * u)**2 / 3.2 + s + h * u * .6), (400 - q) * u], -1)
    T.colocar('f', 8, 8, 2.30, (24, 18, 596, 842)); T.colocar('b', 1340, 8, 1.15, (24, 18, 596, 842)); COR, ORB = r4(1340, 980, 660, 260), r4(1340, 1260, 660, 120); liso(COR, CUERO * .6, cuero=1); liso(ORB, ORO, oro=1)
    T.mapas['f'] = lambda c, q, h: f(c, q, h, 0); T.mapas['b'] = lambda c, q, h: f(c, q, -h * .6, -.019)
    T.anadir('cara', lambda p: T.lamina('f', M['f'], D['f'].h, T.uv('f'), p, canto=52), 9000); T.anadir('dorso', lambda p: T.lamina('b', M['b'], D['b'].h, T.uv('b'), p), 1500)
    T.anadir_tira('asa', cordon([(0, .052, z) for z in (-.0851, -.085, -.04, 0, .04, .085, .0851)], (0, .016, .016, .016, .016, .016, 0)), (7, 13), (41, 49), COR)
    for s in (1, -1): T.anadir_tira(f'soporte{s}', cordon([(0, .058, s * .078), (0, .02, s * .080), (0, -.04, s * .086), (0, -.108, s * .092)], .0085), (9, 9), (41, 33), ORB)
    T.montar('Escudo_Leon', igual, distancia_ao=.07, px=u); T.pintar(tinta=(.02, .22)); T.exportar(en_mano('escudo', 'Mano_Escudo'))

elif CUAL == 'espada':                             # ------------------------------ ejes del mango: y hacia la punta
    T.unidad = u = .0005; T.colocar('h', 8, 8, 1.29, (4, 0, 116, 1560)); T.colocar('g', 170, 8, 1.92, (76, 80, 1044, 470)); e = .00026; Yh = .105 + 1540 * u * .98
    T.mapas['h'] = lambda c, f, h: np.stack([(c - 60) * u * 1.02, -h * u, Yh - f * u * .98], -1); T.mapas['g'] = lambda c, f, h: np.stack([(c - 560) * e, -(.0045 + h * e), .100 - (f - 340) * e], -1)
    CUE, PLA = r4(170, 800, 900, 560), r4(170, 1400, 900, 120); liso(CUE, CUERO * .8, cuero=1); x, y, w, hh = CUE; F, C = np.mgrid[0:hh, 0:w]; b = ((F / hh * 9 + C / w) % 1); T.ALTURA[y:y + hh, x:x + w] = 5 * np.sin(np.pi * b)**.5; T.COLOR[y:y + hh, x:x + w] *= (.45 + .55 * np.sin(np.pi * b)**.5)[..., None]; liso(PLA, ORO, oro=1)
    dos = lambda: T.piezas[-1].__setitem__('doble', 1)
    T.anadir('hoja', lambda p: T.lamina('h', M['h'], D['h'].h, T.uv('h'), p), 2600); dos(); T.anadir('guarda', lambda p: T.lamina('g', M['g'], D['g'].h, T.uv('g'), p, canto=26), 4200); dos()
    T.V['q'] = T.V['g']; T.EJE['q'] = 0; T.colocar('q', 1200, 800, 2.6, (446, 1106, 674, 1334)); T.mapas['q'] = lambda c, f, h: np.stack([(c - 560) * e, -(h * e * .95 - .0016), -.108 - (f - 1220) * e], -1); T.anadir('pomo', lambda p: T.lamina('q', M['pomo'], D['g'].h, T.uv('q'), p, canto=6), 900); dos()
    T.anadir_tira('mango', cordon([(0, 0, z) for z in np.linspace(.082, -.088, 13)], .0155), (13, 15), (161, 65), CUE)
    for i, z in enumerate((.080, -.084)): T.anadir_tira(f'virola{i}', cordon([(0, 0, z + d) for d in (-.006, 0, .006)], .0185), (3, 15), (21, 49), PLA)
    T.montar('Espada_Leon', igual, distancia_ao=.03, px=u); T.pintar(tinta=(.02, .22)); T.exportar(en_mano('espada', 'Mano_Espada'))
