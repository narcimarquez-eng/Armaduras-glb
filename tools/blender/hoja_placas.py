"""De una hoja de dibujos (color, normales, profundidad) a una pieza de armadura por placas.

Lo comparten crear_hombrera_leon.py y crear_peto_leon.py. Unidades de trabajo: píxeles de la hoja, con
x a la derecha de quien mira el frente, y hacia atrás y z hacia arriba. `deformar` pasa al final a metros.
"""
import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import bpy
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator, cg

from aligera import reducir

INK = 5                                            # grosor de la línea de tinta que rodea cada placa
TINTA = np.array([.10, .07, .05])


def suave(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rellenar(h, m):
    """Extiende los valores de la máscara m al resto (vecino más cercano)."""
    i = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
    return h[i[0], i[1]]


def escalar(M, w, h):
    f = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((w, h), Image.LANCZOS))
    return f(M) if M.ndim == 2 else np.stack([f(M[..., i]) for i in range(M.shape[2])], -1)


def rampa(t, paradas):
    return np.stack([np.interp(t, [q[0] for q in paradas], [int(q[1][i:i + 2], 16) / 255 for q in paradas]) for i in (1, 3, 5)], -1)


def mayor(m):
    lab, n = ndi.label(m)
    return lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))) if n else m


def integrar(V, K=2.0, salto=14):
    """Altura (px, hacia quien mira) cuyo gradiente es el de las normales; en los saltos entre capas manda la profundidad."""
    m, n, d = V['al'], V['nor'], V['pro']
    nz = np.maximum(n[..., 2], 0.22)
    p, q = np.clip(-n[..., 0] / nz, -3, 3), np.clip(n[..., 1] / nz, -3, 3)
    N = int(m.sum()); idx = -np.ones(m.shape, int); idx[m] = np.arange(N)
    I, J, W, D, k = [], [], [], [], 0
    for ax, g in ((1, p), (0, q)):
        c0, c1 = ((slice(None), slice(None, -1)), (slice(None), slice(1, None))) if ax == 1 else ((slice(None, -1),), (slice(1, None),))
        a = m[c0] & m[c1]; dd = np.diff(d, axis=ax)[a]; s = np.abs(dd) > salto
        w = np.where(s, 0.02, 1.0); gg = np.where(s, K * dd, 0.5 * (g[c0] + g[c1])[a])
        r = np.arange(k, k + len(w)); k += len(w)
        I += [r, r]; J += [idx[c0][a], idx[c1][a]]; W += [-w, w]; D.append(w * gg)
    A = sp.csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(k, N))
    h0 = K * d[m]; h0 -= h0.mean()
    M = A.T @ A + 1e-5 * sp.eye(N); Di = 1 / M.diagonal()
    x, _ = cg(M, A.T @ np.concatenate(D) + 1e-5 * h0, x0=h0, rtol=1e-5, maxiter=1500, M=LinearOperator(M.shape, lambda v: Di * v))
    h = np.zeros(m.shape); h[m] = x
    return h


def leer_vista(carpeta, v):
    """Capas de una vista de la hoja: color, contorno, normales, profundidad y qué es oro, gema o cuero."""
    ab = lambda n: np.asarray(Image.open(os.path.join(carpeta, f'{v}_{n}.png'))).astype(np.float64)
    c = ab('color'); a = ndi.binary_opening(c[..., 3] > 128, iterations=2); R, G, B = c[..., 0], c[..., 1], c[..., 2]
    oro = a & (R > 120) & (R - B > 45)
    return dict(col=c[..., :3] / 255, al=a, nor=ab('normales') / 127.5 - 1, pro=ndi.median_filter(ab('profundidad'), 5), oro=oro,
                gema=a & (B > R + 50) & (B > 150), cuero=ndi.binary_opening(a & ~oro & (R > B + 22) & (R > 58) & (R < 165) & (G < 0.75 * R)))


def volumen(V):
    """Altura de la vista; guarda el resultado en la carpeta temporal para no repetir la cuenta."""
    if 'h' in V: return V['h']
    h = hashlib.sha1(b'v1' + V['nor'].tobytes() + V['pro'].tobytes() + V['al'].tobytes()).hexdigest()[:20]
    r = os.path.join(tempfile.gettempdir(), f'hoja_placas_{h}.npy')
    if os.path.exists(r): return np.load(r)
    z = integrar(V); np.save(r, z); return z


def cargar_cuerpo(ruta):
    """Radio del torso del maniquí: devuelve (referencia, función radio(ángulo en grados, altura))."""
    ref = json.load(open(ruta, encoding='utf-8')); TH, Y, R = np.array(ref['theta'], float), np.array(ref['y']), np.array(ref['r'])

    def radio(th, y):
        i = (np.asarray(th, float) - TH[0]) / (TH[1] - TH[0]); j = (np.asarray(y, float) - Y[0]) / (Y[1] - Y[0])
        return ndi.map_coordinates(R, np.broadcast_arrays(j, i), order=1, mode='nearest')
    return ref, radio


MIRA = {'f': (0, -1, 0), 'b': (0, 1, 0), 'l': (1, 0, 0), 't': (0, 0, 1)}


class Taller:
    def __init__(s, carpeta, vistas, suelo, salida, rapido=False):
        """vistas: {'f': ('frente' o lámina de dibujo.py, columna del eje), ...}; suelo: fila de z = 0."""
        s.padres, s.nombres = {}, {}               # nombres: {grupo: nombre de su malla} cuando no vale el de la pieza
        s.puentes = False                          # True: cada dibujo es una sola chapa y los escalones del relieve se cierran
        s.t0 = time.time(); s.salida = salida; s.rapido = rapido; s.suelo = suelo
        s.TAM = 1024 if rapido else 2048; s.ESC = s.TAM / 2048
        s.PASO_HI, s.PASO_LO = (2, 3) if rapido else (1, 2)
        s.V, s.EJE, s.piezas, s.rect_v = {}, {}, [], {}
        s.mapas, s.unidad = {}, 1.0                   # {vista: f(col, fila, fondo) → metros} para piezas enrolladas; metros por píxel
        for k, (v, eje) in vistas.items():
            s.EJE[k] = eje; s.V[k] = leer_vista(carpeta, v) if isinstance(v, str) else v
        s.AL, s.AN = s.V[k]['al'].shape; s.FIL, s.COL = np.mgrid[0:s.AL, 0:s.AN]
        s._volumen()
        T = s.TAM
        s.COLOR = np.zeros((T, T, 3)); s.ALTURA = np.zeros((T, T)); s.ORO = np.zeros((T, T)); s.GEMA = np.zeros((T, T)); s.CUERO = np.zeros((T, T)); s.MALLA = np.zeros((T, T)); s.TELA = np.zeros((T, T)); s.PLATA = np.zeros((T, T)); s.BOCA = np.zeros((T, T))
        s.rng = np.random.default_rng(3)
        s.aviso('volumen integrado de las normales')

    def aviso(s, t):
        print(f'[{time.time()-s.t0:5.1f}s] {t}', flush=True)

    def _volumen(s):
        with ThreadPoolExecutor(4) as ex:
            for V, h in zip(s.V.values(), ex.map(volumen, list(s.V.values()))): V['h'] = h

    # ------------------------------------------------------------------ capas
    def oro_en(s, k, caja, tol=4):
        """Región de oro cuya caja (x0, x1, y0, y1 en el recorte) es la indicada."""
        lab, _ = ndi.label(s.V[k]['oro'])
        for i, q in enumerate(ndi.find_objects(lab)):
            if max(abs(q[1].start - caja[0]), abs(q[1].stop - caja[1]), abs(q[0].start - caja[2]), abs(q[0].stop - caja[3])) <= tol: return lab == i + 1
        raise RuntimeError(f'no encuentro la placa {caja} en la vista {k}')

    def borde_inferior(s, m):
        """Última fila de la placa en cada columna (con su línea de tinta)."""
        e = np.where(m.any(0), s.AL - 1 - np.argmax(m[::-1], 0), -1).astype(float); ok = e >= 0
        return np.interp(np.arange(s.AN), np.nonzero(ok)[0], e[ok]) + INK

    def capas(s, k, cajas):
        """Reparte la vista en placas de arriba abajo; cada una acaba en su ribete de oro."""
        al, F, C = s.V[k]['al'], s.FIL, s.COL; L, prev = {}, None
        for nom, caja in cajas:
            g = s.oro_en(k, caja); e = s.borde_inferior(g); m = al & (F <= e[None])
            if prev is not None:
                cols = np.nonzero(g.any(0))[0]
                iz = np.where(g.any(1), np.argmax(g, 1), s.AN); de = np.where(g.any(1), s.AN - 1 - np.argmax(g[:, ::-1], 1), -1)
                fs = np.nonzero(g.any(1) & (de - iz > 0.55 * (cols[-1] - cols[0])))[0]
                izq, der = (np.interp(np.arange(s.AL), fs, ndi.median_filter(q[fs], 5)) for q in (iz, de))
                m &= (F > prev[None]) & (C >= izq[:, None] - INK) & (C <= der[:, None] + INK) & (C >= cols[0] - INK) & (C <= cols[-1] + INK)
            L[nom] = m; prev = np.maximum(e, prev) if prev is not None else e
        return L

    def ver_capas(s, k, C, ruta):
        im = s.V[k]['col'] * 0.45; T = [[1, .2, .2], [.2, 1, .2], [.3, .3, 1], [1, 1, .2], [.2, 1, 1], [1, .2, 1], [1, .6, .2]]
        for i, m in enumerate(C.values()): im[m] += 0.55 * np.array(T[i % 7])
        Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(ruta)

    # ------------------------------------------------------------------ atlas
    def pegar(s, x, y, col, oro=None, gema=None, cuero=None, malla=None, tela=None, plata=None):
        h, w = col.shape[:2]; q = (slice(y, y + h), slice(x, x + w)); s.COLOR[q] = np.clip(col, 0, 1)
        for A, M in ((s.ORO, oro), (s.GEMA, gema), (s.CUERO, cuero), (s.MALLA, malla), (s.TELA, tela), (s.PLATA, plata)):
            if M is not None: A[q] = np.clip(M, 0, 1)

    def colocar(s, k, x, y, e, caja=None):
        """Pone la vista k (o el trozo c0, f0, c1, f1) en el atlas a escala e (texeles por píxel, a 2048)."""
        c0, f0, c1, f1 = caja or (0, 0, s.AN, s.AL); V = s.V[k]; e *= s.ESC; x, y = int(x * s.ESC), int(y * s.ESC); w, h = int((c1 - c0) * e), int((f1 - f0) * e)
        dentro = ndi.binary_erosion(V['al'], iterations=V.get('borde', 7))       # sin la línea de tinta del contorno: el canto es metal
        r = lambda M: escalar(rellenar(M * 1.0, dentro)[f0:f1, c0:c1], w, h)
        s.pegar(x, y, np.stack([r(V['col'][..., i]) for i in range(3)], -1), r(V['oro']), escalar(V['gema'][f0:f1, c0:c1] * 1.0, w, h), r(V['cuero']), *(r(V[c]) if c in V else None for c in ('malla', 'tela', 'plata')))
        s.rect_v[k] = (x, y, e, c0, f0)

    def uv(s, k):
        x, y, e, c0, f0 = s.rect_v[k]
        return lambda c, f: ((x + (c - c0 + .5) * e) / s.TAM, 1 - (y + (f - f0 + .5) * e) / s.TAM)

    def rect(s, R):
        return lambda u, v: ((R[0] + 3 + u * (R[2] - 6)) / s.TAM, 1 - (R[1] + 3 + v * (R[3] - 6)) / s.TAM)

    def acero(s, w, h, base):
        g = sum(np.asarray(Image.fromarray(s.rng.random((max(2, h // k), max(2, w // (k * 3)))).astype(np.float32)).resize((w, h), Image.BICUBIC)) * a for k, a in ((40, .6), (9, .25), (3, .15)))
        return base[None, None] * (0.86 + 0.28 * g)[..., None]

    def dibujar_malla(s, R, nx, ny):
        """Cota de malla: anillas entrelazadas."""
        x, y, w, h = R; yy, xx = np.mgrid[0:h, 0:w]; U, V = xx / w * nx, yy / h * ny; alt = np.zeros((h, w))
        for par in (0, 1):
            a, b = U + 0.5 * par, V - 0.5 * par; fa, fb = a - np.floor(a) - .5, b - np.floor(b) - .5
            aro = np.clip(1 - np.abs(np.hypot(fa, fb) - .40) / .15, 0, 1); alt = np.maximum(alt, np.sqrt(aro) * (0.75 + 0.25 * np.sin(fa * 5 * (1 if par else -1))))
        s.pegar(x, y, (0.05 + 0.50 * alt**1.3)[..., None] * np.array([.92, .96, 1.0]), malla=np.ones((h, w))); s.ALTURA[y:y + h, x:x + w] = alt * 3.0

    def relieve_oro(s, R, alto=3.2):
        x, y, w, h = R; s.ALTURA[y:y + h, x:x + w] = ndi.gaussian_filter(s.ORO[y:y + h, x:x + w], 1.5) * alto

    # ------------------------------------------------------------------ superficies
    def a3d(s, k, c, f, Y):
        """Punto de la vista k (columna, fila, fondo) en el espacio."""
        if k in s.mapas: return s.mapas[k](c, f, Y)
        if k == 'f': return np.stack([c - s.EJE[k], Y, s.suelo - f], -1)
        if k == 'b': return np.stack([s.EJE[k] - c, Y, s.suelo - f], -1)
        if k == 'l': return np.stack([Y, c - s.EJE[k], s.suelo - f], -1)          # lateral con el frente a la izquierda
        ec, ef, ex, ey = s.EJE[k]; return np.stack([(c - ec) * ex, (ef - f) * ey, Y], -1)      # cenital con el frente abajo

    def sin_puas(s, y, m, atras=1, tope=7):
        """En los cantos la tinta hace caer la superficie en picado: se limita respecto a su entorno. atras = signo de alejarse."""
        w = ndi.gaussian_filter(m * 1.0, 6); g = ndi.gaussian_filter(np.where(m, y, 0), 6) / np.maximum(w, 1e-4)
        z = np.minimum(y, g + tope) if atras > 0 else np.maximum(y, g - tope)
        return rellenar(np.where(ndi.distance_transform_edt(m) < 9, z, y), m)

    def lamina(s, k, m, y, uv, paso, voltear=False, recorta=None, canto=0, espejo=False):
        """Malla de la máscara m (rejilla de `paso` px con el contorno ajustado) sobre el fondo y(fila, col). canto = grosor visible; negativo: el fondo es plano, a esa altura (placas de dos caras, que se juntan ahí)."""
        AL, AN = s.AL, s.AN
        sd = ndi.gaussian_filter(ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m), 0.9)
        f, c = np.mgrid[0:AL:paso, 0:AN:paso].astype(float); mc = lambda A, f, c: ndi.map_coordinates(A, [f, c], order=1)
        d = mc(sd, f, c); gf, gc = np.gradient(sd); dentro = d > 0
        celda = dentro[:-1, :-1] | dentro[1:, :-1] | dentro[:-1, 1:] | dentro[1:, 1:]
        celda &= mc(sd, f[:-1, :-1] + paso / 2, c[:-1, :-1] + paso / 2) > -0.15 * paso
        for _ in range(2):                         # los vértices de fuera se llevan al contorno
            g1, g2 = mc(gf, f, c), mc(gc, f, c); d = mc(sd, f, c); q = np.maximum(g1**2 + g2**2, 0.15)
            mv = np.where(d < 0.4, np.clip(0.4 - d, 0, 1.6 * paso), 0); f, c = f + mv * g1 / q, c + mv * g2 / q
        if recorta is not None: celda &= ~recorta[np.clip(f[:-1, :-1].astype(int), 0, AL - 1), np.clip(c[:-1, :-1].astype(int), 0, AN - 1)]
        Y = mc(y, f, c); esq = np.stack([Y[:-1, :-1], Y[1:, :-1], Y[1:, 1:], Y[:-1, 1:]])
        celda &= (np.ptp(esq, axis=0) < 9 + 6 * paso) | s.puentes      # donde una capa salta sobre otra no se tiende un puente
        i = np.arange(Y.size).reshape(Y.shape); q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1)[celda]
        P = s.a3d(k, c, f, Y).reshape(-1, 3); U = np.stack(uv(c, f), -1).reshape(-1, 2)
        us = np.unique(q); inv = np.zeros(Y.size, int); inv[us] = np.arange(len(us)); P, q, U = P[us], inv[q], U[us]
        mira = np.array(MIRA.get(k, MIRA['f']), float) * (-1 if voltear else 1)
        n = np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]]).sum(0)
        cara = n @ mira
        if k in s.mapas and k not in MIRA:         # vista enrollada: hacia fuera es hacia donde crece el relieve
            V_ = s._normales(P, q); fuera = (s.a3d(k, c, f, Y + 1).reshape(-1, 3) - s.a3d(k, c, f, Y).reshape(-1, 3))[us]; cara = (V_ * fuera).sum() * (-1 if voltear else 1)
        if cara < 0: q = q[:, ::-1]
        if canto:                                  # pared hacia dentro en todo el contorno
            e = np.concatenate([q[:, [a, (a + 1) % 4]] for a in range(4)]); cl = {tuple(x) for x in e.tolist()}
            b = np.array([x for x in cl if (x[1], x[0]) not in cl]); vs = np.unique(b); nu = np.full(len(P), -1); nu[vs] = len(P) + np.arange(len(vs))
            dentro_ = s._normales(P, q)[vs] if k in s.mapas else mira
            fondo = P[vs] - dentro_ * canto * s.unidad
            if s.puentes:                          # recto hacia el fondo y con el filo de atrás liso, sin copiar los dientes del relieve
                w_ = ndi.gaussian_filter(m.astype(float), 12); lisa = ndi.gaussian_filter(np.where(m, y, 0), 12) / np.maximum(w_, 1e-3)
                fondo = s.a3d(k, c, f, mc(np.where(w_ > .05, lisa, y), f, c) - canto).reshape(-1, 3)[us][vs]
            if canto < 0: fondo = s.a3d(k, c, f, np.full_like(Y, canto)).reshape(-1, 3)[us][vs]
            P = np.concatenate([P, fondo]); U = np.concatenate([U, U[vs]])
            q = np.concatenate([q, np.stack([b[:, 1], b[:, 0], nu[b[:, 0]], nu[b[:, 1]]], -1)])
        if espejo: P = P * np.array([-1, 1, 1]); q = q[:, ::-1]
        return P, q, U

    def con_solape(s, m, h, alto=26, meter=0.30):
        """Alarga la placa hacia arriba para que se meta bajo la de encima. h: altura hacia quien mira."""
        cols = m.any(0); top = np.where(cols, np.argmax(m, 0), 0); d = np.clip(top[None] - s.FIL, 0, None)
        ext = m | (cols[None] & (d > 0) & (d <= alto)); base = rellenar(h, ndi.binary_erosion(m, iterations=2))
        fila = np.clip(np.maximum(s.FIL, top[None] + 7), 0, s.AL - 1).astype(int)
        return ext, base[fila, s.COL] - meter * np.where(cols[None], np.clip(top[None] + 7 - s.FIL, 0, None), 0), fila

    def uv_solape(s, k, fila):
        b = s.uv(k); return lambda c, f: b(c, np.maximum(f, ndi.map_coordinates(fila.astype(float), [f, c], order=1)))

    def tira(s, f, nu, nv, R):
        """Superficie paramétrica f(u, v) con dibujo en el rectángulo R del atlas."""
        U, V = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv)); P = f(U, V).reshape(-1, 3); i = np.arange(nu * nv).reshape(nv, nu)
        q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        return P, q, np.stack(s.rect(R)(U, V), -1).reshape(-1, 2)

    def anadir(s, nombre, hacer, tris):
        lo = hacer(s.PASO_LO)
        if tris:                                   # las caras sin área (telas que acaban en un punto) estropean la simplificación
            P, Q, U = lo; ar = np.linalg.norm(np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]), axis=1); Q = Q[ar > 1e-10]; us = np.unique(Q); inv = np.zeros(len(P), int); inv[us] = np.arange(len(us)); lo = (P[us], inv[Q], U[us])
        s.piezas.append(dict(nombre=nombre, lo=lo, hi=hacer(s.PASO_HI), tris=tris))

    def anadir_tira(s, nombre, f, lo, hi, R):
        s.anadir(nombre, lambda p: s.tira(f, *(lo if p == s.PASO_LO else hi), R), 0); s.piezas[-1]['R'] = tuple(R)

    # ------------------------------------------------------------------ Blender: mallas y horneado
    FUNDIR = False                                 # True: las tiras que comparten material se hornean juntas (docenas de velas, plumas o flores)

    def _fundir(s):
        juntas, fuera = {}, []; s.comunes = []
        for p in s.piezas:
            k = (p.get('grupo', ''), p['R']) if 'R' in p and not p['tris'] and 'doble' not in p else None
            if k is None or k not in juntas: fuera.append(p); juntas[k] = p; p['_l'] = [p]
            else: juntas[k]['_l'].append(p)
        for p in fuera:
            l = p.pop('_l')
            if len(l) > 1:                         # comparten dibujo: hornearlas las pisaría unas a otras; su relieve sale de la altura (metros por texel en cada sentido)
                e = []
                for q in l: (P, Q, U) = q['lo']; d = [np.linalg.norm(P[Q[:, a]] - P[Q[:, b]], axis=1).mean() / max(np.abs(U[Q[:, a]] - U[Q[:, b]]).max(1).mean() * s.TAM, 1e-6) for a, b in ((0, 1), (1, 2))]; e.append(d if np.ptp(U[Q[0, [0, 1]], 0]) > np.ptp(U[Q[0, [1, 2]], 0]) else d[::-1])
                p['comun'] = True; s.comunes.append((p['R'], *np.median(e, 0)))
                for c in ('lo', 'hi'): b = np.cumsum([0] + [len(q[c][0]) for q in l]); p[c] = (np.concatenate([q[c][0] for q in l]), np.concatenate([q[c][1] + n for q, n in zip(l, b)]), np.concatenate([q[c][2] for q in l]))
        s.piezas = fuera

    antes = staticmethod(lambda: None)             # lo último que se añade antes de montar (cristales, plumas... de cada tema)

    def montar(s, nombre, deformar, muestras=(16, 40), distancia_ao=0.07, cuerpo=None, px=0.00055, espejo=False):
        """espejo: `deformar` cambia de mano (hay que dar la vuelta a las caras)."""
        if espejo:
            for p in s.piezas:
                for k in ('lo', 'hi'): p[k] = (p[k][0], p[k][1][:, ::-1], p[k][2])
        s.deformar = deformar; s.nombre = nombre; s.antes()
        if s.FUNDIR: s._fundir()
        bpy.ops.wm.read_factory_settings(use_empty=True); esc = bpy.context.scene; esc.render.engine = 'CYCLES'; esc.cycles.device = 'CPU'
        s.mat = bpy.data.materials.new(nombre); s.mat.use_nodes = True; nt = s.mat.node_tree; nodo = nt.nodes.new('ShaderNodeTexImage'); otro = bpy.data.materials.new('detalle')
        gordas = [p for p in s.piezas if p['tris'] and len(p['lo'][1]) * 2 > p['tris']]; ligeras = dict(zip(map(id, gordas), reducir([(deformar(p['lo'][0]), *p['lo'][1:], p['tris']) for p in gordas]))) if gordas else {}
        for p in s.piezas:
            if 'comun' not in p:
                P, Q, U = p['hi']; a = ndi.map_coordinates(s.ALTURA, [(1 - U[:, 1]) * s.TAM, U[:, 0] * s.TAM], order=1)
                if a.any(): P = P + s._normales(P, Q) * a[:, None] * s.unidad
                p['ohi'] = s.crear(p['nombre'] + '_hi', deformar(P), Q, U, otro)
            P, Q, U = p['lo']
            if id(p) in ligeras: p['olo'] = s.crear(p['nombre'], *ligeras[id(p)], s.mat); continue
            o = p['olo'] = s.crear(p['nombre'], deformar(P), Q, U, s.mat)
            s._solo(o); m = o.modifiers.new('d', 'DECIMATE' if p['tris'] else 'TRIANGULATE')
            if p['tris']: m.ratio = min(1, p['tris'] / (2 * len(Q))); m.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier='d')
        s.bajas = [p['olo'] for p in s.piezas]
        s.aviso(f"{len(s.piezas)} placas; malla ligera {sum(len(o.data.polygons) for o in s.bajas)} triángulos, detallada {sum(len(p['ohi'].data.polygons) for p in s.piezas if 'ohi' in p)} caras"); propias = [p for p in s.piezas if 'ohi' in p]
        IM = {}
        for n, c in (('tan', (.5, .5, 1, 1)), ('ao', (1, 1, 1, 1)), ('obj', (0, 0, 0, 1))):
            t_ = s.TAM // 2 if n == 'ao' else s.TAM; IM[n] = bpy.data.images.new(n, t_, t_, float_buffer=True, is_data=True); IM[n].generated_color = c      # la oclusión es suave: a media resolución

        def hornear(clave, tipo, **k):
            nodo.image = IM[clave]; nt.nodes.active = nodo; bpy.ops.object.bake(type=tipo, use_clear=False, margin=6, **k)
        for p in s.piezas: p['olo'].hide_render = True
        for p in propias: p['ohi'].hide_render = True
        esc.cycles.samples = 1 if s.rapido else 4
        for p in propias:
            lo, hi = p['olo'], p['ohi']; lo.hide_render = hi.hide_render = False; s._solo(lo); hi.select_set(True)
            k = dict(use_selected_to_active=True, cage_extrusion=8 * px, max_ray_distance=18 * px)
            hornear('tan', 'NORMAL', normal_space='TANGENT', **k); hornear('obj', 'NORMAL', normal_space='OBJECT', **k)
            lo.hide_render = hi.hide_render = True
        s.aviso('normales horneadas')
        for p in propias: bpy.data.objects.remove(p['ohi'])
        for p in s.piezas: p['olo'].hide_render = False
        if cuerpo is not None: oc = s.crear('cuerpo', *cuerpo, np.zeros((len(cuerpo[0]), 2)), otro)
        mundo = bpy.data.worlds.new('m'); esc.world = mundo; mundo.light_settings.distance = distancia_ao; esc.cycles.samples = muestras[0 if s.rapido else 1]
        if propias: s._solo(*[p['olo'] for p in propias]); hornear('ao', 'AO')
        if cuerpo is not None: bpy.data.objects.remove(oc)
        s.IM = IM; s.aviso('oclusión horneada')

    def crear(s, nombre, P, Q, U, m):
        me = bpy.data.meshes.new(nombre); n, nv = Q.shape
        me.vertices.add(len(P)); me.vertices.foreach_set('co', P.astype(np.float32).ravel())
        me.loops.add(n * nv); me.loops.foreach_set('vertex_index', Q.astype(np.int32).ravel())
        me.polygons.add(n); me.polygons.foreach_set('loop_start', np.arange(0, n * nv, nv, dtype=np.int32)); me.update(calc_edges=True)
        me.uv_layers.new(name='UVMap').data.foreach_set('uv', U[Q.ravel()].astype(np.float32).ravel())
        me.polygons.foreach_set('use_smooth', [True] * n); me.materials.append(m); me.update()
        o = bpy.data.objects.new(nombre, me); bpy.context.scene.collection.objects.link(o); return o

    @staticmethod
    def _normales(P, Q):
        n = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]); N = np.zeros_like(P)
        for i in range(4): np.add.at(N, Q[:, i], n)
        return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

    @staticmethod
    def _solo(*os_):
        bpy.ops.object.select_all(action='DESELECT')
        for o in os_: o.select_set(True)
        bpy.context.view_layer.objects.active = os_[0]

    comunes = ()

    def _leer(s, k):
        t = s.IM[k].size[0]; a = np.empty(t * t * 4, np.float32); s.IM[k].pixels.foreach_get(a); a = a.reshape(t, t, 4)[::-1, :, :3].astype(float)
        if t < s.TAM: a = np.repeat(escalar(a[..., 0], s.TAM, s.TAM)[..., None], 3, 2)
        for (x, y, w, h), eu, ev in s.comunes:
            q = (slice(y, y + h), slice(x, x + w)); H = ndi.gaussian_filter(s.ALTURA[q], .7) * s.unidad; n = np.stack([-np.gradient(H, axis=1) / max(eu, 1e-7), np.gradient(H, axis=0) / max(ev, 1e-7), np.ones(H.shape)], -1); n[..., :2] = np.clip(n[..., :2], -1.6, 1.6); n /= np.linalg.norm(n, axis=-1, keepdims=True)
            if k == 'tan': a[q] = n * .5 + .5
            elif k == 'ao': a[q] = np.clip(.80 + .35 * (H - ndi.gaussian_filter(H, 9 * s.ESC)) / max(H.max(), 1e-7), .4, 1)[..., None]
            else: a[q] = np.stack([np.zeros(H.shape), -np.clip(.80 + .5 * n[..., 1], .2, 1), .35 + .5 * n[..., 0]], -1) * .5 + .5
        return a

    # ------------------------------------------------------------------ pintura: el dibujo con luz, sombra y brillo de metal
    METAL = 0.55                                   # cuánto de metal tiene la chapa que no es oro (el esmalte, casi nada)
    ORO_R = [(0, '#2b1508'), (.3, '#66400f'), (.58, '#ae7d25'), (.8, '#dfb550'), (.94, '#ffe59a'), (1, '#fff7d6')]
    ACERO_R = [(0, '#0b0d13'), (.35, '#151a22'), (.62, '#262e3a'), (.84, '#434f5e'), (1, '#76848f')]
    PLATA_R = [(0, '#1b2029'), (.35, '#3b4552'), (.62, '#71808f'), (.84, '#b3c1cc'), (1, '#f2f7fa')]
    CUERO_R = [(0, '#120805'), (.35, '#341a10'), (.65, '#643420'), (.88, '#99593a'), (1, '#cf9a74')]
    TINTE = False                                  # el cuero conserva el color del dibujo (ropa de hoy) en vez de la gama de marrones
    BRASA = False                                  # la gema arde: su brillo es el del dibujo, no el de la luz que recibe
    GEMA_R = [(0, '#0a3a66'), (.5, '#1d8fd6'), (.85, '#7fd8ff'), (1, '#f0fdff')]

    def pintar(s, tinta=(0.02, 0.27)):
        AO = np.clip(s._leer('ao')[..., 0], 0, 1); N = s._leer('obj') * 2 - 1; N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
        lum = s.COLOR.mean(-1); bl = lambda M: np.clip(ndi.gaussian_filter(M, 0.8 * s.ESC), 0, 1)[..., None]
        te, pl = bl(s.TELA), bl(s.PLATA); g, cu, ma, ge = bl(s.ORO), bl(s.CUERO), bl(s.MALLA), np.clip(s.GEMA, 0, 1)[..., None]; cu = cu * (1 - g)
        L = suave(-0.35, 1.0, 0.44 * N[..., 2] + 0.55 * np.maximum(np.abs(N[..., 1]), 0.8 * np.abs(N[..., 0])) + 0.10 * N[..., 0]) * (0.35 + 0.65 * suave(0.05, 0.9, AO))
        to, ta, tc = suave(0.10, 0.52, lum), suave(*tinta, lum), suave(0.08, 0.26, lum)
        C = rampa(L, s.ACERO_R) * (0.35 + 0.65 * ta)[..., None]
        C = C * (1 - pl) + rampa(L, s.PLATA_R) * (0.35 + 0.65 * ta)[..., None] * pl
        C = C * (1 - cu) + (s.COLOR * (.28 + 1.15 * L)[..., None] if s.TINTE else rampa(L, s.CUERO_R) * (0.30 + 0.70 * tc)[..., None]) * cu
        C = C * (1 - g) + rampa(L, s.ORO_R) * (0.30 + 0.70 * to)[..., None] * g
        C = C * (1 - ma) + s.COLOR * (0.45 + 0.9 * L)[..., None] * ma
        C = C * (1 - te) + s.COLOR * (0.35 + 1.0 * L)[..., None] * te
        C = C * (1 - ge) + rampa(np.clip(lum / .5, 0, 1) if s.BRASA else np.clip(L * 1.1, 0, 1), s.GEMA_R) * ge
        C = C * (1 - s.BOCA[..., None]) + np.array([.20, .035, .03]) * s.BOCA[..., None]
        br = cu[..., 0] if s.TINTE else 0; g, ge, cu = g[..., 0], ge[..., 0], np.maximum(cu, te)[..., 0]
        ORM = np.stack([0.35 + 0.65 * AO, np.clip(0.42 - 0.08 * g + 0.25 * (1 - np.where(g > .5, to, ta)) - .25 * ge + .28 * cu - .20 * br, .08, 1), np.clip(s.METAL + (0.70 - s.METAL) * g, 0, 1) * (1 - ge) * (1 - cu)], -1)
        s.tmp = tempfile.mkdtemp(prefix='hoja_'); s.rutas = {}
        for n, A, q, t in (('col', C, 90, s.TAM), ('nor', s._leer('tan'), 91, s.TAM), ('orm', ORM, 82, 1024), ('emi', C * s.GEMA[..., None] * 0.9, 80, 512)):
            im = Image.fromarray((np.clip(A, 0, 1) * 255 + .5).astype(np.uint8)); im = im.resize((t, t), Image.LANCZOS) if t < im.width else im
            s.rutas[n] = os.path.join(s.tmp, f'{s.nombre}_{n}.jpg'); im.save(s.rutas[n], quality=q, subsampling=0)
        s.aviso('texturas pintadas')

    def marcar_boca(s, k, zona):
        """Interior de la boca del león: oscuro y rojizo. zona = c0, f0, c1, f1."""
        c = s.V[k]['col']; x, y, e, c0, f0 = s.rect_v[k]
        m = (c.mean(-1) < .33) & (c[..., 0] - c[..., 2] > .10) & (s.COL > zona[0]) & (s.COL < zona[2]) & (s.FIL > zona[1]) & (s.FIL < zona[3])
        m = ndi.gaussian_filter(m * 1.0, 1)[f0:, c0:]; b = np.clip(escalar(m, int(m.shape[1] * e), int(m.shape[0] * e)), 0, 1)[:s.TAM - y, :s.TAM - x]; s.BOCA[y:y + b.shape[0], x:x + b.shape[1]] = b

    # ------------------------------------------------------------------ exportar
    def exportar(s, huesos=None, extra=None):
        """huesos: {nombre: (matriz 4x4 en ejes de Blender, espejo)}. Sin huesos, la pieza va suelta."""
        nt = s.mat.node_tree; nt.nodes.clear(); N = lambda t: nt.nodes.new('ShaderNode' + t); l = nt.links.new
        sal, bs = N('OutputMaterial'), N('BsdfPrincipled'); l(bs.outputs[0], sal.inputs[0]); tex = {}
        for k, r in s.rutas.items():
            n = N('TexImage'); n.image = bpy.data.images.load(r); n.image.colorspace_settings.name = 'sRGB' if k in ('col', 'emi') else 'Non-Color'; tex[k] = n
        sep, nm = N('SeparateColor'), N('NormalMap'); l(tex['col'].outputs[0], bs.inputs['Base Color']); l(tex['orm'].outputs[0], sep.inputs[0])
        l(sep.outputs[1], bs.inputs['Roughness']); l(sep.outputs[2], bs.inputs['Metallic']); l(tex['nor'].outputs[0], nm.inputs['Color']); l(nm.outputs[0], bs.inputs['Normal'])
        l(tex['emi'].outputs[0], bs.inputs['Emission Color']); bs.inputs['Emission Strength'].default_value = 1.0; s.mat.use_backface_culling = False
        for p in s.piezas:                         # placas de dos caras iguales (hoja de espada): la otra, ya pintada
            if 'doble' in p:
                q = p['olo'].copy(); q.data = p['olo'].data.copy(); col_ = bpy.context.scene.collection.objects; col_.link(q); eje = p['doble']
                for w in q.data.vertices: w.co[eje] = -w.co[eje]
                q.data.flip_normals(); s._solo(p['olo'], q); bpy.context.view_layer.objects.active = p['olo']; bpy.ops.object.join()
        # grupos: placas que van a huesos distintos (p. ej. brazal y dorso de la mano)
        listas = {}
        for p in s.piezas: listas.setdefault(p.get('grupo', ''), []).append(p['olo'])
        col = bpy.context.scene.collection.objects; juntas = {}; tris = 0
        for g, objetos in listas.items():
            s._solo(*objetos); bpy.ops.object.join(); o = bpy.context.view_layer.objects.active; o.name = o.data.name = s.nombres.get(g, s.nombre + g); tris += len(o.data.polygons); juntas[g] = o
        os.makedirs(os.path.dirname(s.salida), exist_ok=True)
        exp = lambda r: bpy.ops.export_scene.gltf(filepath=r, export_format='GLB', export_yup=True, export_image_format='JPEG', export_jpeg_quality=90, export_animations=False, export_extras=True)
        if huesos:
            from mathutils import Matrix
            raiz = bpy.data.objects.new('CreadorHumano_hombre', None); col.link(raiz); usadas = set()
            for h, v in huesos.items():            # v = (matriz de reposo, espejo[, grupo, matriz de las placas al hueso])
                M, espejo, g, L = (*v, '', None)[:4] if len(v) == 2 else v; o = juntas[g]
                b = bpy.data.objects.new(h, None); col.link(b); b.parent = raiz
                if h in s.padres:                  # hueso del que cuelga (la mano, para lo que se empuña)
                    n_, A_ = s.padres[h]; b.parent = m_ = bpy.data.objects.new(n_, None); col.link(m_); m_.parent = raiz; m_.matrix_basis = Matrix(A_.tolist())
                b.matrix_basis = Matrix(M.tolist())
                p = o if g not in usadas else bpy.data.objects.new(s.nombres.get(g, s.nombre + g) + '_' + h[-1], o.data.copy())
                if g in usadas: col.link(p)
                usadas.add(g)
                if L is not None and p is o: p.data.transform(Matrix(L.tolist()))
                if espejo:
                    for q in p.data.vertices: q.co.x = -q.co.x
                    p.data.flip_normals()
                p.parent = b
                for k, w in ((extra(h) if callable(extra) else extra) or {}).items(): b[k] = json.dumps(w)
        exp(s.salida); s.aviso(f'{s.salida}: {tris} triángulos{" por lado" if huesos and len(huesos) > 1 else ""}, {os.path.getsize(s.salida)/1e6:.2f} MB')
