#!/usr/bin/env python3
"""Hombrera del león: de una hoja de dibujos (color, normales, profundidad) a placas limpias en Blender.

En vez de mezclar todas las vistas en un bloque macizo, la pieza se corta en placas (cúpula, frente con león y
cuernos, banda de runas, tres láminas y cota de malla). Cada placa sale de una sola vista, así que no hay dibujos
dobles ni bordes estirados. El volumen se obtiene integrando el mapa de normales de la hoja; el fino se hornea con
Cycles sobre una malla ligera.

Uso: python tools/blender/crear_hombrera_leon.py salida.glb [--rapido]     (necesita bpy, numpy, scipy, pillow)
Trabaja en píxeles de la hoja (x derecha, z arriba, y hacia atrás) y pasa a metros al exportar.
"""
import math
import os
import sys
import tempfile
import time

import bpy
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator, cg

AQUI = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(AQUI, 'referencias', 'hombrera_leon')
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
RAPIDO = '--rapido' in sys.argv
TAM = 1024 if RAPIDO else 2048
PASO_HI, PASO_LO = (2, 3) if RAPIDO else (1, 2)
METRO = 0.00055                                   # metros por píxel de la hoja
AN, AL = 575, 860                                 # tamaño de cada recorte
EJE = {'f': 381.5 - 95, 'b': 2388.5 - 2100}       # columna del eje de simetría en cada recorte
SUELO = 925 - 75                                  # fila del punto más bajo
T0 = time.time()
aviso = lambda t: print(f'[{time.time()-T0:5.1f}s] {t}', flush=True)


# ------------------------------------------------------------------ hoja
def abrir(v, n):
    return np.asarray(Image.open(os.path.join(REF, f'{v}_{n}.png'))).astype(np.float64)


VISTA = {}
for k, v in (('f', 'frente'), ('b', 'espalda')):
    c = abrir(v, 'color')
    a = ndi.binary_opening(c[..., 3] > 128, iterations=2)
    R, G, B = c[..., 0], c[..., 1], c[..., 2]
    VISTA[k] = dict(col=c[..., :3] / 255, al=a, nor=abrir(v, 'normales') / 127.5 - 1, pro=ndi.median_filter(abrir(v, 'profundidad'), 5),
                    oro=a & (R > 120) & (R - B > 45), gema=a & (B > R + 50) & (B > 150))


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


def rellenar(h, m):
    """Extiende los valores de la máscara m al resto (vecino más cercano)."""
    i = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True)
    return h[i[0], i[1]]


for V in VISTA.values():
    V['h'] = integrar(V)
aviso('volumen integrado de las normales')

# Profundidad final: el frente mira a -y y la espalda a +y. (cresta, escala)
FONDO = {'f': (-205.0, 1.15), 'b': (172.0, 1.35)}


def fondo(k, h):
    y0, s = FONDO[k]; V = VISTA[k]
    ref = V['h'][600 - 75, int(EJE[k])]
    return y0 + (-s if k == 'f' else s) * (h - ref)


# ------------------------------------------------------------------ capas
FIL, COL = np.mgrid[0:AL, 0:AN]
INK = 5                                           # grosor de la línea de tinta que rodea cada placa


def componente(V, punto):
    lab, _ = ndi.label(V['oro']); return lab == lab[punto[1], punto[0]]


def oro_en(V, x0, x1, y0, y1):
    """Región de oro cuya caja (en coordenadas del recorte) es la indicada, con tolerancia."""
    lab, n = ndi.label(V['oro'])
    for i, s in enumerate(ndi.find_objects(lab)):
        if max(abs(s[1].start - x0), abs(s[1].stop - x1), abs(s[0].start - y0), abs(s[0].stop - y1)) <= 4:
            return lab == i + 1
    raise RuntimeError(f'no encuentro la placa {(x0, x1, y0, y1)}')


def borde_inferior(m):
    """Última fila de la placa en cada columna (con su línea de tinta)."""
    e = np.where(m.any(0), AL - 1 - np.argmax(m[::-1], 0), -1).astype(float)
    ok = e >= 0
    e = np.interp(np.arange(AN), np.nonzero(ok)[0], e[ok])
    return e + INK, ok


def capas(k, cajas):
    V = VISTA[k]; al = V['al']; L = {}
    prev = None
    for nom, caja in cajas:
        g = oro_en(V, *caja); e, ok = borde_inferior(g)
        m = al & (FIL <= e[None])
        if prev is not None:
            cols = np.nonzero(g.any(0))[0]
            # por fila, entre los cantos izquierdo y derecho de su propio marco de oro
            iz = np.where(g.any(1), np.argmax(g, 1), AN); de = np.where(g.any(1), AN - 1 - np.argmax(g[:, ::-1], 1), -1)
            fs = np.nonzero(g.any(1) & (de - iz > 0.55 * (cols[-1] - cols[0])))[0]
            izq = np.interp(np.arange(AL), fs, ndi.median_filter(iz[fs], 5)); der = np.interp(np.arange(AL), fs, ndi.median_filter(de[fs], 5))
            m &= (FIL > prev[None]) & (COL >= izq[:, None] - INK) & (COL <= der[:, None] + INK) & (COL >= cols[0] - INK) & (COL <= cols[-1] + INK)
        L[nom] = m; prev = np.maximum(e, prev) if prev is not None else e
    return L


CF = capas('f', [('frente', (12, 561, 16, 556)), ('runas', (76, 498, 500, 638)), ('lama1', (132, 441, 604, 706)), ('lama2', (147, 426, 666, 775)), ('lama3', (163, 410, 734, 846))])
CB = capas('b', [('dorso', (19, 564, 133, 553)), ('runas', (81, 502, 497, 622)), ('lama1', (137, 445, 599, 704)), ('lama2', (152, 431, 665, 774)), ('lama3', (168, 415, 733, 844))])

# Frente: la cúpula que asoma por detrás de los cuernos está mucho más lejos en el mapa de profundidad
Vf, Vb = VISTA['f'], VISTA['b']
lejos = CF['frente'] & (Vf['pro'] < 148) & (FIL < 400)
lejos = ndi.binary_opening(lejos, iterations=2)
CF['cupula'] = lejos
CF['frente'] = ndi.binary_opening(CF['frente'] & ~ndi.binary_dilation(lejos, iterations=1), iterations=2)
lab, n = ndi.label(CF['frente']); sz = ndi.sum(CF['frente'], lab, range(1, n + 1))
CF['frente'] = np.isin(lab, [i + 1 for i in range(n) if sz[i] > 900])          # el cuerno de atrás es una isla aparte
# Espalda: fuera cuernos y aletas, que son la cara trasera del frente
Xb = EJE['b'] - COL
cuernos = Vb['al'] & (Vb['pro'] < 136) & (FIL < 300)
cuernos = ndi.binary_opening(cuernos, iterations=2)
aletas = Vb['al'] & (FIL > 382) & (np.abs(Xb) > 214 + 0.10 * np.clip(FIL - 440, 0, None)) & ~CB['runas']
CB['dorso'] &= ~ndi.binary_dilation(cuernos, iterations=1) & ~aletas
CB['dorso'] = ndi.binary_opening(CB['dorso'], iterations=3)
lab, n = ndi.label(CB['dorso']); CB['dorso'] = lab == 1 + int(np.argmax(ndi.sum(CB['dorso'], lab, range(1, n + 1))))
CB['trasera'] = cuernos | aletas
if os.environ.get('VER_CAPAS'):
    for k, C in (('f', CF), ('b', CB)):
        im = VISTA[k]['col'] * 0.45
        for i, m in enumerate(C.values()):
            im[m] += 0.55 * np.array([[1, .2, .2], [.2, 1, .2], [.3, .3, 1], [1, 1, .2], [.2, 1, 1], [1, .2, 1], [1, .6, .2]][i])
        Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(os.environ['VER_CAPAS'] + k + '.png')

# ------------------------------------------------------------------ atlas: frente | espalda | cúpula, malla, runas
ESC = TAM / 2048
E1 = 1.72 * ESC
O = {'f': (int(14 * ESC), int(8 * ESC)), 'b': (int(1034 * ESC), int(8 * ESC))}
FRANJA = int(1510 * ESC)
COLOR = np.zeros((TAM, TAM, 3)); ALTURA = np.zeros((TAM, TAM)); ORO = np.zeros((TAM, TAM)); GEMA = np.zeros((TAM, TAM))


def escalar(M, w, h):
    f = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((w, h), Image.LANCZOS))
    return f(M) if M.ndim == 2 else np.stack([f(M[..., i]) for i in range(M.shape[2])], -1)


def pegar(x, y, col, oro=None, gema=None):
    h, w = col.shape[:2]
    COLOR[y:y + h, x:x + w] = np.clip(col, 0, 1)
    if oro is not None: ORO[y:y + h, x:x + w] = np.clip(oro, 0, 1)
    if gema is not None: GEMA[y:y + h, x:x + w] = np.clip(gema, 0, 1)


def uv_vista(k):
    return lambda c, f: ((O[k][0] + (c + .5) * E1) / TAM, 1 - (O[k][1] + (f + .5) * E1) / TAM)


for k in 'fb':
    V = VISTA[k]; w, h = int(AN * E1), int(AL * E1)
    dentro = ndi.binary_erosion(V['al'], iterations=7)       # sin la línea de tinta del contorno: el canto es metal
    pegar(*O[k], escalar(np.stack([rellenar(V['col'][..., i], dentro) for i in range(3)], -1), w, h), escalar(rellenar(V['oro'] * 1.0, dentro), w, h), escalar(V['gema'] * 1.0, w, h))
ACERO = np.median(Vb['col'][150:200, 250:330].reshape(-1, 3), 0)

# ------------------------------------------------------------------ mallas
PIEZAS = []


def lamina(nombre, k, m, y, uv, paso, voltear=False, recorta=None):
    """Malla de la máscara m (rejilla de `paso` px con el contorno ajustado) sobre la superficie y(fila, col)."""
    sd = ndi.gaussian_filter(ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m), 0.9)
    f, c = np.mgrid[0:AL:paso, 0:AN:paso].astype(float)
    s = ndi.map_coordinates(sd, [f, c], order=1)
    gf, gc = np.gradient(sd)
    dentro = s > 0
    usa = np.zeros(s.shape, bool); celda = dentro[:-1, :-1] | dentro[1:, :-1] | dentro[:-1, 1:] | dentro[1:, 1:]
    cen = ndi.map_coordinates(sd, [f[:-1, :-1] + paso / 2, c[:-1, :-1] + paso / 2], order=1)
    celda &= cen > -0.15 * paso
    for i in range(2):                            # los vértices de fuera se llevan al contorno
        g1, g2 = ndi.map_coordinates(gf, [f, c], order=1), ndi.map_coordinates(gc, [f, c], order=1)
        s = ndi.map_coordinates(sd, [f, c], order=1); q = np.maximum(g1**2 + g2**2, 0.15)
        mv = np.where(s < 0.4, np.clip((0.4 - s), 0, 1.6 * paso), 0)
        f, c = f + mv * g1 / q, c + mv * g2 / q
    if recorta is not None:
        celda &= ~recorta[np.clip(f[:-1, :-1].astype(int), 0, AL - 1), np.clip(c[:-1, :-1].astype(int), 0, AN - 1)]
    id_ = np.arange(s.size).reshape(s.shape)
    Y = ndi.map_coordinates(y, [f, c], order=1)
    esq = np.stack([Y[:-1, :-1], Y[1:, :-1], Y[1:, 1:], Y[:-1, 1:]])
    celda &= np.ptp(esq, axis=0) < 9 + 6 * paso     # donde una capa salta sobre otra no se tiende un puente
    q = np.stack([id_[:-1, :-1], id_[1:, :-1], id_[1:, 1:], id_[:-1, 1:]], -1)[celda]
    X = (c - EJE[k]) if k == 'f' else (EJE[k] - c)
    P = np.stack([X, Y, SUELO - f], -1).reshape(-1, 3)
    U = np.stack(uv(c, f), -1).reshape(-1, 2)
    if voltear: q = q[:, ::-1]
    us = np.unique(q); inv = np.zeros(s.size, int); inv[us] = np.arange(len(us))
    return P[us], inv[q], U[us]


def con_solape(m, h, alto=26, meter=0.30):
    """Alarga la placa hacia arriba para que se meta bajo la de encima."""
    cols = m.any(0); top = np.where(cols, np.argmax(m, 0), 0)
    d = np.clip(top[None] - FIL, 0, None)
    ext = m | (cols[None] & (d > 0) & (d <= alto))
    base = rellenar(h, ndi.binary_erosion(m, iterations=2))
    fila = np.clip(np.maximum(FIL, top[None] + 7), 0, AL - 1).astype(int)
    return ext, base[fila, COL] - meter * np.where(cols[None], np.clip(top[None] + 7 - FIL, 0, None), 0), fila


def uv_solape(k, fila):
    b = uv_vista(k)
    return lambda c, f: b(c, np.maximum(f, ndi.map_coordinates(fila.astype(float), [f, c], order=1)))


def anadir(nombre, hacer, tris):
    PIEZAS.append(dict(nombre=nombre, lo=hacer(PASO_LO), hi=hacer(PASO_HI), tris=tris))


def sin_puas(k, y, m, tope=7):
    """En los cantos la línea de tinta hace caer la superficie en picado: se limita respecto a su entorno."""
    w = ndi.gaussian_filter(m * 1.0, 6); g = ndi.gaussian_filter(np.where(m, y, 0), 6) / np.maximum(w, 1e-4)
    z = np.minimum(y, g + tope) if k == 'f' else np.maximum(y, g - tope)
    z = np.where(ndi.distance_transform_edt(m) < 9, z, y)
    return rellenar(z, m)


# --- frente (león, filigrana, cuernos y aletas)
uvb = uv_vista('b')
espejo_col = np.clip(np.round(EJE['b'] - (COL - EJE['f'])).astype(int), 0, AN - 1)
tr = ndi.binary_erosion(CB['trasera'], iterations=3)
rell_tr = ndi.distance_transform_edt(~tr, return_distances=False, return_indices=True)
visible_detras = ndi.binary_dilation(CB['trasera'], iterations=16) | ndi.binary_dilation(~Vb['al'] & (FIL < 560), iterations=16)


def uv_trasera(c, f):
    cb = np.clip(EJE['b'] - (c - EJE['f']), 0, AN - 1)
    i, j = np.clip(np.round(f), 0, AL - 1).astype(int), np.round(cb).astype(int)
    return uvb(np.where(tr[i, j], cb, rell_tr[1][i, j]), np.where(tr[i, j], f, rell_tr[0][i, j]))


def placa_doble(nombre, m, t1, t2):
    """Cara de delante y, donde se ve, cara de atrás con grosor redondeado (el dibujo sale de la vista de espalda)."""
    y = sin_puas('f', fondo('f', rellenar(Vf['h'], ndi.binary_erosion(m, iterations=1))), m)
    anadir(nombre, lambda p: lamina('', 'f', m, y, uv_vista('f'), p), t1)
    d = ndi.distance_transform_edt(m); w = ndi.gaussian_filter(m * 1.0, 7)
    liso = ndi.gaussian_filter(np.where(m, y, 0), 7) / np.maximum(w, 1e-3)
    q = np.clip(d / 17, 0, 1)
    yt = np.maximum(liso + 1.5 + 21 * np.sqrt(1 - (1 - q)**2), y + 1.2)
    yt = rellenar(np.where(d < 1.5, y + 0.6, yt), m)
    anadir(nombre + '_detras', lambda p: lamina('', 'f', m, yt, uv_trasera, p, True, recorta=~visible_detras[FIL, espejo_col]), t2)
    return y


mF = CF['frente']
suelto = ndi.binary_dilation(oro_en(Vf, 370, 438, 35, 172), iterations=INK) & mF & (Vf['pro'] < 182)      # cuerno de atrás
yf = placa_doble('frente', ndi.binary_opening(mF & ~suelto, iterations=2), 5200, 1200)
placa_doble('cuerno', ndi.binary_opening(suelto, iterations=2), 260, 200)
mF = mF & ~suelto

# --- espalda
yb = sin_puas('b', fondo('b', rellenar(Vb['h'], ndi.binary_erosion(CB['dorso'], iterations=2))), CB['dorso'])
anadir('dorso', lambda p: lamina('dorso', 'b', CB['dorso'], yb, uv_vista('b'), p), 2000)

# --- banda de runas y láminas, delante y detrás
FUERA = {'f': np.where(mF, yf, np.nan), 'b': np.where(CB['dorso'], yb, np.nan)}      # superficie exterior visible, para meter lo demás por dentro
for nom, t in (('runas', 900), ('lama1', 650), ('lama2', 600), ('lama3', 600)):
    for k, C in (('f', CF), ('b', CB)):
        ext, h, fila = con_solape(C[nom], VISTA[k]['h'])
        y = sin_puas(k, fondo(k, h), ext)
        FUERA[k] = np.where(ext & (FIL >= C[nom].argmax(0)[None]), y, FUERA[k])
        anadir(f'{nom}_{k}', (lambda k, ext, y, fila: lambda p: lamina('', k, ext, y, uv_solape(k, fila), p))(k, ext, y, fila), t)

def por_dentro(P, margen=9):
    """Empuja los puntos que atravesarían las placas de delante o de detrás."""
    fi = SUELO - P[..., 2]
    for k, sg in (('f', 1), ('b', -1)):
        M = np.isfinite(FUERA[k]); y = FUERA[k]
        lim = ndi.maximum_filter(np.where(M, y, -1e4), 9) if k == 'f' else ndi.minimum_filter(np.where(M, y, 1e4), 9)
        w = ndi.gaussian_filter(M * 1.0, 4); lim = ndi.gaussian_filter(np.where(M, lim, 0), 4) / np.maximum(w, 1e-4)
        co = EJE[k] + P[..., 0] * sg
        d = ndi.map_coordinates(M * 1.0, [fi, co], order=1) > 0.5; l = ndi.map_coordinates(lim, [fi, co], order=1)
        P[..., 1] = np.where(d, np.maximum(P[..., 1], l + margen) if k == 'f' else np.minimum(P[..., 1], l - margen), P[..., 1])
    return P


# --- cúpula: contorno de la espalda, que gira por arriba hasta el frente y baja por detrás de los cuernos
con = CB['dorso'] | ndi.binary_fill_holes(CB['dorso'])
filas = np.arange(135, 415)
ang = np.linspace(-1, 1, 161)
der = np.array([EJE['b'] - np.nonzero(con[f])[0][0] if con[f].any() else 0 for f in filas], float)
izq = np.array([np.nonzero(con[f])[0][-1] - EJE['b'] if con[f].any() else 0 for f in filas], float)
an = ndi.gaussian_filter1d(ndi.median_filter(0.5 * (der + izq), 7), 2)
ini = int(np.argmax(an > 2)); pts = np.stack([an[ini:], SUELO - filas[ini:]], -1)
pts = np.vstack([[0, pts[0, 1] + 1], pts])
s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]); s /= s[-1]
silx, silz = np.interp(np.abs(ang), s, pts[:, 0]) * np.sign(ang), np.interp(np.abs(ang), s, pts[:, 1])
fb = SUELO - silz; cb = np.clip(EJE['b'] - silx, 0, AN - 1)
hacia = np.stack([-silx, 330 - silz], -1); hacia /= np.linalg.norm(hacia, axis=1, keepdims=True)
yb_b = ndi.gaussian_filter1d(ndi.map_coordinates(yb, [fb - hacia[:, 1] * 5, cb - hacia[:, 0] * 5], order=1), 5)
yfr = -62 - 26 * (1 - np.abs(ang))
RUN = (int(20 * ESC), FRANJA, int(1300 * ESC), int(170 * ESC))
CUP = (int(20 * ESC), FRANJA + int(180 * ESC), int(1300 * ESC), int(340 * ESC))
MAL = (int(1340 * ESC), FRANJA, int(690 * ESC), int(520 * ESC))
LISO = (CUP[0] + CUP[2] // 8, CUP[1] + CUP[3] // 3, CUP[2] // 4, CUP[3] // 2)      # trozo de acero sin adornos
rect = lambda R: (lambda u, v: ((R[0] + 3 + u * (R[2] - 6)) / TAM, 1 - (R[1] + 3 + v * (R[3] - 6)) / TAM))


def tira(f, nu, nv, R):
    U, V_ = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
    P = f(U, V_).reshape(-1, 3); i = np.arange(nu * nv).reshape(nv, nu)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    return P, q, np.stack(rect(R)(U, V_), -1).reshape(-1, 2)


def f_corona(U, V_):                              # tejado entre el borde trasero y el delantero
    a = 2 * U - 1; g = lambda q: np.interp(a, ang, q)
    y = g(yb_b) * (1 - V_) + g(yfr) * V_
    bombo = 1 + 0.055 * np.sin(np.pi * V_)**0.8 * (1 - 0.4 * np.abs(a))
    return np.stack([g(silx) * bombo, y, 330 + (g(silz) - 330) * bombo], -1)


def cupula_base(U, V_):                           # frente de la cúpula: hacia dentro y abajo, tras el león
    a = 2 * U - 1; g = lambda q: np.interp(a, ang, q)
    k = 1 - (0.62 - 0.30 * np.abs(a)**3) * V_
    return np.stack([g(silx) * k, g(yfr) - 88 * np.sin(np.pi / 2 * V_), 330 + (g(silz) - 330) * k], -1)


U0, V0 = np.meshgrid(np.linspace(0, 1, 321), np.linspace(0, 1, 81)); P0 = cupula_base(U0, V0)
hunde = por_dentro(P0.copy(), 24)[..., 1] - P0[..., 1]
hunde = ndi.gaussian_filter(ndi.maximum_filter(hunde, (15, 25)), (5, 9))      # hundido suave, sin escalones


def f_cupula(U, V_):
    P = cupula_base(U, V_); P[..., 1] += ndi.map_coordinates(hunde, [V_ * 80, U * 320], order=1)
    return P


anadir('corona', lambda p: tira(f_corona, 49 if p == PASO_LO else 321, 6 if p == PASO_LO else 41, RUN), 0)
anadir('cupula', lambda p: tira(f_cupula, 65 if p == PASO_LO else 321, 8 if p == PASO_LO else 81, CUP), 0)

# --- costados de la banda de runas (cierran el anillo) y tubo de cota de malla
def canto(k, C, lado):
    m = C['runas']; fs = np.arange(506, 628, 4); xs = []
    for f in fs:
        c = np.nonzero(m[min(f, np.nonzero(m.any(1))[0][-1] - 3)])[0]; xs.append((c[-1] if (lado > 0) == (k == 'f') else c[0]))
    xs = np.array(xs, float); h = VISTA[k]['h']
    y = fondo(k, rellenar(h, ndi.binary_erosion(m, iterations=3)))
    return np.abs(xs - EJE[k]), ndi.map_coordinates(y, [np.clip(fs, 0, AL - 1), xs], order=1), SUELO - fs


def f_malla(U, V_):
    q = 2 * np.pi * U; z = 345 - V_ * (345 - 26 + 0)
    b = 0.86 + 0.14 * np.clip((z - 30) / 200, 0, 1)
    e = 2 / 2.5; c_, s_ = np.cos(q), np.sin(q)
    onda = 5 * np.abs(np.sin(q * 9)) * (V_ > 0.98)
    return por_dentro(np.stack([168 * b * np.sign(s_) * np.abs(s_)**e, -14 - 150 * b * np.sign(c_) * np.abs(c_)**e, z - onda], -1))


anadir('malla', lambda p: tira(f_malla, 41 if p == PASO_LO else 241, 6 if p == PASO_LO else 81, MAL), 0)
for lado in (1, -1):
    (xf, yff, zf), (xb, ybb, zb) = canto('f', CF, lado), canto('b', CB, lado)

    def f_lado(U, V_, lado=lado, xf=xf, yff=yff, xb=xb, ybb=ybb, zf=zf):
        t = np.linspace(0, 1, len(xf)); g = lambda q: np.interp(V_, t, q)
        x = g(xf) * (1 - U) + g(xb) * U + 20 * np.sin(np.pi * U) - 1.5
        P = np.stack([lado * x, g(yff) * (1 - U) + g(ybb) * U, g(zf)], -1)
        return P
    anadir(f'lado{lado}', (lambda f: lambda p: tira(f, 7 if p == PASO_LO else 61, 5 if p == PASO_LO else 61, LISO))(f_lado), 0)
    # costado: cierra el hueco entre el frente y la espalda por detrás del medallón
    fs = np.arange(372, 530, 6.0); X0 = 206.0
    yc1 = ndi.map_coordinates(yf, [fs, np.full_like(fs, EJE['f'] + lado * X0)], order=1) + 12
    yc2 = ndi.map_coordinates(yb, [fs, np.full_like(fs, EJE['b'] - lado * X0)], order=1) - 5

    def f_costado(U, V_, lado=lado, yc1=yc1, yc2=yc2, fs=fs):
        t = np.linspace(0, 1, len(fs)); g = lambda q: np.interp(V_, t, q)
        return np.stack([lado * (X0 - 3 + 24 * np.sin(np.pi * U)), g(yc1) * (1 - U) + g(yc2) * U, SUELO - g(fs)], -1)
    anadir(f'costado{lado}', (lambda f: lambda p: tira(f, 6 if p == PASO_LO else 61, 5 if p == PASO_LO else 61, LISO))(f_costado), 0)
aviso(f'{len(PIEZAS)} placas cortadas')

# ------------------------------------------------------------------ dibujo de las zonas que la hoja no enseña
rng = np.random.default_rng(3)


def acero(w, h):
    g = sum(np.asarray(Image.fromarray(rng.random((max(2, h // k), max(2, w // (k * 3)))).astype(np.float32)).resize((w, h), Image.BICUBIC)) * a for k, a in ((40, .6), (9, .25), (3, .15)))
    return ACERO[None, None] * (0.86 + 0.28 * g)[..., None]


ORO_C = np.median(Vf['col'][Vf['oro']], 0); TINTA = np.array([.10, .07, .05])
x, y, w, h = RUN; t = acero(w, h); o = np.zeros((h, w)); v = np.linspace(0, 1, h)[:, None] * np.ones((1, w))
# las runas de la banda, repetidas sobre la corona
rn = Vf['oro'][548:592, 95:262]; lab, _ = ndi.label(rn); marco = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
rn = (rn & ~np.isin(lab, marco[marco > 0])) * 1.0; rh = int(h * .27); rw = int(rn.shape[1] * rh / rn.shape[0])
rr = np.clip(escalar(rn, rw, rh), 0, 1); j0 = (h - rh) // 2
for x0 in range(int(20 * ESC), w - rw, int(rw * 1.12)):
    o[j0:j0 + rh, x0:x0 + rw] = np.maximum(o[j0:j0 + rh, x0:x0 + rw], rr)
borde = np.minimum(v, 1 - v); o = np.maximum(o, np.abs(borde - .20) < .035); tin = np.clip(1 - np.abs(np.abs(borde - .20) - .05) / .018, 0, 1)
pegar(x, y, (t * (1 - o[..., None]) + ORO_C * o[..., None]) * (1 - tin[..., None]) + TINTA * tin[..., None], o)
x, y, w, h = CUP; t = acero(w, h); v = np.linspace(0, 1, h)[:, None] * np.ones((1, w)); u = np.abs(np.linspace(-1, 1, w))[None]
ancho = 0.085 + 0.10 * np.clip(1 - u / .07, 0, 1)
o = (v < ancho) * 1.0; tin = np.clip(1 - np.abs(v - ancho - .012) / .016, 0, 1)
pegar(x, y, (t * (1 - o[..., None]) + ORO_C * o[..., None]) * (1 - tin[..., None]) + TINTA * tin[..., None], o)
# cota de malla: anillas entrelazadas
x, y, w, h = MAL
nx, ny = 34, 18; yy, xx = np.mgrid[0:h, 0:w]; U, V_ = xx / w * nx, yy / h * ny
alt = np.zeros((h, w))
for par in (0, 1):
    a, b = U + 0.5 * par, V_ - 0.5 * par
    d = np.hypot((a - np.floor(a) - .5) * 1.0, (b - np.floor(b) - .5) * 1.0); aro = np.clip(1 - np.abs(d - .40) / .15, 0, 1)
    incl = 0.75 + 0.25 * np.sin((a - np.floor(a) - .5) * 5 * (1 if par else -1))
    alt = np.maximum(alt, np.sqrt(aro) * incl)
pegar(x, y, (0.05 + 0.50 * alt**1.3)[..., None] * np.array([.92, .96, 1.0]))
MALLA_ALT = alt; ALTURA[y:y + h, x:x + w] = alt * 3.0
for (x, y, w, h) in (RUN, CUP):
    ALTURA[y:y + h, x:x + w] = ndi.gaussian_filter(ORO[y:y + h, x:x + w], 1.5) * 3.2

# ------------------------------------------------------------------ Blender
bpy.ops.wm.read_factory_settings(use_empty=True)
esc = bpy.context.scene; esc.render.engine = 'CYCLES'; esc.cycles.device = 'CPU'
mat = bpy.data.materials.new('Hombrera_Leon'); mat.use_nodes = True; nt = mat.node_tree; img_nodo = nt.nodes.new('ShaderNodeTexImage')
otro = bpy.data.materials.new('detalle')


def crear(nombre, P, Q, U, m):
    me = bpy.data.meshes.new(nombre); n = len(Q); nv = Q.shape[1]
    me.vertices.add(len(P)); me.vertices.foreach_set('co', (P * METRO).astype(np.float32).ravel())
    me.loops.add(n * nv); me.loops.foreach_set('vertex_index', Q.astype(np.int32).ravel())
    me.polygons.add(n); me.polygons.foreach_set('loop_start', np.arange(0, n * nv, nv, dtype=np.int32))
    me.update(calc_edges=True)
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', U[Q.ravel()].astype(np.float32).ravel())
    me.polygons.foreach_set('use_smooth', [True] * n); me.materials.append(m); me.update()
    o = bpy.data.objects.new(nombre, me); esc.collection.objects.link(o); return o


def normales_v(P, Q):
    n = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]]); N = np.zeros_like(P)
    for i in range(4): np.add.at(N, Q[:, i], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


for p in PIEZAS:
    P, Q, U = p['hi']
    a = ndi.map_coordinates(ALTURA, [(1 - U[:, 1]) * TAM, U[:, 0] * TAM], order=1)
    if a.any():                                   # relieve de las piezas dibujadas aquí
        P = P + normales_v(P, Q) * (a * (-1 if p['nombre'] in ('lado-1',) else 1))[:, None]
    p['ohi'] = crear(p['nombre'] + '_hi', P, Q, U, otro)
    o = p['olo'] = crear(p['nombre'], *p['lo'], mat)
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
    if p['tris']:
        n = 2 * len(p['lo'][1]); m = o.modifiers.new('d', 'DECIMATE'); m.ratio = min(1, p['tris'] / n); m.use_collapse_triangulate = True
    else:
        o.modifiers.new('d', 'TRIANGULATE')
    bpy.ops.object.modifier_apply(modifier='d')
bajas = [p['olo'] for p in PIEZAS]
aviso(f"malla ligera {sum(len(o.data.polygons) for o in bajas)} triángulos, detallada {sum(len(p['ohi'].data.polygons) for p in PIEZAS)} caras")

IM = {}
for n, c in (('tan', (.5, .5, 1, 1)), ('ao', (1, 1, 1, 1)), ('obj', (0, 0, 0, 1))):
    IM[n] = bpy.data.images.new(n, TAM, TAM, float_buffer=True, is_data=True); IM[n].generated_color = c


def hornear(clave, tipo, **k):
    img_nodo.image = IM[clave]; nt.nodes.active = img_nodo; bpy.ops.object.bake(type=tipo, use_clear=False, margin=6, **k)


for p in PIEZAS: p['olo'].hide_render = p['ohi'].hide_render = True
esc.cycles.samples = 1 if RAPIDO else 4
for p in PIEZAS:
    lo, hi = p['olo'], p['ohi']; lo.hide_render = hi.hide_render = False
    bpy.ops.object.select_all(action='DESELECT'); hi.select_set(True); lo.select_set(True); bpy.context.view_layer.objects.active = lo
    k = dict(use_selected_to_active=True, cage_extrusion=8 * METRO, max_ray_distance=18 * METRO)
    hornear('tan', 'NORMAL', normal_space='TANGENT', **k); hornear('obj', 'NORMAL', normal_space='OBJECT', **k)
    lo.hide_render = hi.hide_render = True
aviso('normales horneadas')
for o in bajas: o.hide_render = False
mundo = bpy.data.worlds.new('m'); esc.world = mundo; mundo.light_settings.distance = 0.07
esc.cycles.samples = 16 if RAPIDO else 40
bpy.ops.object.select_all(action='DESELECT')
for o in bajas: o.select_set(True)
bpy.context.view_layer.objects.active = bajas[0]; hornear('ao', 'AO')
aviso('oclusión horneada')


def leer(k):
    a = np.empty(TAM * TAM * 4, np.float32); IM[k].pixels.foreach_get(a); return a.reshape(TAM, TAM, 4)[::-1, :, :3].astype(float)


# ------------------------------------------------------------------ pintura: el dibujo de la hoja con luz, sombra y brillo de metal
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
AO = np.clip(leer('ao')[..., 0], 0, 1); N = leer('obj') * 2 - 1; N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
lum = COLOR.mean(-1); g = np.clip(ndi.gaussian_filter(ORO, 0.8 * ESC), 0, 1)[..., None]
luz = 0.62 * N[..., 2] + 0.55 * np.abs(N[..., 1]) + 0.10 * N[..., 0]
L = suave(-0.35, 1.0, luz) * (0.35 + 0.65 * suave(0.05, 0.9, AO))
rampa = lambda t, ps: np.stack([np.interp(t, [q[0] for q in ps], [int(q[1][i:i + 2], 16) / 255 for q in ps]) for i in (1, 3, 5)], -1)
tinta_o = suave(0.10, 0.52, lum); tinta_a = suave(0.02, 0.27, lum)
oro = rampa(L, [(0, '#2b1508'), (.3, '#66400f'), (.58, '#ae7d25'), (.8, '#dfb550'), (.94, '#ffe59a'), (1, '#fff7d6')]) * (0.30 + 0.70 * tinta_o)[..., None]
ace = rampa(L, [(0, '#0b0d13'), (.35, '#151a22'), (.62, '#262e3a'), (.84, '#434f5e'), (1, '#8b99a8')]) * (0.35 + 0.65 * tinta_a)[..., None]
COLUMNA = np.mgrid[0:AL, 0:AN][1]; COL = ace * (1 - g) + oro * g
x, y, w, h = MAL; COL[y:y + h, x:x + w] = COLOR[y:y + h, x:x + w] * (0.45 + 0.9 * L[y:y + h, x:x + w])[..., None]
ge = np.clip(GEMA, 0, 1)[..., None]
COL = COL * (1 - ge) + rampa(np.clip(L * 1.1, 0, 1), [(0, '#0a3a66'), (.5, '#1d8fd6'), (.85, '#7fd8ff'), (1, '#f0fdff')]) * ge
# interior de la boca del león: oscuro y rojizo, no dorado
boca = np.zeros((TAM, TAM)); bm = (Vf['col'].mean(-1) < .33) & (Vf['col'][..., 0] - Vf['col'][..., 2] > .10) & (np.abs(COLUMNA - EJE['f']) < 26) & (FIL > 380) & (FIL < 425)
bs = np.clip(escalar(ndi.gaussian_filter(bm * 1.0, 1), int(AN * E1), int(AL * E1)), 0, 1); boca[O['f'][1]:O['f'][1] + bs.shape[0], O['f'][0]:O['f'][0] + bs.shape[1]] = bs
COL = COL * (1 - boca[..., None]) + np.array([.20, .035, .03]) * boca[..., None]
G_ = g[..., 0]; ORM = np.stack([0.35 + 0.65 * AO, np.clip(0.42 - 0.08 * G_ + 0.25 * (1 - np.where(G_ > .5, tinta_o, tinta_a)) - .25 * ge[..., 0], .08, 1), np.clip(0.55 + 0.15 * G_, 0, 1) * (1 - ge[..., 0])], -1)
EMI = COL * ge * 0.9
TMP = tempfile.mkdtemp(prefix='hombrera_')


def guardar(n, A, q, tam=None):
    im = Image.fromarray((np.clip(A, 0, 1) * 255 + .5).astype(np.uint8))
    if tam and tam < im.width: im = im.resize((tam, tam), Image.LANCZOS)
    r = os.path.join(TMP, n + '.jpg'); im.save(r, quality=q, subsampling=0); return r


rutas = dict(col=guardar('Leon_color', COL, 90), nor=guardar('Leon_normal', leer('tan'), 91), orm=guardar('Leon_orm', ORM, 82, 1024), emi=guardar('Leon_brillo', EMI, 80, 512))
aviso('texturas pintadas')

# ------------------------------------------------------------------ exportar
for p in PIEZAS: bpy.data.objects.remove(p['ohi'])
nt.nodes.clear(); sal, bs_ = nt.nodes.new('ShaderNodeOutputMaterial'), nt.nodes.new('ShaderNodeBsdfPrincipled'); nt.links.new(bs_.outputs[0], sal.inputs[0]); tex = {}
for k, r_ in rutas.items():
    n = nt.nodes.new('ShaderNodeTexImage'); n.image = bpy.data.images.load(r_); n.image.colorspace_settings.name = 'sRGB' if k in ('col', 'emi') else 'Non-Color'; tex[k] = n
sep, nm = nt.nodes.new('ShaderNodeSeparateColor'), nt.nodes.new('ShaderNodeNormalMap')
nt.links.new(tex['col'].outputs[0], bs_.inputs['Base Color']); nt.links.new(tex['orm'].outputs[0], sep.inputs[0])
nt.links.new(sep.outputs[1], bs_.inputs['Roughness']); nt.links.new(sep.outputs[2], bs_.inputs['Metallic'])
nt.links.new(tex['nor'].outputs[0], nm.inputs['Color']); nt.links.new(nm.outputs[0], bs_.inputs['Normal'])
nt.links.new(tex['emi'].outputs[0], bs_.inputs['Emission Color']); bs_.inputs['Emission Strength'].default_value = 1.0
mat.use_backface_culling = False
bpy.ops.object.select_all(action='DESELECT')
for o in bajas: o.select_set(True)
bpy.context.view_layer.objects.active = bajas[0]; bpy.ops.object.join(); o = bpy.context.view_layer.objects.active; o.name = o.data.name = 'Hombrera_Leon'
os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=SALIDA, export_format='GLB', export_yup=True, export_image_format='JPEG', export_jpeg_quality=90, export_animations=False)
aviso(f'{SALIDA}: {len(o.data.polygons)} triángulos, {os.path.getsize(SALIDA)/1e6:.2f} MB')
