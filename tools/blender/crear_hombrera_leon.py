#!/usr/bin/env python3
"""Hombrera del león: de una hoja de dibujos a placas limpias en Blender (ver hoja_placas.py).

En vez de mezclar todas las vistas en un bloque macizo, la pieza se corta en placas (cúpula, frente con león y
cuernos, banda de runas, tres láminas y cota de malla). Cada placa sale de una sola vista, así que no hay dibujos
dobles ni bordes estirados.

Uso: python tools/blender/crear_hombrera_leon.py salida.glb [--rapido] [--pareja]
     --pareja exporta izquierda y derecha colgadas de los brazos del maniquí del estudio.
"""
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hoja_placas import INK, TINTA, Taller, escalar, rellenar

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
T = Taller(os.path.join(AQUI, 'referencias', 'hombrera_leon'), {'f': ('frente', 381.5 - 95), 'b': ('espalda', 2388.5 - 2100)}, 925 - 75, SALIDA, '--rapido' in sys.argv)
VISTA, EJE, FIL, COL, AN, AL, SUELO, ESC, TAM = T.V, T.EJE, T.FIL, T.COL, T.AN, T.AL, T.suelo, T.ESC, T.TAM
METRO = 0.00055                                   # metros por píxel de la hoja

# Profundidad final: el frente mira a -y y la espalda a +y. (cresta, escala)
FONDO = {'f': (-205.0, 1.15), 'b': (172.0, 1.35)}


def fondo(k, h):
    y0, s = FONDO[k]; ref = VISTA[k]['h'][600 - 75, int(EJE[k])]
    return y0 + (-s if k == 'f' else s) * (h - ref)


# ------------------------------------------------------------------ capas
CF = T.capas('f', [('frente', (12, 561, 16, 556)), ('runas', (76, 498, 500, 638)), ('lama1', (132, 441, 604, 706)), ('lama2', (147, 426, 666, 775)), ('lama3', (163, 410, 734, 846))])
CB = T.capas('b', [('dorso', (19, 564, 133, 553)), ('runas', (81, 502, 497, 622)), ('lama1', (137, 445, 599, 704)), ('lama2', (152, 431, 665, 774)), ('lama3', (168, 415, 733, 844))])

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

T.colocar('f', 14, 8, 1.72); T.colocar('b', 1034, 8, 1.72)
FRANJA = int(1510 * ESC)
RUN = (int(20 * ESC), FRANJA, int(1300 * ESC), int(170 * ESC))
CUP = (int(20 * ESC), FRANJA + int(180 * ESC), int(1300 * ESC), int(340 * ESC))
MAL = (int(1340 * ESC), FRANJA, int(690 * ESC), int(520 * ESC))
LISO = (CUP[0] + CUP[2] // 8, CUP[1] + CUP[3] // 3, CUP[2] // 4, CUP[3] // 2)      # trozo de acero sin adornos
sin_puas = lambda k, y, m: T.sin_puas(y, m, 1 if k == 'f' else -1)

# ------------------------------------------------------------------ mallas
uvb = T.uv('b')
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
    T.anadir(nombre, lambda p: T.lamina('f', m, y, T.uv('f'), p), t1)
    d = ndi.distance_transform_edt(m); w = ndi.gaussian_filter(m * 1.0, 7)
    liso = ndi.gaussian_filter(np.where(m, y, 0), 7) / np.maximum(w, 1e-3)
    q = np.clip(d / 17, 0, 1)
    yt = np.maximum(liso + 1.5 + 21 * np.sqrt(1 - (1 - q)**2), y + 1.2)
    yt = rellenar(np.where(d < 1.5, y + 0.6, yt), m)
    T.anadir(nombre + '_detras', lambda p: T.lamina('f', m, yt, uv_trasera, p, True, recorta=~visible_detras[FIL, espejo_col]), t2)
    return y


mF = CF['frente']
suelto = ndi.binary_dilation(T.oro_en('f', (370, 438, 35, 172)), iterations=INK) & mF & (Vf['pro'] < 182)      # cuerno de atrás
yf = placa_doble('frente', ndi.binary_opening(mF & ~suelto, iterations=2), 5200, 1200)
placa_doble('cuerno', ndi.binary_opening(suelto, iterations=2), 260, 200)
mF = mF & ~suelto

# --- espalda
yb = sin_puas('b', fondo('b', rellenar(Vb['h'], ndi.binary_erosion(CB['dorso'], iterations=2))), CB['dorso'])
T.anadir('dorso', lambda p: T.lamina('b', CB['dorso'], yb, T.uv('b'), p), 2000)

# --- banda de runas y láminas, delante y detrás
FUERA = {'f': np.where(mF, yf, np.nan), 'b': np.where(CB['dorso'], yb, np.nan)}      # superficie exterior visible, para meter lo demás por dentro
for nom, t in (('runas', 900), ('lama1', 650), ('lama2', 600), ('lama3', 600)):
    for k, C in (('f', CF), ('b', CB)):
        ext, h, fila = T.con_solape(C[nom], VISTA[k]['h'])
        y = sin_puas(k, fondo(k, h), ext)
        FUERA[k] = np.where(ext & (FIL >= C[nom].argmax(0)[None]), y, FUERA[k])
        T.anadir(f'{nom}_{k}', (lambda k, ext, y, fila: lambda p: T.lamina(k, ext, y, T.uv_solape(k, fila), p, canto=6))(k, ext, y, fila), t)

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


T.anadir('corona', lambda p: T.tira(f_corona, 49 if p == T.PASO_LO else 321, 6 if p == T.PASO_LO else 41, RUN), 0)
T.anadir('cupula', lambda p: T.tira(f_cupula, 65 if p == T.PASO_LO else 321, 8 if p == T.PASO_LO else 81, CUP), 0)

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


T.anadir('malla', lambda p: T.tira(f_malla, 41 if p == T.PASO_LO else 241, 6 if p == T.PASO_LO else 81, MAL), 0)
for lado in (1, -1):
    (xf, yff, zf), (xb, ybb, zb) = canto('f', CF, lado), canto('b', CB, lado)

    def f_lado(U, V_, lado=lado, xf=xf, yff=yff, xb=xb, ybb=ybb, zf=zf):
        t = np.linspace(0, 1, len(xf)); g = lambda q: np.interp(V_, t, q)
        x = g(xf) * (1 - U) + g(xb) * U + 20 * np.sin(np.pi * U) - 1.5
        P = np.stack([lado * x, g(yff) * (1 - U) + g(ybb) * U, g(zf)], -1)
        return P
    T.anadir(f'lado{lado}', (lambda f: lambda p: T.tira(f, 7 if p == T.PASO_LO else 61, 5 if p == T.PASO_LO else 61, LISO))(f_lado), 0)
    # costado: cierra el hueco entre el frente y la espalda por detrás del medallón
    fs = np.arange(372, 530, 6.0); X0 = 206.0
    yc1 = ndi.map_coordinates(yf, [fs, np.full_like(fs, EJE['f'] + lado * X0)], order=1) + 12
    yc2 = ndi.map_coordinates(yb, [fs, np.full_like(fs, EJE['b'] - lado * X0)], order=1) - 5

    def f_costado(U, V_, lado=lado, yc1=yc1, yc2=yc2, fs=fs):
        t = np.linspace(0, 1, len(fs)); g = lambda q: np.interp(V_, t, q)
        return np.stack([lado * (X0 - 3 + 24 * np.sin(np.pi * U)), g(yc1) * (1 - U) + g(yc2) * U, SUELO - g(fs)], -1)
    T.anadir(f'costado{lado}', (lambda f: lambda p: T.tira(f, 6 if p == T.PASO_LO else 61, 5 if p == T.PASO_LO else 61, LISO))(f_costado), 0)

# ------------------------------------------------------------------ dibujo de las zonas que la hoja no enseña
ACERO = np.median(Vb['col'][150:200, 250:330].reshape(-1, 3), 0); ORO_C = np.median(Vf['col'][Vf['oro']], 0)
acero = lambda w, h: T.acero(w, h, ACERO)
pegar = T.pegar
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
T.dibujar_malla(MAL, 34, 18)
for R in (RUN, CUP): T.relieve_oro(R)

# ------------------------------------------------------------------ hornear, pintar y exportar
T.marcar_boca('f', (EJE['f'] - 26, 380, EJE['f'] + 26, 425))
if '--pareja' not in sys.argv:
    T.montar('Hombrera_Leon', lambda P: P * METRO); T.pintar(); T.exportar()
    sys.exit()

# Pareja: el león mira hacia fuera. Coordenadas del hueso del brazo del maniquí (x hacia fuera, y a lo largo del brazo).
ESCALA, FONDO_K, Z0, SALE, GIRO = 1.02, 0.86, 520, 0.030, -12.0
G = np.radians(GIRO)


def al_brazo(P):
    ancho, afuera, largo = P[:, 0], -(P[:, 1] + 14) * FONDO_K, P[:, 2] - Z0
    largo = np.where(largo < 0, largo * 0.90, largo)
    x, y, z = (q * METRO * ESCALA for q in (afuera, largo, -ancho))            # ejes del estudio: x fuera, y arriba, z al frente
    x = x + SALE
    x, y = x * np.cos(G) - y * np.sin(G), x * np.sin(G) + y * np.cos(G)
    return np.stack([x, -z, y], -1)                                            # a ejes de Blender


T.montar('Hombrera_Leon', al_brazo); T.pintar()
c, s = 0.8021, 0.5972                                                          # reposo de UpperArm_L en el maniquí
T.exportar({'UpperArm_L': (np.array([[c, 0, -s, .1879], [0, 1, 0, .004], [s, 0, c, 1.6314], [0, 0, 0, 1]]), False),
            'UpperArm_R': (np.array([[c, 0, s, -.1879], [0, 1, 0, .004], [-s, 0, c, 1.6314], [0, 0, 0, 1]]), True)})
