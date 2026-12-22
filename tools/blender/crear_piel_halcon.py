"""Piel del explorador para la cabeza del estudio, sacada de la hoja de diseño (referencias/halcon/cabeza.webp, vistas de frente y de perfil).

La hoja se proyecta sobre la cabeza ya con su forma ('halcon+'). La luz del dibujo se calcula con el volumen de la cara y se descuenta:
así quedan las cejas, la barba, los labios y el color de la piel, y la luz la pone el estudio. Salen tres láminas en la plantilla de la cara:
  piel_halcon.webp     color relativo al tono de la piel, en raíz: tono = piel × 2 × (valor / 255)²
  pelo_halcon.webp     cejas y patillas, aparte: el estudio las tiñe del color del pelo
  relieve_halcon.webp  poros y arrugas en relieve

Uso: python tools/blender/crear_piel_halcon.py cabeza.glb relieve_joven.webp salida/
"""
import json, os, struct, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

GLB, REL, SAL = sys.argv[1:4]; N = 1024; AQUI = os.path.dirname(os.path.abspath(__file__)); K = .489
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
b = open(GLB, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); B = b[28 + n:]; CO = {5126: '<f4', 5123: '<u2'}


def dato(i):
    a = j['accessors'][i]; k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[a['type']]; v = lambda q, t, c, w: np.frombuffer(B, t, c * w, j['bufferViews'][q]['byteOffset']).reshape(-1, w).astype(float)
    x = v(a['bufferView'], CO[a['componentType']], a['count'], k).copy() if 'bufferView' in a else np.zeros((a['count'], k))
    if 'sparse' in a: s = a['sparse']; x[v(s['indices']['bufferView'], '<u2', s['count'], 1)[:, 0].astype(int)] = v(s['values']['bufferView'], '<f4', s['count'], k)
    return x


def pinta(P2, prof, T, at, ancho, alto):
    """Triángulos en 2D con el dato 'at' por vértice; si hay profundidad, gana el más cercano."""
    O, Z, HAY = np.zeros((alto, ancho, at.shape[1])), np.full((alto, ancho), -1e9), np.zeros((alto, ancho), bool); e = -.02 if prof is None else -1e-6
    for t in T:
        X, Y = P2[t].T; a = (X[1] - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (Y[1] - Y[0])
        x0, x1, y0, y1 = max(int(X.min()), 0), min(int(X.max()) + 1, ancho - 1), max(int(Y.min()), 0), min(int(Y.max()) + 1, alto - 1)
        if abs(a) < 1e-9 or x0 > x1 or y0 > y1: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); w1 = ((gx - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (gy - Y[0])) / a; w2 = ((X[1] - X[0]) * (gy - Y[0]) - (gx - X[0]) * (Y[1] - Y[0])) / a; w0 = 1 - w1 - w2; s = np.s_[y0:y1 + 1, x0:x1 + 1]
        k = (w0 >= e) & (w1 >= e) & (w2 >= e); z = 0 if prof is None else w0 * prof[t[0]] + w1 * prof[t[1]] + w2 * prof[t[2]]; k &= z > Z[s] if prof is not None else True
        Z[s] = np.where(k, z, Z[s]); O[s][k] = (w0[..., None] * at[t[0]] + w1[..., None] * at[t[1]] + w2[..., None] * at[t[2]])[k]; HAY[s] |= k
    return O, HAY


# ---------------------------------------------------- la cabeza con su forma: posición y normal, en la plantilla y en cada vista de la hoja
mallas = []
for m in j['meshes'][:2]:
    p = m['primitives'][0]; P = dato(p['attributes']['POSITION']); R = P.copy(); P = (P + dato(p['targets'][m['extras']['targetNames'].index('halcon+')]['POSITION'])) * 1e3; T = dato(p['indices']).astype(int).reshape(-1, 3); _, inv = np.unique(np.round(R * 2e5), axis=0, return_inverse=True); inv = inv.reshape(-1)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); V = np.zeros((inv.max() + 1, 3)); [np.add.at(V, inv[T[:, c]], fn) for c in range(3)]; mallas.append((P, (V / np.maximum(np.linalg.norm(V, axis=1), 1e-12)[:, None])[inv], T, dato(p['attributes']['TEXCOORD_0']) * N - .5))
PN, HAY, OREJA = np.zeros((N, N, 6)), np.zeros((N, N), bool), np.zeros((N, N), bool)
for i, (P, V, T, U) in enumerate(mallas): o, h = pinta(U, None, T, np.concatenate([P, V], 1), N, N); PN[h] = o[h]; HAY |= h; OREJA = np.where(h, i == 1, OREJA)
ix = tuple(ndi.distance_transform_edt(~HAY, return_distances=False, return_indices=True)); PN, OREJA = PN[ix], OREJA[ix]; X, Y, Z = PN[..., 0], PN[..., 1], PN[..., 2]; NOR = PN[..., 3:]; aX = np.abs(X)

lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055)**2.4); HO = Image.open(os.path.join(AQUI, 'referencias', 'halcon', 'cabeza.webp')).convert('RGBA'); LUM = np.array((.3, .6, .1))
fr = lambda x, y: (341 + x / K, 377 - (y - 122.4) / K); la = lambda z, y: (746 - (z - 123) / K, 377.5 - (y - 122.4) / K); ANCHO, ALTO, Y0 = 440, 560, 180
RECORTE = {'f': 121, 'l': 690}; vistas = {}          # el recorte de frente queda centrado en la nariz: así se puede reflejar


def sh(n): x, y, z = n[..., 0], n[..., 1], n[..., 2]; return np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], -1)


def rellena(I, w, *ss):
    """Extiende lo que vale por donde no hay dato, de cerca a lejos."""
    o, W = I * w[..., None], w.astype(float)
    for s in ss: g = ndi.gaussian_filter(I * w[..., None], (s, s, 0)); gw = ndi.gaussian_filter(w.astype(float), s); k = np.clip(gw * 3, 0, 1) * (1 - W); o += g / np.maximum(gw, 1e-6)[..., None] * k[..., None]; W += k
    return o / np.maximum(W, 1e-6)[..., None]


borra = lambda I, w, s: ndi.gaussian_filter(I * w[..., None], (s, s, 0)) / np.maximum(ndi.gaussian_filter(w.astype(float), s), 1e-4)[..., None]
REF = None
for q in 'fl':
    x0 = RECORTE[q]; A = np.asarray(HO.crop((x0, Y0, x0 + ANCHO, Y0 + ALTO))); H = lin(A[..., :3] / 255.); L = H @ LUM; ALFA = ndi.binary_erosion(A[..., 3] > 250, iterations=3)
    P, V, T, _ = mallas[0]; p = np.stack(fr(P[:, 0], P[:, 1]) if q == 'f' else la(P[:, 2], P[:, 1]), 1) - (x0, Y0); G, h = pinta(p, P[:, 2] if q == 'f' else P[:, 0], T, np.concatenate([P, V], 1), ANCHO, ALTO); x, y, z = G[..., 0], G[..., 1], G[..., 2]; NI = np.stack([ndi.gaussian_filter(G[..., 3 + c], 1.5) for c in range(3)], -1); NI /= np.maximum(np.linalg.norm(NI, axis=-1, keepdims=True), 1e-6); ax = np.abs(x)
    ojo = np.exp(-((ax - 37) / 22)**4 - ((y - 121) / 9)**4) > .35; ceja = (np.abs(ax - 41) < 37) & (np.abs(y - 136) < 14) & (z > 58); boca = (ax < 36) & (np.abs(y - 42) < 11); barba = (y < 62) | ((y < 85) & (z < 60)); fosa = (ax < 23) & (np.abs(y - 72) < 8)
    # mechones sueltos sobre la frente y pelo: lo mucho más oscuro que su alrededor, por encima de las cejas
    alto_ = (y > 148) | ((q == 'l') & (y > 124) & (z < 86) & (z > 40) & ~ceja); med = ndi.median_filter(L, 31); mechon = ndi.binary_dilation(alto_ & (L < med * .86), iterations=3); pelo = (L < .10) & (alto_ | (z < 62) & (y > 78)); pelo = ndi.binary_dilation(pelo, iterations=4) & (alto_ | (z < 66) & (y > 76))
    sat = 1 - H.min(-1) / np.maximum(H.max(-1), 1e-4); rim = (sat < .40) & (L > .22) & ((ax > 52) if q == 'f' else (z > 88)) & ~boca; cejas = ndi.binary_dilation(ndi.binary_opening(ceja & (L < ndi.median_filter(L, 61) * .62) & (y > 129 - .10 * np.abs(ax - 37)), iterations=1), iterations=3); vale = ALFA & h & ~cejas & ~mechon & ~pelo & ~ndi.binary_dilation(rim, iterations=3); lm = ndi.median_filter(L, 41); brillo = (L > lm * 1.16) & (sat < ndi.median_filter(sat, 41) - .035) & ~boca & ~(ojo | (ax < 26)) & (y < 150); vale &= ~ndi.binary_dilation(ndi.binary_opening(brillo, iterations=1), iterations=5); vale &= (NI[..., 2] > .16) if q == 'f' else (NI[..., 0] > .10)
    piel = vale & ~(ojo | ceja | boca | barba | fosa); M = sh(NI[piel]); r_ = np.eye(9) * len(M) * .004; r_[0, 0] = 0; co = np.linalg.solve(M.T @ M + r_, M.T @ L[piel]); luz = sh(NI) @ co; med_ = np.median(luz[piel]); luz = np.clip(luz / med_, .45, 1.9)          # la luz del dibujo, como función de hacia dónde mira la piel
    if REF is None: c = piel & (ax < 60); REF = np.median((H / luz[..., None])[c], 0); print('tono', '#%02x%02x%02x' % tuple(int(round(255 * (c * 12.92 if c < .0031308 else 1.055 * c**(1 / 2.4) - .055))) for c in REF))
    I = rellena(H / luz[..., None]**.92 / REF, vale, 1.5, 4, 10, 30)
    pelos = np.clip((1 - (H @ LUM) / np.maximum(luz, .4) / (REF @ LUM) / np.maximum(I @ LUM, .3)) * 1.25 - .12, 0, 1) * (cejas if q == 'f' else pelo & ~ndi.binary_erosion(y > 170, iterations=2))
    # lo que aún quede de luz a lo grande: se iguala donde sólo hay piel; donde hay barba se respeta
    base = borra(I, piel, 16); peso = np.clip(ndi.gaussian_filter(piel.astype(float), 16) * 2.2, 0, 1); resto = np.clip(base @ LUM, .55, 1.6); I = I / (1 + (resto - 1) * (peso * .75))[..., None]
    E = ndi.gaussian_filter(I @ LUM, 9); I = I / np.maximum(1, E / 1.05)[..., None]**.85
    if q == 'l': g = np.median((I @ LUM)[piel]); I = I / g; tn = np.median(I[piel], 0); I = I / (tn / (tn @ LUM))**.8
    if q == 'f':          # las dos mitades con la misma luz: la sombra a un lado de la nariz no es piel
        E = np.maximum(ndi.gaussian_filter(I, (7, 7, 0)), .02); R = E[:, ::-1]; a, c = np.maximum(E @ LUM, R @ LUM), np.minimum(E @ LUM, R @ LUM); I = I / E * (E + R) / ((E + R) @ LUM)[..., None] * (a * .68 + c * .32)[..., None]
    vistas[q] = (I, ndi.gaussian_filter((vale | cejas).astype(float), 2.), pelos)

toma = lambda I, c, q: ndi.map_coordinates(I, [c[1] - Y0, c[0] - RECORTE[q]], order=1, mode='nearest'); col = lambda q, c: np.stack([toma(vistas[q][0][..., k], c, q) for k in range(3)], -1)
cf, cl = fr(X, Y), la(Z, Y); IF, IL = col('f', cf), col('l', cl); nx, ny, nz = np.abs(NOR[..., 0]), NOR[..., 1], NOR[..., 2]
wf = suave(.22, .55, nz) * suave(74, 60, aX) * (toma(vistas['f'][1], cf, 'f') * .95 + .05); wl = suave(.30, .70, nx) * suave(100, 82, Z) * (toma(vistas['l'][1], cl, 'l') * .95 + .05) * suave(-.85, -.4, ny)
cen = np.maximum(np.exp(-(aX / 56)**8) * suave(62, 80, Z) * suave(0, 12, Y), np.exp(-(aX / 72)**14 - ((Y - 128) / 26)**4) * suave(40, 56, Z)); wl *= 1 - cen; wf = np.maximum(wf, cen * .9) + 1e-4 * (nz > 0); wl += 1e-4; g = 5; wf, wl = ndi.gaussian_filter(wf, g), ndi.gaussian_filter(wl, g)          # ojos, cejas, nariz y boca, enteros de la vista de frente
C = (IF * wf[..., None] + IL * wl[..., None]) / (wf + wl)[..., None]; hay = suave(.10, .45, wf + wl) * ~OREJA * HAY * (Z > 0); C = C * hay[..., None] + rellena(C, (hay > .8) & (Y > -4), 4, 12, 30) * (1 - hay[..., None])          # lo que no mira ni al frente ni al lado se rellena con lo de alrededor
E = ndi.gaussian_filter(C @ LUM, 13); zona = suave(38, 50, aX) * suave(50, 66, Y) * suave(116, 104, Y) * suave(20, 34, Z) * ~OREJA; C *= (1 + (np.maximum(1, .95 / np.maximum(E, .3)) - 1) * zona)[..., None]          # la mejilla, sin la sombra del pómulo
cubre = suave(-12, 4, Y - .16 * np.clip(70 - Z, 0, 60)) * suave(4, 26, Z) * suave(196, 180, Y) * ~OREJA; cubre = ndi.gaussian_filter(cubre, 4) * ~OREJA
bajo = suave(16, -6, Y) * suave(4, 50, Z) * ~OREJA; sombra = np.array([.80, .74, .70]); som = 1 + (sombra - 1) * (bajo * suave(-34, -14, Y))[..., None]          # la barba sigue bajo la barbilla
C = C * cubre[..., None] + som * (1 - cubre[..., None]); C = np.where(OREJA[..., None], [1.10, .93, .92], C)
gy, gx = np.mgrid[0:N, 0:N]; dentro = np.maximum(suave(.45, .10, nz) * (aX < 36) * (np.abs(Y - 42.5) < 7) * (Z > 80), (gx < 200) & (gy > 860)); C *= (1 - ndi.gaussian_filter(dentro * 1., 1)[..., None] * np.array([.55, .72, .72]))          # el interior de la boca, oscuro
l_ = (C @ LUM)[..., None]; C = l_ + (C - l_) * .86
pe = np.maximum(toma(vistas['f'][2], cf, 'f') * (Z > 50) * suave(71, 66, aX), toma(vistas['l'][2], cl, 'l') * suave(3, -3, Z - np.interp(Y, [82, 92, 102, 112, 122, 131, 141, 151], [20, 32, 36, 39, 40, 38, 33, 30])) * suave(6, 12, Z) * suave(166, 150, Y) * suave(72, 80, Y) * (nx > .3)) * ~OREJA; f = os.path.join(SAL, 'pelo_halcon.webp'); Image.fromarray(np.uint8(pe * 255)).save(f, quality=88, method=6); print(f, os.path.getsize(f) // 1000, 'KB')
g = np.clip(C, 0, 1.99)**.5 / 2**.5; f = os.path.join(SAL, 'piel_halcon.webp'); Image.fromarray(np.uint8(np.clip(g * 255, 0, 255) + .5)).save(f, quality=92, method=6); print(f, os.path.getsize(f) // 1000, 'KB')

# ---------------------------------------------------- relieve: lo oscuro y fino de la hoja, un poco hundido
L = np.log(np.maximum(C @ LUM, .05)); D = np.clip(ndi.gaussian_filter(L, .8) - ndi.gaussian_filter(L, 7), -.35, .3); ojo = np.exp(-((aX - 37) / 22)**4 - ((Y - 121) / 9)**4); boca = np.exp(-(aX / 36)**6 - ((Y - 42) / 10)**4); cej = np.exp(-((aX - 39) / 33)**4 - ((Y - 136) / 10)**4)
A = D * 5 * (1 - .9 * np.maximum(np.maximum(ojo, boca), cej)) * cubre * (1 - .55 * suave(62, 45, Y)); dy, dx = np.gradient(A); ba = np.asarray(Image.open(REL).convert('RGB')) / 127.5 - 1.; v = np.stack([ba[..., 0] - dx, ba[..., 1] + dy, np.maximum(ba[..., 2], .2)], -1); v /= np.linalg.norm(v, axis=-1, keepdims=True)
f = os.path.join(SAL, 'relieve_halcon.webp'); Image.fromarray(np.uint8(np.clip(v * 127.5 + 127.5, 0, 255))).save(f, quality=84, method=6); print(f, os.path.getsize(f) // 1000, 'KB')
