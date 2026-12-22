"""Piel de orco para la cabeza del estudio, sacada de la hoja de diseño (referencias/orco/cabeza.webp, vistas de frente y de perfil).

La hoja se proyecta sobre la cabeza ya con su forma de orco. Salen tres láminas en la plantilla de la cara:
  piel_orco.webp     color relativo al tono de la piel, en raíz: tono = piel × 2 × (valor / 255)²
  pelo_orco.webp     dónde nace el pelo
  relieve_orco.webp  arrugas y poros en relieve

Uso: python tools/blender/crear_piel_orco.py cabeza.glb relieve_hombre.webp salida/
"""
import json, os, struct, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

GLB, REL, SAL = sys.argv[1:4]; N = 1024; AQUI = os.path.dirname(os.path.abspath(__file__))
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
b = open(GLB, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); B = b[28 + n:]
CO = {5126: '<f4', 5123: '<u2'}


def dato(i):
    a = j['accessors'][i]; k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[a['type']]; v = lambda q, t, c, w: np.frombuffer(B, t, c * w, j['bufferViews'][q]['byteOffset']).reshape(-1, w).astype(float)
    x = v(a['bufferView'], CO[a['componentType']], a['count'], k).copy() if 'bufferView' in a else np.zeros((a['count'], k))
    if 'sparse' in a: s = a['sparse']; x[v(s['indices']['bufferView'], '<u2', s['count'], 1)[:, 0].astype(int)] = v(s['values']['bufferView'], '<f4', s['count'], k)
    return x


# ---------------------------------------------------- posición y normal (cabeza de orco) de cada píxel de la plantilla
POS, NOR, HAY, OREJA = np.zeros((N, N, 3)), np.zeros((N, N, 3)), np.zeros((N, N), bool), np.zeros((N, N), bool)
for m in j['meshes'][:2]:
    p = m['primitives'][0]; nom = m['extras']['targetNames']; P = sum((dato(p['targets'][nom.index(k)]['POSITION']) for k in ('orco+', 'oreja_elfo+')), dato(p['attributes']['POSITION'])); U, T = dato(p['attributes']['TEXCOORD_0']) * N - .5, dato(p['indices']).astype(int).reshape(-1, 3)
    _, inv = np.unique(np.round(P * 2e5), axis=0, return_inverse=True); inv = inv.reshape(-1); fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); V = np.zeros((inv.max() + 1, 3))
    for c in range(3): np.add.at(V, inv[T[:, c]], fn)
    V = (V / np.maximum(np.linalg.norm(V, axis=1), 1e-12)[:, None])[inv]
    for t in T:
        X, Y = U[t].T; a = (X[1] - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (Y[1] - Y[0])
        if abs(a) < 1e-9: continue
        x0, x1, y0, y1 = max(int(X.min()), 0), min(int(X.max()) + 1, N - 1), max(int(Y.min()), 0), min(int(Y.max()) + 1, N - 1); gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        w1 = ((gx - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (gy - Y[0])) / a; w2 = ((X[1] - X[0]) * (gy - Y[0]) - (gx - X[0]) * (Y[1] - Y[0])) / a; w0 = 1 - w1 - w2; k = (w0 > -.02) & (w1 > -.02) & (w2 > -.02); s = np.s_[y0:y1 + 1, x0:x1 + 1]
        for M, Q in ((POS, P), (NOR, V)): M[s][k] = (w0[..., None] * Q[t[0]] + w1[..., None] * Q[t[1]] + w2[..., None] * Q[t[2]])[k]
        HAY[s] |= k; OREJA[s] = np.where(k, m['name'] == 'Orejas', OREJA[s])
ix = tuple(ndi.distance_transform_edt(~HAY, return_distances=False, return_indices=True)); POS, NOR, OREJA = POS[ix], NOR[ix], OREJA[ix]; X, Y, Z = POS[..., 0] * 1e3, POS[..., 1] * 1e3, POS[..., 2] * 1e3; aX = np.abs(X)

# ---------------------------------------------------- la hoja: milímetros a píxeles (ojos a 122,5 mm; 1,148 mm por píxel)
lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055)**2.4); HO = Image.open(os.path.join(AQUI, 'referencias', 'orco', 'cabeza.webp')).convert('RGBA'); K = 1.148
ALFA = np.asarray(HO)[..., 3] > 250; H = lin(np.asarray(HO.convert('RGB')) / 255.); fr = lambda x, y: (20 + 590 / 4 + x / K, 60 + 582 / 4 - (y - 122.5) / K); la = lambda z, y: (350 + 545 / 4 - z / K, 60 + 590 / 4 - (y - 122.5) / K)
lum = H @ (.3, .6, .1); verde = ALFA & (H[..., 1] > H[..., 2] * 1.35) & (lum > .012)          # piel (no pelo, ni metal, ni fondo)
gy, gx = np.mgrid[0:500, 0:2000]; F = lambda x, y: ((gx - fr(x, 0)[0]) * K, (fr(0, y)[1] - gy) * K)
xm, ym = (gx - fr(0, 0)[0]) * K, (fr(0, 0)[1] - gy) * K; zm, yl = (la(0, 0)[0] - gx) * K, (la(0, 0)[1] - gy) * K; de_f = gx < 330; de_l = (gx > 330) & (gx < 660)
malo = np.zeros_like(verde); malo |= de_f & (np.abs(xm) > 32) & (np.abs(xm) < 53) & (ym > 34.5) & (ym < 74); malo |= de_f & (np.abs(xm) > 24.5) & (np.abs(xm) < 33.5) & (ym > 43) & (ym < 56)          # colmillos
malo |= de_l & (zm > 96) & (zm < 122) & (yl > 34) & (yl < 74); malo |= de_f & (np.abs(xm) > 88); malo |= de_f & (np.abs(np.abs(xm) - 38) < 19) & (np.abs(ym - 121.5) < 6.2)          # y el globo del ojo
labio = de_f & (np.abs(xm) < 50) & (np.abs(ym - 41) < 14); ceja = de_f & (ym > 124) & (ym < 152) & (np.abs(xm) < 76); fosa = de_f & (np.abs(xm) < 28) & (ym > 72) & (ym < 100)
apagado = (H[..., 1] < H[..., 2] * 1.95) & (lum > .10); malo |= apagado & ((de_f & (np.abs(xm) > 52)) | (de_l & (zm > 60)))          # brillos blancos del contorno
vale = ALFA & (verde | ((labio | ceja | fosa) & (lum > .001))) & ~malo; vale &= ndi.binary_erosion(ALFA, iterations=3)
REF = np.median(H[de_f & vale & (np.abs(xm) < 45) & (((ym > 160) & (ym < 190)) | ((ym > 52) & (ym < 70)))], 0); print('tono', '#%02x%02x%02x' % tuple(int(round(255 * (c * 12.92 if c < .0031308 else 1.055 * c**(1 / 2.4) - .055))) for c in REF))


def rellena(I, w, *ss):
    """Extiende lo que vale por donde no hay dato, de cerca a lejos."""
    o, W = I * w[..., None], w.astype(float)
    for s in ss: g = ndi.gaussian_filter(I * w[..., None], (s, s, 0)); gw = ndi.gaussian_filter(w.astype(float), s); k = np.clip(gw * 3, 0, 1) * (1 - W); o += g / np.maximum(gw, 1e-6)[..., None] * k[..., None]; W += k
    return o / np.maximum(W, 1e-6)[..., None]


R = H / REF; zonas = {}
for nom, z in (('f', de_f), ('l', de_l)):
    v = vale & z; r = rellena(R, v, 1.5, 4, 10, 30); L = r @ (.3, .6, .1); gw = ndi.gaussian_filter(v.astype(float), 17); luz = ndi.gaussian_filter(L * v, 17) / np.maximum(gw, 1e-4); r = r / np.clip(luz, .15, 3)[..., None]**.86; tono = ndi.gaussian_filter(r * v[..., None], (26, 26, 0)) / np.maximum(ndi.gaussian_filter(v.astype(float), 26), 1e-4)[..., None]; tono /= np.maximum(tono @ (.3, .6, .1), .05)[..., None]; r = r / np.clip(tono, .4, 1.9)**.55          # fuera la luz de estudio; quedan pliegues y tono
    zonas[nom] = (r, ndi.gaussian_filter(v.astype(float), 1.2))
toma = lambda I, c: ndi.map_coordinates(I, [c[1], c[0]], order=1, mode='nearest')
cf = fr(X, Y); cf2 = fr(-X, Y); cl = la(Z, Y); col = lambda q, c: np.stack([toma(zonas[q][0][..., k], c) for k in range(3)], -1)
IF = .7 * col('f', cf) + .3 * col('f', cf2); IL = col('l', cl); nx, nz = np.abs(NOR[..., 0]), NOR[..., 2]; ny = NOR[..., 1]; wf = suave(.12, .45, nz) * suave(83, 73, aX) * (toma(zonas['f'][1], cf) * .7 + .3); wl = suave(.35, .75, nx) * suave(98, 78, Z) * (toma(zonas['l'][1], cl) * .8 + .2) * suave(-.75, -.35, ny) + 1e-3
ce = np.exp(-((aX - 46) / 34)**6 - ((Y - 134) / 26)**4) * (Z > 35); wl *= 1 - ce; wf = np.maximum(wf, ce)          # ceja y ojo, enteros de la vista de frente
wf = np.maximum(wf, 1e-3 * (nz > 0)); C = (IF * wf[..., None] + IL * wl[..., None]) / (wf + wl)[..., None]
cubre = suave(-6, 22, Y + .55 * np.clip(Z - 10, 0, 60)) * np.clip(suave(.03, .20, ndi.gaussian_filter(wf + wl, 4)), 0, 1) * suave(-32, -12, Y) * suave(-6, 14, Z) * suave(214, 200, Y) * ~OREJA; C = C * cubre[..., None] + 1 - cubre[..., None]
rosa = np.array([1.36, .80, 1.02]); ab = np.where(OREJA, .20 + .50 * suave(105, 150, Y) * suave(96, 118, aX), 0); ab = ndi.gaussian_filter(ab, 3); C *= 1 + (rosa - 1) * ab[..., None]          # las orejas, más rojizas hacia la punta
C *= (1 + .02 * ndi.gaussian_filter(np.random.default_rng(3).standard_normal((N, N)), 6) * 21)[..., None]

# ---------------------------------------------------- nacimiento del pelo: pico en la frente, entradas y patilla (mm, leído en las dos vistas)
yf = np.interp(aX, [0, 10, 25, 45, 58, 66, 74], [200, 202, 207, 209, 204, 192, 165]); zl = np.interp(Y, [80, 84, 103, 135, 150, 166, 185, 203, 211], [18, 21, 30, 33, 45, 56, 52, 50, 60]); az = np.random.default_rng(8)
ru = ndi.gaussian_filter(az.standard_normal((N, N)), 2.5) * 22; frontal = suave(-3, 5, Y - yf + ru) * (Z > 40); lado = suave(4, -3, Z - zl + ru) * suave(80, 90, Y) * np.where(Y < 132, suave(9, 14, Z), 1); nuca = suave(-14, -24, Z) * suave(35, 45, Y); pelo = np.clip(np.maximum(np.maximum(frontal, lado), nuca), 0, 1) * ~OREJA
g = C.clip(0, 1.99)**.5 / 2**.5; Image.fromarray(np.uint8(np.clip(pelo * 255, 0, 255) + .5)).save(os.path.join(SAL, 'pelo_orco.webp'), quality=85, method=6)
f = os.path.join(SAL, 'piel_orco.webp'); Image.fromarray(np.uint8(np.clip(g * 255, 0, 255) + .5)).save(f, quality=88, method=6); print(f, os.path.getsize(f) // 1000, 'KB')

# ---------------------------------------------------- relieve: lo oscuro de la hoja, hundido
L = np.log(np.maximum(C @ (.3, .6, .1), .05)); L = ndi.gaussian_filter(L, 1.6); D = np.clip(L - ndi.gaussian_filter(L, 16), -.5, .35); ojo = np.exp(-((aX - 38) / 21)**4 - ((Y - 121) / 9)**4); boca = np.exp(-(aX / 50)**6 - ((Y - 44) / 12)**4); cej = np.exp(-((aX - 40) / 32)**4 - ((Y - 137) / 11)**4)
A = D * 15 * (1 - .9 * np.maximum(np.maximum(ojo, boca), cej)) * cubre; dy, dx = np.gradient(A); ba = np.asarray(Image.open(REL).convert('RGB')) / 127.5 - 1.; v = np.stack([ba[..., 0] * 1.5 - dx, ba[..., 1] * 1.5 + dy, np.maximum(ba[..., 2], .2)], -1); v /= np.linalg.norm(v, axis=-1, keepdims=True)
f = os.path.join(SAL, 'relieve_orco.webp'); Image.fromarray(np.uint8(np.clip(v * 127.5 + 127.5, 0, 255))).save(f, quality=84, method=6); print(f, os.path.getsize(f) // 1000, 'KB')
