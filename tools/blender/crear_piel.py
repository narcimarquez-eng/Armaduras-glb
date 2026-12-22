"""Capas de la piel para la cabeza de crear_cabeza.py (misma plantilla de textura). El estudio las combina con el tono elegido.

  piel_hombre / piel_mujer / piel_mayor   color relativo a la piel (170 = igual que el tono elegido), de las láminas CC0 de MakeHuman
  relieve_joven / relieve_mayor           mapa de normales: poros, labios y arrugas
  capas_pelo   R cejas finas, G cejas normales, B cejas pobladas
  capas_barba  R barba completa, G perilla y bigote, B cuero cabelludo
  capas_color  R labios, G sombra de ojos, B rubor
  capas_extra  R cejas en ángulo, G línea de ojos, B cejas élficas
  marcas.json  cicatrices, pinturas y tatuajes como trazos sobre la plantilla

Uso: python tools/blender/crear_piel.py cabeza.glb carpeta_laminas salida/ [--solo-elfica]      (carpeta_laminas: skin_*_bare.jpg del paquete 'ara3d-data' de npm, CC0)
"""
import json, os, struct, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import LinearNDInterpolator

GLB, LAM, SAL = [a for a in sys.argv[1:] if a[:2] != '--']; os.makedirs(SAL, exist_ok=True); N = 1024
rng = np.random.default_rng(5); suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
b = open(GLB, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); B = b[28 + n:]


def dato(i):
    a = j['accessors'][i]; k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[a['type']]; v = j['bufferViews'][a['bufferView']]; return np.frombuffer(B, {5126: '<f4', 5123: '<u2'}[a['componentType']], a['count'] * k, v['byteOffset']).reshape(-1, k).astype(float)


# ---------------------------------------------------- mapa de posición: qué punto de la cabeza cae en cada píxel
POS = np.zeros((N, N, 3)); HAY = np.zeros((N, N), bool); OIDO = np.zeros((N, N)); XY, UVF = [], []
for m in j['meshes'][:2]:
    p = m['primitives'][0]; P, U, Nn, T = dato(p['attributes']['POSITION']), dato(p['attributes']['TEXCOORD_0']) * N - .5, dato(p['attributes']['NORMAL']), dato(p['indices']).astype(int).reshape(-1, 3)
    if m['name'] == 'Cabeza':
        q = (Nn[:, 2] > .05) & (P[:, 2] > .03) & (U[:, 1] < .97 * N); XY.append(P[q, :2]); UVF.append(U[q])
    for t in T:
        X, Y = U[t].T; a = (X[1] - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (Y[1] - Y[0])
        if abs(a) < 1e-9: continue
        x0, x1, y0, y1 = max(int(X.min()), 0), min(int(X.max()) + 1, N - 1), max(int(Y.min()), 0), min(int(Y.max()) + 1, N - 1); gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        w1 = ((gx - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (gy - Y[0])) / a; w2 = ((X[1] - X[0]) * (gy - Y[0]) - (gx - X[0]) * (Y[1] - Y[0])) / a; w0 = 1 - w1 - w2; k = (w0 > -.02) & (w1 > -.02) & (w2 > -.02)
        POS[y0:y1 + 1, x0:x1 + 1][k] = (w0[..., None] * P[t[0]] + w1[..., None] * P[t[1]] + w2[..., None] * P[t[2]])[k]; HAY[y0:y1 + 1, x0:x1 + 1] |= k; OIDO[y0:y1 + 1, x0:x1 + 1][k] = m['name'] == 'Orejas'
ix = ndi.distance_transform_edt(~HAY, return_distances=False, return_indices=True); POS = POS[tuple(ix)]; X, Y, Z = np.abs(POS[..., 0]), POS[..., 1], POS[..., 2]
AUV = LinearNDInterpolator(np.concatenate(XY), np.concatenate(UVF))            # de (x, y) de frente a píxel
OJ = [x for x in j['nodes'] if 'extras' in x][0]['extras']['ojos']['base'][0]; ox, oy = OJ[:2]; print('cubierto', HAY.mean().round(3), 'ojo', OJ)

# ---------------------------------------------------- láminas CC0 llevadas a la plantilla (inversa de uv_cara)
u, v = np.meshgrid((np.arange(N) + .5) / N, (np.arange(N) + .5) / N); q = np.clip((u - .5) / .5 / .985, -1, 1); la = np.sign(q) * np.sinh(np.abs(q) * 2.1) / np.sinh(2.1) * .345 + .4835; lb = .635 + .363 * np.clip((v - .01) / .98, 0, 1) ** (1 / 1.55)


def lamina(f):
    I = np.asarray(Image.open(os.path.join(LAM, f'skin_{f}.jpg')).convert('RGB')).astype(float); H = I.shape[0]; return np.stack([ndi.map_coordinates(I[..., c], [(1 - la) * H - .5, lb * H - .5], order=3, mode='nearest') for c in range(3)], -1).clip(1, 255)


rz = lambda s, a=1.: ndi.gaussian_filter(rng.standard_normal((N, N)), s) * s * 3.5 * a
def guarda(a, f, q=88):
    if '--solo-elfica' in sys.argv and f != 'capas_extra.webp': return
    Image.fromarray(np.clip(a, 0, 255).astype('uint8')).save(os.path.join(SAL, f), quality=q, method=6, exact=True); print(f, os.path.getsize(os.path.join(SAL, f)) // 1000, 'KB')


altura = Y + .004 - np.where(Z < 0, .050 - .20 * np.clip(-Z - .03, 0, .05), .050 - .62 * np.clip(Z, 0, .11)); cuello = suave(.016, -.008, altura); borde = np.clip(ndi.distance_transform_edt(HAY) / 6, 0, 1)
lum = {}
for nom, f in (('hombre', 'young_caucasian_male_bare'), ('mujer', 'young_caucasian_female_bare'), ('mayor', 'old_caucasian_male_bare')):
    I = lamina(f); cara = HAY & (X < .06) & (Z > .06) & (Y > .02) & (Y < .16); ref = np.median(I[cara], 0); R = I / ref
    R = R * (1 - cuello[..., None]) + cuello[..., None]                  # el cuello acaba en el tono liso del cuerpo
    L = R.mean(-1); lum[nom] = L; lejos = np.maximum(suave(.135, .160, Y), suave(.056, .078, X)) * (1 - .6 * np.exp(-((X - .108) / .012) ** 2 - ((Y - .1) / .035) ** 2)); plano = ndi.gaussian_filter(R, (45, 45, 0)); R = R * (1 - lejos[..., None]) + R / plano * lejos[..., None]; fina = L - ndi.gaussian_filter(L, 5); R = R + fina[..., None] * .8; R = R * (1 - np.array([.02, .10, .13]) * (suave(.094, .100, X) * suave(.03, .01, Z) * suave(.05, .06, Y) * suave(.16, .14, Y))[..., None])                                         # un poco más de nitidez
    R *= (1 + .010 * rz(1.2) + .010 * rz(5) + .010 * rz(28))[..., None]; R[..., 1:] *= (1 - .008 * rz(14))[..., None]                       # moteado de la piel
    F = ndi.gaussian_filter(R, (8, 8, 0)); F = R[tuple(ix)]; R = np.where(HAY[..., None], R, F); R[int(.95 * N):, :int(.05 * N)] = (.42, .2, .17); guarda(R * 170, f'piel_{nom}.webp', 86)

# ---------------------------------------------------- relieve
poro = -np.clip(ndi.gaussian_filter(rng.random((N, N)) ** 14, .9) * 9, 0, 1.2); zp = .45 + .9 * np.exp(-((X - .022) / .03) ** 2 - ((Y - .085) / .035) ** 2) + .3 * suave(.03, .0, X) * suave(.14, .16, Y)
for nom, L, k in (('joven', lum['hombre'], 2.2), ('mayor', lum['mayor'], 7.5)):
    det = ndi.gaussian_filter(L, .8) - ndi.gaussian_filter(L, 9); ojo_ = np.exp(-((X - ox) / .021) ** 4 - ((Y - oy) / .010) ** 4); boca = np.exp(-(X / .026) ** 4 - ((Y - .036) / .014) ** 4)
    H = (det * k * (1 - .8 * np.maximum(ojo_, boca)) + poro * .10 * zp + .05 * rz(1.1) * .5 + .035 * rz(2.4)) * borde * (1 - cuello); dy, dx = np.gradient(H); nz = np.stack([-dx * 3.2, dy * 3.2, np.ones_like(H)], -1); nz /= np.linalg.norm(nz, axis=-1, keepdims=True); guarda(nz * 127.5 + 127.5, f'relieve_{nom}.webp', 82)

# ---------------------------------------------------- pelo dibujado hebra a hebra (a doble tamaño)
S2 = 2


def hebras(lista):
    im = Image.new('L', (N * S2, N * S2)); d = ImageDraw.Draw(im)
    T = np.stack([l[0] for l in lista])
    for s in (1, -1):
        Q = AUV((T * [s, 1]).reshape(-1, 2)).reshape(T.shape)
        for q, (_, w, t) in zip(Q, lista):
            if not np.isnan(q).any(): d.line([tuple(p) for p in (q + .5) * S2], fill=int(255 * t), width=w)
    return np.asarray(im.resize((N, N), Image.LANCZOS)).astype(float)


def ceja(alto, grueso, n, ang, largo=.0085):
    """Curva de la ceja (de dentro a fuera) con pelos que suben en el arranque y se tumban hacia la sien."""
    K = np.array([[ox - .0215, oy + .0165 - ang * .0040], [ox - .008, oy + .0205 - ang * .0005], [ox + .007, oy + .0225 + ang * .0030], [ox + .0215, oy + .0150 + ang * .0035]]); K[:, 1] += alto - .0018; L = []
    for _ in range(n):
        t = rng.random() ** .92; c = [np.interp(t, [0, .33, .68, 1], K[:, k]) for k in (0, 1)]; c[1] += .0014 * np.sin(t * np.pi); g = grueso * (.75 + .5 * np.sin(np.clip(t * 1.25, 0, 1) * np.pi)) * (1 - .75 * suave(.6, 1, t)); o = rng.uniform(-1, 1)
        a = np.radians(np.interp(t, [0, .2, .6, 1], [84, 48, 14, -22]) - o * 20 + rng.normal(0, 8)); l = largo * rng.uniform(.6, 1.1) * (1 - .35 * t); s = np.linspace(0, 1, 6)[:, None]; a2 = a - np.radians(20) * s
        L.append((np.array(c) + [0, o * g] + s * l * np.concatenate([np.cos(a2), np.sin(a2)], 1), int(rng.integers(2, 4)), rng.uniform(.8, 1)))
    return hebras(L)


def con_base(H, f): return np.clip(H + ndi.gaussian_filter(H, 5) * f, 0, 255)


C = [con_base(ceja(-.0005, .0011, 260, .3), .5), con_base(ceja(0, .0021, 520, .2), .6), con_base(ceja(.0002, .0028, 820, .1, .0095), .7), con_base(ceja(.0004, .0019, 520, .85), .6)]; guarda(np.stack(C[:3], -1), 'capas_pelo.webp', 90)


def ceja_elfica():
    """Larga, fina y casi recta, calcada de la hoja de diseño. Se dibuja sobre la cara ya con sus formas de elfa y de ahí pasa a la plantilla."""
    az = np.random.default_rng(21); m = [m for m in j['meshes'] if m['name'] == 'Cabeza'][0]; p = m['primitives'][0]; P, U = dato(p['attributes']['POSITION']).copy(), dato(p['attributes']['TEXCOORD_0']) * N - .5; Nn = dato(p['attributes']['NORMAL'])
    for nom, f in (('mujer+', .7), ('nariz_ancha-', .4), ('elfico+', 1.)):
        a = j['accessors'][p['targets'][m['extras']['targetNames'].index(nom)]['POSITION']]['sparse']; v = lambda q, t, k: np.frombuffer(B, t, a['count'] * k, j['bufferViews'][q['bufferView']]['byteOffset']).reshape(-1, k); P[v(a['indices'], '<u2', 1)[:, 0]] += v(a['values'], '<f4', 3) * f
    q = (Nn[:, 2] > .05) & (P[:, 2] > .03) & (U[:, 1] < .97 * N); uv_ = LinearNDInterpolator(P[q, :2], U[q]); K = np.array([[12.5, 126.2], [24, 130.4], [38, 134.2], [50, 135.6], [57, 134], [64, 130]]) / 1e3; tk = np.array([0, .24, .52, .74, .87, 1]); im = Image.new('L', (N * 3, N * 3)); d = ImageDraw.Draw(im)
    for _ in range(900):
        t = az.random() ** .95; c = np.array([np.interp(t, tk, K[:, k]) for k in (0, 1)]); g = .0021 * np.interp(t, [0, .12, .5, .8, 1], [.75, 1.05, 1, .62, .15]); o = az.uniform(-1, 1); a = np.radians(np.interp(t, [0, .12, .5, .8, 1], [62, 38, 18, -8, -28]) - o * 12 + az.normal(0, 5)); l = .0068 * az.uniform(.6, 1.1) * (1 - .35 * t); r = np.linspace(0, 1, 6)[:, None]; a2 = a - np.radians(10) * r
        L = c + [0, o * g] + r * l * np.concatenate([np.cos(a2), np.sin(a2)], 1)
        for sg in (1, -1):
            w = uv_(L * [sg, 1])
            if not np.isnan(w).any(): d.line([tuple(x) for x in (w + .5) * 3], fill=int(255 * az.uniform(.7, 1)), width=int(az.integers(2, 5)))
    H = np.asarray(im.resize((N, N), Image.LANCZOS)).astype(float); return np.clip(H + ndi.gaussian_filter(H, 4) * .55, 0, 255)


if '--solo-elfica' in sys.argv:                  # sólo cambia esa ceja; lo demás se deja como está
    E = np.array(Image.open(os.path.join(SAL, 'capas_extra.webp')).convert('RGB')).astype(float); E[..., 2] = ceja_elfica(); guarda(E, 'capas_extra.webp', 92); sys.exit()

# ---------------------------------------------------- zonas
ruido = .5 + .5 * np.clip(rz(9), -1, 1); by = .036                                                                       # línea de la boca
mejilla = .040 + (X / .092) ** 1.6 * .070; labio = np.exp(-(X / .0265) ** 6 - ((Y - by) / .0105) ** 6)
completa = suave(.010, -.010, Y - mejilla) * suave(.000, .030, Z) * suave(-.052, -.022, Y); pat = suave(.082, .092, X) * suave(-.004, .010, Z) * suave(.040, .018, Z) * suave(.128, .110, Y) * suave(.03, .06, Y)
bigote = suave(.034, .024, X) * suave(by + .004, by + .008, Y) * suave(by + .0235, by + .016, Y + X * .10) * (Z > .06); mosca = suave(.030, .017, X - .25 * np.clip(.02 - Y, 0, .03)) * suave(by - .006, by - .011, Y) * suave(-.040, -.020, Y) * (Z > .05); comis = suave(.0055, .002, np.abs(X - .031)) * suave(by + .012, by, Y) * suave(by - .03, by - .010, Y) * (Z > .05)
limpia = 1 - suave(.25, .7, labio); barba = np.clip(np.maximum.reduce([completa, pat, bigote]) * (.86 + .2 * ruido), 0, 1) * limpia; perilla = np.clip(np.maximum.reduce([bigote, mosca, comis]) * (.86 + .2 * ruido), 0, 1) * limpia
linea = .172 - (X / .115) ** 2 * .010; zl = np.interp(Y, [.085, .10, .125, .15, .17], [.020, .030, .040, .048, .058]) - .010 * ruido; cuero = np.maximum(suave(linea + .013, linea + .028, Y) * (Z > .03), suave(zl, zl - .010, Z) * suave(.080, .094, Y)); cuero = (1 - ndi.gaussian_filter(OIDO, 2)) * np.maximum(cuero, suave(.0, -.02, Z) * suave(.034, .052, Y + ruido * .006)); barba, perilla = barba * (1 - .85 * cuello), perilla * (1 - cuello)
guarda(np.stack([barba * 255, perilla * 255, np.clip(cuero, 0, 1) * 255], -1), 'capas_barba.webp', 88)
I = lamina('young_caucasian_female_bare'); rojo = I[..., 0] / (I[..., 1] + 1); rojo = rojo / np.median(rojo[HAY & (X < .05) & (Y > .0) & (Y < .10) & (Z > .06)]); labios = suave(1.04, 1.13, ndi.gaussian_filter(rojo, 2)) * np.exp(-(X / .031) ** 8 - ((Y - by) / .020) ** 8); labios = ndi.grey_closing(labios, 15)
d = np.hypot((X - ox) / .0235, (Y - oy - .004) / .0135); sombra = suave(1.15, .45, d) * suave(oy - .006, oy + .002, Y) * HAY * (Z > .06); rubor = np.exp(-((X - .052) / .020) ** 2 - ((Y - .078 - (X - .052) * .5) / .014) ** 2) * (Z > .03)
par_ = np.abs(np.hypot((X - ox) / .0165, (Y - oy) / .0075) - 1); raya = suave(.30, .05, par_) * (.45 + .55 * (Y > oy)) * HAY * (Z > .06)
# nada va en el canal alfa: el navegador borra el color donde vale 0
guarda(np.stack([labios * 255, sombra * 255, rubor * 255], -1), 'capas_color.webp', 88); guarda(np.stack([C[3], raya * 255, ceja_elfica()], -1), 'capas_extra.webp', 90)

# ---------------------------------------------------- marcas: trazos [x, y, ancho] en coordenadas de frente → plantilla
mm = lambda *p: [[x, y] for x, y in p]


def curva(K, n=26):
    K = np.array(K, float); t = np.linspace(0, len(K) - 1, n); i = np.clip(t.astype(int), 0, len(K) - 2); f = (t - i)[:, None]; P = np.vstack([2 * K[0] - K[1], K, 2 * K[-1] - K[-2]]); p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
    return .5 * (2 * p1 + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * f ** 3)


def trazo(K, a, b=None, perf='huso', jit=0):
    """Polígono de una pincelada de ancho a…b que sigue la curva K."""
    c = curva(K); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; n_ = np.stack([-T[:, 1], T[:, 0]], 1); s = np.linspace(0, 1, len(c)); w = np.interp(s, [0, 1], [a, b if b is not None else a]) * (np.sin(np.pi * np.clip(s, .02, .98)) ** .55 if perf == 'huso' else np.minimum(1, np.minimum(s, 1 - s) * 14 + .35)); w = w * (1 + jit * ndi.gaussian_filter1d(rng.standard_normal(len(c)), 1)) / 2
    P = np.vstack([c + n_ * w[:, None], (c - n_ * w[:, None])[::-1]]); q = AUV(P); q = q[~np.isnan(q).any(1)]; return ((q + .5) / N).round(4).tolist()


esp = lambda K: [[-x, y] for x, y in K]; M = {}
M['cicatriz_ojo'] = {'nombre': 'Cicatriz en el ojo', 'tipo': 'cicatriz', 'trazos': [trazo([(ox - .004, .163), (ox + .001, .148), (ox + .0005, .137)], .0024, jit=.25), trazo([(ox + .001, .1125), (ox + .003, .098), (ox + .001, .080)], .0026, jit=.25)]}
M['cicatriz_mejilla'] = {'nombre': 'Corte en la mejilla', 'tipo': 'cicatriz', 'trazos': [trazo([(-.068, .094), (-.050, .080), (-.032, .064)], .0026, jit=.25)] + [trazo([(-.050 + d, .0835 + d * .85 + .003), (-.047 + d, .0765 + d * .85)], .0011) for d in (-.010, -.002, .007)]}
M['cicatriz_labio'] = {'nombre': 'Corte en el labio', 'tipo': 'cicatriz', 'trazos': [trazo([(.016, .066), (.013, .050), (.0145, .030), (.011, .012)], .0021, jit=.25)]}
M['zarpazo'] = {'nombre': 'Zarpazo', 'tipo': 'cicatriz', 'trazos': [trazo([(.012 + d, .160 - d * .4), (.030 + d, .100 - d * .3), (.026 + d, .048 - d * .1)], .0025, jit=.3) for d in (.0, .0135, .027)]}
M['banda'] = {'nombre': 'Banda en los ojos', 'tipo': 'pintura', 'trazos': [trazo([(-.080, .119), (-.040, .122), (0, .120), (.040, .122), (.080, .119)], .025, perf='recto', jit=.10)]}
M['garras'] = {'nombre': 'Garras en las mejillas', 'tipo': 'pintura', 'trazos': [trazo(K, .0060, .0030, jit=.12) for d in (0, .0115, .023) for K0 in [[(.076, .098 - d), (.052, .090 - d), (.030, .076 - d * .9)]] for K in (K0, esp(K0))]}
M['lagrimas'] = {'nombre': 'Lágrimas de guerra', 'tipo': 'pintura', 'trazos': [trazo(K, .0085, .0025, perf='recto', jit=.08) for K0 in [[(ox, .1105), (ox + .001, .080), (ox - .002, .040)], [(ox, .164), (ox, .150), (ox, .1385)]] for K in (K0, esp(K0))]}
M['media'] = {'nombre': 'Media cara', 'tipo': 'pintura', 'trazos': [trazo([(.0385, .190), (.0365, .150), (.040, .100), (.038, .050), (.032, -.004)], .070, .058, perf='recto', jit=.02)]}
M['tribal'] = {'nombre': 'Tatuaje tribal', 'tipo': 'tatuaje', 'trazos': [trazo(K, a, .0008) for K, a in (([(-.060, .150), (-.074, .128), (-.071, .102), (-.056, .086)], .0075), ([(-.064, .118), (-.056, .102), (-.040, .094)], .0055), ([(-.072, .104), (-.066, .080), (-.050, .060)], .0070), ([(-.062, .080), (-.052, .072), (-.036, .072)], .0045), ([(-.052, .060), (-.044, .044), (-.044, .026)], .0055), ([(-.054, .156), (-.040, .163), (-.020, .160)], .0050))]}
M['runas'] = {'nombre': 'Runas', 'tipo': 'tatuaje', 'trazos': [trazo(K, .0016, perf='recto') for K in ([(0, .170), (0, .146)], [(0, .167), (.007, .161)], [(0, .161), (.007, .155)], [(.018, .162), (.018, .146)], [(.018, .162), (.025, .154), (.018, .149)], [(-.018, .162), (-.018, .146)], [(-.025, .146), (-.018, .155), (-.011, .146)], [(.066, .100), (.066, .080)], [(.066, .097), (.058, .090), (.066, .084)], [(-.066, .100), (-.066, .080)], [(-.066, .100), (-.057, .093)], [(-.066, .092), (-.057, .085)])]}
M['menton'] = {'nombre': 'Rayas en el mentón', 'tipo': 'tatuaje', 'trazos': [trazo([(x, .0205 - abs(x) * .05), (x, .008), (x * .92, -.008)], .0030, perf='recto') for x in (0, .0075, -.0075, .015, -.015)]}
json.dump(M, open(os.path.join(SAL, 'marcas.json'), 'w'), separators=(',', ':'), ensure_ascii=False); print('marcas', {k: (len(v['trazos']), min(len(t) for t in v['trazos'])) for k, v in M.items()})
