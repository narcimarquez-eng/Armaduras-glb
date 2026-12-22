"""Manos y pies del maniquí a partir de la malla base de MakeHuman (CC0), en los ejes de la mano y del pie del estudio.

La mano sale con los dedos rectos (articulaciones a cero) y dos huesos con su peso por vértice; el estudio la dobla con sus propias falanges.
Sólo se guarda la izquierda: la derecha es su reflejo. La textura (1024²) lleva la mano en la mitad izquierda y el pie en la derecha.

Uso: python tools/blender/crear_extremos.py carpeta_makehuman carpeta_laminas salida/     (escribe extremos.glb, piel_extremos.webp y relieve_extremos.webp)
"""
import gzip, json, os, struct, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

MH, LAM, SAL = sys.argv[1:4]; os.makedirs(SAL, exist_ok=True)
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
norma = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def leer_obj(f):
    V, T, G, g = [], [], {}, None
    for l in open(f):
        s = l.split()
        if not s: continue
        if s[0] == 'v': V.append([float(x) for x in s[1:4]])
        elif s[0] == 'vt': T.append([float(x) for x in s[1:3]])
        elif s[0] == 'g': g = s[1]
        elif s[0] == 'f': G.setdefault(g, []).append([[int(x) - 1 for x in q.split('/')[:2]] for q in s[1:]])
    return np.array(V), np.array(T), {k: np.array(v) for k, v in G.items()}


V, T, G = leer_obj(os.path.join(MH, '3dobjs', 'base.obj'))
for n in ('caucasian-male-young', 'universal-male-young-averagemuscle-averageweight'):
    for l in gzip.open(os.path.join(MH, 'targets', 'macrodetails', n + '.target.gz'), 'rt'):
        if l[0] != '#' and l.strip(): a = l.split(); V[int(a[0])] += [float(x) for x in a[1:4]]
F = G['body']; Fv, Ft = F[..., 0], F[..., 1]; J = lambda n: V[np.unique(G['joint-l-' + n][..., 0])].mean(0)

# ------------------------------------------------------------------ mano: ejes del estudio (dedos -Y, dorso +X, pulgar +Z)
W = J('hand'); D = [[J(f'finger-{i}-{k}') for k in (1, 2, 3, 4)] for i in range(1, 6)]; nud = np.mean([D[i][0] for i in (1, 2, 3, 4)], 0)
Y = norma(W - nud); Z = D[1][0] - D[4][0]; Z = norma(Z - Y * (Z @ Y)); X = np.cross(Y, Z); R = np.stack([X, Y, Z]); LARGO = .070; E = LARGO / np.linalg.norm(nud - W); H = (V - W) @ R.T * E
JH = [[(q - W) @ R.T * E for q in d] for d in D]
sel = (H[Fv][..., 1].max(1) < .030) & (np.abs(H[Fv]).max((1, 2)) < .30) & (V[Fv][..., 0].min(1) > 3.0); hv = np.unique(Fv[sel]); print('mano', sel.sum(), 'caras; palma mira a', 'x<0' if np.mean([d[3][0] for d in JH[1:]]) < 0 else 'x>0', 'ancho', np.ptp(H[hv], axis=0).round(3))
ZO, LEN = [.0245, .0085, -.0085, -.0240], [.059, .066, .060, .049]; PULGAR = (np.array([-.008, -.029, .032]), .46)
q = H[hv]; NVH = len(hv); PESO = np.zeros((NVH, 15)); DEST = np.zeros((NVH, 15, 3)); DEST[:, 0] = q; PESO[:, 0] = 1


def marco(a, b):
    y = norma(a - b); x = np.array([1., 0, 0]); x = norma(x - y * (x @ y)); return np.stack([x, y, np.cross(x, y)])


# a qué dedo pertenece cada vértice y a qué altura de la cadena está
def cadena(jj):
    best = np.full(NVH, 9.); s = np.zeros(NVH); ac = 0
    for k in range(3):
        a, b = jj[k], jj[k + 1]; L = np.linalg.norm(b - a); t = (q - a) @ (b - a) / L; c = np.clip(t, -9 if k == 0 else 0, 9 if k == 2 else L); d = np.linalg.norm(q - a - np.outer(c, (b - a) / L), axis=1); m = d < best; best = np.where(m, d, best); s = np.where(m, ac + c, s); ac += L
    return best, s


CAD = [cadena(jj) for jj in JH]; cerca = np.argmin([np.where(CAD[i][1] > (-.004 if i else .012), CAD[i][0], 9) for i in range(5)], 0); radios = []; Ls0 = np.linalg.norm(JH[0][1] - JH[0][0])
for i in range(5):
    jj = JH[i]; d, s = CAD[i]; mio = (cerca == i) & (s > -.012); Ls = [np.linalg.norm(jj[k + 1] - jj[k]) for k in range(3)]
    if i == 0:                   # pulgar: el metacarpo va con la palma; se mueven las dos últimas falanges
        o = PULGAR[0]; hu = [(jj[1], jj[2], o, .031), (jj[2], jj[3], None, .027)]; base = 13; ini = [Ls[0], Ls[0] + Ls[1]]
    else:
        f = i - 1; se = [LEN[f] * k for k in (.42, .33, .25)]; se[2] *= 1.05; hu = [(jj[0], jj[1], np.array([0, -.068, ZO[f]]), se[0]), (jj[1], jj[2], None, se[1]), (jj[2], jj[3], None, se[2])]; base = 1 + 3 * f; ini = [0, Ls[0], Ls[0] + Ls[1]]
    r = np.median(d[mio & (s > Ls[0])]); radios.append(round(float(r) * 1e3, 1)); an = [max(.0085, r * 1.3), r * .75, r * .75] if i else [r * 1.1, r * .75]; w = np.zeros((NVH, len(hu) + 1)); w[:, 0] = 1; o0 = None
    for k in range(len(hu)): e = suave(ini[k] - an[k], ini[k] + an[k], s) * (cerca == i); w[:, k + 1] = e; w[:, k] = w[:, k] * (1 - e)
    for k, (a, b, o, L) in enumerate(hu):
        M = marco(a, b); p = (q - a) @ M.T; f = L / np.linalg.norm(b - a); o0 = o if o is not None else o0
        if i == 0:               # el pulgar cuelga de su propia articulación, algo abierto respecto a ella
            o0 = np.zeros(3) if k == 0 else np.array([0, -.031, 0])
        p = p * [1, f, 1] + (o0 if i == 0 else o0); DEST[:, base + k] = p; o0 = o0 - [0, L, 0]
    PESO[:, base:base + len(hu)] = w[:, 1:]; PESO[:, 0] = np.where(cerca == i, w[:, 0], PESO[:, 0])
print('radios de los dedos (mm)', radios)
# la membrana entre el pulgar y la palma se suaviza por vecindad para que no se rasgue
idx = {int(k): i for i, k in enumerate(hv)}; ar = np.array([[idx[int(a)], idx[int(b)]] for f in Fv[sel] for a, b in zip(f, np.roll(f, -1))]); ar = np.concatenate([ar, ar[:, ::-1]]); gr = np.bincount(ar[:, 0], minlength=NVH)[:, None]
sp_ = CAD[0][1]; zona = (suave(.014, .0, np.abs(sp_ - Ls0)) * (CAD[0][0] < .05) * (cerca == 0))[:, None]; zona = np.maximum(zona, (suave(.05, .02, np.linalg.norm(q - JH[0][1], axis=1)) * (sp_ < Ls0 + .02))[:, None])
for f in range(1, 5): zona = np.maximum(zona, (suave(.024, .010, np.abs(CAD[f][1])) * suave(.026, .014, CAD[f][0]))[:, None])
for _ in range(10): PESO = PESO * (1 - zona) + zona * (.35 * PESO + .65 * np.stack([np.bincount(ar[:, 0], PESO[ar[:, 1], c], NVH) for c in range(15)], 1) / gr)
PESO /= PESO.sum(1, keepdims=True)
orden = np.argsort(-PESO, 1)[:, :2]; w2 = np.take_along_axis(PESO, orden, 1); w2 /= w2.sum(1, keepdims=True)
# posición de cada vértice en los ejes de sus dos huesos (la palma en los de la mano; cada falange en los suyos, con la articulación en el origen)
ORI = np.zeros((15, 3))
for f in range(4):
    a = np.array([0, -.068, ZO[f]]); ac = 0
    for k, c in enumerate((0, .42, .33)): ac += LEN[f] * c; ORI[1 + 3 * f + k] = a - [0, ac, 0]
LOC = DEST - ORI[None]; LOC[:, 0] = q
# el pulgar conserva su postura natural con la mano en reposo: cada hueso mira por -Y a lo largo de la falange y se cierra girando en Z hacia los dedos
CIERRE = norma(np.array([-.036, -.030, -.020]))


def hueso(a, b):
    d = norma(b - a); x = -norma(CIERRE - d * (CIERRE @ d)); return np.stack([x, -d, np.cross(x, -d)], 1)          # columnas: ejes del hueso en la mano


def euler(M): return [float(np.arctan2(-M[1, 2], M[2, 2])), float(np.arcsin(np.clip(M[0, 2], -1, 1))), float(np.arctan2(-M[0, 1], M[0, 0]))]


a, b, c = JH[0][1:]; M1, M2 = hueso(a, b), hueso(b, c); LOC[:, 13] = (q - a) @ M1; LOC[:, 14] = (q - b) @ M2
PULG = {'p': a.tolist(), 'e': euler(M1), 'p2': (M1.T @ (b - a)).tolist(), 'e2': euler(M1.T @ M2)}; print('pulgar', {k: np.round(v, 3).tolist() for k, v in PULG.items()})

# ------------------------------------------------------------------ pie: ejes del tobillo (planta -Y, punta +Z)
AN = J('ankle'); z = J('foot-2') - J('foot-1'); z = norma(np.array([z[0], 0, z[2]])); x = np.cross([0, 1, 0], z); RP = np.stack([x, [0, 1, 0], z]); P = (V - AN) @ RP.T
sp = (V[Fv][..., 0].min(1) > .2) & (P[Fv][..., 1].max(1) < .62); pv = np.unique(Fv[sp]); EP = .232 / np.ptp(P[pv, 2]); P = P * EP; suelo = P[pv, 1].min(); P[:, 1] *= np.where(P[:, 1] < 0, -.0625 / suelo, 1); P[:, 2] += .1690 - P[pv, 2].max(); print('pie', sp.sum(), 'caras', P[pv].min(0).round(3), P[pv].max(0).round(3))

# ------------------------------------------------------------------ textura
N = 1024; img = np.asarray(Image.open(os.path.join(LAM, 'skin_young_caucasian_male_bare.jpg')).convert('RGB')).astype(float); S = img.shape[0]
TEX = np.zeros((N, N, 3)); REL = np.zeros((N, N, 3)); UV = T.copy(); hechos = {}
for k, ft, x0 in (('mano', Ft[sel], 0), ('pie', Ft[sp], 1)):
    # las islas se agrupan: cada una se encoge a su hueco sin deformarse
    ids = np.unique(ft); par = np.arange(len(T))
    def raiz(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for f in ft:
        for a, b in zip(f, np.roll(f, -1)): par[raiz(a)] = raiz(b)
    gr = np.array([raiz(i) for i in ids]); g, cu = np.unique(gr, return_counts=True); gran = g[np.argmax(cu)]; t = T[ids[gr == gran]]; lo, hi = t.min(0) - .004, t.max(0) + .004; print(k, 'islas', sorted(cu)[::-1][:6], 'caja', lo.round(3), hi.round(3))
    otras = ids[gr != gran]; aux = [T[ids[gr == u]] for u in g[cu > 12]]; lo, hi = np.min([a.min(0) for a in aux if np.abs(a.mean(0) - t.mean(0)).max() < .25], 0) - .004, np.max([a.max(0) for a in aux if np.abs(a.mean(0) - t.mean(0)).max() < .25], 0) + .004
    an, al = N // 2, N; e = min(an / ((hi - lo)[0] * S), al / ((hi - lo)[1] * S)); w, h = int((hi - lo)[0] * S * e), int((hi - lo)[1] * S * e); yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    src = np.stack([ndi.map_coordinates(img[..., c], [(1 - hi[1]) * S + yy / e, lo[0] * S + xx / e], order=3, mode='nearest') for c in range(3)], -1); TEX[:h, x0 * an:x0 * an + w] = src.clip(1, 255)
    dentro = lambda t: (t >= lo - 1e-6).all(-1) & (t <= hi + 1e-6).all(-1)
    UV[ids] = np.where(dentro(T[ids])[:, None], np.stack([(x0 * an + (T[ids, 0] - lo[0]) * S * e) / N, (hi[1] - T[ids, 1]) * S * e / N], -1), [(x0 + .5) * .5, .985]); hechos[k] = (w, h, e); print('  escala', round(e, 2), w, h, 'fuera de la caja', (~dentro(T[ids])).sum())
hay = TEX.sum(-1) > 0; ij = ndi.distance_transform_edt(~hay, return_distances=False, return_indices=True); TEX = TEX[tuple(ij)]
for x0 in (0, 1):
    s = np.s_[:, x0 * N // 2:(x0 + 1) * N // 2]; ref = np.median(TEX[s][hay[s]], 0); Rr = TEX[s] / ref; TEX[s] = 1 + (Rr - 1) * 1.15
L = TEX.mean(-1); TEX += (L - ndi.gaussian_filter(L, 3))[..., None] * .5
# altura: venas y pliegues a partir del dibujo
H_ = (ndi.gaussian_filter(L, .8) - ndi.gaussian_filter(L, 9)) * 14 + np.random.default_rng(3).standard_normal((N, N)) * .10; H_ = ndi.gaussian_filter(H_, .6); dy, dx = np.gradient(H_); n = norma(np.stack([-dx * 2.4, dy * 2.4, np.ones_like(H_)], -1))
np.save('/dev/null', 0) if False else None
CUFF = np.zeros((N, N))                                                                    # el borde de la muñeca y del tobillo se funde con la piel lisa
from PIL import ImageDraw
for ft, fv, alt, y0, y1 in ((Ft[sel], Fv[sel], H[:, 1], -.012, .012), (Ft[sp], Fv[sp], P[:, 1], .000, .026)):
    im = Image.new('L', (N, N)); d = ImageDraw.Draw(im)
    for a, b in zip(ft, fv): d.polygon([tuple(UV[i] * N) for i in a], fill=int(255 * suave(y0, y1, alt[b].mean())))
    CUFF = np.maximum(CUFF, ndi.gaussian_filter(np.asarray(im).astype(float) / 255, 5))
CUFF = np.clip(CUFF * 1.3, 0, 1)[..., None]; TEX = TEX * (1 - CUFF) + CUFF; n = norma(n * (1 - CUFF) + [0, 0, 1] * CUFF)
for a, f, c in ((TEX * 170, 'piel_extremos.webp', 88), (n * 127.5 + 127.5, 'relieve_extremos.webp', 82)): Image.fromarray(np.clip(a, 0, 255).astype('uint8')).save(os.path.join(SAL, f), quality=c, method=6); print(f, os.path.getsize(os.path.join(SAL, f)) // 1000, 'KB')

# ------------------------------------------------------------------ glb
b, bv, ac = bytearray(), [], []


def dato(x, tipo, comp, destino, lim=False):
    while len(b) % 4: b.append(0)
    bv.append({'buffer': 0, 'byteOffset': len(b), 'byteLength': x.nbytes, 'target': destino}); b.extend(x.tobytes()); a = {'bufferView': len(bv) - 1, 'componentType': comp, 'count': x.size if tipo == 'SCALAR' else len(x), 'type': tipo}
    if lim: a['min'], a['max'] = x.min(0).tolist(), x.max(0).tolist()
    ac.append(a); return len(ac) - 1


def montar(cv, ct):
    u, inv = np.unique(cv.astype(np.int64) * 100000 + ct, return_inverse=True); q = inv.reshape(cv.shape); return u // 100000, UV[u % 100000], np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


f4 = lambda a: a.astype('<f4'); mallas = []
i, u, t = montar(Fv[sel], Ft[sel]); pos = np.searchsorted(hv, i); L0 = LOC[pos, orden[pos, 0]]; L1 = LOC[pos, orden[pos, 1]]
mallas.append({'name': 'Mano', 'primitives': [{'attributes': {'POSITION': dato(f4(L0), 'VEC3', 5126, 34962, True), 'TEXCOORD_0': dato(f4(u), 'VEC2', 5126, 34962), '_SEGUNDO': dato(f4(L1), 'VEC3', 5126, 34962), '_HUESOS': dato(f4(np.c_[orden[pos], w2[pos]]), 'VEC4', 5126, 34962)}, 'indices': dato(t.astype('<u2').ravel(), 'SCALAR', 5123, 34963)}]})
print('mano', len(i), 'vértices', len(t), 'triángulos')
i, u, t = montar(Fv[sp], Ft[sp]); mallas.append({'name': 'Pie', 'primitives': [{'attributes': {'POSITION': dato(f4(P[i]), 'VEC3', 5126, 34962, True), 'TEXCOORD_0': dato(f4(u), 'VEC2', 5126, 34962)}, 'indices': dato(t.astype('<u2').ravel(), 'SCALAR', 5123, 34963)}]}); print('pie', len(i), 'vértices', len(t), 'triángulos')
j = {'asset': {'version': '2.0', 'generator': 'crear_extremos.py', 'copyright': 'CC0 - MakeHuman (Data Collection AB, Joel Palmius, Jonas Hauquier)'}, 'scene': 0, 'scenes': [{'nodes': [0, 1]}], 'nodes': [{'name': 'Mano', 'mesh': 0, 'extras': {'pulgar': PULG}}, {'name': 'Pie', 'mesh': 1}], 'meshes': mallas, 'accessors': ac, 'bufferViews': bv, 'buffers': [{'byteLength': len(b)}]}
while len(b) % 4: b.append(0)
j['buffers'][0]['byteLength'] = len(b); s = json.dumps(j, separators=(',', ':')).encode(); s += b' ' * (-len(s) % 4) if False else bytes(32 for _ in range(-len(s) % 4))
open(os.path.join(SAL, 'extremos.glb'), 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(s) + len(b)) + struct.pack('<II', len(s), 0x4E4F534A) + s + struct.pack('<II', len(b), 0x004E4942) + bytes(b)); print('extremos.glb', os.path.getsize(os.path.join(SAL, 'extremos.glb')) // 1000, 'KB')
