"""Cabeza humana con deslizadores para el estudio, a partir de la malla y las deformaciones de MakeHuman (CC0, dominio público).

La cabeza se ajusta al cráneo del maniquí (referencias/cabeza_base.json) para que el pelo, las coronas y los cascos sigan
encajando. Ejes del hueso de la cabeza: x izquierda, y arriba, z delante. Sale un .glb con tres mallas (Cabeza, Orejas y
Pestanas) que comparten las mismas formas: cada deslizador del estudio son dos formas, 'nombre+' y 'nombre-'.

Uso: python tools/blender/crear_cabeza.py carpeta_makehuman salida.glb
     carpeta_makehuman: la carpeta data/mpfb2 del paquete 'anny' de PyPI (3dobjs/base.obj y targets/, licencia CC0)
"""
import gzip, json, os, struct, sys
import numpy as np
from scipy import ndimage as ndi

AQUI = os.path.dirname(os.path.abspath(__file__))
MH, SAL = sys.argv[1], sys.argv[2]
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))


# ------------------------------------------------------------------ lectura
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


V0, T0, G = leer_obj(os.path.join(MH, '3dobjs', 'base.obj')); NV = len(V0)


def forma(n):
    D = np.zeros((NV, 3))
    for l in gzip.open(os.path.join(MH, 'targets', n + '.target.gz'), 'rt'):
        if l[0] != '#' and l.strip(): a = l.split(); D[int(a[0])] = [float(x) for x in a[1:4]]
    return D


par = lambda n: forma(n.replace('/', '/l-', 1)) + forma(n.replace('/', '/r-', 1))      # deformación simétrica (izquierda + derecha)
MAC = 'macrodetails/'
hombre = forma(MAC + 'caucasian-male-young') + forma(MAC + 'universal-male-young-averagemuscle-averageweight')
P0 = V0 + hombre
C = G['body']; Fv, Ft = C[..., 0], C[..., 1]
OJO = [np.unique(G[f'helper-{s}-eye'][..., 0]) for s in 'lr']

# ------------------------------------------------------------------ ajuste al maniquí
B = json.load(open(os.path.join(AQUI, 'referencias', 'cabeza_base.json')))
CEN, CRA = np.array(B['centro']), ndi.gaussian_filter(np.array(B['craneo']), (.6, .8), mode='nearest')
oreja_v = np.linalg.norm(par('ears/ear-wing-incr'), axis=1) > .02
ar = np.concatenate([Fv[:, [k, (k + 1) % 4]] for k in range(4)]); ar = np.concatenate([ar, ar[:, ::-1]]); gr = np.maximum(np.bincount(ar[:, 0], minlength=NV), 1); OREJA = oreja_v.astype(float)
for _ in range(40): OREJA = np.maximum(oreja_v, np.bincount(ar[:, 0], OREJA[ar[:, 1]], NV) / gr)       # la oreja arrastra con suavidad la piel de alrededor
isla = T0[Ft].mean(1); BOCA = (isla[:, 0] > .74) & (isla[:, 1] < .16); FOSA = (isla[:, 0] < .17) & (isla[:, 1] > .5) & (isla[:, 1] < .66); dentro = np.zeros(NV, bool); dentro[Fv[BOCA | FOSA]] = True
cab = np.unique(Fv[(P0[Fv].mean(1)[:, 1] > 6.75) & (np.abs(P0[Fv].mean(1)[:, 0]) < 1.05)]); ARR, MEN = P0[cab, 1].max(), None
mz = P0[cab][np.abs(P0[cab, 0]) < .05]; MEN = mz[(mz[:, 2] > 1.2) & (mz[:, 1] < 7.4)][:, 1].min()                 # borde de la barbilla
ESC = (.2575 + .016) / (ARR - MEN); OJY = .2575 - ESC * (ARR - P0[OJO[0], 1].mean())
print(f'escala {ESC:.4f}, barbilla {MEN:.2f}, ojos a {OJY:.4f}')


def colocar(P, arr=ARR, men=MEN):
    """De decímetros de MakeHuman a los ejes de la cabeza; los ojos bajan a la altura del canon (0,1225)."""
    e = (.2575 + .016) / (arr - men); y = .2575 - e * (arr - P[:, 1]); t = np.clip((y + .016) / .2735, -.4, 1); k = (OJY - .1225) / ((OJY + .016) / .2735 * (1 - (OJY + .016) / .2735))
    return np.stack([P[:, 0] * ESC * 1.045, y - k * t * (1 - t) * (t > 0), P[:, 2] * ESC - .0605], -1)


Q0 = colocar(P0)
radio = lambda D: ndi.map_coordinates(CRA, [(np.degrees(np.arcsin(np.clip(D[:, 1], -1, 1))) + 90) / 5, (np.degrees(np.arctan2(D[:, 0], D[:, 2])) + 180) / 5], order=1, mode='nearest')
zona = lambda P: np.maximum(suave(.145, .225, P[:, 1]), suave(-.075, .0, -P[:, 2])) * suave(-.02, .045, P[:, 1])


def base_pol(D):
    x, y, z = D[:, 0] ** 2, D[:, 1], D[:, 2]
    return np.stack([np.ones_like(x), x, y, z, y * y, y * z, x * y, x * z, y ** 3, y * y * z, z ** 3, x * x, x * y * z, x * y * y], -1)


sel = cab[(zona(Q0[cab]) > .3) & ~oreja_v[cab] & (Q0[cab, 1] > .02) & ~dentro[cab]]; D_ = Q0[sel] - CEN; R_ = np.linalg.norm(D_, axis=1); D_ /= R_[:, None]
COEF = np.linalg.lstsq(base_pol(D_), np.log((radio(D_) - .0012) / R_), rcond=None)[0]


def ajustar(Q):
    """Lleva la bóveda del cráneo a la forma del maniquí, con transición suave hacia la cara."""
    D = Q - CEN; R = np.maximum(np.linalg.norm(D, axis=1), 1e-9); U = D / R[:, None]; f = np.clip(base_pol(U) @ COEF, -.1, .3)
    o = np.maximum(suave(0, .5, OREJA), 1 - suave(.25, .75, zona(Q))); f = f * o + np.clip(np.log((radio(U) - .0045) / R), -.12, .3) * (1 - o)          # donde manda el cráneo, exacto
    Q = CEN + D * np.exp(f * zona(Q))[:, None]
    # frente y sienes: nunca por fuera del cráneo del maniquí, para no asomar por el pelo ni por el aro de una corona
    D = Q - CEN; R = np.maximum(np.linalg.norm(D, axis=1), 1e-9); lim = np.maximum(suave(.132, .172, Q[:, 1]), suave(.085, .040, Q[:, 2]) * suave(.050, .085, Q[:, 1])) * (1 - suave(0, .5, OREJA)); e_ = R - radio(D / R[:, None]) + .0040; sobra = .0012 * np.logaddexp(0, e_ / .0012); Q = Q - D / R[:, None] * (sobra * lim)[:, None]
    # el cuello se mete dentro del cuello del maniquí
    h = Q[:, 1] - np.where(Q[:, 2] < 0, .050 - .20 * np.clip(-Q[:, 2] - .03, 0, .05), .050 - .62 * np.clip(Q[:, 2], 0, .11)); zd, zt = np.interp(Q[:, 1], [-.050, -.030, -.010, 0, .010, .030], [.028, .033, .039, .043, .052, .066]), np.interp(Q[:, 1], [-.050, -.010, .030], [-.088, -.080, -.073]); zc = (zd + zt) / 2
    e = np.hypot(Q[:, 0] / .0605, (Q[:, 2] - zc) / ((zd - zt) / 2)); t = np.interp(h, [-.060, -.034, -.014, 0], [.86, .93, 1.02, 1.30])
    k = np.minimum(e, t) / np.maximum(e, 1e-6); k = 1 + (k - 1) * suave(.004, -.012, h) * (1 - suave(0, .5, OREJA)); return np.stack([Q[:, 0] * k, Q[:, 1], zc + (Q[:, 2] - zc) * k], -1)


BASE = ajustar(Q0); r = BASE[sel] - CEN; rr = np.linalg.norm(r, axis=1); err = rr - radio(r / rr[:, None]); print(f'cráneo: error {err.min() * 1e3:.1f}…{err.max() * 1e3:.1f} mm')


def delta(D, normaliza=False):
    P = P0 + D
    if normaliza:            # otro cuerpo entero (mujer, edad…): se iguala la altura de la cabeza y el fondo del cráneo
        arr = P[cab, 1].max(); m = P[cab][np.abs(P[cab, 0]) < .05]; m = m[(m[:, 2] > m[:, 2].max() - .6)]; men = m[(m[:, 1] < arr - 1.9) & (m[:, 1] > arr - 2.7)]; men = men[men[:, 2] > men[:, 2].max() - .42][:, 1].min()
        q = np.stack([P[:, 0], P[:, 1], P[:, 2]], -1); q[:, 2] += (P0[OJO[0], 2].mean() - P[OJO[0], 2].mean()); d = ajustar(colocar(q, arr, men)) - BASE
        w = 1 - zona(BASE) * (1 - suave(0, .6, OREJA)); return d * w[:, None]      # el cráneo no se mueve: lo cubren el pelo y los cascos
    return ajustar(colocar(P)) - BASE


# ------------------------------------------------------------------ deslizadores: nombre, forma '+', forma '-'
f = forma; m2 = lambda a: forma(MAC + a)
DES = {
    'mujer': (delta(m2('caucasian-female-young') + m2('universal-female-young-averagemuscle-averageweight') - hombre, True), None),
    'edad': (delta(m2('caucasian-male-old') - m2('caucasian-male-young') + m2('universal-male-old-averagemuscle-averageweight') - m2('universal-male-young-averagemuscle-averageweight') if os.path.exists(os.path.join(MH, 'targets', MAC, 'universal-male-old-averagemuscle-averageweight.target.gz')) else m2('caucasian-male-old') - m2('caucasian-male-young'), True), None),
    'asia': (delta(m2('asian-male-young') - m2('caucasian-male-young'), True), None),
    'africa': (delta(m2('african-male-young') - m2('caucasian-male-young'), True), None),
}
PARES = {
    'volumen': ('head/head-fat-incr', 'head/head-fat-decr'), 'cuadrada': ('head/head-square', 'head/head-oval'), 'afilada': ('head/head-invertedtriangular', 'head/head-round'),
    'mandibula': ('chin/chin-bones-incr', 'chin/chin-bones-decr'), 'menton_ancho': ('chin/chin-width-incr', 'chin/chin-width-decr'), 'menton_sale': ('chin/chin-prominent-incr', 'chin/chin-prominent-decr'),
    'menton_alto': ('chin/chin-height-incr', 'chin/chin-height-decr'), 'hoyuelo': ('chin/chin-cleft-incr', None), 'pomulos': ('*cheek/cheek-bones-incr', '*cheek/cheek-bones-decr'), 'mejillas': ('*cheek/cheek-volume-incr', '*cheek/cheek-volume-decr'),
    'ceja_alta': ('eyebrows/eyebrows-trans-up', 'eyebrows/eyebrows-trans-down'), 'ceja_angulo': ('eyebrows/eyebrows-angle-up', 'eyebrows/eyebrows-angle-down'), 'arco': ('eyebrows/eyebrows-trans-forward', 'eyebrows/eyebrows-trans-backward'),
    'ojo_grande': ('*eyes/eye-scale-incr', '*eyes/eye-scale-decr'), 'ojo_abierto': ('*eyes/eye-height2-incr', '*eyes/eye-height2-decr'), 'ojo_rasgado': ('*eyes/eye-corner2-up', '*eyes/eye-corner2-down'),
    'ojo_separado': ('*eyes/eye-trans-out', '*eyes/eye-trans-in'), 'parpado': ('*eyes/eye-eyefold-down', '*eyes/eye-eyefold-up'), 'ojera': ('*eyes/eye-bag-incr', '*eyes/eye-bag-decr'),
    'nariz_larga': ('nose/nose-scale-vert-incr', 'nose/nose-scale-vert-decr'), 'nariz_ancha': ('nose/nose-scale-horiz-incr', 'nose/nose-scale-horiz-decr'), 'nariz_sale': ('nose/nose-scale-depth-incr', 'nose/nose-scale-depth-decr'),
    'nariz_caballete': ('nose/nose-hump-incr', 'nose/nose-hump-decr'), 'nariz_curva': ('nose/nose-curve-convex', 'nose/nose-curve-concave'), 'nariz_punta': ('nose/nose-point-up', 'nose/nose-point-down'), 'nariz_punta_ancha': ('nose/nose-point-width-incr', 'nose/nose-point-width-decr'),
    'aletas': ('nose/nose-flaring-incr', 'nose/nose-flaring-decr'), 'puente': ('nose/nose-width1-incr', 'nose/nose-width1-decr'), 'griega': ('nose/nose-greek-incr', 'nose/nose-greek-decr'),
    'boca_ancha': ('mouth/mouth-scale-horiz-incr', 'mouth/mouth-scale-horiz-decr'), 'labio_sup': ('mouth/mouth-upperlip-volume-incr', 'mouth/mouth-upperlip-volume-decr'), 'labio_inf': ('mouth/mouth-lowerlip-volume-incr', 'mouth/mouth-lowerlip-volume-decr'),
    'labio_alto': ('mouth/mouth-scale-vert-incr', 'mouth/mouth-scale-vert-decr'), 'comisuras': ('mouth/mouth-angles-up', 'mouth/mouth-angles-down'), 'boca_alta': ('mouth/mouth-trans-up', 'mouth/mouth-trans-down'), 'surcos': ('mouth/mouth-laugh-lines-in', 'mouth/mouth-laugh-lines-out'),
    'oreja_grande': ('*ears/ear-scale-incr', '*ears/ear-scale-decr'), 'oreja_abierta': ('*ears/ear-wing-incr', '*ears/ear-wing-decr'),
}
lee = lambda n: None if n is None else delta(par(n[1:]) if n[0] == '*' else forma(n))
for k, (a, b) in PARES.items(): e = {'arco': .4}.get(k, 1); DES[k] = tuple(None if x is None else x * e for x in (lee(a), lee(b)))
# Oreja de elfo: el borde de arriba se estira hacia arriba y atrás, afilándose
oy = BASE[oreja_v, 1]; sube = np.where(oreja_v, suave(np.quantile(oy, .45), oy.max(), BASE[:, 1]), 0.)
q_ = BASE - CEN; r_ = np.linalg.norm(q_, axis=1); sube = sube * suave(.002, .010, r_ - radio(q_ / r_[:, None]))       # la raíz se queda en su sitio, bajo el pelo
cx = np.array([np.sign(x) for x in BASE[:, 0]]) * BASE[oreja_v & (BASE[:, 0] > 0) & (BASE[:, 1] > np.quantile(oy, .85)), 0].mean(); cz = BASE[oreja_v & (BASE[:, 1] > np.quantile(oy, .85)), 2].mean()
pico = suave(.45, .95, sube); elfo = np.stack([(cx - BASE[:, 0]) * (.30 + .62 * pico) + np.sign(BASE[:, 0]) * .012, .034 + (oy.max() - BASE[:, 1]) * .5 * pico, (cz - BASE[:, 2]) * (.62 + .30 * pico) - .026], -1) * (sube ** 1.35)[:, None]
DES['oreja_elfo'] = (elfo, None)

# ojos: centro y radio, y cómo los mueve cada forma
ojo = lambda P: [(lambda q: (np.array([*(q[:, :2].min(0) + q[:, :2].max(0)) / 2, q[:, 2].min() + np.ptp(q[:, :2], axis=0).mean() / 2 + .0012]), np.ptp(q[:, :2], axis=0).mean() / 2))(P[o]) for o in OJO]
E0 = ojo(BASE); print('ojos', [(c.round(4), round(r, 4)) for c, r in E0]); ojos = {'base': [[*c.round(5).tolist(), round(r, 5)] for c, r in E0], 'formas': {}}

# Bajo el pelo el cráneo no cambia de forma: los peinados y los cascos están hechos a su medida
calma = np.maximum(suave(.165, .200, BASE[:, 1]), suave(.030, -.010, BASE[:, 2]) * suave(.070, .100, BASE[:, 1])) * (1 - suave(0, .5, OREJA))
for k in DES: DES[k] = tuple(None if x is None else x * (1 - .92 * calma)[:, None] for x in DES[k])

# ------------------------------------------------------------------ mallas
cF = BASE[Fv].mean(1); nuca = cF[:, 2] < -.03; FOSA &= ~nuca; BOCA &= ~nuca; usa = np.isin(Fv, cab).all(1) & (cF[:, 1] > -.040) & (np.abs(cF[:, 0]) < .115 + .05 * oreja_v[Fv].any(1))
usa &= ~(BOCA & (cF[:, 2] < .103)) & ~(FOSA & (cF[:, 2] < E0[0][0][2] + .003)); Fv, Ft, fosa, nuca = Fv[usa], Ft[usa], FOSA[usa], nuca[usa]
print('caras', len(Fv), 'fosas', fosa.sum())


def uv_cara(t):
    """La isla de la cabeza girada (frente arriba) y estirada para que la cara ocupe casi toda la textura."""
    a, b = (t[:, 1] - .5165 + .0335) , t[:, 0]; a = t[:, 1] - .4835
    g = lambda s, c, w, L: np.sign(s) * np.where(np.abs(s) < w, np.abs(s) * c / w, c + (np.abs(s) - w) * (1 - c) / (L - w))
    s = a / .345; h = 2.1; u = .5 + .5 * np.sign(s) * (np.arcsinh(np.abs(s) * np.sinh(h)) / h) * .985
    q = np.clip((b - .635) / (.998 - .635), 0, 1); v = q ** 1.55                                                     # 0 coronilla, 1 cuello
    return np.stack([u, .01 + .98 * v], -1)


UV = uv_cara(T0); to = np.unique(Ft[T0[Ft][..., 0].min(1) < .6]); UV[to] = np.array([.5, .945]) + (T0[to] - T0[to].mean(0)) * .02          # el cuello bajo usa la piel lisa
fo = np.unique(np.concatenate([Ft[fosa].ravel(), Ft[(T0[Ft][..., 1].max(1) < .15) & (T0[Ft][..., 0].min(1) > .7) & ~nuca].ravel()])); UV[fo] = np.array([.02, .98]) + (T0[fo] - T0[fo].mean(0)) * .02


def montar(cv, ct, uv):
    """Une vértice y coordenada de textura; devuelve índices del vértice original, uv y triángulos."""
    K = cv.astype(np.int64) * 100000 + ct; u, inv = np.unique(K, return_inverse=True); q = inv.reshape(cv.shape)
    return u // 100000, uv[u % 100000], np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


oc = oreja_v[Fv].all(1); MALLAS = {'Cabeza': montar(Fv[~oc], Ft[~oc], UV), 'Orejas': montar(Fv[oc], Ft[oc], UV)}
pv = np.concatenate([G[f'helper-{s}-eyelashes-{k}'] for s in 'lr' for k in (1, 2)]); UP = T0.copy()          # pestañas: u a lo largo del párpado, v de la raíz (0) a la punta (1)
from scipy.spatial import cKDTree
for s_ in 'lr':
    for k in (1, 2):
        g_ = G[f'helper-{s_}-eyelashes-{k}']; iv, it = g_[..., 0].ravel(), g_[..., 1].ravel(); p = BASE[iv]; d = cKDTree(BASE[np.unique(Fv)]).query(p)[0]
        UP[it] = np.stack([(np.abs(p[:, 0]) - np.abs(p[:, 0]).min()) / np.ptp(np.abs(p[:, 0])), np.clip(d / max(d.max(), 1e-9), 0, 1) * .5 + (.5 if k == 2 else 0)], -1); print('pestañas', s_, k, len(np.unique(iv)), 'raíz→punta', (np.sort(d)[[0, len(d) // 2, -1]] * 1e3).round(1))
MALLAS['Pestanas'] = montar(pv[..., 0], pv[..., 1], UP)
for k, (i, u, t) in MALLAS.items(): print(k, len(i), 'vértices', len(t), 'triángulos', BASE[i].min(0).round(3), BASE[i].max(0).round(3))

FORMAS = {}
for k, (a, b) in DES.items():
    for s, d in (('+', a), ('-', b)):
        if d is None: continue
        FORMAS[k + s] = d; e = ojo(BASE + d); q = [[*(c - c0).round(5).tolist(), round(r - r0, 5)] for (c, r), (c0, r0) in zip(e, E0)]
        if np.abs(q).max() > 2e-5: ojos['formas'][k + s] = q


# ------------------------------------------------------------------ glb (las formas, dispersas: sólo los vértices que se mueven)
class Glb:
    def __init__(s): s.b = bytearray(); s.v = []; s.a = []

    def vista(s, x, destino=None):
        while len(s.b) % 4: s.b.append(0)
        d = {'buffer': 0, 'byteOffset': len(s.b), 'byteLength': x.nbytes}
        if destino: d['target'] = destino
        s.b += x.tobytes(); s.v.append(d); return len(s.v) - 1

    def dato(s, x, tipo, comp, destino=None, lim=False):
        a = {'bufferView': s.vista(x, destino), 'componentType': comp, 'count': len(x) if tipo != 'SCALAR' else x.size, 'type': tipo}
        if lim: a['min'], a['max'] = x.min(0).tolist(), x.max(0).tolist()
        s.a.append(a); return len(s.a) - 1

    def disperso(s, D):
        i = np.nonzero(np.abs(D).max(1) > 1.5e-5)[0]; a = {'componentType': 5126, 'count': len(D), 'type': 'VEC3', 'min': np.minimum(D.min(0), 0).tolist(), 'max': np.maximum(D.max(0), 0).tolist()}
        if len(i): a['sparse'] = {'count': len(i), 'indices': {'bufferView': s.vista(i.astype(np.uint16)), 'componentType': 5123}, 'values': {'bufferView': s.vista(D[i].astype(np.float32))}}
        s.a.append(a); return len(s.a) - 1


g = Glb(); mallas, nodos = [], []; N = np.zeros((NV, 3)); q = np.concatenate([Fv[:, [0, 1, 2]], Fv[:, [0, 2, 3]]]); n = np.cross(BASE[q[:, 1]] - BASE[q[:, 0]], BASE[q[:, 2]] - BASE[q[:, 0]])
for c in range(3): np.add.at(N, q[:, c], n)
N[np.unique(pv[..., 0])] = (0, 0, 1); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
for k, (i, u, t) in MALLAS.items():
    p = {'attributes': {'POSITION': g.dato(BASE[i].astype(np.float32), 'VEC3', 5126, 34962, True), 'NORMAL': g.dato(N[i].astype(np.float32), 'VEC3', 5126, 34962), 'TEXCOORD_0': g.dato(u.astype(np.float32), 'VEC2', 5126, 34962)},
         'indices': g.dato(t.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': 0, 'targets': [{'POSITION': g.disperso(d[i])} for d in FORMAS.values()]}
    mallas.append({'name': k, 'primitives': [p], 'weights': [0.0] * len(FORMAS), 'extras': {'targetNames': list(FORMAS)}}); nodos.append({'name': k, 'mesh': len(mallas) - 1})
j = {'asset': {'version': '2.0', 'generator': 'crear_cabeza.py', 'copyright': 'CC0 - MakeHuman (Data Collection AB, Joel Palmius, Jonas Hauquier)'}, 'scene': 0, 'scenes': [{'nodes': [3]}], 'nodes': nodos + [{'name': 'Head', 'children': [0, 1, 2], 'extras': {'ojos': ojos}}],
     'meshes': mallas, 'materials': [{'name': 'Piel', 'pbrMetallicRoughness': {'baseColorFactor': [.85, .62, .51, 1], 'metallicFactor': 0, 'roughnessFactor': .6}}], 'accessors': g.a, 'bufferViews': g.v, 'buffers': [{'byteLength': len(g.b)}]}
J = json.dumps(j, separators=(',', ':')).encode(); J += b' ' * (-len(J) % 4); g.b += b'\0' * (-len(g.b) % 4)
open(SAL, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(J) + len(g.b)) + struct.pack('<II', len(J), 0x4E4F534A) + J + struct.pack('<II', len(g.b), 0x004E4942) + bytes(g.b))
print(f'{SAL}: {len(FORMAS)} formas, {os.path.getsize(SAL) / 1e6:.2f} MB')
