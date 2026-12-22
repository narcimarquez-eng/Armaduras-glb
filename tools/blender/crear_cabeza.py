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
DES['oreja_elfo'] = (np.zeros((NV, 3)), None)          # se esculpe abajo, sobre la oreja subdividida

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


# ------------------------------------------------------------------ orejas: malla el doble de fina y forma de elfo
from scipy import sparse
from scipy.spatial import cKDTree
oc = oreja_v[Fv].all(1)


def subdivide(q, nv):
    """Un paso de Catmull-Clark sobre los cuadros q. Devuelve la matriz que lleva los nv vértices a los nuevos (los primeros nv conservan su número) y los
    cuadros pequeños. El borde no se mueve: ahí la oreja se cose a la cabeza."""
    ar = np.stack([q, np.roll(q, -1, 1)], -1).reshape(-1, 2); u, inv, n = np.unique(np.sort(ar, 1), axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(-1); nf, ne = len(q), len(u); cara = np.repeat(np.arange(nf), 4)
    sp = lambda f, c, v, a, b: sparse.csr_matrix((np.broadcast_to(v, np.shape(f)).astype(float), (f, c)), (a, b)); C = sp(np.repeat(np.arange(nf), 4), q.ravel(), .25, nf, nv); M = sp(np.repeat(np.arange(ne), 2), u.ravel(), .5, ne, nv)
    den = n == 2; D = lambda x: sparse.diags(np.asarray(x, float)); FE = D(1 / n) @ sp(inv, cara, 1., ne, nf) @ C; E = D(np.where(den, .5, 1)) @ M + D(np.where(den, .5, 0)) @ FE
    va = np.bincount(q.ravel(), minlength=nv); dentro_ = np.zeros(nv, bool); dentro_[q.ravel()] = True; dentro_[u[~den].ravel()] = False; k = np.maximum(va, 1); w = np.where(dentro_, 1 / k, 0)
    V = D(np.where(dentro_, (k - 3) / k, 1)) + D(w / k) @ sp(q.ravel(), cara, 1., nv, nf) @ C + D(2 * w / k) @ sp(u.ravel(), np.repeat(np.arange(ne), 2), 1., nv, ne) @ M
    e = nv + inv.reshape(-1, 4); c = nv + ne + np.arange(nf); return sparse.vstack([V, E, C]).tocsr(), np.concatenate([np.stack([q[:, i], e[:, i], c, e[:, i - 1]], -1) for i in range(4)]), sparse.vstack([sparse.identity(nv), M, C]).tocsr(), np.r_[np.unique(u[~den]), nv + np.nonzero(~den)[0]]


FINA, qv, _, borde_o = subdivide(Fv[oc], NV); _, qt, LIN, _ = subdivide(Ft[oc], len(T0))
UV_O = LIN @ UV; ANTES, BASE = BASE, FINA @ BASE; NV2 = len(BASE); DES = {k: tuple(None if x is None else FINA @ x for x in v) for k, v in DES.items()}


def oreja_elfo(SALE):
    """Hoja larga y afilada que sale hacia fuera, arriba y atrás. Contorno calcado de la hoja de diseño (de perfil), en metros desde el centro de la concha."""
    D = np.zeros((NV2, 3)); u_ = np.unique(qv)
    CONT = np.array(HOJA_ELFO); PUNTA = CONT[np.argmax(np.hypot(*CONT.T))]; L = np.hypot(*PUNTA); eje_ = PUNTA / L; aP = np.arctan2(eje_[1], eje_[0]); giro = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    pts = np.concatenate([CONT[i] + (CONT[(i + 1) % len(CONT)] - CONT[i]) * np.linspace(0, 1, 60, endpoint=False)[:, None] for i in range(len(CONT))]); at = giro(np.arctan2(pts[:, 1], pts[:, 0]) - aP); o = np.argsort(at); at, rt = at[o], np.hypot(*pts.T)[o]
    for lado in (-1, 1):
        iv = u_[BASE[u_, 0] * lado > 0]; P = BASE[iv]; w = np.stack([-(P[:, 2] - CONCHA[0]), P[:, 1] - CONCHA[1]], -1); r = np.hypot(*w.T); an = np.arctan2(w[:, 1], w[:, 0])
        # contorno de partida: el radio mayor en cada dirección
        g_ = np.linspace(-np.pi, np.pi, 73); ro = np.array([(r * (np.cos(giro(an - a)) > .985)).max() for a in g_]); ro = ndi.gaussian_filter1d(np.maximum(ro, .006), .8, mode='wrap'); Ro = np.interp(an, g_, ro)
        punta = np.argmax(np.where(np.abs(giro(an - np.radians(62))) < .16, r / Ro, 0)); a0 = an[punta]; d = giro(an - a0); d = np.where(np.abs(d) < 1.9, np.sign(d) * 1.9 * (np.abs(d) / 1.9)**1.35, d); Rn = np.interp(giro(d), at, rt, period=2 * np.pi)
        s_ = np.clip(r / Ro, 0, 1); s0 = .52; rib = .0042; sr = 1 - rib / Ro; hacia = np.where(s_ < s0, s_ * Ro, np.where(s_ < sr, s0 * Ro + (Rn - rib - s0 * Ro) * (s_ - s0) / np.maximum(sr - s0, .05), Rn - (1 - s_) * Ro)); f = suave(.40, .62, s_)
        r2 = r * (1 - f) + hacia * f; a2 = aP + d; a2 = an + giro(a2 - an) * f; w2 = np.stack([np.cos(a2), np.sin(a2)], -1) * r2[:, None]
        t = np.clip((w2 @ eje_ - .004) / (L - .004), 0, 1); xm = np.abs(P[:, 0]); x2 = xm + (.1075 - xm) * .72 * suave(.1, 1, t) + SALE * t**1.08
        N = np.stack([lado * x2, CONCHA[1] + w2[:, 1], CONCHA[0] - w2[:, 0]], -1); b = BASE[borde_o]; b = b[b[:, 0] * lado > 0]; k = suave(-.001, .011, cKDTree(b).query(P)[0] - .0005) * (~np.isin(iv, borde_o)); D[iv] = (N - P) * k[:, None]
    return D


# contorno de perfil (atrás, arriba) y cuánto se separa la punta de la cabeza
CONCHA = (.0005, .0915); SALE = .063
HOJA_ELFO = [(-.0125, .010), (-.0095, .024), (.002, .037), (.024, .054), (.052, .0745), (.0425, .047), (.0325, .019), (.0225, -.004), (.0125, -.020), (.001, -.0285), (-.011, -.022), (-.0125, -.006)]
DES['oreja_elfo'] = (oreja_elfo(SALE), None)


# Rostro élfico: puntos de la cara (mm; x, y, y cuánto avanza z) llevados a los de la hoja de diseño, de frente y de perfil. Entre ellos, una deformación suave.
#        de (x, y)      a (x, y)      z
CALCO = [((0, 130), (0, 130), 0), ((0, 115), (0, 115), -1), ((0, 95), (0, 95), -4), ((0, 77), (0, 76), -5), ((0, 60), (0, 63.5), -4), ((16.5, 68), (14, 70), -2.5), ((9, 100), (7.6, 100), -2), ((11, 85), (9, 85), -3),
         ((0, 45), (0, 49.5), -6), ((0, 36), (0, 43), -5), ((0, 23), (0, 33.5), -6), ((29, 34), (25.5, 42.5), -2), ((14, 43), (12.5, 47.5), -5), ((14, 25), (12.5, 35), -5),
         ((0, 17), (0, 27), -5), ((0, 5), (0, 13), -6), ((0, -11), (0, -1), -6), ((24, -7), (17, 3), -5), ((44, 9), (35, 15), -4), ((59, 25), (51, 30), -2), ((67, 45), (61, 47), -1), ((71, 70), (68, 71), 0), ((45, 78), (45, 80), 1),
         ((53, 113), (56, 116.5), 0), ((19, 112), (20, 111.5), 0), ((38, 120), (38, 120), 0), ((38, 108), (38, 109), 0), ((40, 133), (40, 134), 1), ((74, 100), (74, 100), 0), ((74, 125), (74, 125), 0), ((0, 155), (0, 155), 0), ((50, 152), (50, 152), 0)]


def rostro_elfico():
    from scipy.interpolate import RBFInterpolator
    B = BASE + DES['mujer'][0] * .6 + DES['nariz_ancha'][1] * .4; ca = np.unique(Fv[~oc]); A, D = [], []
    for (x, y), (x2, y2), dz in CALCO:
        q = B[ca]; k = ca[np.argsort(np.hypot(q[:, 0] - x / 1e3, q[:, 1] - y / 1e3) + np.where(q[:, 2] < .03, 1, 0) - q[:, 2] * .08)[0]]          # el vértice de la cara más cercano a ese punto
        for l in ((1, -1) if x else (1,)): A.append(B[k] * (1 if B[k, 0] * l >= 0 else -1, 1, 1) if x else B[k] * (0, 1, 1)); D.append(((x2 - x) * l / 1e3, (y2 - y) / 1e3, dz / 1e3))
    for l in (1, -1):
        for q in ((.080, .02, .015), (.082, .07, .02), (.055, -.03, .02), (.085, .13, .02), (.06, .2, .05)): A.append(np.array(q) * (l, 1, 1)); D.append((0, 0, 0))
    A, D = np.array(A), np.array(D); f = RBFInterpolator(A * 1e3, D * 1e3, kernel='thin_plate_spline', smoothing=2.)(B * 1e3) / 1e3
    f[:, 0] = np.where(np.abs(B[:, 0]) < 1e-4, 0, f[:, 0]); w = suave(.022, .062, B[:, 2]) * suave(.172, .145, B[:, 1]); oreja = np.zeros(NV2, bool); oreja[np.unique(qv)] = True; f = f * (w * ~oreja)[:, None]
    # óvalo afilado: el contorno de la cara, de la sien a la barbilla, se estrecha hasta el de la hoja (factor por alturas, medido sobre el dibujo)
    X, Y_, Z_ = np.abs(B[:, 0] + f[:, 0]), B[:, 1] + f[:, 1], B[:, 2]; k = 1 - np.interp(Y_ * 1e3, [0, 10, 20, 30, 40, 50, 60, 75, 95, 115], [.74, .77, .80, .835, .87, .90, .92, .94, .97, 1])
    f[:, 0] -= (B[:, 0] + f[:, 0]) * k * suave(.008, .045, X) * suave(.000, .050, Z_) * suave(-.045, -.010, Y_) * ~oreja; return f


DES['elfico'] = (rostro_elfico(), None); v_ = np.linalg.norm(DES['elfico'][0], axis=1); print('rostro élfico: mueve hasta', round(v_[np.unique(Fv)].max() * 1e3, 1), 'mm')

# Rostro de orco, calcado igual de su hoja (referencias/orco): aquí cada punto dice a qué profundidad z va (mm)
#        de (x, y)      a (x, y, z)
ORCO = [((0, 155), (0, 157, 124)), ((0, 140), (0, 139, 131)), ((0, 122), (0, 123, 127)), ((0, 100), (0, 107, 134)), ((0, 80), (0, 93, 142)), ((0, 71), (0, 81, 137)), ((0, 64), (0, 74, 126)), ((0, 55), (0, 62, 128)), ((0, 48), (0, 53, 131)),
        ((0, 40), (0, 46, 131)), ((0, 28), (0, 31, 132)), ((0, 21), (0, 23, 124)), ((0, 8), (0, 5, 127)), ((0, -12), (0, -14, 113)),
        ((13, 134), (12, 129, '+7')), ((38, 139), (40, 136, '+8')), ((60, 134), (66, 134, '+5')), ((19.5, 120), (20, 118.5, '+0')), ((55, 120), (54, 121.5, '+0')), ((39, 127), (38, 125.5, '+1')), ((39, 115.5), (38, 116, '+0')),
        ((21, 74), (25, 90, '-3')), ((15, 84), (20, 100, '-3')), ((10, 69), (13, 82, '-5')), ((10, 110), (13, 112, '+2')), ((30, 90), (31, 100, '+0')), ((40, 62), (55, 64, '+5')), ((22, 62), (30, 68, '+3')), ((31, 37.5), (48, 37, '-5')),
        ((15, 47), (24, 52, '-2')), ((15, 39.5), (24, 44.5, '+1')), ((15, 28), (25, 30, '+4')), ((20, 20), (28, 20, '+3')), ((31, 64), (42, 69, '-1')), ((20, 0), (24, -4, '+3')), ((35, 8), (40, 1, '+3')), ((50, 20), (57, 13, '+2')), ((64, 38), (75, 34, '+0')),
        ((70, 70), (79, 70, '+0')), ((71, 100), (80, 103, '+1')), ((74, 125), (79, 126, '+1')), ((72, 150), (72, 150, '+1')), ((40, 155), (40, 157, '+3'))]

CUELLO_ORCO = .26


def rostro_orco():
    from scipy.interpolate import RBFInterpolator
    B = BASE; ca = np.unique(Fv[~oc]); A, D = [], []
    for (x, y), (x2, y2, z2) in ORCO:
        q = B[ca]; k = ca[np.argsort(np.hypot(q[:, 0] - x / 1e3, q[:, 1] - y / 1e3) + np.where(q[:, 2] < .03, 1, 0) - q[:, 2] * .08)[0]]; dz = float(z2) if isinstance(z2, str) else z2 - B[k, 2] * 1e3
        for l in ((1, -1) if x else (1,)): p_ = B[k] * (np.sign(B[k, 0] or 1) * l, 1, 1) if x else B[k] * (0, 1, 1); A.append(p_); D.append((x2 * l / 1e3 - p_[0], y2 / 1e3 - p_[1], dz / 1e3))
    for l in (1, -1):
        for q in ((.088, .07, -.005), (.060, -.045, .02), (.090, .13, -.005), (.06, .2, .05), (.03, .2, .09)): A.append(np.array(q) * (l, 1, 1)); D.append((0, 0, 0))
        A.append(np.array((.078, .035, .005)) * (l, 1, 1)); D.append((.003 * l, -.003, 0))
    f = RBFInterpolator(np.array(A) * 1e3, np.array(D) * 1e3, kernel='thin_plate_spline', smoothing=1.)(B * 1e3) / 1e3
    f[:, 0] = np.where(np.abs(B[:, 0]) < 1e-4, 0, f[:, 0]); oreja = np.zeros(NV2, bool); oreja[np.unique(qv)] = True; f *= (suave(-.004, .030, B[:, 2]) * suave(.182, .158, B[:, 1]) * suave(-.050, -.022, B[:, 1]) * ~oreja)[:, None]
    # cuello de toro: el arranque del cuello se ensancha con él (cuello del cuerpo de orco)
    q = B[:, [0, 2]] - (0, .018); w = suave(.058, .004, B[:, 1]) * suave(.080, .035, B[:, 2]) * ~oreja; f[:, [0, 2]] = f[:, [0, 2]] * (1 - w)[:, None] + (q * CUELLO_ORCO * w[:, None])
    return f + (oreja_elfo(.022) - DES['oreja_elfo'][0])          # la oreja de punta, más recogida que la de los elfos


DES['orco'] = (rostro_orco(), None); v_ = np.linalg.norm(DES['orco'][0], axis=1); print('rostro de orco: mueve hasta', round(v_[np.unique(Fv[~oc])].max() * 1e3, 1), 'mm')

# Rostro de explorador, medido en su hoja (referencias/halcon): de frente x = (px - 341) × 0,489 e y = 122,4 - (py - 377) × 0,489; de perfil z = 123 + (746 - px) × 0,489 (mm)
#          de (x, y)      a (x, y, z)
HALCON = [((0, 170), (0, 170, '+1')), ((0, 155), (0, 155, 121)), ((0, 140), (0, 140, 125)), ((0, 122), (0, 121, 122)), ((0, 100), (0, 101, 133)), ((0, 80), (0, 80, 142.5)), ((0, 71), (0, 70.5, 138)), ((0, 64), (0, 66, 124)), ((0, 55), (0, 57, 122.5)), ((0, 48), (0, 48, 124)),
          ((0, 40), (0, 42.8, 119)), ((0, 28), (0, 33, 119.5)), ((0, 21), (0, 26, 113.5)), ((0, 8), (0, 10, 115.5)), ((0, -12), (0, -9, 101)),
          ((13, 134), (12, 133, '-1')), ((38, 139), (37, 137, '+1')), ((60, 134), (60, 135, '-1')), ((19.5, 120), (19.2, 118.6, '-4')), ((55, 120), (53.8, 119.6, '-5')), ((39, 127), (37.5, 127.2, '-5')), ((39, 115.5), (37, 114, '-5')),
          ((21, 74), (21, 76, 112)), ((15, 84), (16, 86, '-3')), ((10, 69), (10.5, 72, '-3')), ((10, 110), (9, 110, '-1')), ((30, 90), (30, 92, '-4')), ((40, 62), (40, 64, '-6')), ((22, 62), (22, 65, '-7')), ((31, 37.5), (32, 42, 102.5)),
          ((8.6, 47), (8.6, 50, '-8')), ((15, 47), (16, 48.6, '-8')), ((15, 39.5), (16, 43, '-8')), ((15, 28), (15, 33.4, '-9')), ((20, 20), (20, 25, '-9')), ((31, 64), (31, 65, '-6')), ((20, 0), (20, 2, '-8')), ((35, 8), (34, 9, '-7')), ((50, 20), (48, 22, '-5')), ((64, 38), (62, 39, '-3')),
          ((70, 70), (69, 70, '-1')), ((55, 80), (54, 82, '-2')), ((71, 100), (70, 100, '-1')), ((74, 125), (73, 125, '+0')), ((72, 150), (72, 150, '+0')), ((40, 155), (40, 155, '+1')), ((40, 170), (40, 170, '+0'))]
# mitad del ancho de la cara por alturas, sobre el contorno de la vista de frente (mm)
OVALO_H = ([-9, -2.4, 9, 21, 33, 42, 55, 71, 95, 120, 140, 160], [12, 28.5, 43.5, 57.5, 67.7, 71.8, 74.5, 76, 78, 80, 82, 84])


def rostro_halcon():
    from scipy.interpolate import RBFInterpolator
    B = BASE; ca = np.unique(Fv[~oc]); A, D = [], []
    for (x, y), (x2, y2, z2) in HALCON:
        q = B[ca]; k = ca[np.argsort(np.hypot(q[:, 0] - x / 1e3, q[:, 1] - y / 1e3) + np.where(q[:, 2] < .03, 1, 0) - q[:, 2] * .08)[0]]; dz = float(z2) if isinstance(z2, str) else z2 - B[k, 2] * 1e3
        for l in ((1, -1) if x else (1,)): p_ = B[k] * (np.sign(B[k, 0] or 1) * l, 1, 1) if x else B[k] * (0, 1, 1); A.append(p_); D.append((x2 * l / 1e3 - p_[0], y2 / 1e3 - p_[1], dz / 1e3))
    for l in (1, -1):
        for q in ((.088, .07, -.005), (.060, -.045, .02), (.090, .13, -.005), (.06, .2, .05), (.03, .2, .09), (.078, .035, .000)): A.append(np.array(q) * (l, 1, 1)); D.append((0, 0, 0))
    f = RBFInterpolator(np.array(A) * 1e3, np.array(D) * 1e3, kernel='thin_plate_spline', smoothing=1.)(B * 1e3) / 1e3
    f[:, 0] = np.where(np.abs(B[:, 0]) < 1e-4, 0, f[:, 0]); oreja = np.zeros(NV2, bool); oreja[np.unique(qv)] = True; f *= (suave(-.004, .030, B[:, 2]) * suave(.188, .165, B[:, 1]) * suave(-.050, -.022, B[:, 1]) * ~oreja)[:, None]
    # el óvalo: se mide el ancho de la cara por alturas y se lleva al de la hoja
    P = B + f; c = P[ca]; ys = np.arange(-9, 161, 4.) / 1e3; an = np.array([np.abs(c[(np.abs(c[:, 1] - y) < .006) & (c[:, 2] > .028)][:, 0]).max() for y in ys]); an = ndi.gaussian_filter1d(an, 1.); k = np.interp(ys * 1e3, *OVALO_H) / 1e3 / an; print('óvalo', k.round(2)); k = 1 - np.interp(P[:, 1], ys, np.minimum(k, 1.03))
    f[:, 0] -= P[:, 0] * k * suave(.012, .050, np.abs(P[:, 0])) * suave(.000, .040, P[:, 2]) * suave(-.040, -.012, P[:, 1]) * suave(.165, .140, P[:, 1]) * ~oreja
    # la boca, cerrada: el canto del labio de arriba baja y tapa el de abajo
    Q = Fv[~oc]; Q = Q.reshape(len(Q), -1); P = B + f; fn = np.cross(P[Q[:, 1]] - P[Q[:, 0]], P[Q[:, 2]] - P[Q[:, 0]]); V = np.zeros_like(B); [np.add.at(V, Q[:, c], fn) for c in range(Q.shape[1])]; ny = V[:, 1] / np.maximum(np.linalg.norm(V, axis=1), 1e-12)
    y = P[:, 1] * 1e3; x = np.abs(P[:, 0]) * 1e3; labio = suave(-.35, -.8, ny) * suave(47.5, 45, y) * (y > 41) * suave(33, 26, x) * (B[:, 2] > .108); f[:, 1] -= .0009 * labio; f[:, 2] += .0003 * labio
    for c, r in ojo(B + f):          # los párpados, siempre por fuera del ojo
        v = B[ca] + f[ca] - c; d = np.linalg.norm(v, axis=1); k = (d < r + .0007) & (d > r - .004) & (v[:, 2] > .002); f[ca[k]] += v[k] / d[k][:, None] * (r + .0007 - d[k])[:, None]; print('párpado', k.sum(), 'puntos')
    P = B + f; linea = np.interp(P[:, 2], [.010, .040, .070, .100], [.044, .030, .008, -.006]); w = suave(.004, -.016, P[:, 1] - linea) * suave(.080, .040, P[:, 2]) * ~oreja; f[:, [0, 2]] += (P[:, [0, 2]] - (0, .018)) * (.24 * w)[:, None]; return f          # el cuello, algo más ancho


DES['halcon'] = (rostro_halcon(), None); v_ = np.linalg.norm(DES['halcon'][0], axis=1); print('rostro de explorador: mueve hasta', round(v_[np.unique(Fv[~oc])].max() * 1e3, 1), 'mm')

MALLAS = {'Cabeza': montar(Fv[~oc], Ft[~oc], UV), 'Orejas': montar(qv, qt, UV_O)}
pv = np.concatenate([G[f'helper-{s}-eyelashes-{k}'] for s in 'lr' for k in (1, 2)]); UP = T0.copy()          # pestañas: u a lo largo del párpado, v de la raíz (0) a la punta (1)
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


def tubo(C, R, n=12, cierra=True):
    """Tubo de radio R alrededor de la curva C; triángulos y uv."""
    C = np.asarray(C, float); t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; a = np.cross(t, [.13, .2, 1.]); a /= np.linalg.norm(a, axis=1)[:, None]; b = np.cross(t, a); an = np.linspace(0, 2 * np.pi, n + 1)
    P = C[:, None] + (a[:, None] * np.cos(an)[None, :, None] + b[:, None] * np.sin(an)[None, :, None]) * np.asarray(R)[:, None, None]; m = len(C); k = np.arange((m - 1) * (n + 1)).reshape(m - 1, n + 1)[:, :-1].ravel(); T = np.concatenate([np.stack([k, k + 1, k + n + 2], -1), np.stack([k, k + n + 2, k + n + 1], -1)])
    U = np.stack(np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m)), -1).reshape(-1, 2); P = P.reshape(-1, 3); v = P[T[0]]; nn = np.cross(v[1] - v[0], v[2] - v[0]); T = T if nn @ (v.mean(0) - C[:2].mean(0)) > 0 else T[:, ::-1]; return P, U, T


EXTRAS = {}; BO = BASE + DES['orco'][0]; piel_ = np.unique(Fv[~oc]); lob = np.unique(qv); q_ = BASE + DES['oreja_elfo'][0] + DES['orco'][0]
def anade(nombre, piezas):
    """piezas: (vértices en la cabeza de orco, uv, triángulos, vértice de la piel que los lleva)"""
    P, U, T, A_ = [], [], [], []; n = 0
    for p, u, t, a in piezas: P.append(p); U.append(u); T.append(t + n); A_.append(np.full(len(p), a)); n += len(p)
    EXTRAS[nombre] = (np.concatenate(P), np.concatenate(U), np.concatenate(T), np.concatenate(A_))
col, aros = [], []
for l in (1, -1):
    t = np.linspace(0, 1, 16)
    delante = lambda x, y: np.array([(lambda d: BO[piel_][d < .0045][:, 2].max() if (d < .0045).any() else BO[piel_][np.argmin(d), 2])(np.hypot(BO[piel_, 0] - a, BO[piel_, 1] - b)) for a, b in zip(x, y)])
    for (x0, xm, x1), (y0, y1), gordo, sale in (((.0405, .0480, .0450), (.0370, .0710), .0064, .0030), ((.0285, .0290, .0280), (.0430, .0530), .0033, .0016)):          # el grande y el pequeño de al lado
        X_ = l * ((1 - t)**2 * x0 + 2 * t * (1 - t) * xm + t**2 * x1); Y_ = y0 + (y1 - y0) * t; Z_ = ndi.gaussian_filter1d(delante(X_, Y_), 2, mode='nearest') - gordo * 1.25 + (sale + gordo * .85) * suave(0, .32, t); b0 = np.array((X_[0], Y_[0], Z_[0])); k = piel_[np.argmin(np.linalg.norm(BO[piel_] - b0, axis=1))]
        C_ = np.concatenate([[b0 - (0, .003, .006)], np.stack([X_, Y_, Z_], -1)]); R_ = gordo * np.r_[.8, (1 - t**1.9) * (.88 + .12 * np.sin(t * np.pi)) + .0002 / gordo]; col.append((*tubo(C_, R_), k))
    k = lob[np.argmin(np.where(q_[lob, 0] * l > 0, np.linalg.norm(q_[lob] - np.array([l * .098, .073, -.006]), axis=1), 9))]; c = q_[k] + (l * .0035, -.0045, -.002); a = np.linspace(0, 2 * np.pi, 37); aros.append((*tubo(c + np.stack([l * .002 * np.sin(a), .0105 * np.cos(a), .0105 * np.sin(a)], -1), np.full(37, .0014), 8), k)); print('aro en', q_[k].round(4))
anade('Colmillos', col); anade('Aros', aros)

g = Glb(); mallas, nodos = [], []; N = np.zeros((NV, 3)); q = np.concatenate([Fv[:, [0, 1, 2]], Fv[:, [0, 2, 3]]]); n = np.cross(BASE[q[:, 1]] - BASE[q[:, 0]], BASE[q[:, 2]] - BASE[q[:, 0]])
for c in range(3): np.add.at(N, q[:, c], n)
N[np.unique(pv[..., 0])] = (0, 0, 1); N = FINA @ N; N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
for k, (i, u, t) in MALLAS.items():
    p = {'attributes': {'POSITION': g.dato(BASE[i].astype(np.float32), 'VEC3', 5126, 34962, True), 'NORMAL': g.dato(N[i].astype(np.float32), 'VEC3', 5126, 34962), 'TEXCOORD_0': g.dato(u.astype(np.float32), 'VEC2', 5126, 34962)},
         'indices': g.dato(t.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': 0, 'targets': [{'POSITION': g.disperso(d[i])} for d in FORMAS.values()]}
    mallas.append({'name': k, 'primitives': [p], 'weights': [0.0] * len(FORMAS), 'extras': {'targetNames': list(FORMAS)}}); nodos.append({'name': k, 'mesh': len(mallas) - 1})
for k, (P, U, T, a) in EXTRAS.items():
    lleva = {n: d[a] for n, d in FORMAS.items()}; base = P - lleva['orco+'] - (lleva['oreja_elfo+'] if k == 'Aros' else 0); nn = np.zeros_like(P); q = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for c in range(3): np.add.at(nn, T[:, c], q)
    p = {'attributes': {'POSITION': g.dato(base.astype(np.float32), 'VEC3', 5126, 34962, True), 'NORMAL': g.dato((nn / np.maximum(np.linalg.norm(nn, axis=1), 1e-12)[:, None]).astype(np.float32), 'VEC3', 5126, 34962), 'TEXCOORD_0': g.dato(U.astype(np.float32), 'VEC2', 5126, 34962)},
         'indices': g.dato(T.astype(np.uint16).ravel(), 'SCALAR', 5123, 34963), 'material': 0, 'targets': [{'POSITION': g.disperso(d)} for d in lleva.values()]}
    mallas.append({'name': k, 'primitives': [p], 'weights': [0.0] * len(FORMAS), 'extras': {'targetNames': list(FORMAS)}}); nodos.append({'name': k, 'mesh': len(mallas) - 1})
j = {'asset': {'version': '2.0', 'generator': 'crear_cabeza.py', 'copyright': 'CC0 - MakeHuman (Data Collection AB, Joel Palmius, Jonas Hauquier)'}, 'scene': 0, 'scenes': [{'nodes': [len(nodos)]}], 'nodes': nodos + [{'name': 'Head', 'children': list(range(len(nodos))), 'extras': {'ojos': ojos}}],
     'meshes': mallas, 'materials': [{'name': 'Piel', 'pbrMetallicRoughness': {'baseColorFactor': [.85, .62, .51, 1], 'metallicFactor': 0, 'roughnessFactor': .6}}], 'accessors': g.a, 'bufferViews': g.v, 'buffers': [{'byteLength': len(g.b)}]}
J = json.dumps(j, separators=(',', ':')).encode(); J += b' ' * (-len(J) % 4); g.b += b'\0' * (-len(g.b) % 4)
open(SAL, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(J) + len(g.b)) + struct.pack('<II', len(J), 0x4E4F534A) + J + struct.pack('<II', len(g.b), 0x004E4942) + bytes(g.b))
print(f'{SAL}: {len(FORMAS)} formas, {os.path.getsize(SAL) / 1e6:.2f} MB')
