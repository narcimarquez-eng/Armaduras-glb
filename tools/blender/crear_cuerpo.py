#!/usr/bin/env python3
"""Cuerpos del estudio a partir de MakeHuman (CC0): de cada tramo (tronco, cuello, brazo, antebrazo, muslo, espinilla) se mide el radio alrededor de su
hueso, en una rejilla de alturas y ángulos. Hombre y mujer llevan además lo que cambia con el músculo, el peso y la edad.
El estudio suma esas variaciones según los deslizadores y levanta la malla, así que un solo archivo pequeño da todos los cuerpos.

Los brazos de MakeHuman se giran antes a la pose A del estudio, para que las piezas vecinas compartan superficie y no se note la unión.

Uso: python -I tools/blender/crear_cuerpo.py carpeta_makehuman salida.bin     (carpeta data/mpfb2 del paquete 'anny' de PyPI, licencia CC0)
Formato: uint32 con el largo de la cabecera JSON, la cabecera y los radios en int16 (décimas de milímetro).
"""
import gzip, json, os, struct, sys
import numpy as np
from scipy import ndimage as ndi, sparse as sp
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MH, SAL = sys.argv[1], sys.argv[2]
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
norma = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
rot = lambda e, a: {'x': np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]), 'z': np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])}[e]


def leer_obj(f):
    V, G, g = [], {}, None
    for l in open(f):
        s = l.split()
        if not s: continue
        if s[0] == 'v': V.append([float(x) for x in s[1:4]])
        elif s[0] == 'g': g = s[1]
        elif s[0] == 'f': G.setdefault(g, []).append([int(q.split('/')[0]) - 1 for q in s[1:]])
    return np.array(V), {k: np.array(v) for k, v in G.items()}


V0, G = leer_obj(os.path.join(MH, '3dobjs', 'base.obj')); F = G['body']; NV = F.max() + 1
JV = {k[6:]: np.unique(v) for k, v in G.items() if k.startswith('joint-')}


def meta(n):
    D = np.zeros_like(V0)
    for l in gzip.open(os.path.join(MH, 'targets', n + '.target.gz'), 'rt'):
        if l[0] != '#' and l.strip(): a = l.split(); D[int(a[0])] += [float(x) for x in a[1:4]]
    return D


def cuerpo(sexo, edad='young', musc='average', peso='average'):
    D = V0 + sum(meta(f'macrodetails/{r}-{sexo}-{edad}') for r in ('caucasian', 'african', 'asian')) / 3 + meta(f'macrodetails/universal-{sexo}-{edad}-{musc}muscle-{peso}weight')
    return D * .1                                       # decímetros a metros


# pesos de los huesos, agrupados por tramo
W = json.load(open(os.path.join(MH, 'rigs', 'standard', 'weights.default.json')))['weights']
P = {k: np.zeros(NV) for k in ('tronco', 'cabeza', 'cuello', 'brazo', 'antebrazo', 'muslo', 'espinilla', 'mano', 'pie', 'otro')}
for b, l in W.items():
    lado = b.endswith('.L'); n = b[:-2] if b[-2:] in ('.L', '.R') else b
    if n.startswith('neck'): k = 'cuello'
    elif n.startswith(('head', 'jaw', 'eye', 'tongue', 'oris', 'orbi', 'levator', 'special', 'temporal', 'risorius')): k = 'cabeza'
    elif n.startswith('upperarm'): k = 'brazo'
    elif n.startswith('lowerarm'): k = 'antebrazo'
    elif n.startswith(('wrist', 'finger', 'metacarpal')): k = 'mano'
    elif n.startswith('upperleg'): k = 'muslo'
    elif n.startswith('lowerleg'): k = 'espinilla'
    elif n.startswith(('foot', 'toe')): k = 'pie'
    else: k = 'tronco'
    if k in ('brazo', 'antebrazo', 'mano', 'muslo', 'espinilla', 'pie') and not lado: k = 'otro'
    for i, w in l:
        if i < NV: P[k][i] += w
t = sum(P.values()); t[t == 0] = 1; P = {k: v / t for k, v in P.items()}


def subdividir():
    """Un paso de Catmull-Clark como matriz, para aplicarlo igual a posiciones y pesos."""
    nf = len(F); ar = np.sort(np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2), 1); u, inv = np.unique(ar, axis=0, return_inverse=True); inv = inv.reshape(nf, 4); ne = len(u)
    Fp = sp.csr_matrix((np.full(nf * 4, .25), (np.repeat(np.arange(nf), 4), F.ravel())), (nf, NV)); cu = np.bincount(inv.ravel(), minlength=ne)
    Em = sp.csr_matrix((np.full(ne * 2, .5), (np.repeat(np.arange(ne), 2), u.ravel())), (ne, NV)); Ef = sp.csr_matrix((1 / cu[inv.ravel()], (inv.ravel(), np.repeat(np.arange(nf), 4))), (ne, nf)) @ Fp
    b = (cu < 2)[:, None]; Ep = sp.diags(np.where(cu < 2, 1., .5)) @ Em + sp.diags(np.where(cu < 2, 0., .5)) @ Ef
    n = np.maximum(np.bincount(F.ravel(), minlength=NV), 1); Vf = sp.csr_matrix((1 / n[F.ravel()], (F.ravel(), np.repeat(np.arange(nf), 4))), (NV, nf)) @ Fp
    m = np.maximum(np.bincount(u.ravel(), minlength=NV), 1); Ve = sp.csr_matrix((1 / m[u.ravel()], (u.ravel(), np.repeat(np.arange(ne), 2))), (NV, ne)) @ Em
    Vp = sp.diags(1 / n) @ Vf + sp.diags(2 / n) @ Ve + sp.diags((n - 3) / n) @ sp.eye(NV)
    M = sp.vstack([Vp, Ep, Fp]).tocsr(); q = [np.stack([F[:, i], NV + inv[:, i], np.full(nf, NV + ne) + np.arange(nf), NV + inv[:, i - 1]], 1) for i in range(4)]
    return M, np.concatenate(q)


SUB, FS = subdividir(); PS = {k: SUB @ v for k, v in P.items()}
POSE = {'hombro': .64, 'codo': (-.10, -.05), 'cadera': .04, 'rodilla': .04}


def girar(X, j, w, R):
    return X + w[:, None] * ((X - j) @ R.T + j - X)


def marco(R): return R                                  # columnas = ejes locales en el mundo


def posar(V):
    """Lleva brazo y pierna izquierdos a la pose A del estudio. Devuelve la malla subdividida y el hueso de cada tramo: origen, ejes y largo."""
    J = {k: V[i].mean(0) for k, i in JV.items()}; X = V[:NV].copy(); q = lambda n: J['l-' + n]
    hom, cod, mun, cad, rod, tob = (q(n) for n in ('shoulder', 'elbow', 'hand', 'upper-leg', 'knee', 'ankle'))
    def llevar(a, b, R):                                # giro que pone el hueso a-b en el eje -y de R
        d = norma(b - a); y = -R[:, 1]; v = np.cross(d, y); c = d @ y; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)
    Rh = rot('z', POSE['hombro']); Rc = Rh @ rot('x', POSE['codo'][0]) @ rot('z', POSE['codo'][1]); Rm = rot('z', POSE['cadera']); Rr = Rm @ rot('x', POSE['rodilla'])
    g = llevar(hom, cod, Rh); w = P['brazo'] + P['antebrazo'] + P['mano']; X = girar(X, hom, w, g); cod2 = g @ (cod - hom) + hom; mun2 = g @ (mun - hom) + hom
    g2 = llevar(cod2, mun2, Rc); X = girar(X, cod2, P['antebrazo'] + P['mano'], g2); mun2 = g2 @ (mun2 - cod2) + cod2
    g = llevar(cad, rod, Rm); X = girar(X, cad, P['muslo'] + P['espinilla'] + P['pie'], g); rod2 = g @ (rod - cad) + cad; tob2 = g @ (tob - cad) + cad
    g2 = llevar(rod2, tob2, Rr); X = girar(X, rod2, P['espinilla'] + P['pie'], g2); tob2 = g2 @ (tob2 - rod2) + rod2
    return SUB @ X, {'hombro': hom, 'cadera': cad, 'cuello': J['neck']}, {'brazo': (hom, Rh, np.linalg.norm(cod - hom)), 'antebrazo': (cod2, Rc, np.linalg.norm(mun - cod)), 'muslo': (cad, Rm, np.linalg.norm(rod - cad)), 'espinilla': (rod2, Rr, np.linalg.norm(tob - rod))}


# rejilla de cada tramo: alturas en partes del hueso (0 = articulación de arriba, 1 = la de abajo); en el tronco 0 = cadera y 1 = hombro
def alturas(a, b, n, dens=()):
    x = np.linspace(a, b, 2000); d = np.ones_like(x)
    for c, an, k in dens: d += k * np.exp(-((x - c) / an)**2)
    s = np.cumsum(d); s = (s - s[0]) / (s[-1] - s[0]); return np.interp(np.linspace(0, 1, n), s, x)


TR = {'tronco': (alturas(-.20, 1.235, 78, ((1.08, .12, 1.0),)), 64), 'brazo': (alturas(-.34, 1.17, 46), 40), 'antebrazo': (alturas(-.18, 1.09, 38), 36), 'muslo': (alturas(-.26, 1.12, 48), 40), 'espinilla': (alturas(-.13, 1.08, 42), 36)}
DOMO = {'tronco': (.10, .035), 'brazo': (.16, .13), 'antebrazo': (.14, .08), 'muslo': (.14, .10), 'espinilla': (.11, .07)}   # cierre redondeado de cada punta


def rellenar(R, ok):
    """Huecos (donde sigue el tramo vecino): superficie tensa, sin abombar."""
    A = np.where(ok, R, 0.); i = ndi.distance_transform_edt(~np.concatenate([ok] * 3, 1), return_distances=False, return_indices=True); n = R.shape[1]; A = np.concatenate([R] * 3, 1)[tuple(i)][:, n:2 * n]
    for _ in range(500):
        B = np.pad(A, ((1, 1), (0, 0)), 'edge'); m = (B[:-2] + B[2:] + np.roll(A, 1, 1) + np.roll(A, -1, 1)) / 4; A = np.where(ok, R, m)
    return A


def medir(V):
    X, J, H = posar(V); N = {}; tri = np.concatenate([FS[:, [0, 1, 2]], FS[:, [0, 2, 3]]]); sal = {}
    fuera = {'tronco': PS['tronco'] + PS['cuello'] * .7, 'brazo': PS['brazo'] + PS['antebrazo'] * .9, 'antebrazo': PS['antebrazo'] + .9 * PS['brazo'] + PS['mano'], 'muslo': PS['muslo'] + .9 * PS['espinilla'], 'espinilla': PS['espinilla'] + .9 * PS['muslo'] + PS['pie']}
    propio = {'tronco': PS['tronco'] + PS['cuello'] + PS['cabeza'] + PS['otro'], 'brazo': PS['brazo'], 'antebrazo': PS['antebrazo'] + PS['mano'], 'muslo': PS['muslo'], 'espinilla': PS['espinilla'] + PS['pie']}
    # el lado derecho queda sin posar: el tronco se mide sólo en su mitad izquierda y se refleja
    for k, (s, na) in TR.items():
        cara = fuera[k][tri].min(1) > (.12 if k != 'tronco' else .22); T = tri[cara]; bvh = BVHTree.FromPolygons([Vector(p) for p in X], T.tolist()); R = np.zeros((len(s), na)); ok = np.zeros((len(s), na), bool)
        if k == 'tronco':
            y = J['cadera'][1] + s * (J['hombro'][1] - J['cadera'][1]); an = np.linspace(-np.pi / 2, np.pi / 2, na // 2 + 1)           # ángulo: -90 espalda, 0 costado izquierdo, 90 pecho
            z0 = np.interp(s, [-.2, .15, .55, .9, 1.2], [J['cadera'][2] - .005, J['cadera'][2] - .005, J['cadera'][2] + .012, J['cuello'][2] + .004, J['cuello'][2] + .004]); O = np.stack([np.full_like(y, 1e-5), y, z0], 1); E = np.eye(3); an = np.concatenate([an, np.full(na - len(an), np.nan)])
        else:
            o, E, L = H[k]; O = o - np.outer(s * L, E[:, 1]); an = np.arange(na) / na * 2 * np.pi
        w = propio[k]
        for i in range(len(s)):
            for j in range(na):
                if np.isnan(an[j]): continue
                d = E @ np.array([np.cos(an[j]), 0, np.sin(an[j])]); h, n, f, r = bvh.ray_cast(Vector(O[i]), Vector(d), .45)
                if h is None or np.dot(n, d) < .02: continue
                t = T[f]; b = np.linalg.norm(X[t] - np.array(h), axis=1); b = 1 / np.maximum(b, 1e-5); mio = (w[t] * b).sum() / b.sum()
                R[i, j] = r - .0035 * (1 - suave(.25, .5, mio)); ok[i, j] = True                          # se mete bajo el vecino donde manda él
        if k == 'tronco':
            m = na // 2; R = np.concatenate([R[:, :m + 1], R[:, 1:m][:, ::-1]], 1); ok = np.concatenate([ok[:, :m + 1], ok[:, 1:m][:, ::-1]], 1)
        # rayos que se cuelan hasta otra parte: saltos bruscos respecto a su entorno
        med = ndi.median_filter(np.pad(np.pad(rellenar(R, ok), ((0, 0), (2, 2)), 'wrap'), ((2, 2), (0, 0)), 'edge'), (5, 5))[2:-2, 2:-2]; ok &= np.abs(R - med) < .02 + .10 * med
        R = rellenar(R, ok); R = ndi.gaussian_filter(R, (.55, .55), mode=('nearest', 'wrap'))
        if k == 'tronco':                               # maniquí neutro: sin detalles íntimos, sólo el volumen general
            G = ndi.gaussian_filter(R, (1.6, 1.8), mode=('nearest', 'wrap')); j = np.arange(na) / na * 2 * np.pi - np.pi / 2; ab = suave(.30, .12, s)[:, None]; pe = .75 * (suave(.50, .62, s) * suave(1.0, .9, s))[:, None] * suave(.1, .4, np.sin(j)); m = np.maximum(ab, pe)
            R = R * (1 - m) + G * m
        if k in ('antebrazo', 'espinilla'): i = np.searchsorted(s, .95 if k == 'antebrazo' else .90); R[i:] = R[i]           # la mano y el pie los pone el estudio
        a, b = DOMO[k]; e = np.clip((s[0] + a - s) / a, 0, 1); R *= (np.maximum(1 - e**2, 0) ** .45)[:, None]; e = np.clip((s - s[-1] + b) / b, 0, 1); R *= (np.maximum(1 - e**2, 0) ** .45)[:, None]
        sal[k] = R
        if k == 'tronco': sal['z0'] = z0 - J['cadera'][2]
    sal['hueso'] = [J['hombro'][0], J['cadera'][0], J['hombro'][1] - J['cadera'][1], J['cuello'][1] - J['cadera'][1], J['hombro'][2] - J['cadera'][2], J['cuello'][2] - J['cadera'][2]] + [H[k][2] for k in ('brazo', 'antebrazo', 'muslo', 'espinilla')]
    return sal


if __name__ == '__main__':
    VAR = [(f'{s[0]}_{n}', (s,) + a) for s in ('male', 'female') for n, a in (('base', ()), ('fuerte', ('young', 'max')), ('flojo', ('young', 'min')), ('grueso', ('young', 'average', 'max')), ('delgado', ('young', 'average', 'min')), ('fuertegrueso', ('young', 'max', 'max')), ('mayor', ('old',)))]
    datos = []; cab = {'tramos': {k: {'s': [round(float(x), 5) for x in s], 'n': n} for k, (s, n) in TR.items()}, 'variantes': {}}; tmp = {}
    for n, a in VAR:
        m = medir(cuerpo(*a)); tmp[n] = m; cab['variantes'][n] = {'hueso': [round(float(x), 4) for x in m['hueso']], 'z0': [round(float(x), 4) for x in m['z0']]}
        for k in TR: datos.append(np.round(np.clip(m[k], 0, 3) * 1e4).astype('<i2').ravel())
        print(n, 'hombro %.3f cadera %.3f' % tuple(m['hueso'][:2]), {k: '%.3f' % m[k].max() for k in TR}, flush=True)
    j = json.dumps(cab, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4); b = np.concatenate(datos).tobytes()
    open(SAL, 'wb').write(struct.pack('<I', len(j)) + j + b); print('%.0f KB' % ((len(j) + len(b)) / 1024))
