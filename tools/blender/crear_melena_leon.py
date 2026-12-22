#!/usr/bin/env python3
"""Melena media peinada hacia atrás, en tarjetas: mechones tumbados sobre el cráneo del maniquí (referencias/cabeza_base.json).

Las hebras de la textura son pelos de verdad renderizados con Cycles; la textura sale en grises con transparencia, y el color
(raíz, punta y mechas) lo pone el estudio. Trabaja en los ejes del hueso de la cabeza: x izquierda, y arriba, z delante.
La malla lleva dos formas alternativas: 'corona' (el pelo se hunde bajo el aro) y 'casco' (pegado al cráneo).

Uso: python tools/blender/crear_melena_leon.py salida.glb [--rapido] [--textura=atlas.png]
"""
import json
import os
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Matrix
from scipy import ndimage as ndi

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.abspath([a for a in sys.argv[1:] if a.endswith('.glb')][0])
RAPIDO = '--rapido' in sys.argv
TEX = ([a.split('=', 1)[1] for a in sys.argv if a.startswith('--textura=')] or [os.path.join(tempfile.mkdtemp(), 'melena.png')])[0]
AN, AL, COLS = (1024, 1024, 8) if RAPIDO else (2048, 1024, 8)
rng = np.random.default_rng(45)
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
norma = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

# ---------------------------------------------------------------------------- cabeza
B = json.load(open(os.path.join(AQUI, 'referencias', 'cabeza_base.json')))
CEN, CRA, CUE = np.array(B['centro']), ndi.gaussian_filter(np.array(B['craneo']), (.6, .8), mode='nearest'), ndi.gaussian_filter(np.array(B['cuello']), (1, .8), mode='nearest')


def fuera(P):
    """Distancia (aproximada) por fuera del cráneo y del cuello con la gola."""
    P = np.asarray(P, float)
    if P.ndim == 1: return fuera(P[None])[0]
    Q = P - CEN; R = np.linalg.norm(Q, axis=-1); la = np.degrees(np.arcsin(np.clip(Q[..., 1] / np.maximum(R, 1e-9), -1, 1))); lo = np.degrees(np.arctan2(Q[..., 0], Q[..., 2]))
    a = R - ndi.map_coordinates(CRA, [(la + 90) / 5, (lo + 180) / 5], order=1, mode='nearest')
    x, z = P[..., 0], P[..., 2] - B['eje_z']; th = np.degrees(np.arctan2(x, z)); b = np.hypot(x, z) - ndi.map_coordinates(CUE, [(P[..., 1] - B['y'][0]) / B['y'][1], (th + 180) / 10], order=1, mode='nearest')
    b = b + .5 * np.clip(P[..., 1] - .055, 0, 1); k = .012; h = np.clip(.5 + .5 * (b - a) / k, 0, 1)      # unión suave en la nuca
    return b * (1 - h) + a * h - k * h * (1 - h)


def normal(P):
    P = np.asarray(P, float); e = np.concatenate([np.eye(3), -np.eye(3)]) * .004; D = fuera(P[None] + e.reshape((6,) + (1,) * (P.ndim - 1) + (3,))); return norma(np.moveaxis(D[:3] - D[3:], 0, -1))


def volumen(P):
    """Grosor de la melena en cada sitio: copete delante y arriba, sienes pegadas, nuca con cuerpo."""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]; arriba = suave(.17, .24, y); lado = suave(.055, .095, x) * suave(.225, .16, y); atras = suave(.0, -.08, z)
    v = .015 + .011 * arriba + .009 * atras * suave(-.02, .10, y); v = v * (1 - .52 * lado * (1 - atras)) + .004 * suave(.05, .10, z) * arriba
    return v + .013 * suave(.09, -.01, y) + .017 * suave(.10, .0, y) * suave(.03, .08, x)


def cuero(P):
    """¿Nace pelo aquí? Frente con entradas suaves, sienes, sin orejas, nuca."""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    frente = .176 - .004 * np.exp(-(x / .018)**2) + .010 * np.exp(-((x - .055) / .018)**2) - .055 * suave(.066, .092, x)
    ok = np.where(z > .045, y > frente, y > np.where(z > -.030, np.maximum(.152, frente - .1), .035 + .11 * suave(-.060, -.036, z)))
    patilla = (x > .08) & (z > .026) & (z < .048) & (y > .118); return ok | patilla


# ---------------------------------------------------------------------------- peinado: curvas que resbalan por la cabeza
def peinar(raiz, capa, fin, paso=.004, tope=130, abre=0.0, semilla=0.0, corta=9.0):
    """Recorrido de un mechón desde la raíz. capa: 0 pegado al cráneo … 1 por fuera; fin: altura a la que acaba."""
    P = [np.array(raiz, float)]; d = np.array([0, .3, -1.0]); s = 0; h = .0015
    while len(P) < tope and s < corta:
        p = P[-1]; n = normal(p); x, y, z = p; ax = abs(x); caer = suave(.02, -.085, z) * .9 + .1 * suave(.21, .15, y)
        oreja = suave(.070, .088, ax) * suave(.165, .140, y) * suave(-.048, -.036, z); caer = caer * (1 - oreja)
        meta = np.array([0, -caer, -(1 - caer) - .05]) + oreja * np.array([0, .45, -.6])
        meta[0] += np.sign(x) * (.16 * suave(.12, .02, y) * suave(.03, .08, ax) + abre * suave(.16, .02, y))
        if y < .045: meta = np.array([meta[0] + np.sign(x) * .10, -1.0, -.12 + (.30 + abre) * suave(.05, .09, ax)]) + n * .55 * suave(.0, -.05, y)
        meta = meta - n * (meta @ n) if y > .0 else meta - n * min(0, meta @ n); d = d * .72 + norma(meta) * .28; d = norma(d - n * (d @ n) * (.9 if y > 0 else .35))
        q = p + d * paso; s += paso; o = float(volumen(q)) * (.10 + .90 * capa) + .012 * capa * suave(-.01, -.06, q[1]); h += (o - h) * (.13 if capa > .5 else .2); q = q + normal(q) * (h - float(fuera(q)))
        P.append(q)
        if q[1] < fin: break
    P = np.array(P); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return P, L


def remuestrea(P, L, n, curva=1.0):
    t = np.linspace(0, 1, n)**curva * L[-1]; P = ndi.gaussian_filter1d(P, 1.6, axis=0, mode='nearest'); return np.stack([np.interp(t, L, P[:, i]) for i in range(3)], -1), t


class Malla:
    def __init__(s): s.P, s.F, s.U, s.O, s.G, s.N = [], [], [], [], [], []; s.n = 0

    def rejilla(s, P, U, oc, sem, N=None):
        """P (largo, ancho, 3). U textura, oc = luz que llega (1 fuera, 0 enterrado), sem = azar del mechón."""
        a, b = P.shape[:2]; i = np.arange(a * b).reshape(a, b) + s.n; f = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        q = P.reshape(-1, 3); T = np.gradient(P, axis=0).reshape(-1, 3); n = normal(q) if N is None else N.reshape(-1, 3)
        k = np.cross(q[f[:, 1] - s.n] - q[f[:, 0] - s.n], q[f[:, 3] - s.n] - q[f[:, 0] - s.n]); f = f[:, ::-1] if (k * n[f[:, 0] - s.n]).sum() < 0 else f
        s.P.append(q); s.F.append(f); s.U.append(U.reshape(-1, 2)); s.O.append(np.stack([oc.reshape(-1), np.full(a * b, sem)], -1)); s.G.append(norma(T)); s.N.append(n); s.n += a * b


M = Malla()


def tarjeta(P, L, ancho, col, capa, sem, n=13, m=4, giro=0.0, comba=.18, desvio=0.0, junta=.5, luz=1.0, v0=0.0, v1=1.0, onda=0.0):
    """Cinta a lo largo del mechón. desvio: distancia lateral al centro del mechón, que se recoge hacia la punta (junta)."""
    C, t = remuestrea(P, L, n, .92); T = norma(np.gradient(C, axis=0)); N = normal(C); S = norma(np.cross(T, N)); N = norma(np.cross(S, T)); u = np.linspace(-1, 1, m); f = t / t[-1]
    w = ancho * np.where(f < .12, .62 + .38 * suave(0, .12, f), 1) * (1 - .34 * suave(.55, 1, f)); lado = desvio * (1 - junta * suave(.15, .95, f)) + onda * np.sin(f * 9 + sem * 6.3) * f * (.5 + 1.4 * f)
    a = giro * (.3 + f); S2 = S * np.cos(a)[:, None] + N * np.sin(a)[:, None]; N2 = N * np.cos(a)[:, None] - S * np.sin(a)[:, None]
    X = C[:, None] + S[:, None] * lado[:, None, None] + S2[:, None] * (u * w[:, None] / 2)[..., None] + N2[:, None] * (comba * w[:, None] * (1 - u**2) - comba * w[:, None] * .5)[..., None]
    dentro = fuera(X); X = X + normal(X) * np.clip(.0016 - dentro, 0, None)[..., None]
    U = np.stack(np.broadcast_arrays((col + .03 + (u[None] + 1) / 2 * .94) / COLS, (v0 + (v1 - v0) * f)[:, None]), -1); oc = np.broadcast_to(luz * (.42 + .58 * capa) * (1 - .22 * np.abs(u[None])**2), X.shape[:2]) * (.80 + .20 * suave(0, .15, f))[:, None]
    M.rejilla(X, U, oc * (1 - .25 * suave(.06, -.02, X[..., 1]) * (X[..., 2] > -.07)), sem)


def raices(n, zona, dist):
    """Puntos repartidos por el cuero cabelludo con separación mínima."""
    v = norma(rng.normal(size=(6000, 3))); v[:4500, 1] = np.abs(v[:4500, 1]); p = CEN + rng.permutation(v) * .10; out = []
    for _ in range(3): p = p - normal(p) * (fuera(p) - .001)[:, None]
    for q in p[cuero(p)]:
        if zona(q) and all(np.linalg.norm(q - w) > dist for w in out): out.append(q)
        if len(out) >= n: break
    return out


DENTRO = lambda p: bool(cuero(p + np.array([0, -.009, .010])))        # lejos de la línea de la frente: ahí sólo pelo fino


def orilla(n, tope=74):
    """Nacimiento del pelo: de sien a sien, por encima de la frente."""
    out = []
    for t in np.linspace(-1, 1, n):
        lon = t * tope; v0 = None
        for la in np.arange(5, 75, .5):
            v = np.array([np.sin(np.radians(lon)) * np.cos(np.radians(la)), np.sin(np.radians(la)), np.cos(np.radians(lon)) * np.cos(np.radians(la))]); p = CEN + v * .12
            for _ in range(3): p = p - normal(p) * (fuera(p) - .001)
            if cuero(p): v0 = p; break
        if v0 is not None: out.append(v0)
    return out


FIN = lambda a, b: rng.uniform(a, b)
# 0) cuero cabelludo: una malla con la misma textura, peinada de la frente a la nuca (los polos caen en las orejas)
def base():
    na, nb = (34, 26); a, b = np.meshgrid(np.radians(np.linspace(20, 218, na)), np.radians(np.linspace(-74, 74, nb)), indexing='ij'); X = CEN + .1 * np.stack([np.sin(b), np.cos(b) * np.sin(a), np.cos(b) * np.cos(a)], -1)
    for _ in range(3): X = X - normal(X) * (fuera(X) - .0012)[..., None]
    n0 = M.n; U = np.stack([(np.linspace(0, 3, nb)[None] + 0 * a) % 1 * 0 + (np.abs((np.linspace(0, 6, nb) % 2) - 1) * .92 + .04)[None] / COLS, np.broadcast_to(np.linspace(.04, .55, na)[:, None], a.shape)], -1); M.rejilla(X, U, np.full(a.shape, .42), .5)
    C_ = X.reshape(-1, 3); ok = cuero(C_ + np.array([0, -.004, 0])) & cuero(C_ + np.array([0, -.004, .008])) & (cuero(C_ + np.array([0, -.012, .012])) | (C_[:, 2] < .03)) & cuero(C_); F_ = M.F[-1]; M.F[-1] = F_[ok[F_ - n0].all(1)]


base()
# 1) fondo tupido pegado a la cabeza: que nunca asome piel
for p in raices(120, DENTRO, .015):
    P, L = peinar(p, .12, FIN(-.055, -.015)); tarjeta(P, L, .030, rng.integers(0, 3), .10, rng.random(), n=9, m=3, comba=.10)
# 2) cuerpo: mechones de tres tarjetas que se juntan hacia la punta; cada uno con su altura y su luz, para que se lean separados
for capa, n, dist, fin in ((.46, 40, .022, (-.070, -.030)), (.80, 34, .024, (-.085, -.020))):
    for p in raices(n, DENTRO, dist):
        sem = rng.random(); alto = rng.uniform(-.16, .16); P, L = peinar(p, capa + alto, FIN(*fin), abre=rng.normal(0, .22))
        if L[-1] < .05: continue
        for d in (-1, 0, 1): tarjeta(P, L * rng.uniform(.95, 1), .0185, rng.integers(0, 5), capa, np.clip(sem + rng.normal(0, .06), 0, 1), n=12, m=3, giro=d * .42, desvio=d * .0105, junta=.80, comba=.24, onda=.004, luz=1 + alto * 1.2 - .10 * abs(d))
# 3) capa de fuera: mechones que salen del nacimiento de la frente y cruzan toda la cabeza
bor = orilla(30)
for i, p in enumerate(bor):
    sem = rng.random(); alto = rng.uniform(-.16, .12); P, L = peinar(p, .96 + alto, FIN(-.080, .045), abre=rng.normal(0, .18))
    for d in (-.6, .6): tarjeta(P, L * rng.uniform(.93, 1), .0165, rng.integers(3, 6), 1.0, np.clip(sem + rng.normal(0, .07), 0, 1), n=17, m=3, giro=d * .45, desvio=d * .009, junta=.75, comba=.24, onda=.005, luz=1 + alto)
# 4) nacimiento fino en la frente y las sienes
for p in orilla(76, 80) + orilla(76, 80):
    P, L = peinar(p + rng.normal(0, .003, 3), rng.uniform(.35, .75), -.05, corta=rng.uniform(.05, .10)); tarjeta(P, L, .014, rng.integers(4, 8), .8, rng.random(), n=7, m=2, giro=rng.normal(0, .15), comba=0)
# 5) sueltos
for p in raices(34, lambda p: p[1] > .10, .02):
    P, L = peinar(p, rng.uniform(1.0, 1.22), FIN(-.06, .02), abre=rng.normal(0, .35)); tarjeta(P, L, .009, rng.integers(6, 8), 1.0, rng.random(), n=13, m=2, giro=rng.normal(0, .3), comba=0, onda=.006)
# 6) patillas
for s in (1, -1):
    for i in range(9):
        p = np.array([s * .10, rng.uniform(.122, .160), rng.uniform(.030, .046)])
        for _ in range(4): p = p - normal(p) * (fuera(p) - .001)
        P = np.stack([p + np.array([0, -1, -.30]) * t for t in np.linspace(0, rng.uniform(.018, .030), 6)]); P = P - normal(P) * (fuera(P) - .002)[:, None]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; tarjeta(P, L, .011, rng.integers(5, 7), .6, rng.random(), n=5, m=2, comba=0)


def formas(P):
    """Las dos formas apretadas: mismo pelo, menos separado del cráneo."""
    o, n, y, z = fuera(P), normal(P), P[:, 1], P[:, 2]; yc = .170 - .011 * suave(.05, -.09, z) * 1.0
    k = np.exp(-(np.clip(np.abs(y - yc) - .020, 0, None) / .014)**2) * suave(.055, .10, y); tope = .0055; ap = np.where(o > tope * .5, tope * .5 + (o - tope * .5) * np.clip(tope * .5 / .024, 0, 1), o)
    corona = P + n * ((ap - o) * k)[:, None]; k2 = suave(.05, .09, y); ap2 = np.minimum(o, .0020 + o * .14); return corona, P + n * ((ap2 - o) * k2)[:, None]


# ---------------------------------------------------------------------------- textura: hebras renderizadas
def escena():
    bpy.ops.wm.read_factory_settings(use_empty=True); e = bpy.context.scene; e.render.engine = 'CYCLES'; e.cycles.device = 'CPU'; return e


def hebras():
    e = escena(); H = AL / (AN / COLS); V, F, S = [], [], []; nv = 0; lados = 5; r2 = np.random.default_rng(7)
    #        hebras, submechones, grosor, dónde empiezan a acabar las puntas, raíz irregular
    TIPOS = [(330, 7, 1, .84, .0), (320, 5, 1, .78, .0), (320, 9, 1, .86, .0), (270, 6, 1, .74, .07), (240, 4, 1, .70, .08), (130, 5, .9, .55, .08), (75, 4, .9, .5, .10), (42, 3, .9, .45, .08)]
    for c, (n, sub, g, pf, ri) in enumerate(TIPOS):
        cs = (np.arange(sub) + .5 + r2.uniform(-.25, .25, sub)) / sub; fs = r2.uniform(pf, 1, sub); zs = r2.uniform(0, .10, sub); on = r2.uniform(0, 6.3, sub)
        for _ in range(n):
            x0 = r2.uniform(.03, .97); j = int(np.argmin(np.abs(cs - x0) + r2.uniform(0, .10, sub))); a = r2.uniform(0, ri + 1e-6); b = min(.995, fs[j] * r2.uniform(.86, 1.0) + .01); t = np.linspace(0, 1, 22); v = a + (b - a) * t
            jun = .30 + .62 * suave(.25, 1, v); x = x0 * (1 - jun) + cs[j] * jun + .020 * np.sin(v * 7 + on[j]) * v + .012 * np.sin(v * 11 + r2.uniform(0, 6)) * r2.uniform(0, 1) + r2.normal(0, .004)
            z = zs[j] + .07 * (1 - ((x0 - cs[j]) * sub)**2 * .8) + r2.uniform(0, .05); x = np.clip(x, .02, .98); gr = r2.uniform(.0045, .0085) * g * (1 - .8 * suave(.55, 1, t)) * (.5 + .5 * suave(0, .06, t) if ri else 1)
            an = np.arange(lados) * 2 * np.pi / lados; q = np.stack([(c + x)[:, None] + gr[:, None] * np.cos(an), np.broadcast_to(((1 - v) * H)[:, None], (22, lados)), np.asarray(z)[..., None] + gr[:, None] * np.sin(an) if np.ndim(z) else z + gr[:, None] * np.sin(an)], -1).reshape(-1, 3)
            i = np.arange(22 * lados).reshape(22, lados); f = np.stack([i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]], -1).reshape(-1, 4) + nv; V.append(q); F.append(f); S.append(np.full(len(q), r2.uniform(.55, 1.0) * (.80 + .20 * zs[j] / .10))); nv += len(q)
    me = bpy.data.meshes.new('h'); me.from_pydata(np.concatenate(V).tolist(), [], np.concatenate(F).tolist()); at = me.attributes.new('luz', 'FLOAT', 'POINT'); at.data.foreach_set('value', np.concatenate(S)); me.polygons.foreach_set('use_smooth', [True] * len(me.polygons)); o = bpy.data.objects.new('h', me); e.collection.objects.link(o)
    m = bpy.data.materials.new('h'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N = lambda k: nt.nodes.new('ShaderNode' + k); ao, a, mu, em, sa = N('AmbientOcclusion'), N('Attribute'), N('Math'), N('Emission'), N('OutputMaterial')
    ao.inputs['Distance'].default_value = .10; ao.samples = 8; a.attribute_name = 'luz'; mu.operation = 'MULTIPLY'; l = nt.links.new; l(ao.outputs['AO'], mu.inputs[0]); l(a.outputs['Fac'], mu.inputs[1]); l(mu.outputs[0], em.inputs['Color']); l(em.outputs[0], sa.inputs[0]); me.materials.append(m)
    cam = bpy.data.cameras.new('c'); cam.type = 'ORTHO'; cam.ortho_scale = max(COLS, H); co = bpy.data.objects.new('c', cam); co.location = (COLS / 2, H / 2, 5); e.collection.objects.link(co); e.camera = co
    e.render.resolution_x, e.render.resolution_y, e.render.film_transparent = AN, AL, True; e.cycles.samples = 24 if RAPIDO else 64; e.cycles.use_denoising = False; e.view_settings.view_transform = 'Raw'; e.render.image_settings.color_mode = 'RGBA'; ruta = TEX + '.bruta.png'; e.render.filepath = ruta; bpy.ops.render.render(write_still=True)
    from PIL import Image
    I = np.asarray(Image.open(ruta)).astype(float) / 255; A = I[..., 3]; Lz = I[..., 0]; p = (A > .5)
    Lz = np.clip((Lz - np.percentile(Lz[p], 2)) / np.ptp(np.percentile(Lz[p], [2, 98])), 0, 1); Lz = .16 + .84 * Lz**.85
    ij = ndi.distance_transform_edt(A < .35, return_distances=False, return_indices=True); Lz = np.where(A < .35, ndi.gaussian_filter(Lz[tuple(ij)], 1.5), Lz); g = np.round(Lz * 255).astype(np.uint8)
    Image.fromarray(np.dstack([g, g, g, np.round(np.clip(A * 1.15, 0, 1) * 255).astype(np.uint8)])).save(TEX, optimize=True); os.remove(ruta)


if not os.path.exists(TEX): hebras()

# ---------------------------------------------------------------------------- exportación
e = escena(); P, F, U, O, G, N = np.concatenate(M.P), np.concatenate(M.F), np.concatenate(M.U), np.concatenate(M.O), np.concatenate(M.G), np.concatenate(M.N)
R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float); aB = lambda q: q @ R.T
me = bpy.data.meshes.new('Melena_Leon'); me.from_pydata(aB(P).tolist(), [], F.tolist()); uv = me.uv_layers.new(name='UVMap'); idx = np.empty(len(me.loops), int); me.loops.foreach_get('vertex_index', idx); uv.data.foreach_set('uv', np.stack([U[idx, 0], 1 - U[idx, 1]], -1).ravel())
me.polygons.foreach_set('use_smooth', [True] * len(me.polygons)); me.normals_split_custom_set_from_vertices(aB(N).tolist())
at = me.attributes.new('_FIBRA', 'FLOAT_VECTOR', 'POINT'); at.data.foreach_set('vector', G.ravel())             # ya en ejes del estudio
at = me.attributes.new('_CAPA', 'FLOAT2', 'POINT'); at.data.foreach_set('vector', O.ravel())
c = me.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT'); t = (.35 + .65 * U[:, 1])[:, None] * O[:, :1]; c.data.foreach_set('color', np.c_[np.repeat(t, 3, 1), np.ones(len(t))].ravel())
o = bpy.data.objects.new('Melena_Leon', me); e.collection.objects.link(o); o.shape_key_add(name='Basis')
for nombre, Q in zip(('corona', 'casco'), formas(P)): o.shape_key_add(name=nombre).data.foreach_set('co', aB(Q).ravel())
m = bpy.data.materials.new('Melena_Leon'); m.use_nodes = True; nt = m.node_tree; bs = nt.nodes['Principled BSDF']; ti = nt.nodes.new('ShaderNodeTexImage'); ti.image = bpy.data.images.load(TEX); ti.image.colorspace_settings.name = 'sRGB'; l = nt.links.new
mx, va, co = nt.nodes.new('ShaderNodeMix'), nt.nodes.new('ShaderNodeVertexColor'), nt.nodes.new('ShaderNodeMath'); va.layer_name = 'Color'; mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs[0].default_value = 1; l(ti.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (.42, .22, .09, 1); l(mx.outputs[2], bs.inputs['Base Color'])
co.operation = 'GREATER_THAN'; co.inputs[1].default_value = .4; l(ti.outputs[1], co.inputs[0]); l(co.outputs[0], bs.inputs['Alpha']); bs.inputs['Roughness'].default_value = .5; m.use_backface_culling = False; me.materials.append(m)
A = np.eye(4); A[:3, :3] *= .9; A[:3, 3] = (0, 1.7749, .023); C = np.eye(4); C[:3, :3] = R; hu = bpy.data.objects.new('Head', None); e.collection.objects.link(hu); hu.matrix_basis = Matrix((C @ A @ C.T).tolist()); o.parent = hu
os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=SALIDA, export_format='GLB', export_yup=True, export_image_format='AUTO', export_animations=False, export_attributes=True, export_vertex_color='NONE', export_morph=True, export_morph_normal=False)
print(f'{SALIDA}: {len(F) * 2} triángulos, {len(M.P)} tarjetas, {os.path.getsize(SALIDA) / 1e6:.2f} MB; hueco mínimo {fuera(P).min() * 900:.1f} mm; alto {P[:, 1].min():.3f}…{P[:, 1].max():.3f}')
