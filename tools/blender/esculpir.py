"""Escultura por campos de distancia: se suman tubos, elipsoides y huecos, se saca la malla y se pintan las texturas a partir del mismo campo.

Metros y ejes del estudio (x a la izquierda del personaje, y arriba, z delante).
"""
import bpy
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator as Pch
from skimage import measure

A = np.asarray
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def curva(P, n=24):
    P = A(P, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))]; return np.stack([Pch(L, P[:, i])(np.linspace(0, L[-1], n)) for i in range(P.shape[1])], 1)


class Campo:
    def __init__(s, lo, hi, paso, gordo=1.0):
        s.gordo = gordo; s.lo, s.paso = A(lo, float), paso; s.n = np.ceil((A(hi, float) - s.lo) / paso).astype(int) + 1; s.D = np.full(s.n, .05, np.float32)

    def _zona(s, a, b, k):
        i0 = np.clip(np.floor((A(a) - k - s.lo) / s.paso).astype(int), 0, s.n - 1); i1 = np.clip(np.ceil((A(b) + k - s.lo) / s.paso).astype(int) + 1, 1, s.n); z = tuple(slice(p, q) for p, q in zip(i0, i1))
        return z, np.stack(np.meshgrid(*[s.lo[i] + s.paso * np.arange(i0[i], i1[i]) for i in range(3)], indexing='ij'), -1).astype(np.float32)

    def _mete(s, z, d, k, quita):
        a = s.D[z]
        if quita: d = -d; h = np.clip(.5 + .5 * (d - a) / k, 0, 1); s.D[z] = a * (1 - h) + d * h + k * h * (1 - h)
        else: h = np.clip(.5 + .5 * (a - d) / k, 0, 1); s.D[z] = a * (1 - h) + d * h - k * h * (1 - h)

    def elip(s, c, r, k=.004, quita=False, ejes=None):
        c, r = A(c, float), np.broadcast_to(A(r, float), 3) * (1 if quita else s.gordo); m = r.max(); z, P = s._zona(c - m, c + m, k + .012); q = P - c
        if ejes is not None: q = q @ A(ejes, np.float32).T          # filas: ejes propios
        n = np.linalg.norm(q / r, axis=-1); g = np.linalg.norm(q / r**2, axis=-1); s._mete(z, n * (n - 1) / np.maximum(g, 1e-6), k, quita); return s

    def tubo(s, P, r, k=.004, quita=False, plano=None, n=20):
        """P: puntos; r: radio en cada punto; plano = (dirección, factor): aplasta la sección en esa dirección."""
        P = A(P, float); r = np.broadcast_to(np.atleast_1d(A(r, float)), len(P)) if np.ndim(r) == 0 or len(np.atleast_1d(r)) == len(P) else np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(r)), r)
        r = r * (1 if quita else s.gordo); Q = curva(np.c_[P, r], n) if len(P) > 2 else np.c_[P, r]; m = Q[:, 3].max(); z, X = s._zona(Q[:, :3].min(0) - m, Q[:, :3].max(0) + m, k + .010); best = np.full(X.shape[:3], 1., np.float32)
        o = s.lo + s.paso * A([q.start for q in z])
        for a, b in zip(Q[:-1], Q[1:]):            # cada tramo mira sólo a su alrededor
            g = max(a[3], b[3]) * (1 if plano is None else max(1, 1 / plano[1])) + k + .004; i0 = np.maximum(np.floor((np.minimum(a, b)[:3] - g - o) / s.paso).astype(int), 0); i1 = np.maximum(np.ceil((np.maximum(a, b)[:3] + g - o) / s.paso).astype(int) + 1, 0); f = tuple(slice(p, q) for p, q in zip(i0, i1))
            if not best[f].size: continue
            d = (b[:3] - a[:3]).astype(np.float32); l = float(d @ d) + 1e-12; w = X[f] - a[:3].astype(np.float32); t = np.clip((w @ d) / l, 0, 1); v = w - t[..., None] * d
            if plano is not None: e = A(plano[0], np.float32); v = v + (v @ e)[..., None] * e * (plano[1] - 1)
            best[f] = np.minimum(best[f], np.sqrt(np.einsum('...i,...i->...', v, v)) - (a[3] + (b[3] - a[3]) * t))
        s._mete(z, best, k, quita); return s

    def caja(s, c, r, ejes, borde=.002, k=.002, quita=False):
        c, r = A(c, float), A(r, float); m = np.linalg.norm(r); z, X = s._zona(c - m, c + m, k + .006); q = np.abs((X - c) @ A(ejes, np.float32).T) - (r - borde); s._mete(z, np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - borde, k, quita); return s

    def malla(s, caras):
        V, F, _, _ = measure.marching_cubes(np.pad(s.D, 1, constant_values=.05), 0, spacing=(s.paso,) * 3); V = V - s.paso + s.lo; me = bpy.data.meshes.new('t'); me.from_pydata(V, [], F[:, ::-1]); o = bpy.data.objects.new('t', me); bpy.context.scene.collection.objects.link(o)
        d = o.modifiers.new('d', 'DECIMATE'); d.ratio = min(1, caras / len(F)); m = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o)
        V2 = np.empty(len(m.vertices) * 3); m.vertices.foreach_get('co', V2); m.calc_loop_triangles(); T = np.empty(len(m.loop_triangles) * 3, int); m.loop_triangles.foreach_get('vertices', T); V2, T = V2.reshape(-1, 3), T.reshape(-1, 3)
        _, u = np.unique(np.sort(T, 1), axis=0, return_index=True); T = T[np.sort(u)]
        for _ in range(3): V2 = V2 - s.grad(V2) * s.mide(V2)[:, None]
        a, b, c = V2[T[:, 0]], V2[T[:, 1]], V2[T[:, 2]]
        if np.einsum('ij,ij->i', a, np.cross(b, c)).sum() < 0: T = T[:, ::-1]
        return V2, T

    def mide(s, P): return ndi.map_coordinates(s.D, ((A(P) - s.lo) / s.paso).T, order=1, mode='nearest')

    def grad(s, P, e=None):
        e = e or s.paso; G = np.stack([s.mide(P + d) - s.mide(P - d) for d in np.eye(3) * e], -1); return G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)


def ruido(P, f, sem=0):
    """Ruido suave en el espacio, de 0 a 1."""
    R = np.random.default_rng(sem).random((32, 32, 32)).astype(np.float32); return ndi.map_coordinates(R, (A(P) * f % 32).T, order=1, mode='grid-wrap')


def fbm(P, f, n=4, sem=0): return sum(ruido(P + i * 3.7, f * 2**i, sem + i) * .5**i for i in range(n)) / sum(.5**i for i in range(n))


def desplegar(mallas, nombre, margen=.004, angulo=1.15, detalle=None):
    """Junta mallas [(V, T)] y las despliega en un solo atlas. detalle: cuánto sitio de más se lleva cada una. Devuelve objeto y a qué malla pertenece cada cara."""
    V, T, G, n = [], [], [], 0
    for i, (v, t) in enumerate(mallas): V.append(v); T.append(t + n); G.append(np.full(len(t), i)); n += len(v)
    me = bpy.data.meshes.new(nombre); D = detalle or [1] * len(V); me.from_pydata(np.concatenate([v * d for v, d in zip(V, D)]), [], np.concatenate(T)); me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool)); o = bpy.data.objects.new(nombre, me); bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o; o.select_set(True); me.uv_layers.new(name='UVMap'); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=angulo, island_margin=margen, area_weight=.3, rotate_method='AXIS_ALIGNED'); bpy.ops.uv.pack_islands(margin=margen, rotate=True); bpy.ops.object.mode_set(mode='OBJECT'); o.select_set(False); me.vertices.foreach_set('co', np.concatenate(V).ravel()); me.update()
    return o, np.concatenate(G)


def datos(o):
    me = o.data; me.calc_loop_triangles(); nt = len(me.loop_triangles); T, L = np.empty(nt * 3, int), np.empty(nt * 3, int); me.loop_triangles.foreach_get('vertices', T); me.loop_triangles.foreach_get('loops', L); V = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', V); U = np.empty(len(me.loops) * 2); me.uv_layers[0].data.foreach_get('uv', U); N = np.empty(len(me.loops) * 3); me.corner_normals.foreach_get('vector', N)
    return V.reshape(-1, 3), T.reshape(-1, 3), U.reshape(-1, 2)[L].reshape(-1, 3, 2), N.reshape(-1, 3)[L].reshape(-1, 3, 3)


def texeles(V, T, U, N, tam):
    """Posición, normal, tangentes y cara de cada texel del atlas."""
    Pos, Nor, Tan, Bit = (np.zeros((tam, tam, 3), np.float32) for _ in range(4)); Car = np.full((tam, tam), -1, np.int32)
    for t in range(len(T)):
        q = U[t] * tam; q = np.c_[q[:, 0], tam - q[:, 1]]; x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, tam); e1, e2 = q[1] - q[0], q[2] - q[0]; det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-9: continue
        X, Y = np.meshgrid(np.arange(x0, x1) + .5 - q[0, 0], np.arange(y0, y1) + .5 - q[0, 1]); b = (X * e2[1] - Y * e2[0]) / det; c = (Y * e1[0] - X * e1[1]) / det; a = 1 - b - c; m = np.minimum(np.minimum(a, b), c) > -.03 if abs(det) > 4 else np.minimum(np.minimum(a, b), c) > -.4
        if not m.any(): continue
        W = np.stack([a[m], b[m], c[m]], 1); W = np.clip(W, 0, 1); W /= W.sum(1, keepdims=True); f = (slice(y0, y1), slice(x0, x1)); p = V[T[t]]; Pos[f][m] = W @ p; Nor[f][m] = W @ N[t]; Car[f][m] = t
        d1, d2 = p[1] - p[0], p[2] - p[0]; Tan[f][m] = (d1 * e2[1] - d2 * e1[1]) / det; Bit[f][m] = -(d2 * e1[0] - d1 * e2[0]) / det
    return Pos, Nor, Tan, Bit, Car


def a_tangente(n, Nor, Tan, Bit):
    u = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9); N = u(Nor); T = u(Tan - N * (Tan * N).sum(-1, keepdims=True)); B = np.cross(N, T); B *= np.sign((B * Bit).sum(-1, keepdims=True)); return np.stack([(n * T).sum(-1), (n * B).sum(-1), (n * N).sum(-1)], -1)


def rellena(im, m):
    i = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True); return im[i[0], i[1]]


def imagen(nombre, im, color=True):
    h, w = im.shape[:2]; b = bpy.data.images.new(nombre, w, h, alpha=im.shape[2] == 4); b.colorspace_settings.name = 'sRGB' if color else 'Non-Color'; q = np.ones((h, w, 4), np.float32); q[..., :im.shape[2]] = np.clip(im, 0, 1); b.pixels.foreach_set(q[::-1].ravel()); b.pack(); return b


def tono_estudio(c): return -np.log(1 - np.clip(c, 0, .93)) / 2.7      # el estudio enseña 1 - exp(-2,7 c)


def oclusion(o, tam=1024, dist=.12, muestras=24):
    """Oclusión ambiental horneada con Cycles sobre el atlas de o, con todo lo visible de la escena haciendo sombra."""
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.samples = muestras; sc.cycles.use_denoising = False; sc.world = sc.world or bpy.data.worlds.new('w'); sc.world.light_settings.distance = dist; im = bpy.data.images.new('ao', tam, tam); im.colorspace_settings.name = 'Non-Color'
    mat = bpy.data.materials.new('ao'); mat.use_nodes = True; n = mat.node_tree.nodes.new('ShaderNodeTexImage'); n.image = im; mat.node_tree.nodes.active = n; prev = list(o.data.materials); o.data.materials.clear(); o.data.materials.append(mat)
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.bake(type='AO', margin=8); q = np.empty(tam * tam * 4, np.float32); im.pixels.foreach_get(q); o.data.materials.clear(); [o.data.materials.append(m) for m in prev]; bpy.data.images.remove(im)
    return ndi.gaussian_filter(q.reshape(tam, tam, 4)[::-1, :, 0], 1.0)


def material(nombre, color, normal=None, orm=None, rug=.8, metal=0., emite=None, alfa=False, doble=False):
    m = bpy.data.materials.new(nombre); m.use_nodes = True; t = m.node_tree; b = t.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = rug; b.inputs['Metallic'].default_value = metal; m.use_backface_culling = not doble
    def tex(im): n = t.nodes.new('ShaderNodeTexImage'); n.image = im; return n
    c = tex(color); t.links.new(c.outputs[0], b.inputs['Base Color'])
    if alfa: q = t.nodes.new('ShaderNodeMath'); q.operation = 'GREATER_THAN'; q.inputs[1].default_value = .5; t.links.new(c.outputs[1], q.inputs[0]); t.links.new(q.outputs[0], b.inputs['Alpha'])
    if normal is not None: n = t.nodes.new('ShaderNodeNormalMap'); t.links.new(tex(normal).outputs[0], n.inputs['Color']); t.links.new(n.outputs[0], b.inputs['Normal'])
    if orm is not None: s = t.nodes.new('ShaderNodeSeparateColor'); t.links.new(tex(orm).outputs[0], s.inputs[0]); t.links.new(s.outputs[1], b.inputs['Roughness']); t.links.new(s.outputs[2], b.inputs['Metallic'])
    if emite: t.links.new(c.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = emite
    return m


def exporta(sal, nodos, calidad=88):
    """nodos: {hueso: [(nombre, V, T, UV por esquina, normales por esquina, material)]}, ya en ejes del hueso."""
    bpy.ops.object.select_all(action='DESELECT'); hechos = []
    for h, L in nodos.items():
        e = bpy.data.objects.new(h, None); bpy.context.scene.collection.objects.link(e); hechos.append(e)
        for n, V, T, U, N, m in L:
            u, inv = np.unique(T, return_inverse=True); me = bpy.data.meshes.new(n); me.from_pydata(V[u], [], inv.reshape(-1, 3)); me.polygons.foreach_set('use_smooth', np.ones(len(T), bool)); me.uv_layers.new(name='UVMap').data.foreach_set('uv', U.reshape(-1).astype(np.float32)); me.normals_split_custom_set(N.reshape(-1, 3)); me.materials.append(m); o = bpy.data.objects.new(n, me); o.parent = e; bpy.context.scene.collection.objects.link(o); hechos.append(o)
    for o in hechos: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=sal, export_format='GLB', use_selection=True, export_yup=False, export_image_format='JPEG', export_image_quality=calidad, export_animations=False, export_apply=False)
