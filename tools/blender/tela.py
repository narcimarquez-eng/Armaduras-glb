"""Tela de verdad: simula la caída y las arrugas de una prenda con el simulador de Blender y devuelve sus puntos.

La prenda es una rejilla (filas de arriba abajo, columnas alrededor). Se le da la forma de partida, cuánta tela le sobra a lo
ancho y a lo largo (lo que se arruga) y qué puntos van sujetos. El resultado se guarda para no repetir la cuenta.
"""
import hashlib
import os
import pickle
import subprocess
import sys
import tempfile

import bpy
import numpy as np
from scipy import ndimage as ndi


def _malla(nombre, P, Q):
    me = bpy.data.meshes.new(nombre); me.from_pydata(P.tolist(), [], Q.tolist()); me.update(); o = bpy.data.objects.new(nombre, me); bpy.context.scene.collection.objects.link(o); return o


def caras(nv, nu, vuelta):
    i = np.arange(nv * nu).reshape(nv, nu); i = np.concatenate([i, i[:, :1]], 1) if vuelta else i
    return np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)


def _ruido(g, forma, bulto):
    r = ndi.gaussian_filter(g.normal(size=forma), (bulto, bulto, 0), mode='wrap'); return r / r.std()


def simular(P, ancho=1.1, largo=1.1, sujeto=None, cuerpos=(), pasos=60, gravedad=1.0, rigidez=.4, masa=.25, vuelta=True, propia=False, roce=8, sep=.0025, semilla=1, meneo=.0012, calidad=6, bulto=1):
    """P: (filas, columnas, 3). ancho y largo: cuánto mide la tela en reposo respecto a P (número o uno por fila). sujeto: 0-1 por punto."""
    P = np.asarray(P, float); nv, nu = P.shape[:2]; suj = np.zeros((nv, nu)) if sujeto is None else np.broadcast_to(sujeto, (nv, nu)); A, B = np.broadcast_to(ancho, nv).astype(float), np.broadcast_to(largo, nv).astype(float)
    clave = hashlib.sha1(b'tela4' + P.astype(np.float32).tobytes() + suj.astype(np.float32).tobytes() + A.tobytes() + B.tobytes() + repr((pasos, gravedad, rigidez, masa, vuelta, propia, roce, sep, semilla, meneo, calidad, bulto)).encode() + b''.join(np.asarray(c[0], np.float32).tobytes() for c in cuerpos)).hexdigest()[:20]; ruta = os.path.join(tempfile.gettempdir(), f'tela_{clave}.npy')
    if os.path.exists(ruta): return np.load(ruta)
    if not os.environ.get('TELA_HIJO'):            # en un proceso aparte: tras simular, Blender se atasca al reducir las mallas grandes
        f = ruta + '.pkl'; pickle.dump(dict(P=P, ancho=ancho, largo=largo, sujeto=sujeto, cuerpos=[tuple(np.asarray(q) for q in c[:2]) for c in cuerpos], pasos=pasos, gravedad=gravedad, rigidez=rigidez, masa=masa, vuelta=vuelta, propia=propia, roce=roce, sep=sep, semilla=semilla, meneo=meneo, calidad=calidad, bulto=bulto), open(f, 'wb')); subprocess.run([sys.executable, os.path.abspath(__file__), f], env={**os.environ, 'TELA_HIJO': '1'}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); os.remove(f)
        if os.path.exists(ruta): return np.load(ruta)
    bpy.ops.wm.read_factory_settings(use_empty=True); esc = bpy.context.scene; esc.gravity = (0, 0, -9.81 * gravedad)
    for i, (p, q) in enumerate(cuerpos):
        o = _malla(f'cuerpo{i}', np.asarray(p), np.asarray(q)); o.modifiers.new('c', 'COLLISION'); o.collision.thickness_outer = sep; o.collision.thickness_inner = .02; o.collision.cloth_friction = roce
    g = np.random.default_rng(semilla); R = P + _ruido(g, P.shape, bulto) * meneo * (1 - suj)[..., None]; o = _malla('tela', R.reshape(-1, 3), caras(nv, nu, vuelta))
    # forma de reposo: un tubo recto con las medidas de la tela (más grande que el hueco donde va)
    d = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1); y = np.concatenate([[0], -np.cumsum(d * B[1:])]); c = np.linalg.norm(np.diff(np.concatenate([P, P[:, :1]], 1) if vuelta else P, axis=1), axis=2).sum(1) * A
    if vuelta: t = np.arange(nu) / nu * 2 * np.pi; X = np.stack([c[:, None] / (2 * np.pi) * np.sin(t), -c[:, None] / (2 * np.pi) * np.cos(t), np.broadcast_to(y[:, None], (nv, nu))], -1)
    else: X = np.stack([c[:, None] * (np.arange(nu) / (nu - 1) - .5), 0 * P[..., 0], np.broadcast_to(y[:, None], (nv, nu))], -1)
    o.shape_key_add(name='Basis'); k = o.shape_key_add(name='reposo'); k.data.foreach_set('co', X.astype(np.float32).ravel()); k.value = 0; o.active_shape_key_index = 0
    vg = o.vertex_groups.new(name='sujeto')
    for w in np.unique(suj[suj > 0]): vg.add(np.nonzero(suj.ravel() == w)[0].tolist(), float(w), 'REPLACE')
    m = o.modifiers.new('t', 'CLOTH'); s = m.settings; s.quality = calidad; s.mass = masa; s.vertex_group_mass = 'sujeto'; s.pin_stiffness = 1; s.rest_shape_key = k; s.tension_stiffness = s.compression_stiffness = 15; s.shear_stiffness = 5; s.bending_stiffness = rigidez; s.tension_damping = s.compression_damping = 5; s.air_damping = 3
    q = m.collision_settings; q.use_collision = bool(cuerpos); q.distance_min = sep; q.collision_quality = 3; q.use_self_collision = propia; q.self_distance_min = sep; m.point_cache.frame_start, m.point_cache.frame_end = 1, pasos; esc.frame_end = pasos
    for f in range(1, pasos + 1): esc.frame_set(f)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = e.to_mesh(); F = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', F); F = F.reshape(nv, nu, 3).astype(float); np.save(ruta, F); return F


class Pano:
    """Superficie simulada: punto(u, v) y normal(u, v), con u alrededor (0-1, da la vuelta) y v de arriba (0) abajo (1)."""

    def __init__(s, F, vuelta=True, fino=0.0):
        F = ndi.gaussian_filter(F, (fino, fino, 0), mode=('nearest', 'wrap' if vuelta else 'nearest', 'nearest')) if fino else F; s.F, s.vuelta, (s.nv, s.nu) = F, vuelta, F.shape[:2]
        G = np.concatenate([F[:, -3:], F, F[:, :3]], 1) if vuelta else F; s.g = 3 if vuelta else 0; du, dv = np.gradient(G, axis=1), np.gradient(G, axis=0); n = np.cross(dv, du); s.G, s.n = G, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    def _lee(s, A, u, v, orden):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        if not u.ndim: return s._lee(A, u[None], v[None], orden)[0]
        c = (u % 1.0 if s.vuelta else np.clip(u, 0, 1)) * (s.nu if s.vuelta else s.nu - 1) + s.g; f = np.clip(v, 0, 1) * (s.nv - 1); return np.stack([ndi.map_coordinates(A[..., i], [f, c], order=orden, mode='nearest') for i in range(3)], -1)

    def __call__(s, u, v, h=0.0):
        P = s._lee(s.G, u, v, 3); n = s._lee(s.n, u, v, 1); return P + n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9) * np.asarray(h)[..., None]


if __name__ == '__main__': simular(**pickle.load(open(sys.argv[1], 'rb')))
