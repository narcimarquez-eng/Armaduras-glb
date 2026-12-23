"""Reduce mallas de rejilla en un proceso limpio (dentro del taller, con las telas ya en memoria, Blender tarda diez veces más o se atasca)."""
import os
import pickle
import subprocess
import sys
import tempfile

import bpy
import numpy as np


def reduce(P, Q, U, tris):
    me = bpy.data.meshes.new('m'); me.from_pydata(P.tolist(), [], Q.tolist()); q = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', q); me.uv_layers.new(name='UVMap').data.foreach_set('uv', U[q].astype(np.float32).ravel()); me.update(); o = bpy.data.objects.new('m', me); bpy.context.scene.collection.objects.link(o)
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; m = o.modifiers.new('d', 'DECIMATE'); m.ratio = min(1, tris / (2 * len(Q))); m.use_collapse_triangulate = True; bpy.ops.object.modifier_apply(modifier='d'); me = o.data
    p, l, t, uv = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loops), np.int32), np.empty(len(me.polygons), np.int32), np.empty(len(me.loops) * 2, np.float32); me.vertices.foreach_get('co', p); me.loops.foreach_get('vertex_index', l); me.polygons.foreach_get('loop_total', t); me.uv_layers[0].data.foreach_get('uv', uv)
    assert (t == 3).all(); V = np.zeros((len(p) // 3, 2)); V[l] = uv.reshape(-1, 2); bpy.data.objects.remove(o); return p.reshape(-1, 3).astype(float), l.reshape(-1, 3).astype(int), V


def reducir(L):
    """L: lista de (P, Q, U, triángulos)."""
    f = tempfile.mktemp(suffix='.pkl'); pickle.dump(L, open(f, 'wb')); subprocess.run([sys.executable, os.path.abspath(__file__), f], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); R = pickle.load(open(f, 'rb')); os.remove(f); return R


if __name__ == '__main__': bpy.ops.wm.read_factory_settings(use_empty=True); f = sys.argv[1]; R = [reduce(*a) for a in pickle.load(open(f, 'rb'))]; pickle.dump(R, open(f, 'wb'))
