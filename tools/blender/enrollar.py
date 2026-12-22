"""Lo que comparten los conjuntos que se enrollan sobre el cuerpo nuevo (crear_conjunto_mago.py, crear_conjunto_asesino.py)."""
import json
import os

import numpy as np
from scipy import ndimage as ndi

AQUI = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(os.path.join(AQUI, 'referencias', 'cuerpo_nuevo.json')))
VIEJO = json.load(open(os.path.join(AQUI, 'referencias', 'cuerpo_base.json')))
REF = {'caja_torso': N['caja_torso']}; REFV = {'caja_torso': json.load(open(os.path.join(AQUI, 'referencias', 'torso_base.json')))['caja_torso']}
C4 = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])
rad = np.radians


def cuerpo(B, colgar=False, liso_=0.0):
    """Radio del cuerpo alrededor de su eje: f(grados, 0 = delante; altura). colgar: nunca se mete hacia dentro al bajar."""
    Y, R = np.array(B['y']), np.array(B['r'])[:, :-1]
    if liso_: R = np.maximum(R, ndi.gaussian_filter(R, (liso_, liso_), mode=('nearest', 'wrap')))
    if colgar: R = np.maximum.accumulate(R[::-1], 0)[::-1]
    def f(th, y):
        th, y = np.broadcast_arrays(np.atleast_1d(np.asarray(th, float)), np.asarray(y, float)); t = (th + 180) % 360 / 7.5
        return ndi.map_coordinates(R, [np.clip((y - Y[0]) / (Y[1] - Y[0]), 0, len(Y) - 1), t], order=1, mode='grid-wrap')
    return f


def polar(th, r, y, centro=(0, 0)):
    q = rad(th); return np.stack(np.broadcast_arrays(centro[0] + r * np.sin(q), -(centro[1] + r * np.cos(q)), y), -1)


def malla_cuerpo(f, y0, y1, centro=(0, 0), n=24):
    th, y = np.meshgrid(np.linspace(-180, 180, 49), np.linspace(y0, y1, n)); P = polar(th, f(th, y), y, centro).reshape(-1, 3); i = np.arange(len(P)).reshape(th.shape)
    return P, np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


def cordon(P, a):
    """Tubo de radio a (número o uno por punto) que sigue los puntos P."""
    P = np.asarray(P, float); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); ref = np.array([0, 0, 1.0]) if abs(t[:, 2]).mean() < .8 else np.array([0, 1.0, 0])
    n = np.cross(t, ref); n /= np.linalg.norm(n, axis=1, keepdims=True); b = np.cross(t, n); s = np.linspace(0, 1, len(P))
    def f(U, V):
        g = lambda A: np.stack([np.interp(U, s, A[:, i]) for i in range(3)], -1); q = 2 * np.pi * V; return g(P) + (np.interp(U, s, a)[..., None] if np.ndim(a) else a) * (g(n) * np.cos(q)[..., None] + g(b) * np.sin(q)[..., None])
    return f


def hueso(n): return C4 @ np.array(N['huesos'][n]) @ C4.T


def reposo(X, Y, Z, t):
    A = np.eye(4); A[:3, 0], A[:3, 1], A[:3, 2], A[:3, 3] = X, Y, Z, t; return C4 @ A @ C4.T


def espejo(A):
    S = np.diag([-1., 1, 1, 1]); return S @ A @ S


def par(h, A, grupo='', L=None):
    return {h + '_L': (A, False, grupo, L), h + '_R': (espejo(A), True, grupo, None)}
