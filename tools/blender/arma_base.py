"""Taller ligero de armas: cintas, chapas, tornos y gemas con su pintura, a un .glb pequeño (sin Blender: numpy, cv2 y scipy).

Ejes del arma: y arriba (a lo largo), x el lado del filo, z el grueso; la mano cierra en y = 0.
Cada pintura es p(u, t, S, T, D) → color, relieve (m), metal, rugosidad, luz. u: -1..1 de canto a canto; t: 0..1 a lo largo; D: metros hasta el canto.
"""
import json
import struct

import cv2
import numpy as np
import scipy.ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.spatial import Delaunay

A = lambda v: np.asarray(v, float)
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
mez = lambda a, b, t: a * (1 - t[..., None]) + b * t[..., None]
tono_estudio = lambda c: -np.log(1 - np.clip(c, 0, .93)) / 2.7      # el estudio enseña 1 - exp(-2,7 c)
_R = [ndi.gaussian_filter(np.random.default_rng(k).random((256, 256)), 1.1, mode='wrap') for k in range(4)]; _R = [(q - q.mean()) / q.std() * .2 + .5 for q in _R]


def ruido(S, T, f, sem=0, n=3): return sum(ndi.map_coordinates(_R[(sem + i) % 4], [(T * f * 2**i * 3 + 37 * sem) % 256, (S * f * 2**i * 3 + 17 * sem) % 256], order=1, mode='grid-wrap') * .5**i for i in range(n)) / sum(.5**i for i in range(n))


def curva(P, n):
    P = A(P)
    if len(P) == 2: return P[0] + (P[1] - P[0]) * np.linspace(0, 1, n)[:, None]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)**.6)]; return CubicSpline(L, P)(np.linspace(0, L[-1], n))


def forma(*tramos, n=9):
    """Contorno por tramos suaves; donde se juntan dos queda esquina."""
    return np.concatenate([(curva(t, n) if len(t) > 2 else A(t))[:-1] if np.allclose(t[-1], tramos[(i + 1) % len(tramos)][0]) else (curva(t, n) if len(t) > 2 else A(t)) for i, t in enumerate(tramos)])


def lleva(x=0, y=0, z=0, g=0, k=1, espejo=False, gy=0):
    """Coloca: escala k, espejo en x, giro g (grados, en el plano xy) y gy (alrededor de y), y traslado."""
    c, s = np.cos(np.radians(g)), np.sin(np.radians(g)); R = A([[c, -s, 0], [s, c, 0], [0, 0, 1]]); c, s = np.cos(np.radians(gy)), np.sin(np.radians(gy)); M = np.eye(4); M[:3, :3] = A([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ R * k
    if espejo: M[:3, 0] *= -1
    M[:3, 3] = x, y, z; return M


ESPEJO = np.diag([-1., 1, 1, 1])


def pose_movil(ex, piv, t, D):
    """Las mismas cuentas que hace el estudio (poseMovil). En D segundos da un número entero de pasos, así el bucle no salta."""
    piv = A(piv).copy(); q, e = [0, 0, 0, 1.], [1., 1, 1]; onda = lambda T: 2 * np.pi * max(1, round(D / T)) * t / D; m = ex['mov']
    if m in 'zy': p = 2 * np.pi / ex['n']; a = ex.get('giro', 1) * p * max(1, round(D * (.7 if m == 'z' else 1.3) / p)) * t / D; q = [0, 0, np.sin(a / 2), np.cos(a / 2)] if m == 'z' else [0, np.sin(a / 2), 0, np.cos(a / 2)]
    if m == 'z': e = [1 + .03 * np.sin(onda(2.7))] * 3
    if m == 'y': piv[1] += .012 * np.sin(onda(2.7))
    if m == 'sube': piv[1] += .012 * np.sin(onda(2.7) + ex['f'])
    if m == 'latido': e = [1 + .13 * (.5 - .5 * np.cos(onda(1.8)))**2] * 3
    if m == 'destello': f = (onda(2.7) / 2 / np.pi) % 1; f = min(1, f / .6); C = A(ex['camino']); y = C[0, 1] + (C[-1, 1] - C[0, 1]) * f; piv[:2] = np.interp(y, C[:, 1], C[:, 0]), y; e = [max(1e-3, np.sin(np.pi * f))] * 3
    return dict(rotation=q, translation=piv, scale=e)


class Arma:
    def __init__(s): s.P, s.M, s.h, s.R, s.mov = [], [np.eye(4)], 'Mano_Espada', {}, {}

    def movil(s, tipo, piv, **ex):
        """Lo que se haga dentro va en un nodo propio que se mueve (ver pose_movil) alrededor de piv."""
        class _C:
            def __enter__(c): n = sum(m['ex']['mov'] == tipo for m in s.mov.values()); c.h = s.h; h = f'Mov_{tipo}{n + 1 if n else ""}'; s.mov[h] = dict(padre=s.h, piv=(s.M[-1] @ np.r_[A(piv), 1])[:3], ex=dict(mov=tipo, **ex)); s.h = h
            def __exit__(c, *a): s.h = c.h
        return _C()

    def con(s, M):
        class _C:
            def __enter__(c): s.M.append(s.M[-1] @ M)
            def __exit__(c, *a): s.M.pop()
        return _C()

    def _mete(s, V, N, T, q, L, pinta, det, clave):
        M = s.M[-1]; V = V @ M[:3, :3].T + M[:3, 3]; N = N @ np.linalg.inv(M[:3, :3]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); k = abs(np.linalg.det(M[:3, :3]))**(1 / 3)
        if np.linalg.det(M[:3, :3]) < 0: T = T[:, ::-1]
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); T = T[np.linalg.norm(fn, axis=1) > 1e-10]
        if clave is None: clave = len(s.P)
        if clave not in s.R: s.R[clave] = [L[0] * k * det, L[1] * k * det, pinta, L]
        else: s.R[clave][0] = max(s.R[clave][0], L[0] * k * det); s.R[clave][1] = max(s.R[clave][1], L[1] * k * det)
        s.P.append((s.h, V, N, T, q, clave))

    def _rejilla(s, P, q, L, pinta, det, clave, cierra=False):
        """P: (n, m, 3). Las normales salen de la propia malla."""
        n, m = P.shape[:2]; I = np.arange(n * m).reshape(n, m); a, b, c, d = I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel(); T = np.r_[np.c_[a, b, c], np.c_[a, c, d]]; V = P.reshape(-1, 3); fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = np.zeros_like(V); [np.add.at(N, T[:, i], fn) for i in range(3)]; N = N.reshape(n, m, 3)
        if cierra: N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]
        N = N.reshape(-1, 3); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); s._mete(V, N, T, q, L, pinta, det, clave)

    PERFIL = dict(rombo=([-1, -.5, 0, .5, 1], [0, .62, 1, .62, 0]), canal=([-1, -.62, -.24, -.10, .10, .24, .62, 1], [0, .86, 1, .60, .60, 1, .86, 0]), plano=([-1, -.72, 0, .72, 1], [.12, .9, 1, .9, .12]), redondo=([-1, -.86, -.5, 0, .5, .86, 1], [0, .5, .87, 1, .87, .5, 0]), sable=([-1, -.8, -.2, .3, 1], [.55, 1, .95, .6, 0]))

    def cinta(s, P, w, g, pinta, perfil='rombo', n=20, det=1.0, clave=None, z=0.0, wl=None):
        """Hoja a lo largo de P (x, y): w(t) medio ancho hacia el filo (+x si sube) y wl(t) hacia el otro lado; g(t) medio grueso."""
        Q = curva(P, n + 1); t = np.linspace(0, 1, n + 1); d = np.gradient(Q, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); no = np.c_[d[:, 1], -d[:, 0]]; f = lambda v: np.broadcast_to(v(t) if callable(v) else np.interp(t, np.linspace(0, 1, np.size(v)), np.atleast_1d(v)), t.shape); W = np.maximum(f(w), 1e-4); WL = W if wl is None else np.maximum(f(wl), 1e-4); G = f(g); Z = f(z); x, h = map(A, s.PERFIL[perfil]); L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        off = np.where(x[None] > 0, x[None] * W[:, None], x[None] * WL[:, None]); B = Q[:, None] + no[:, None] * off[..., None]; Lu = float((W + WL).max()); q = np.stack(np.broadcast_arrays((x[None] + 1) / 2, t[:, None]), -1).reshape(-1, 2); clave = clave or f'c{len(s.P)}'; Wm = lambda tt, uu: np.where(uu > 0, np.interp(tt, t, W), np.interp(tt, t, WL)); p = lambda u, tt, S, T, D: pinta(u, tt, S, T, (1 - np.abs(u)) * Wm(tt, u))
        for lado in (1, -1): P3 = np.concatenate([B, (Z[:, None] + lado * h[None] * G[:, None])[..., None]], -1); s._rejilla(P3 if lado < 0 else P3, q, (Lu, L), p, det, clave) if lado < 0 else s._vuelta(P3, q, (Lu, L), p, det, clave)

    def _vuelta(s, P3, q, L, p, det, clave):
        n, m = P3.shape[:2]; s._rejilla(P3[:, ::-1], q.reshape(n, m, 2)[:, ::-1].reshape(-1, 2), L, p, det, clave)

    def chapa(s, C, g, pinta, bisel=.006, huecos=(), det=1.0, clave=None, z=0.0, canto=.12, comba=None, paso=.02):
        """Chapa de contorno libre, a dos caras; el grueso crece desde el canto hasta «bisel»."""
        C = [A(c) for c in (C, *huecos)]; lo, hi = C[0].min(0) - .004, C[0].max(0) + .004; e = min(2600., 900 / (hi - lo).max()); px = lambda c: np.round((c - lo) * e * 16).astype(np.int32).reshape(-1, 1, 2); tam = np.ceil((hi - lo) * e).astype(int) + 2; M = np.zeros((tam[1], tam[0]), np.uint8); cv2.fillPoly(M, [px(C[0])], 255, shift=4); [cv2.fillPoly(M, [px(c)], 0, shift=4) for c in C[1:]]
        D = cv2.distanceTransform(M, cv2.DIST_L2, 5) / e; en = lambda p: ndi.map_coordinates(D, [(p[:, 1] - lo[1]) * e, (p[:, 0] - lo[0]) * e], order=1, mode='nearest'); bisel = min(bisel, D.max() * .92)
        def denso(c, m): return np.concatenate([a + (b - a) * np.linspace(0, 1, max(1, int(np.ceil(np.linalg.norm(b - a) / m))), endpoint=False)[:, None] for a, b in zip(c, np.roll(c, -1, 0))])
        borde = [denso(c, paso) for c in C]; K = [b for b in borde]; dentro = []
        for c in cv2.findContours((D >= bisel).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
            c = cv2.approxPolyDP(c, .0009 * e, True).reshape(-1, 2) / e + lo
            if len(c) > 2: dentro.append(denso(c, paso * 1.5))
        if comba is not None: x, y = np.meshgrid(np.arange(lo[0], hi[0], paso), np.arange(lo[1], hi[1], paso)); p = np.c_[x.ravel(), y.ravel()]; dentro.append(p[en(p) > bisel * 1.3])
        nb = sum(map(len, K)); V = np.concatenate(K + dentro); T = Delaunay(V + np.random.default_rng(0).normal(0, 1e-7, V.shape)).simplices; me = lambda k: V[T].mean(1) * k + V[T[:, 0]] * (1 - k); m = V[T]; ok = np.all([en((m[:, i] + m[:, (i + 1) % 3]) / 2) > -1 for i in range(3)], 0) & (en(m.mean(1)) > .0006) & np.all([(en((m[:, i] + m[:, (i + 1) % 3]) / 2) > .0002) | ((T[:, i] < nb) & (T[:, (i + 1) % 3] < nb)) for i in range(3)], 0); T = T[ok]
        p1, p2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]; ar = p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0]; T[ar < 0] = T[ar < 0][:, ::-1]; T = T[np.abs(ar) > 1e-9]; d = en(V); d[:nb] = 0; h = g * (canto + (1 - canto) * np.sin(np.clip(d / bisel, 0, 1) * np.pi / 2)); gy, gx = np.gradient(ndi.gaussian_filter(D, 2)); s1 = lambda q: ndi.map_coordinates(q, [(V[:, 1] - lo[1]) * e, (V[:, 0] - lo[0]) * e], order=1, mode='nearest'); G = np.c_[s1(gx), s1(gy)]; G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9); pen = np.where(d < bisel * .9, min(1.4, g / bisel * 1.2), .12)[:, None]; Z = z + (0 if comba is None else comba(V[:, 0], V[:, 1]))
        L = hi - lo; q = (V - lo) / L; clave = clave or f'h{len(s.P)}'; p = lambda u, t, S, TT, _: pinta(u, t, S, TT, ndi.map_coordinates(D, [TT * e, S * e], order=1, mode='nearest'))
        for lado in (1, -1): N = np.c_[-G * pen, np.full(len(V), 1. * lado)]; s._mete(np.c_[V, Z + lado * h], N, T if lado > 0 else T[:, ::-1], q, tuple(L), p, det, clave)

    def torno(s, Y, r, pinta, lados=10, n=None, det=1.0, clave=None, plano=1.0, x=0.0, z=0.0, tapa=True):
        """Pieza torneada: radios r en las alturas Y (quebrada, sin suavizar)."""
        Y, r = A(Y), A(r); L = np.hypot(np.diff(Y), np.diff(r)).sum()
        if n: y = np.linspace(0, 1, n + 1); k = np.linspace(0, 1, len(Y)); Y, r = np.interp(y, k, Y), np.interp(y, k, r)
        if tapa: Y, r = np.r_[Y[0], Y, Y[-1]], np.r_[1e-5, r, 1e-5]
        l = np.r_[0, np.cumsum(np.hypot(np.diff(Y), np.diff(r)) + 1e-7)]; a = np.linspace(0, 2 * np.pi, lados + 1); P = np.stack([x + r[:, None] * np.cos(a), np.repeat(Y[:, None], lados + 1, 1), z + r[:, None] * np.sin(a) * plano], -1); q = np.stack(np.broadcast_arrays(np.linspace(0, 1, lados + 1)[None], (l / l[-1])[:, None]), -1).reshape(-1, 2); s._rejilla(P, q, (2 * np.pi * r.max(), l[-1]), pinta, det, clave, True)

    def tubo(s, P, r, pinta, lados=7, n=14, det=1.0, clave=None):
        P = A(P); Q = curva(P, n + 1); r = np.interp(np.linspace(0, 1, n + 1), np.linspace(0, 1, np.size(r)), np.atleast_1d(r)); t = np.gradient(Q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); e = [np.cross(t[0], np.eye(3)[np.argmin(np.abs(t[0]))])]
        for q in t[1:]: v = e[-1] - q * (e[-1] @ q); e.append(v / np.linalg.norm(v))
        e = A(e); e /= np.linalg.norm(e, axis=1, keepdims=True); b = np.cross(t, e); Q, r, e, b = np.r_[Q[:1], Q, Q[-1:]], np.r_[1e-5, r, 1e-5], np.r_[e[:1], e, e[-1:]], np.r_[b[:1], b, b[-1:]]; a = np.linspace(0, 2 * np.pi, lados + 1); X = Q[:, None] + r[:, None, None] * (e[:, None] * np.cos(a)[None, :, None] + b[:, None] * -np.sin(a)[None, :, None]); L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        q = np.stack(np.broadcast_arrays(np.linspace(0, 1, lados + 1)[None], np.linspace(0, 1, n + 3)[:, None]), -1).reshape(-1, 2); s._rejilla(X, q, (2 * np.pi * r.max(), L), pinta, det, clave, True)

    def gema(s, c, r, pinta, lados=6, det=1.6, clave=None, punta=.45, giro=0.0):
        """Cristal tallado: facetas planas. r = (ancho, alto arriba, alto abajo, grueso)."""
        a = np.linspace(0, 2 * np.pi, lados + 1)[:-1] + giro; ani = lambda y, k: np.stack([c[0] + r[0] * k * np.cos(a), np.full(lados, c[1] + y), c[2] + r[3] * k * np.sin(a)], 1); B, H = ani(-r[2] * punta, 1), ani(r[1] * punta, 1); ab, ar = A([[c[0], c[1] - r[2], c[2]]]), A([[c[0], c[1] + r[1], c[2]]]); V, N, q = [], [], []
        for i in range(lados):
            j = (i + 1) % lados
            for tri, uv in (((B[i], H[i], H[j]), ((0, .3), (0, .7), (1, .7))), ((B[i], H[j], B[j]), ((0, .3), (1, .7), (1, .3))), ((H[i], ar[0], H[j]), ((0, .7), (.5, 1), (1, .7))), ((B[i], B[j], ab[0]), ((0, .3), (1, .3), (.5, 0)))):
                f = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                if f @ (sum(tri) / 3 - A(c)) < 0: tri, uv, f = tri[::-1], uv[::-1], -f
                f = f / max(np.linalg.norm(f), 1e-12); V += list(tri); N += [f] * 3; q += list(uv)
        s._mete(A(V), A(N), np.arange(len(V)).reshape(-1, 3), A(q), (2 * r[0], r[1] + r[2]), pinta, det, clave)

    def guarda(s, sal, nombre, tam=1024, nombres=None, q=84, fuerza=1.0):
        R, m = s.R, 4; ks = list(R)
        def pon(e):
            T = [(max(6, int(R[k][0] * e)) + 2 * m, max(6, int(R[k][1] * e)) + 2 * m) for k in ks]; T = [(w, h, False) if w >= h else (h, w, True) for w, h in T]; x = y = al = 0; S = {}
            for i in sorted(range(len(T)), key=lambda i: -T[i][1]):
                w, h, g = T[i]
                if w > tam: return None
                if x + w > tam: x = 0; y += al; al = 0
                if y + h > tam: return None
                S[ks[i]] = (x, y, w, h, g); x += w; al = max(al, h)
            return S
        a, b = 20., 40000.
        for _ in range(26): k = (a * b)**.5; a, b = (k, b) if pon(k) else (a, k)
        S = pon(a); COL, H, ME, RU, EM, MA = np.zeros((tam, tam, 3)), np.zeros((tam, tam)), np.zeros((tam, tam)), np.ones((tam, tam)) * .8, np.zeros((tam, tam, 3)), np.zeros((tam, tam), bool)
        for k, (x, y, w, h, g) in S.items():
            _, _, pinta, L = R[k]; W, Hh = (h, w) if g else (w, h); u, v = (np.arange(W) + .5 - m) / (W - 2 * m), (np.arange(Hh) + .5 - m) / (Hh - 2 * m); X, Y = np.meshgrid(np.clip(u, 0, 1), np.clip(v, 0, 1)); c, al, me, ru, em = pinta(X * 2 - 1, Y, X * L[0], Y * L[1], np.full(X.shape, .006)); al = np.broadcast_to(al, X.shape) * (W - 2 * m) / L[0]; me, ru = np.broadcast_to(me, X.shape), np.broadcast_to(ru, X.shape); em = np.zeros(X.shape + (3,)) + em
            if g: c, em, al, me, ru = c.transpose(1, 0, 2), em.transpose(1, 0, 2), al.T, me.T, ru.T
            f = (slice(y, y + h), slice(x, x + w)); COL[f], H[f], ME[f], RU[f], EM[f], MA[f] = c, al, me, ru, em, True
        hg = ndi.gaussian_filter(H, .6); COL = COL * (1 - .55 * np.clip((ndi.gaussian_filter(H, 3) - H) * .4, 0, 1))[..., None]; gy, gx = np.gradient(hg); N = np.stack([-gx, gy, np.ones_like(gx)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); i = ndi.distance_transform_edt(~MA, return_distances=False, return_indices=True); re = lambda q: q[i[0], i[1]]; chica = lambda q, k: cv2.resize(q.astype(np.float32), (tam // k, tam // k), interpolation=cv2.INTER_AREA)
        def jpg(im, q): return cv2.imencode('.jpg', (np.clip(im, 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
        ims = [jpg(re(tono_estudio(COL)), q), jpg(chica(re(N) * .5 + .5, 2), 86), jpg(chica(re(np.stack([np.ones_like(RU), np.clip(RU, .15, 1), ME], -1)), 4), 82)]; luz = EM.max() > .02
        if luz: ims.append(jpg(chica(re(tono_estudio(EM)), 2), 82))
        B, vistas, acc, mallas, nodos = b'', [], [], [], []
        def mete(d, **k): nonlocal B; vistas.append(dict(buffer=0, byteOffset=len(B), byteLength=len(d), **k)); B += d + b'\0' * (-len(d) % 4); return len(vistas) - 1
        tris = 0
        for h in dict.fromkeys(p[0] for p in s.P):
            V, NN, T, U, n = [], [], [], [], 0
            for h2, v, no, t, uv, k in s.P:
                if h2 != h: continue
                x, y, w, hh, g = S[k]; W, Hh = (hh, w) if g else (w, hh); a_, b_ = m + uv[:, 0] * (W - 2 * m), m + uv[:, 1] * (Hh - 2 * m); px, py = (b_, a_) if g else (a_, b_); V.append(v); NN.append(no); T.append(t + n); U.append(np.stack([(x + px) / tam, (y + py) / tam], 1)); n += len(v)
            if h in s.mov: V = [v - s.mov[h]['piv'] for v in V]
            V, NN, T, U = map(np.concatenate, (V, NN, T, U)); us, inv = np.unique(T, return_inverse=True); J = np.c_[np.round(V[us] * 1e5), np.round(NN[us] * 60), np.round(U[us] * 8192)]; _, pr, iv = np.unique(J, axis=0, return_index=True, return_inverse=True); us = us[pr]; inv = iv.ravel()[inv.ravel()]; V, NN, U = V[us].astype('<f4'), NN[us].astype('<f4'), U[us]; tris += len(inv) // 3; assert len(V) < 65535
            ac = lambda d, tipo, ct, tg, **k: (acc.append(dict(bufferView=mete(d.tobytes(), target=tg), componentType=ct, count=len(d), type=tipo, **k)), len(acc) - 1)[1]
            at = dict(POSITION=ac(V, 'VEC3', 5126, 34962, min=V.min(0).tolist(), max=V.max(0).tolist()), NORMAL=ac(NN, 'VEC3', 5126, 34962), TEXCOORD_0=ac((np.clip(U, 0, 1) * 65535 + .5).astype('<u2'), 'VEC2', 5123, 34962, normalized=True)); no = (nombres or {}).get(h, nombre); mallas.append(dict(name=no, primitives=[dict(attributes=at, indices=ac(inv.astype('<u2'), 'SCALAR', 5123, 34963), material=0)])); nodos += [dict(name=h, children=[len(nodos) + 1]), dict(name=no if h not in s.mov else f'{no}_{h}', mesh=len(mallas) - 1)]
        ix = {n['name']: i for i, n in enumerate(nodos) if 'children' in n}; anim = dict(name='movimiento', channels=[], samplers=[]); D = 10.8; tt = np.linspace(0, D, 163)
        for h, m_ in s.mov.items():
            nodos[ix[h]].update(translation=[float(x) for x in m_['piv']], extras=m_['ex']); nodos[ix[m_['padre']]]['children'].append(ix[h]); q_ = [pose_movil(m_['ex'], m_['piv'], x, D) for x in tt]
            for k_, tipo in (('rotation', 'VEC4'), ('translation', 'VEC3'), ('scale', 'VEC3')):
                v = np.array([x[k_] for x in q_], '<f4')
                if np.abs(v - v[0]).max() < 1e-6: continue
                e_ = []
                for d, tp in ((tt.astype('<f4'), 'SCALAR'), (v, tipo)): acc.append(dict(bufferView=mete(d.tobytes()), componentType=5126, count=len(d), type=tp, **(dict(min=[0.0], max=[float(np.float32(D))]) if tp == 'SCALAR' else {}))); e_.append(len(acc) - 1)
                anim['samplers'].append(dict(input=e_[0], output=e_[1], interpolation='LINEAR')); anim['channels'].append(dict(sampler=len(anim['samplers']) - 1, target=dict(node=ix[h], path=k_)))
        raices = [i for i, n in enumerate(nodos) if 'children' in n and n['name'] not in s.mov]
        mat = dict(name=nombre, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicRoughnessTexture=dict(index=2), metallicFactor=1, roughnessFactor=1), normalTexture=dict(index=1))
        if luz: mat.update(emissiveFactor=[1, 1, 1], emissiveTexture=dict(index=3), extensions=dict(KHR_materials_emissive_strength=dict(emissiveStrength=fuerza)))
        im = [dict(bufferView=mete(d), mimeType='image/jpeg') for d in ims]; j = dict(asset=dict(version='2.0', generator='tools/blender/crear_armas_grados.py'), scene=0, scenes=[dict(nodes=raices)], nodes=nodos, meshes=mallas, materials=[mat], textures=[dict(source=i, sampler=0) for i in range(len(im))], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], images=im, accessors=acc, bufferViews=vistas, buffers=[dict(byteLength=len(B))]); anim['channels'] and j.update(animations=[anim]); luz and j.update(extensionsUsed=['KHR_materials_emissive_strength']); j = json.dumps(j, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
        open(sal, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(B)) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(B), 0x004E4942) + B); print(nombre, 'caras', tris, 'px/m', int(a), len(B) // 1024, 'KB', flush=True)


# ---------------------------------------------------------------- pinturas
def _runas(n, sem):
    """Tira de signos: n casillas de 64 x 64."""
    r = np.random.default_rng(sem); I = np.zeros((64 * n, 64), np.uint8)
    for i in range(n):
        p = [(32, 6), (32, 58), (12, 18), (52, 18), (12, 46), (52, 46), (32, 32)]; e = r.permutation(7)[:5]
        for a, b in zip(e[:-1], e[1:]): cv2.line(I, (p[a][0], p[a][1] + 64 * i), (p[b][0], p[b][1] + 64 * i), 255, 5, cv2.LINE_AA)
    return I / 255.


def acero(tono, filo=None, ancho=.007, luz=None, runas=0, vena=0.0, brillo=0.0, damasco=0.0, oscuro=.62, punta=None, sem=0, me=.42):
    """Hoja. filo: color del canto; luz: color que emite; runas: cuántos signos; vena: línea de luz en el centro; brillo: luz en el canto."""
    tono = A(tono); filo = tono * 1.5 + .12 if filo is None else A(filo); R = _runas(runas, sem) if runas else None
    def f(u, t, S, T, D):
        a, b = ruido(S, T, 30, sem), ruido(S * 5, T * .25, 160, sem + 1); c = np.ones(u.shape + (1,)) * tono * (.98 + .30 * t + .35 * (b - .5) + .45 * (a - .5))[..., None]; c = mez(c, tono * oscuro, suave(ancho * 1.2, ancho * 3.4, D) * (.85 - .45 * t)); H = .0002 * b; e = 0 * c
        if damasco: w = np.sin((T * 70 + 6 * ruido(S, T, 22, sem + 2)) * 6.28); c = c * (1 + damasco * .28 * w)[..., None]
        if punta is not None: c = mez(c, A(punta), .75 * suave(.35, 1, t))
        k = suave(ancho, ancho * .72, D); c = mez(c, filo * (.85 + .4 * (b[..., None] - .3)), .85 * k); H = H - .0005 * suave(ancho * .25, 0, np.abs(D - ancho)); ray = suave(.03, 0, np.abs(ruido(S + T * .4, T, 14, sem + 2, 2) - .5)) * suave(.55, .65, a); c = mez(c, filo, .35 * ray)
        if R is not None: v = (t - .10) / .62; h = R.shape[0]; W = S.max() * .34; x = (S - S.max() / 2) / W * 64 + 32; y = v * h; q = ndi.map_coordinates(R, [y, x], order=1, cval=0) * ((v > 0) & (v < 1)); c = mez(c, A(luz if luz is not None else tono * .25), .85 * q); H = H - .0008 * q; e = e + q[..., None] * (A(luz) if luz is not None else 0)
        if vena: q = suave(.22, .05, np.abs(u) + .04 * np.sin(T * 90)) * suave(.0, .06, t) * suave(1, .8, t); c = mez(c, A(luz), .8 * q); e = e + (q * vena)[..., None] * A(luz)
        if brillo: q = suave(ancho * 1.7, 0, D)**1.5 * suave(-.1, .35, t); c = mez(c, A(luz) * .6 + .4, .7 * q); e = e + (q * brillo)[..., None] * A(luz)
        return c, H, me - .3 * k * 0, .30 + .22 * a - .10 * k, e
    return f


def adorno(tono, claro=None, estrias=0, luz=None, brillo=0.0, sem=0, escamas=0.0, oscuro=.42, me=.45, ru=.34):
    """Metal labrado: canto vivo, fondo oscuro y, si se pide, barbas de pluma (estrias) o escamas."""
    tono = A(tono); claro = np.minimum(tono * 1.7 + .08, 1) if claro is None else A(claro)
    def f(u, t, S, T, D):
        a, b = ruido(S, T, 40, sem), ruido(S, T, 190, sem + 1); c = np.ones(u.shape + (1,)) * tono * (.95 + .7 * (a - .5) + .3 * t)[..., None]; H = .0004 * (b - .5); c = mez(c, tono * oscuro, .75 * suave(.0035, .011, D) * (1 - .4 * t)); s = suave(.0011, 0, np.abs(D - .0034)); H = H - .0009 * s; c = mez(c, tono * .2, .75 * s); k = suave(.0030, .0016, D); c = mez(c, claro, .8 * k); e = 0 * c
        if estrias: w = np.sin((t * estrias + np.abs(u) * -2.2) * 6.28); H = H + .0007 * w * (1 - k); c = c * (1 + .30 * w * (1 - k))[..., None]; q = suave(.10, .03, np.abs(u)); c = mez(c, claro, .6 * q)
        if escamas: x, y = S / escamas, T / escamas * 1.3; fila = np.floor(y); fx = (x + .5 * (fila % 2)) % 1 - .5; fy = y - fila; q = np.sqrt(fx**2 * 1.6 + (1 - fy)**2 * .55); w = suave(.75, .2, q); H = H + .0012 * w; c = c * (.45 + .95 * w)[..., None]
        if brillo: q = suave(.004, .014, D); c = mez(c, A(luz), .6 * q); e = (q * brillo * (.5 + .5 * t))[..., None] * A(luz)
        return c, H, me, ru + .2 * a, e
    return f


def cristal(tono, luz=1.0, sem=0, nucleo=.55):
    tono = A(tono)
    def f(u, t, S, T, D): a = ruido(S * 1.5, T, 30, sem); k = suave(1, 0, np.abs(u))**1.5; c = np.ones(u.shape + (1,)) * tono * (.35 + .5 * a + .35 * t)[..., None]; c = mez(c, A([1, 1, 1.]) * .75 + tono * .25, nucleo * k * suave(.3, .75, a + .25)); q = suave(.12, .0, 1 - np.abs(u)); c = mez(c, np.minimum(tono * 1.8 + .2, 1), .7 * q); return c, 0 * u, .05, .16 + 0 * u, luz * c * (.35 + .65 * k)[..., None]
    return f


def cuero(tono, paso=.013, cruz=False, sem=0):
    tono = A(tono)
    def f(u, t, S, T, D):
        a, b = ruido(S, T, 60, sem), ruido(S, T, 300, sem + 1); n = max(1, round(S.max() / .055))
        if cruz: x = (S / S.max() * 4 + T / paso * .5) % 1; y = (S / S.max() * 4 - T / paso * .5) % 1; q = np.minimum(np.abs(x - .5), np.abs(y - .5)) * 2; q = 1 - q
        else: q = ((T / paso + S / S.max()) % 1); q = np.sin(np.clip(q, 0, 1) * np.pi)**.5
        return np.ones(u.shape + (1,)) * tono * (.30 + .85 * q + .5 * (a - .5) + .35 * (b - .5))[..., None], .0014 * q + .0004 * b, 0., .72 + 0 * u, 0.
    return f


def madera(tono, sem=0):
    tono = A(tono)
    def f(u, t, S, T, D): a, b = ruido(S * 7, T * .5, 60, sem), ruido(S, T, 40, sem + 2); c = np.ones(u.shape + (1,)) * tono * (.65 + .7 * b)[..., None]; c = mez(c, tono * .35, suave(.5, .68, a)); return c, .0008 * a, 0., .62 + 0 * u, 0.
    return f


def hueso(sem=0):
    def f(u, t, S, T, D): a, b = ruido(S, T, 40, sem), ruido(S * 4, T, 110, sem + 1); c = np.ones(u.shape + (1,)) * A([.80, .73, .58]) * (.62 + .45 * t + .3 * (a - .5))[..., None]; c = mez(c, A([.36, .26, .16]), .8 * suave(.52, .75, b)); return c, .0005 * b, 0., .55 + 0 * u, 0.
    return f
