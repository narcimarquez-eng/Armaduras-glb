"""Prendas por parches: cada parche es una superficie f(u, v) con su trozo de atlas, que se pinta en metros.

Metros y ejes del estudio (x a la izquierda del personaje, y arriba, z delante).
"""
import cv2
import numpy as np
from mathutils import Vector as Vec
from mathutils.geometry import delaunay_2d_cdt
from scipy.spatial import ConvexHull

from esculpir import *

CUERO, CUERO_OSC, HIERRO, PELO, TELA = A([.335, .220, .150]), A([.205, .140, .105]), A([.42, .40, .38]), A([.50, .42, .33]), A([.215, .185, .170])
mez = lambda a, b, t: a * (1 - t[..., None]) + b * t[..., None]


def r2(S, T, f, sem=0, n=4): return fbm(np.stack([S, T, 0 * S], -1).reshape(-1, 3), f, n, sem).reshape(S.shape)


def cuero(tono=CUERO, borde=.006, costura=0.0, remaches=(), grabado=None, vetas=0.0, sem=0, ancho_borde=None):
    """Cuero viejo. costura: a qué distancia del canto va el pespunte; remaches: [(s, t, radio)] en metros; grabado(S, T) → 0..1, surco."""
    def f(S, T, Lu, Lv):
        a, b, c = r2(S, T, 45, sem), r2(S, T, 260, sem + 3), r2(S, T, 900, sem + 7, 2); d = np.minimum(np.minimum(T, Lv - T), np.minimum(S, Lu - S) if ancho_borde is None else 9)
        col = mez(np.ones(S.shape + (1,)) * tono, tono * 1.55, suave(.48, .74, a) * .55); col = mez(col, tono * .45, suave(.50, .26, a) * .50); H = .0009 * (b - .5) + .0005 * (c - .5)
        ray = suave(.013, .0, np.abs(r2(S * .35 + T * .1, T * 2.2, 90, sem + 11, 3) - .5)) * suave(.45, .6, r2(S, T, 30, sem + 12)); col = mez(col, tono * 2.0, .5 * ray); H -= .0004 * ray      # arañazos
        if vetas: v = np.sin(T * 2 * np.pi / vetas + 5 * a); col = col * (1 + .10 * v[..., None]); H += .0008 * v
        if borde: g = suave(borde * 1.1, borde * .5, d); H += .0014 * g; col = mez(col, tono * 1.75, .45 * g * suave(.35, .6, b)); s = suave(borde * .35, 0, np.abs(d - borde * 1.35)); H -= .0012 * s; col = mez(col, tono * .30, .8 * s)
        if costura: q = suave(.0011, .0005, np.abs(d - costura)); w = (np.sin((S + T) * 2 * np.pi / .0085) > -.35); col = mez(col, A([.52, .42, .28]), .9 * q * w); H += q * w * .0008 - .0006 * q * ~w
        if grabado is not None: g = grabado(S, T, Lu, Lv); H -= .0014 * g; col = mez(col, tono * .32, .85 * g)
        me, ru = 0 * S, .66 + .16 * (b - .5) + .1 * a
        for x, y, rr in remaches:
            e = np.hypot(S - x, T - y); k = suave(rr, rr * .85, e); col = mez(col, tono * .3, .85 * suave(rr * 1.7, rr, e)); col = mez(col, HIERRO * (.75 + .6 * b[..., None]), k); H = H * (1 - k) + k * (.0026 * np.sqrt(np.clip(1 - (e / rr)**2, 0, 1))); me = np.maximum(me, k); ru = ru * (1 - k) + .42 * k
        return col, H, me, ru
    return f


def metal(tono=HIERRO, sem=0):
    def f(S, T, Lu, Lv): a, b = r2(S, T, 70, sem), r2(S, T, 500, sem + 2); c = mez(np.ones(S.shape + (1,)) * tono, tono * .45, suave(.5, .3, a)); c = mez(c, A([.33, .19, .11]), .55 * suave(.56, .72, r2(S, T, 160, sem + 5))); return c, .0007 * (b - .5), .85 + 0 * S, .42 + .25 * (1 - a)
    return f


def hueso(sem=0):
    def f(S, T, Lu, Lv): a, b = r2(S, T, 60, sem), r2(S * .3, T, 400, sem + 3); c = mez(np.ones(S.shape + (1,)) * A([.74, .675, .545]), A([.42, .33, .22]), suave(.45, .75, b) * .7); c = c * np.interp(S / Lu, [0, .25, 1], [.55, .95, 1.1])[..., None]; return c, .0008 * (b - .5), 0 * S, .6 + 0 * S
    return f


def madera(tono=A([.36, .225, .135]), sem=0):
    def f(S, T, Lu, Lv): a, b = r2(S * .12, T, 420, sem), r2(S, T, 40, sem + 3); c = mez(np.ones(S.shape + (1,)) * tono, tono * .40, suave(.48, .66, a)); c = mez(c, tono * 1.5, .5 * suave(.5, .75, b)); return c, .0012 * (a - .5), 0 * S, .55 + .2 * a
    return f


def vendaje(tono=CUERO, paso=.012, sesgo=.0, sem=0):
    """Tira enrollada."""
    def f(S, T, Lu, Lv): q = (S / paso + sesgo * T / Lv + .10 * np.sin(T / Lv * 2 * np.pi)) % 1; a, b = r2(S, T, 60, sem), r2(S, T, 380, sem + 3); c = np.ones(S.shape + (1,)) * tono * (.62 + .55 * q**.6 + .5 * (a - .5) + .3 * (b - .5))[..., None]; c = mez(c, tono * .22, suave(.10, 0, q) + suave(.93, 1, q)); return c, .0022 * q * suave(1, .9, q) + .0005 * b, 0 * S, .72 + 0 * S
    return f


def pelo(tono=PELO, sem=0):
    """Piel con pelo: la t va de la raíz a la punta."""
    def f(S, T, Lu, Lv): g = r2(S + .006 * np.sin(T * 90 + S * 60), T * .10, 700, sem, 3); a = r2(S, T, 60, sem + 4); t = T / Lv; c = np.ones(S.shape + (1,)) * tono * (.30 + 1.0 * g + .35 * t + .35 * (a - .5))[..., None]; return c, .0030 * g, 0 * S, .92 + 0 * S
    return f


def trapo(tono=TELA, sem=0, manchas=.6):
    def f(S, T, Lu, Lv):
        w = .5 + .25 * np.sin(S * 2 * np.pi / .0032) + .25 * np.sin(T * 2 * np.pi / .0032); a, b, d = r2(S, T * .6, 14, sem), r2(S, T, 70, sem + 3), r2(S, T, 500, sem + 6); t = T / Lv; c = np.ones(S.shape + (1,)) * tono * (1.02 + .14 * w + .75 * (a - .5) + .5 * (d - .5))[..., None]
        c = mez(c, A([.34, .245, .170]), manchas * suave(.42, .70, b * .6 + .55 * t**1.6)); c = mez(c, tono * .35, .5 * suave(.60, .75, r2(S, T, 32, sem + 9))); return c, .0007 * w + .0010 * d, 0 * S, .93 + 0 * S
    return f


def pluma(tono=A([.66, .60, .52]), sem=0):
    """s: a lo largo; t: del cañón al borde."""
    def f(S, T, Lu, Lv): b = np.sin((S - T * .9) * 2 * np.pi / .0036); a = r2(S, T, 90, sem); c = np.ones(S.shape + (1,)) * tono * (.70 + .14 * b + .7 * (a - .35))[..., None]; c = mez(c, tono * .35, suave(.0022, .0008, T)); return c, .0006 * b, 0 * S, .85 + 0 * S
    return f


class Prenda:
    def __init__(s): s.P = []

    def anade(s, h, pintura, V, T, UVm, Lu, Lv, detalle=1.0, cierra=False, refleja=False, clave=None):
        """V: puntos en el mundo; UVm: (s, t) en metros de cada vértice."""
        s.P.append(dict(h=h, pinta=pintura, V=A(V, float), T=A(T, int), uv=A(UVm, float), L=(Lu, Lv), d=detalle, espejo=refleja, clave=clave))

    def tira(s, h, pintura, f, nu, nv, detalle=1.0, da_vuelta=False, **k):
        """f(U, V) → puntos. Se mide para que la pintura no se estire. da_vuelta: cambia la cara buena."""
        U, W = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij'); V = f(U, W); Lu = np.linalg.norm(np.diff(V, axis=0), axis=-1).sum(0).max(); Lv = np.linalg.norm(np.diff(V, axis=1), axis=-1).sum(1).max(); cu, cv = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(V, axis=e), axis=-1).mean(1 - e) + 1e-7)] for e in (0, 1)); cu, cv = cu / cu[-1] * Lu, cv / cv[-1] * Lv; I = np.arange(U.size).reshape(U.shape); a, b, c, d = I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel(); T = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
        s.anade(h, pintura, V.reshape(-1, 3), T[:, ::-1] if da_vuelta else T, np.stack(np.meshgrid(cu, cv, indexing='ij'), -1).reshape(-1, 2), Lu, Lv, detalle, **k)

    def tubo(s, h, pintura, P, r, lados=8, n=16, tapa=True, detalle=1.0, plano=None, **k):
        """Tubo por los puntos P; r: radios repartidos a lo largo. plano = (dirección, factor) lo aplasta."""
        P = A(P, float); r = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, np.size(r)), np.atleast_1d(r)); Q = curva(np.c_[P, r], n + 1) if len(P) > 2 else np.c_[P[0] + (P[1] - P[0]) * np.linspace(0, 1, n + 1)[:, None], np.interp(np.linspace(0, 1, n + 1), [0, 1], r)]
        t = np.gradient(Q[:, :3], axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); e = [np.cross(t[0], np.eye(3)[np.argmin(np.abs(t[0]))])]
        for q in t[1:]: v = e[-1] - q * (e[-1] @ q); e.append(v)
        e = A(e); e /= np.linalg.norm(e, axis=1, keepdims=True); b = np.cross(t, e); x = np.arange(n + 1)
        if tapa: Q = np.r_[Q[:1], Q, Q[-1:]]; Q[0, 3] = Q[-1, 3] = 1e-5; e, b = np.r_[e[:1], e, e[-1:]], np.r_[b[:1], b, b[-1:]]; n += 2
        def f(U, V):
            i = np.rint(U * n).astype(int); q = -2 * np.pi * V; w = Q[i, 3][..., None] * (e[i] * np.cos(q)[..., None] + b[i] * np.sin(q)[..., None])
            if plano is not None: d = A(plano[0], float); w = w + (w @ d)[..., None] * d * (plano[1] - 1)
            return Q[i, :3] + w
        s.tira(h, pintura, f, n, lados, detalle, **k)

    def banda(s, h, pintura, P, fuera, ancho, grueso, n, detalle=1.0, cerrada=False, lomo=.0, **k):
        """Correa: P, puntos del eje por dentro; fuera, normal hacia fuera en cada punto; ancho, medio ancho (número o lista)."""
        P, F = A(P, float), A(fuera, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; u = np.linspace(0, L[-1], n + 1); I = lambda B: np.stack([np.interp(u, L, B[:, j]) for j in range(3)], 1); an = np.interp(u / L[-1], np.linspace(0, 1, np.size(ancho)), np.atleast_1d(ancho)); Q, F = I(P), I(F); t = np.gradient(Q, axis=0)
        if cerrada or np.linalg.norm(P[0] - P[-1]) < 1e-3: t[0] = t[-1] = Q[1] - Q[-2]
        t /= np.linalg.norm(t, axis=1, keepdims=True); F -= t * (F * t).sum(1, keepdims=True); F /= np.linalg.norm(F, axis=1, keepdims=True); W = np.cross(F, t); g = grueso; perfil = A([[-1, 0], [-1, .75], [-.93, 1], [-.35, 1 + lomo], [.35, 1 + lomo], [.93, 1], [1, .75], [1, 0]]); m = len(perfil) - 1
        def f(U, V): i, j = np.rint(U * n).astype(int), np.rint(V * m).astype(int); return Q[i] + W[i] * (perfil[j, 0] * an[i])[..., None] + F[i] * (perfil[j, 1] * g)[..., None]
        s.tira(h, pintura, f, n, m, detalle, **k)

    def recorte(s, h, pintura, f, contorno, Lu, Lv, paso, huecos=(), detalle=1.0, da_vuelta=False, **k):
        """Lámina de contorno libre: contorno y huecos en metros (s, t); f(S, T) → puntos."""
        C = [A(c, float) for c in (contorno, *huecos)]; pts, ed, n = [], [], 0
        def denso(c): return np.concatenate([a + (b - a) * np.linspace(0, 1, max(1, int(np.ceil(np.linalg.norm(b - a) / paso))), endpoint=False)[:, None] for a, b in zip(c, np.roll(c, -1, 0))])
        dentro = lambda p, c: cv2.pointPolygonTest((c * 1e4).astype(np.float32).reshape(-1, 1, 2), (float(p[0] * 1e4), float(p[1] * 1e4)), True) / 1e4
        for i, c in enumerate(C): c = denso(c) if i == 0 else c; pts += list(c); ed += [(n + j, n + (j + 1) % len(c)) for j in range(len(c))]; n += len(c)
        lo, hi = C[0].min(0), C[0].max(0)
        for i, x in enumerate(np.arange(lo[0] + paso * .5, hi[0], paso)):
            for y in np.arange(lo[1] + paso * (.25 + .5 * (i % 2)), hi[1], paso):
                if dentro((x, y), C[0]) > paso * .4 and all(dentro((x, y), c) < -paso * .4 for c in C[1:]): pts.append(A([x, y]))
        V, _, F, *_ = delaunay_2d_cdt([Vec(p) for p in pts], ed, [], 0, 1e-6); V = A([tuple(v) for v in V]); T = [t for t in F if dentro(V[list(t)].mean(0), C[0]) > 0 and all(dentro(V[list(t)].mean(0), c) < 0 for c in C[1:])]; T = A([(q[0], q[i], q[i + 1]) for q in T for i in range(1, len(q) - 1)])
        s.anade(h, pintura, f(V[:, 0], V[:, 1]), T[:, ::-1] if da_vuelta else T, V, Lu, Lv, detalle, **k)

    def remache(s, h, c, n, r, **k):
        n = A(n, float) / np.linalg.norm(n); a = np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0]); a /= np.linalg.norm(a); b = np.cross(n, a); f = lambda U, V: A(c, float) + n * (r * .65 * np.cos(U * 1.5708))[..., None] + r * (a * np.cos(2 * np.pi * V)[..., None] + b * np.sin(2 * np.pi * V)[..., None]) * np.sin(U * 1.5708)[..., None]; s.tira(h, metal(), f, 3, 8, .8, clave='remache', **k)

    def monta(s, nombre, tam, vecinos=(), M=None, dist=.06, muestras=32, nombres=None, margen=5, oscuro=.45):
        """Reparte el atlas, pinta, hornea la sombra y devuelve los nodos por hueso."""
        dueno = {}; R = []
        for i, p in enumerate(s.P):
            c = p['clave'] or i
            if c not in dueno: dueno[c] = len(R); R.append((p['L'], p['d'], i))
            p['r'] = dueno[c]
        def pon(e):
            T = [(max(8, int(L[0] * e * d)) + 2 * margen, max(8, int(L[1] * e * d)) + 2 * margen) for L, d, _ in R]; T = [(w, h, False) if w >= h else (h, w, True) for w, h in T]; x = y = alto = 0; S = [None] * len(T)
            for i in sorted(range(len(T)), key=lambda i: -T[i][1]):
                w, h, g = T[i]
                if w > tam: return None
                if x + w > tam: x = 0; y += alto; alto = 0
                if y + h > tam: return None
                S[i] = (x, y, w, h, g); x += w; alto = max(alto, h)
            return S
        a, b = 20., 40000.
        for _ in range(30): m = (a * b)**.5; a, b = (m, b) if pon(m) else (a, m)
        S = pon(a); print(nombre, 'px/m', int(a)); COL, H, ME, RU, MA = np.zeros((tam, tam, 3)), np.zeros((tam, tam)), np.zeros((tam, tam)), np.ones((tam, tam)) * .8, np.zeros((tam, tam), bool)
        for (L, d, i), (x, y, w, h, g) in zip(R, S):
            W_, H_ = (h, w) if g else (w, h); u, v = (np.arange(W_) + .5 - margen) / (W_ - 2 * margen), (np.arange(H_) + .5 - margen) / (H_ - 2 * margen); X, Y = np.meshgrid(np.clip(u, 0, 1) * L[0], np.clip(v, 0, 1) * L[1]); c, al, me, ru = s.P[i]['pinta'](X, Y, *L); esc = (W_ - 2 * margen) / L[0]; al = al * esc
            if g: c, al, me, ru = c.transpose(1, 0, 2), al.T, me.T, ru.T
            f = (slice(y, y + h), slice(x, x + w)); COL[f], H[f], ME[f], RU[f], MA[f] = c, al, me, ru, True
        V, T, U, B, n = [], [], [], [], 0
        for j, p in enumerate(s.P):
            x, y, w, h, g = S[p['r']]; q = p['uv'] / A(p['L']); W_, H_ = (h, w) if g else (w, h); a_, b_ = margen + q[:, 0] * (W_ - 2 * margen), margen + q[:, 1] * (H_ - 2 * margen); px, py = (b_, a_) if g else (a_, b_); p['UV'] = np.stack([(x + px) / tam, 1 - (y + py) / tam], 1); V.append(p['V']); T.append(p['T'] + n); U.append(p['UV']); B.append(np.full(len(p['T']), j)); n += len(p['V'])
        V, T, U, B = map(np.concatenate, (V, T, U, B)); me = bpy.data.meshes.new(nombre); me.from_pydata(V, [], T); me.polygons.foreach_set('use_smooth', np.ones(len(T), bool)); me.uv_layers.new(name='UVMap').data.foreach_set('uv', U[T].reshape(-1).astype(np.float32)); o = bpy.data.objects.new(nombre, me); bpy.context.scene.collection.objects.link(o)
        for v, t in vecinos: q = bpy.data.meshes.new('v'); q.from_pydata(v, [], t); bpy.context.scene.collection.objects.link(bpy.data.objects.new('v', q))
        compartido = np.zeros((tam, tam)); ao = np.ones((tam, tam)); q = oclusion(o, tam // 2, dist, muestras); ao = np.clip(cv2.resize(q.astype(np.float32), (tam, tam)), 0, 1)
        if 'mira' in __import__('sys').argv: [print(i, d, 'ao %.2f' % ao[y + margen:y + h - margen, x + margen:x + w - margen].mean(), np.round(L, 3)) for (L, d, i), (x, y, w, h, g) in zip(R, S)]
        for (L, d, i), (x, y, w, h, g) in zip(R, S):
            if s.P[i]['clave']: ao[y:y + h, x:x + w] = 1      # trozos que usan varias piezas
        hg = ndi.gaussian_filter(H, .6); hueco = np.clip((ndi.gaussian_filter(H, 3) - H) * .35, 0, 1); COL = COL * (1 - .5 * hueco[..., None]) * (oscuro + (1 - oscuro) * ao)[..., None]; gy, gx = np.gradient(hg); N = np.stack([-gx, gy, np.ones_like(gx)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); N = N * .5 + .5; ORM = np.stack([ao, np.clip(RU, .2, 1), ME], -1)
        COL, N, ORM = (rellena(q, MA) for q in (COL, N, ORM)); baja = lambda im, k: cv2.resize(im.astype(np.float32), (tam // k, tam // k), interpolation=cv2.INTER_AREA); mat = material(nombre, imagen('c', tono_estudio(COL)), imagen('n', baja(N, 1), False), imagen('o', baja(ORM, 2), False), doble=True)
        VN = np.zeros_like(V); fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); [np.add.at(VN, T[:, i], fn) for i in range(3)]
        _, w = np.unique(np.c_[np.round(V * 2e4), np.repeat([p['r'] * 0 + j for j, p in enumerate(s.P)], [len(p['V']) for p in s.P])], axis=0, return_inverse=True); w = w.ravel(); Z = np.zeros((w.max() + 1, 3)); np.add.at(Z, w, VN); VN = Z[w]; VN /= np.maximum(np.linalg.norm(VN, axis=1, keepdims=True), 1e-12)
        nodos = {}
        for h in dict.fromkeys(p['h'] for p in s.P):
            k = np.isin(B, [j for j, p in enumerate(s.P) if p['h'] == h]); base = (nombres or {}).get(h, nombre)
            for lado in ([0, 1] if any(p['espejo'] for p in s.P if p['h'] == h) else [0]):
                h2 = h.replace('_L', '_R') if lado else h; m = np.eye(4) if M is None else M[h2]; I = np.linalg.inv(m); sg = A([-1, 1, 1]) if lado else 1; v = V * sg; vn = VN * sg @ m[:3, :3]; vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12); k2 = k & np.isin(B, [j for j, p in enumerate(s.P) if p['espejo'] != 'no']) if lado else k; t = T[k2][:, ::-1] if lado else T[k]; nodos[h2] = [(base + ('_R' if lado else ''), v @ I[:3, :3].T + I[:3, 3], t, U[t], vn[t], mat)]
        print(nombre, 'caras', sum(len(q[0][2]) for q in nodos.values())); bpy.data.objects.remove(o); return nodos


def cincha(puntos, c, n, sep=.004, grueso=.03, m=96):
    """Correa tensa: envolvente de los puntos que toca el plano (c, n). Devuelve el eje, cerrado, y hacia dónde mira."""
    c, n = A(c, float), A(n, float) / np.linalg.norm(n); q = puntos - c; q = q[np.abs(q @ n) < grueso]; a = np.cross(n, [1, 0, 0]); a = a / np.linalg.norm(a) if np.linalg.norm(a) > .2 else A([0, 0, 1.]); b = np.cross(n, a); X = np.c_[q @ a, q @ b]; H = X[ConvexHull(X).vertices]; H = np.r_[H, H[:1]]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(H, axis=0), axis=1))]; u = np.linspace(0, L[-1], m + 1)[:-1]; Q = np.stack([np.interp(u, L, H[:, i]) for i in (0, 1)], 1); Q = ndi.gaussian_filter1d(Q, 1.6, axis=0, mode='wrap'); t = np.roll(Q, -1, 0) - np.roll(Q, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True); N = np.stack([t[:, 1], -t[:, 0]], 1)
    if ((Q - Q.mean(0)) * N).sum() < 0: N = -N
    Q = Q + N * sep; Q, N = np.r_[Q, Q[:1]], np.r_[N, N[:1]]; return c + Q[:, :1] * a + Q[:, 1:] * b, N[:, :1] * a + N[:, 1:] * b
