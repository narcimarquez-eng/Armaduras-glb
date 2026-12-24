#!/usr/bin/env python3
"""Peinados en tarjetas para la cabeza esculpida. Todos salen del mismo motor: cada mechón nace en el cuero cabelludo y crece paso a paso,
resbalando sobre el cráneo, las orejas, el cuello, los hombros y la espalda (referencias/cabeza_cuerpo.npz, en los ejes del hueso de la cabeza:
x izquierda, y arriba, z delante). Sólo hace falta numpy, scipy y PIL; no abre Blender.

Cada malla lleva tres formas: 'corona' (se hunde bajo un aro), 'casco' (pegado al cráneo) y 'armado' (la caída apartada para las hombreras y el peto).
Las hebras de lisos son las de crear_melena_leon.py; las rizadas se pintan aquí. El color lo pone el estudio.

Uso: python tools/blender/crear_peinados.py salida/ [estilo ...] [--texturas]
"""
import json, os, struct, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

AQUI = os.path.dirname(os.path.abspath(__file__)); REF = os.path.join(AQUI, 'referencias', 'cabeza_cuerpo.npz')
suave = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
norma = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
ej = lambda *v: np.array(v, float)

# ---------------------------------------------------------------------------- distancia al cuerpo, en rejilla
PASO, LO, HI = .005, ej(-.30, -.60, -.34), ej(.30, .36, .30)


def rejilla():
    cache = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'peinados_sdf3_%d.npz' % int(os.path.getmtime(REF)))
    if os.path.exists(cache): z = np.load(cache); return z['c'], z['a'], z['so']
    d = np.load(REF); ax = [np.arange(LO[i], HI[i] + 1e-6, PASO) for i in range(3)]; G = np.stack(np.meshgrid(*ax, indexing='ij'), -1); sh = G.shape[:3]; G = G.reshape(-1, 3); caja = np.full(len(G), 9.); cu = caja.copy(); so = caja.copy()
    for k in ('cabeza', 'orejas', 'cuello', 'tronco', 'brazo_l', 'brazo_r'):
        V, F = d[k + '_v'].astype(float) / 1e4, d[k + '_f'].astype(int); a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; n = np.cross(b - a, c - a); ar = np.linalg.norm(n, axis=1); ok = ar > 1e-12; n = n[ok] / ar[ok, None]; m = max(3, 9 if k == 'tronco' else 4)
        r = np.random.default_rng(1).dirichlet([1, 1, 1], m); q = np.concatenate([a[ok] * w[0] + b[ok] * w[1] + c[ok] * w[2] for w in r]); nn = np.tile(n, (m, 1)); t = cKDTree(q); D, I = t.query(G, k=4, workers=4, distance_upper_bound=.16); I = np.minimum(I, len(q) - 1)
        s = np.sign(((G[:, None] - q[I]) * nn[I]).sum(-1).sum(-1)); dd = np.where(np.isfinite(D[:, 0]), D[:, 0] * s, .2)
        if k == 'orejas': dd = np.abs(D[:, 0]) + .006; dd = np.where(np.isfinite(dd), dd, .2)
        caja = np.minimum(caja, dd)
        if k == 'cabeza':                                                                     # bajo la oreja la malla tiene un hueco: se rellena con la media de los planos de alrededor
            to = cKDTree(d['orejas_v'].astype(float) / 1e4); fu = to.query(q)[0] > .010; q2, n2 = q[fu], nn[fu]; dor = to.query(G, distance_upper_bound=.05)[0]; ce = np.nonzero(dor < .045)[0]; D2, I2 = cKDTree(q2).query(G[ce], k=60, workers=4); w2 = np.exp(-(D2 / (D2[:, :1] + .012))**2); w2 /= w2.sum(1, keepdims=True)
            pl = (((G[ce][:, None] - q2[I2]) * n2[I2]).sum(-1) * w2).sum(1); m2 = 1 - suave(.020, .045, dor[ce]); do = dd.copy(); do[ce] = dd[ce] * (1 - m2) + pl * m2; so = np.minimum(so, do)
        elif k != 'orejas': so = np.minimum(so, dd)
        if k == 'orejas': continue
        if k == 'cabeza': cu = np.minimum(cu, dd)
        elif k == 'cuello': cu = np.minimum(cu, dd - .010 * suave(.02, -.06, G[:, 1]))
        else: cu = np.minimum(cu, dd - .052 * suave(-.02, -.12, G[:, 1]))                       # hueco para las hombreras, la gola y el espaldar
    f = lambda q: ndi.gaussian_filter(q.reshape(sh), .7).astype('f4'); c, a = f(caja), ndi.gaussian_filter(cu.reshape(sh), 1.6).astype('f4'); so = f(so); np.savez(cache, c=c, a=a, so=so); return c, a, so


class Campo:
    def __init__(s, g): s.g = g; s.d = [ndi.gaussian_filter1d(np.gradient(g, axis=i), 1.0, axis=i).astype('f4') for i in range(3)]

    def __call__(s, P): return ndi.map_coordinates(s.g, ((np.asarray(P) - LO) / PASO).reshape(-1, 3).T, order=1, mode='nearest').reshape(np.shape(P)[:-1])

    def n(s, P): c = ((np.asarray(P) - LO) / PASO).reshape(-1, 3).T; return norma(np.stack([ndi.map_coordinates(g, c, order=1, mode='nearest') for g in s.d], -1)).reshape(np.shape(P))


_c, _a, _so = rejilla(); CUERPO, LISO, ARMADO = Campo(_c), Campo(_so), Campo(_a); CEN = ej(0, .135, .012)


def cuero(P, baja=0.0):
    """¿Nace pelo aquí? Misma línea que la que pinta la piel del rostro."""
    x, y, z = np.abs(P[..., 0]), P[..., 1] + baja, P[..., 2]
    frente = .176 - .004 * np.exp(-(x / .018)**2) + .010 * np.exp(-((x - .055) / .018)**2) - .055 * suave(.066, .092, x)
    ok = np.where(z > .045, y > frente, y > np.where(z > -.030, np.maximum(.143, frente - .1), .035 + .108 * suave(-.028, -.012, z)))
    return ok | ((x > .08) & (z > .026) & (z < .048) & (y > .118))


# ---------------------------------------------------------------------------- motor
class Peinado:
    """Se construye dos veces, con el cuerpo desnudo y con el hueco de la armadura: mismos sorteos, distinta caída."""

    def __init__(s, campo, semilla): s.c = campo; s.r = np.random.default_rng(semilla); s.P, s.F, s.U, s.O, s.G, s.N, s.n = [], [], [], [], [], [], 0; s.firme = []; s.cuero = cuero; s.anillas = []; s.ref = .30          # ref: largo al que el pelo ya es todo punta

    def raices(s, n, zona=None, borde=0.0, margen=.0, orla=.0):
        r = s.r; v = norma(r.normal(size=(14000, 3))); p = CEN + v * .13
        for _ in range(5): p = p - LISO.n(p) * (LISO(p) - .001)[:, None]
        ok = s.cuero(p, -borde) & (np.abs(LISO(p) - .001) < .002) & (p[:, 1] > .02)
        if zona is not None: ok &= zona(p)
        if margen or orla: t = cKDTree(p[~s.cuero(p) & (p[:, 1] > -.03)]); d = t.query(p)[0]; ok &= (d < orla) if orla else (d > margen)
        p = p[ok]; el = [0] if len(p) else []; d = np.linalg.norm(p - p[0], axis=1) if len(p) else None      # reparto uniforme: siempre el punto más lejano de los ya puestos
        while len(el) < min(n, len(p)): i = int(np.argmax(d)); el.append(i); d = np.minimum(d, np.linalg.norm(p - p[i], axis=1))
        q = p[el]; return q[r.permutation(len(q))]

    def linea(s, n, ancho=.088, alza=.002):
        """Raíces a lo largo del nacimiento de la frente, de sien a sien."""
        out = []
        for t in np.linspace(-1, 1, n):
            lon = t * np.degrees(np.arcsin(min(1, ancho / .105))); la = np.radians(np.arange(5, 75, .4)); lo = np.radians(lon); p = CEN + .13 * np.stack([np.sin(lo) * np.cos(la), np.sin(la), np.cos(lo) * np.cos(la)], -1)
            for _ in range(5): p = p - CUERPO.n(p) * (CUERPO(p) - .001)[:, None]
            k = np.nonzero(s.cuero(p, -alza))[0]
            if len(k): out.append(p[k[0]])
        return np.array(out)

    def crece(s, R, largo, meta, alto, K=46, inercia=.72, pega=None, d0=None, capa=.5, roce=.004):
        """R (N,3) raíces; largo (N) o escalar; meta(P, f, n) dirección; alto(P, f) altura sobre la piel; pega(P, f) 1 = tumbado sobre la cabeza, 0 = cuelga libre."""
        N = len(R); largo = np.broadcast_to(largo, N); P = np.array(R, float); n = s.c.n(P); D = n if d0 is None else norma(n * .25 + norma(meta(P, 0., n))) if isinstance(d0, str) else norma(np.broadcast_to(d0, (N, 3)).astype(float)); h = np.full(N, .0015); ds = (largo / K)[:, None]; out = [P.copy()]; capa = np.broadcast_to(capa, N)
        for k in range(1, K + 1):
            f = k / K; n = s.c.n(P); m = norma(meta(P, f, n)); w = np.clip(np.ones(N) if pega is None else pega(P, f), 0, 1)
            m = m - n * ((m * n).sum(-1) * w)[:, None]; it = inercia**(largo / K / .004); D = norma(D * it[:, None] + norma(m) * (1 - it[:, None])); Q = P + D * ds
            o = alto(Q, f) * (.12 + .88 * capa); h = h + (o - h) * np.minimum(.5, .16 * largo / K / .004); q = s.c(Q); nq = s.c.n(Q); Q = Q + nq * ((h - q) * w)[:, None]
            lim = .0012 + roce * (.3 + capa) * suave(0, .15, f)
            for _ in range(2): q = s.c(Q); Q = Q + s.c.n(Q) * np.clip(lim - q, 0, .02)[:, None]
            D = norma(D * .5 + norma(Q - P) * .5); P = P + norma(Q - P) * ds; q = s.c(P); P = P + s.c.n(P) * np.clip(lim - q, 0, .02)[:, None]; out.append(P.copy())
        C = np.stack(out, 1); S = ndi.gaussian_filter1d(C, 1.3, axis=1, mode='nearest'); w = suave(0, 4, np.arange(K + 1))[None, :, None]; return C * (1 - w) + S * w         # la raíz no se mueve

    def cintas(s, C, ancho, col, capa, sem, n=12, m=3, giro=0., comba=.2, desvio=0., junta=.6, luz=1., v0=0., v1=1., onda=0., vueltas=1.5, rizo=0., tw=0., afina=.36, cols=8, normales=None, corta=None, g0=0.):
        """Una cinta por curva. rizo: radio del tirabuzón; onda: vaivén lateral; tw: torsión de la cinta."""
        N, K = C.shape[:2]; b = lambda x: np.broadcast_to(np.asarray(x, float), N)[:, None]; t = np.linspace(0, 1, n)**.94 * (1 if corta is None else b(corta)); t = np.broadcast_to(t, (N, n)); i = np.clip(t * (K - 1), 0, K - 1.0001); a = i.astype(int); fr = (i - a)[..., None]; r = np.arange(N)[:, None]
        X0 = C[r, a] * (1 - fr) + C[r, a + 1] * fr; T = norma(np.gradient(X0, axis=1)); Nn = s.luz(X0) if normales is None else normales(X0); Nn = norma(Nn - T * (Nn * T).sum(-1, keepdims=True)); S = np.cross(T, Nn); f = np.linspace(0, 1, n)[None]; sem = b(sem); fase = sem * 6.283 * 3
        lado = b(desvio) * (1 - b(junta) * suave(.15, .95, f)) + b(onda) * np.sin(f * b(vueltas) * 6.283 + fase) * suave(.05, .45, f); alza = b(onda) * .55 * np.cos(f * b(vueltas) * 6.283 + fase) * suave(.05, .45, f)
        re = b(rizo) * suave(.02, .25, f) * (1 - .35 * suave(.7, 1, f)); g = f * b(vueltas) * 6.283 + fase; X0 = X0 + S * (lado + re * np.sin(g))[..., None] + Nn * (alza + re * (1 + np.cos(g)) * .9)[..., None]
        if np.any(np.asarray(rizo) > 0): T = norma(np.gradient(X0, axis=1)); S = norma(np.cross(T, Nn)); Nn2 = np.cross(S, T)
        else: Nn2 = Nn
        gi = b(giro) * (.35 + f) + b(tw) * f; S2 = S * np.cos(gi)[..., None] + Nn2 * np.sin(gi)[..., None]; N2 = Nn2 * np.cos(gi)[..., None] - S * np.sin(gi)[..., None]
        w = b(ancho) * np.where(f < .12, .62 + .38 * suave(0, .12, f), 1) * (1 - afina * suave(.5, 1, f)); u = np.linspace(-1, 1, m)
        X = X0[:, :, None] + S2[:, :, None] * (u * w[..., None] / 2)[..., None] + N2[:, :, None] * ((b(comba) * w)[..., None] * (.5 - u**2))[..., None]
        q = s.c(X); X = X + s.c.n(X) * np.clip(.0014 - q, 0, .012)[..., None]
        cu = (b(col)[..., None] + .03 + (u + 1) / 2 * .94) / cols; U = np.stack(np.broadcast_arrays(cu, (v0 + (v1 - v0) * f)[..., None]), -1); U = np.broadcast_to(U, X.shape[:3] + (2,))
        oc = b(luz) * (.40 + .60 * b(capa)) * (.80 + .20 * suave(0, .15, f)); oc = np.broadcast_to(oc[..., None] * (1 - .20 * u**2), X.shape[:3]); s.malla(X, U, oc, np.broadcast_to(sem[..., None], X.shape[:3]), T[:, :, None] * (.5 + .5 * np.clip(g0 + np.cumsum(np.linalg.norm(np.diff(X0, axis=1, prepend=X0[:, :1]), axis=2), axis=1) / s.ref, 0, 1))[..., None, None] * np.ones(X.shape), np.broadcast_to((N2 if normales is not None else Nn)[:, :, None] + S2[:, :, None] * (u * .45)[..., None], X.shape))

    def luz(s, P):
        """Normal para la luz: la del cráneo arriba y, en la caída, la de una columna; así los hombros no la parten."""
        w = suave(.10, .0, P[..., 1])[..., None]; q = P * ej(1, 0, 1) + ej(0, .02, .015); return norma(s.c.n(P) * (1 - w) + norma(q) * w)

    def mechones(s, C, ancho, cols_, capa, sem, abre=(-1, 0, 1), sep=.55, giro=.4, luz=1., **k):
        """Un mechón son varias cintas que se juntan hacia la punta."""
        for d in abre: s.cintas(C, ancho, s.r.integers(cols_[0], cols_[1], len(C)), capa, np.clip(sem + s.r.normal(0, .06, len(C)), 0, 1), giro=d * giro, desvio=d * np.asarray(ancho) * sep, luz=np.asarray(luz) - .08 * abs(d), corta=s.r.uniform(.92, 1, len(C)), **k)

    def anilla(s, c, eje, r, alto, achata=1., alta=False, m=32):
        """Anilla de oro labrada: cuerpo abombado con cenefa de lazos y un cordón en cada borde."""
        e = norma(np.asarray(eje, float)); a = norma(np.cross(e, ej(0, 0, 1) if abs(e[2]) < .8 else ej(0, 1, 0))); b = np.cross(e, a); h = np.array([-.5, -.5, -.46, -.36, -.32, -.24, -.12, 0, .12, .24, .32, .36, .46, .5, .5]); g = np.array([-.18, .06, .12, .10, 0, .01, .02, .025, .02, .01, 0, .10, .12, .06, -.18]); an = np.linspace(0, 2 * np.pi, m + 1)
        d = (np.maximum(0, 1 - np.abs(h) / .30)[:, None] > 0) * .05 * (np.abs(np.sin(an[None] * 4 + h[:, None] * 9)) ** 3 + np.abs(np.sin(an[None] * 4 - h[:, None] * 9)) ** 3); R = r * (1 + g[:, None] + d)
        X = np.asarray(c) + (a * np.cos(an)[:, None] + b * np.sin(an)[:, None] * achata)[None] * R[..., None] + e * (h * alto)[:, None, None]; k = np.arange((len(h) - 1) * (m + 1)).reshape(-1, m + 1)[:, :-1].ravel(); F = np.concatenate([np.stack([k, k + 1, k + m + 2], -1), np.stack([k, k + m + 2, k + m + 1], -1)]); X = X.reshape(-1, 3)
        q = X[F[len(F) // 4]]; F = F if np.cross(q[1] - q[0], q[2] - q[0]) @ (q.mean(0) - np.asarray(c)) > 0 else F[:, ::-1]; s.anillas.append((X, F, np.asarray(c, float), alta))

    def medalla(s, c, eje, rx, ry, m=48):
        """Broche ovalado de oro, con cenefa y botón en el centro; mira hacia eje."""
        e = norma(np.asarray(eje, float)); a = norma(np.cross(ej(0, 1, 0), e)); b = np.cross(e, a); q = np.array([.001, .10, .17, .23, .27, .34, .42, .50, .58, .66, .72, .78, .84, .90, .95, 1., 1., .94]); h = np.array([.36, .345, .29, .20, .15, .15, .15, .145, .14, .135, .125, .20, .23, .20, .11, .02, -.12, -.16]); an = np.linspace(0, 2 * np.pi, m + 1)
        al = h[:, None] + (.055 * np.exp(-((q - .50) / .13)**2))[:, None] * np.abs(np.sin(an * 4))[None] ** 2; X = np.asarray(c, float) + (a * np.cos(an)[:, None] * rx + b * np.sin(an)[:, None] * ry)[None] * q[:, None, None] + e * (al * rx)[..., None]; k = np.arange((len(h) - 1) * (m + 1)).reshape(-1, m + 1)[:, :-1].ravel()
        F = np.concatenate([np.stack([k, k + 1, k + m + 2], -1), np.stack([k, k + m + 2, k + m + 1], -1)]); X = X.reshape(-1, 3); t = X[F[len(F) // 4]]; F = F if np.cross(t[1] - t[0], t[2] - t[0]) @ e > 0 else F[:, ::-1]; s.anillas.append((X, F, np.asarray(c, float), True))

    def malla(s, X, U, oc, sem, T, N):
        L, a, b = X.shape[:3]; i = np.arange(a * b).reshape(a, b); f = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]); F = (f[None] + (np.arange(L) * a * b)[:, None, None]).reshape(-1, 3) + s.n
        s.P.append(X.reshape(-1, 3)); s.U.append(U.reshape(-1, 2)); s.O.append(np.stack([np.clip(oc, 0, 1.25).reshape(-1), sem.reshape(-1)], -1)); s.G.append(T.reshape(-1, 3)); s.N.append(norma(N.reshape(-1, 3))); s.F.append(F); s.n += L * a * b

    def cordon(s, C, radio, col=0, sem=.5, lados=7, luz=1., achata=1., rep=3, v0=.06, v1=.6, paso=.10, eje=None, tramo=.40):
        """Mechón macizo (trenzas, moños, coleteros): tubo con hebras. C (K,3), radio (K)."""
        K = len(C); T = norma(np.gradient(C, axis=0)); ref = np.broadcast_to(ej(0, 0, 1) if eje is None else eje, (K, 3)); A = norma(np.cross(T, ref)); B = np.cross(A, T); an = np.linspace(0, 2 * np.pi, lados + 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        d = A[:, None] * np.cos(an)[None, :, None] + B[:, None] * (np.sin(an) * achata)[None, :, None]; X = C[:, None] + d * np.asarray(radio)[:, None, None]; u = np.abs((an / (2 * np.pi) * rep) % 2 - 1); v = v0 + (v1 - v0) * np.abs((L / paso) % 2 - 1)
        U = np.stack(np.broadcast_arrays((col + .08 + .84 * u[None]) / 8, v[:, None]), -1); s.malla(X[None], U[None], np.full((1, K, lados + 1), luz), np.full((1, K, lados + 1), sem), T[None, :, None] * (.5 + .5 * np.broadcast_to(tramo, K))[None, :, None, None] * np.ones((1,) + X.shape), norma(d)[None])


# ---------------------------------------------------------------------------- piezas comunes
def casquete(p, meta, n=230, largo=.055, alto=.0035, zona=None, luz=.72, margen=.004):
    """Fondo tupido pegado a la cabeza: que nunca asome piel."""
    R = p.raices(n, zona, margen); C = p.crece(R, largo, meta, lambda P, f: np.full(len(P), alto), K=14, capa=.6); p.cintas(C, .028, p.r.integers(0, 3, len(C)), .35, p.r.random(len(C)), n=6, m=3, comba=.08, luz=luz)


def nacimiento(p, meta, n=90, largo=(.03, .06), alto=.006, ancho=.012, dens=2):
    """Pelo fino en el borde de la frente y las sienes, para que no haya una línea."""
    for _ in range(dens):
        R = p.linea(n, .097) + p.r.normal(0, .002, (n, 3)) * ej(1, .8, 1); C = p.crece(R, p.r.uniform(*largo, len(R)), meta, lambda P, f: np.full(len(P), alto), K=14, capa=p.r.uniform(.3, 1, len(R))); p.cintas(C, ancho, p.r.integers(4, 8, len(C)), .75, p.r.random(len(C)), n=6, m=2, giro=p.r.normal(0, .15, len(C)), comba=0)


def orla(p, meta, n=230, largo=(.030, .065), alto=.006, ancho=.0125, zona=None, luz=.95):
    """Pelo fino en todo el contorno (frente, sienes, detrás de la oreja y nuca): el borde no se corta en seco."""
    for f in (.005, .009):
        R = p.raices(n, zona, orla=f); C = p.crece(R, p.r.uniform(*largo, len(R)), meta, lambda P, f: np.full(len(P), alto), K=14, d0='meta', inercia=.6, capa=p.r.uniform(.3, 1, len(R))); p.cintas(C, ancho, p.r.integers(4, 8, len(C)), .75, p.r.random(len(C)), n=6, m=2, giro=p.r.normal(0, .12, len(C)), comba=0, luz=luz)


def sueltos(p, R, largo, meta, alto, pega=None, ancho=.008, **k):
    C = p.crece(R, largo, meta, alto, pega=pega, capa=1.1); p.cintas(C, ancho, p.r.integers(6, 8, len(C)), 1, p.r.random(len(C)), m=2, giro=p.r.normal(0, .3, len(C)), comba=0, **k)


X, Y, Z = (lambda P: P[..., 0]), (lambda P: P[..., 1]), (lambda P: P[..., 2]); vec = lambda x, y, z: np.stack(np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)), -1); LIBRE = lambda y0=.075, y1=.13: (lambda P, f: suave(y0, y1, P[..., 1]))


# ---------------------------------------------------------------------------- estilos
def corto(p):
    """Corto degradado: lados muy cortos y arriba texturizado hacia delante y al lado."""
    lad = lambda P, f, n: vec(X(P) * .5, -1, -.45); arriba = lambda P: suave(.200, .230, Y(P) + .10 * suave(.02, .10, Z(P)) - .02 * suave(-.05, -.1, Z(P)))
    for k, w, cc in ((1100, .0085, (4, 7)), (1100, .0080, (5, 8))):
        R = p.raices(k, lambda q: arriba(q) < .85); g = suave(.07, .215, Y(R) + .05 * suave(.0, .06, Z(R))); C = p.crece(R, (.012 + .016 * g**2) * p.r.uniform(.8, 1.2, len(R)), lad, lambda P, f: .0018 + .011 * suave(.12, .215, Y(P))**2, K=8, capa=p.r.uniform(.4, 1, len(R))); p.cintas(C, w, p.r.integers(*cc, len(C)), .6, p.r.random(len(C)), n=3, m=2, comba=0, v0=.10, afina=.1, luz=.74 + .22 * g)
    esq = lambda P: suave(.040, .070, np.abs(X(P))) * suave(.030, .060, Z(P)); sube = lambda P, f, n: vec((.35 + X(P) * 1.5) * (1 - esq(P)), .25 + .2 * suave(.04, .1, Z(P)) - 1.1 * esq(P), .55 - .75 * esq(P)) + n * ((.9 - .7 * f) * (1 - .85 * esq(P)))[:, None]; casquete(p, lambda P, f, n: vec(.3, 0, .8), 230, .035, .004, lambda q: arriba(q) > .02)
    for k, l, a, c in ((95, .036, .016, .55), (100, .044, .022, .85), (60, .048, .026, 1.)):
        R = p.raices(k, lambda q: arriba(q) > .28); s = p.r.random(len(R)); C = p.crece(R, l * p.r.uniform(.8, 1.15, len(R)) * (.40 + .60 * suave(.25, .85, arriba(R))) * (1 - .45 * esq(R)), sube, lambda P, f, a=a: a * (.35 + .65 * suave(.25, .85, arriba(P))) * (1 - .6 * esq(P)), K=16, inercia=.80, capa=np.clip(c + p.r.normal(0, .12, len(R)), .2, 1.15)); p.mechones(C, .013, (3, 6), c, s, n=7, sep=.5, comba=.22, luz=p.r.uniform(.85, 1.1, len(R)), v0=.1)
    R = p.linea(30, .054); s = p.r.random(len(R)); C = p.crece(R, p.r.uniform(.028, .038, len(R)), lambda P, f, n: vec(.45 * (1 - 1.6 * suave(.0, .055, X(P))), 1.2 - .9 * f, .30 - .55 * f) + n * .35, lambda P, f: np.full(len(P), .024), K=16, inercia=.8, capa=p.r.uniform(.75, 1.1, len(R))); p.mechones(C, .012, (4, 6), .95, s, n=7, sep=.5, luz=1.05, v0=.05)
    nacimiento(p, lambda P, f, n: vec(np.where(np.abs(X(P)) > .07, 0, .5), np.where(np.abs(X(P)) > .07, -1, .5), -.3), 80, (.012, .026), .006, .010)


def revuelto(p):
    """Corto revuelto con flequillo: mechones en punta que salen de la coronilla."""
    CO = ej(.012, .262, -.045)
    def meta(P, f, n):
        d = P - CO; d = d - n * (d * n).sum(-1, keepdims=True); d = norma(d); return d + vec(0, -.35 * suave(.24, .15, Y(P)), 0) + n * (.75 * (1 - f)**2 - .1) + az[:, None] * np.cross(n, d)
    az = np.zeros(1); casquete(p, lambda P, f, n: norma(P - CO) + vec(0, -.3, 0), 230, .05, .005); alto = lambda P, f: .017 + .013 * suave(.17, .25, Y(P)) - .004 * suave(.05, .10, np.abs(X(P)))
    pe = lambda P, f: 1 - .75 * suave(.45, 1, f)
    for k, l, c in ((130, .060, .45), (125, .072, .8), (80, .078, 1.05)):
        R = p.raices(k); az = p.r.normal(0, .38, len(R)); s = p.r.random(len(R)); la = l * p.r.uniform(.78, 1.2, len(R)) * (1 - .30 * suave(.10, .05, Y(R))); C = p.crece(R, la, meta, alto, K=22, inercia=.76, pega=pe, capa=np.clip(c + p.r.normal(0, .14, len(R)), .2, 1.3)); p.mechones(C, .0175, (0, 6), min(1, c), s, n=9, sep=.55, junta=1.0, comba=.26, afina=.62, luz=p.r.uniform(.82, 1.12, len(R)))
    # flequillo: cae sobre la frente, ladeado
    for q in range(2):
        R = p.linea(26, .078, .012 + .012 * q); az = p.r.normal(.25, .25, len(R)); s = p.r.random(len(R)); C = p.crece(R, p.r.uniform(.050, .070, len(R)), lambda P, f, n: vec(.35 + X(P) * 3 + az * .5, .9 - 3.2 * f, .8 - .9 * f) + n * (.5 - .7 * f), lambda P, f: np.full(len(P), .015 + .005 * q), K=20, inercia=.74, pega=lambda P, f: np.full(len(P), .8), capa=p.r.uniform(.7, 1.15, len(R))); p.mechones(C, .0145, (3, 6), 1, s, n=9, sep=.5, junta=1., comba=.25, afina=.6, luz=p.r.uniform(.9, 1.12, len(R)))
    R = p.raices(46); az = p.r.normal(0, .6, len(R)); sueltos(p, R, p.r.uniform(.05, .085, len(R)), meta, lambda P, f: np.full(len(P), .034), pe, n=8)


def raya(p):
    """Raya al lado: tupé suave, lados peinados hacia atrás hasta la nuca."""
    XR = .046
    def meta(P, f, n): l = np.where(R0[:, 0] > XR, 1., -1.); a = suave(.15, .23, Y(P)); return vec(l * (.95 * a + .05), -.55 * (1 - a) - .1, -.62 - .25 * (1 - a))
    alto = lambda P, f: .008 + .013 * suave(.16, .24, Y(P)) * suave(XR + .01, -.02, X(P)) + .004 * suave(.0, -.08, Z(P)); R0 = p.raices(300, None, .003); C = p.crece(R0, .06, meta, lambda P, f: np.full(len(P), .0035), K=14, d0='meta', capa=.6); p.cintas(C, .028, p.r.integers(0, 3, len(C)), .35, p.r.random(len(C)), n=6, m=3, comba=.08, luz=.7)
    for k, l, c in ((90, .10, .45), (95, .115, .78), (70, .125, 1.)):
        R0 = p.raices(k); s = p.r.random(len(R0)); la = l * p.r.uniform(.85, 1.1, len(R0)) * (1 - .55 * suave(.13, .04, Y(R0)) * suave(0, -.05, Z(R0)) - .40 * suave(.20, .14, Y(R0)) * suave(.05, .08, np.abs(X(R0)))); C = p.crece(R0, la, meta, alto, K=36, inercia=.78, d0='meta', capa=np.clip(c + p.r.normal(0, .10, len(R0)), .2, 1.15), pega=LIBRE(.0, .05)); p.mechones(C, .0185, (0, 6), c, s, n=11, sep=.55, junta=.8, comba=.22, luz=p.r.uniform(.85, 1.1, len(R0)))
    _hilera(p, XR, -.045)
    # tupé: nace en la frente, se levanta y cruza
    R0 = p.linea(40, .072, .004); R0 = R0[R0[:, 0] < XR]; s = p.r.random(len(R0)); C = p.crece(R0, p.r.uniform(.10, .135, len(R0)), lambda P, f, n: vec(-.85, .55 - 1.0 * f, .30 - 1.5 * f) + n * (.7 - 1.2 * f), lambda P, f: .024 - .010 * suave(.55, 1, f) + 0 * X(P), K=30, inercia=.84, capa=p.r.uniform(.8, 1.1, len(R0))); p.mechones(C, .017, (3, 6), 1, s, n=13, sep=.55, junta=.75, comba=.24, luz=p.r.uniform(.95, 1.12, len(R0)))
    or_ = meta; orla(p, lambda P, f, n: vec(np.sign(X(P) - XR) * .2 * (Y(P) > .16), -.5 * (Z(P) < 0) - .15, -.7))
    R0 = p.raices(30, lambda q: q[:, 1] > .15); sueltos(p, R0, p.r.uniform(.06, .11, len(R0)), meta, lambda P, f: alto(P, f) + .007, LIBRE(.0, .05), n=9, onda=.003)


def _hilera(p, xr, z0, n=60):
    """Cierra la raya: mechones cortos que nacen justo en ella, a un lado y a otro."""
    for d in (-1, 1):
        for q in range(2):
            z = np.linspace(z0, .108, n) + p.r.normal(0, .0015, n); R = np.stack([np.full(n, xr + d * .0012 * (1 + q)), np.full(n, .27), z], -1)
            for _ in range(8): R = R - ej(0, 1, 0) * (CUERPO(R) - .001)[:, None] / np.maximum(CUERPO.n(R)[:, 1:2], .35)
            R = R[cuero(R)]; C = p.crece(R, .085 + .03 * q, lambda P, f, n: vec(d, -.1 - .5 * f, -.30 - .5 * f), lambda P, f: np.full(len(P), .007 + .004 * q), K=18, d0='meta', inercia=.6, capa=p.r.uniform(.7, 1, len(R))); p.cintas(C, .015, p.r.integers(0, 5, len(R)), .8, p.r.random(len(R)), n=8, m=2, comba=0, afina=.3, v1=1., luz=p.r.uniform(.70, .86, len(R)))


def _larga(p, largo, raya_x, onda=0., vueltas=1.5, flequillo=False, cuerpo=0., cola=1., mete=0., nk=(70, 80, 62), ancho=.021):
    """Melena que cae desde la raya, por detrás de los hombros o por delante según dónde nace."""
    def meta(P, f, n):
        l = np.where(R0[:, 0] > raya_x, 1., -1.); a = suave(.13, .235, Y(P)); ax = np.abs(X(P)); cor = suave(-.035, -.085, Z(P)) * suave(.15, .22, Y(P)); cara = suave(.02, .07, Z(P)) * suave(.115, .05, ax)
        m = vec(l * (.95 * a * (1 - .8 * cor) + .35 * cara * (1 - a) + .02), -1.0 * (1 - .75 * a) - .4 * cor, -.34 * a - .5 * cor - .55 * cara - .22 * suave(.07, .0, Y(P)) * suave(.06, .0, np.abs(Z(P))) * atras); ab = suave(.045, -.03, Y(P)); del_ = R0[:, 2] > .035
        xo = np.where(del_, l * (.082 + .030 * ca), R0[:, 0] * .95); jala = vec(-(X(P) - xo) * 9, -1.0, np.where(del_, 1.15 * suave(.115, .06, Z(P)), -1.15 * suave(-.17, -.10, Z(P))))
        return m * (1 - ab)[:, None] + jala * ab[:, None] + vec(-l * mete * suave(.75, 1., f), 0, mete * .25 * suave(.75, 1, f))
    alto = lambda P, f: .009 + (.008 + cuerpo) * suave(.10, .24, Y(P)) + (.003 + cuerpo) * suave(.0, -.08, Z(P)); pe = LIBRE(.075, .15); atras = 0.; ca = 0.
    R0 = p.raices(230, None, .003); C = p.crece(R0, .07, meta, lambda P, f: np.full(len(P), .0035), K=16, d0='meta', capa=.6); p.cintas(C, .029, p.r.integers(0, 3, len(C)), .35, p.r.random(len(C)), n=6, m=3, comba=.08, luz=.7)
    for i, (k, c) in enumerate(zip(nk, (.40, .75, 1.))):
        R0 = p.raices(k); atras = np.where(Z(R0) > .02, p.r.uniform(.2, 1.5, len(R0)), 1.0); s = p.r.random(len(R0)); dr = suave(.03, .24, Y(R0)); ca = p.r.uniform(-1, 1, len(R0)); la = (largo + .17 * dr) * p.r.uniform(.86, 1.06, len(R0)); K = 110
        C = p.crece(R0, la, meta, alto, K=K, inercia=.80, d0='meta', pega=pe, capa=np.clip(c + p.r.normal(0, .10, len(R0)), .15, 1.2), roce=.010); p.mechones(C, ancho, (0, 6), c, s, n=(15 if i == 0 else 20) if largo > .2 else 13, sep=.55, junta=.45, comba=.22, afina=.40 * cola, onda=onda * p.r.uniform(.7, 1.3, len(R0)), vueltas=vueltas * p.r.uniform(.85, 1.15, len(R0)), luz=p.r.uniform(.84, 1.1, len(R0)))
    _hilera(p, raya_x, -.060)
    if not flequillo:
        R0 = np.concatenate([p.linea(44, .092, .003), p.linea(120, .1035, .003)[np.r_[0:14, 106:120]]]); atras = p.r.uniform(.3, 1.6, len(R0)); ca = p.r.uniform(-1, 1, len(R0)); s = p.r.random(len(R0)); C = p.crece(R0, (largo + .16) * p.r.uniform(.82, 1.02, len(R0)), meta, lambda P, f: alto(P, f) + .003, K=110, inercia=.80, d0='meta', pega=pe, capa=p.r.uniform(.8, 1.1, len(R0)), roce=.012); p.mechones(C, ancho * .8, (3, 6), 1, s, abre=(-.6, .6), n=20 if largo > .2 else 13, sep=.6, junta=.4, onda=onda, vueltas=vueltas, luz=p.r.uniform(.92, 1.12, len(R0)))
    R0 = p.raices(240, lambda q: q[:, 2] > .03, orla=.007); atras = 1.; ca = 0.; C = p.crece(R0, p.r.uniform(.06, .12, len(R0)), meta, lambda P, f: np.full(len(P), .007), K=20, d0='meta', capa=p.r.uniform(.3, 1, len(R0))); p.cintas(C, .012, p.r.integers(4, 8, len(C)), .75, p.r.random(len(C)), n=6, m=2, comba=0)
    R0 = p.raices(40, lambda q: q[:, 1] > .12); atras = p.r.uniform(.3, 1.4, len(R0)); ca = p.r.uniform(-1, 1, len(R0)); sueltos(p, R0, (largo + .12) * p.r.uniform(.6, 1, len(R0)), meta, lambda P, f: alto(P, f) + .008, pe, n=16, onda=.006 + onda, vueltas=vueltas)


def larga(p): _larga(p, .46, .004)


def ondas(p): _larga(p, .42, .040, onda=.0135, vueltas=2.6, cuerpo=.008, cola=1.1, ancho=.023)


def bob(p):
    """Media melena recta a la altura de la barbilla, con flequillo; el pelo sale de la coronilla."""
    CO = ej(0, .262, -.040)
    def meta(P, f, n):
        d = P - CO; d = norma(d - n * (d * n).sum(-1, keepdims=True)); w = suave(.21, .15, Y(P))[:, None]; fr = suave(.06, .09, Z(P)) * suave(.075, .05, np.abs(X(P))); return d * (1 - w) + w * vec(X(P) * 1.2 - X(P) * 5 * suave(.06, -.03, Y(P)), -1, -.12 * (1 - fr)) + ((1 - w) * .25 * vec(0, -1, 0))
    def hasta(R): az = np.degrees(np.arctan2(np.abs(X(R)), Z(R) + .035)); return np.where(az < 36, .1475 + .004 * (az / 36)**2, np.interp(az, [36, 46, 180], [.05, -.022, -.030]))
    alto = lambda P, f: .008 + .009 * suave(.12, .23, Y(P)) + .004 * suave(.10, .0, Y(P)); pe = LIBRE(.07, .14); casquete(p, meta, 250, .06, .004, luz=.7)
    for k, c in ((95, .40), (110, .75), (95, 1.), (46, .55)):
        R = p.raices(k, None if k != 46 else lambda q: (np.abs(q[:, 0]) > .045) & (q[:, 2] < .0) & (q[:, 1] < .165)); s = p.r.random(len(R)); y1 = hasta(R) + p.r.normal(0, .0022, len(R)); C = p.crece(R, .36, meta, alto, K=90, inercia=.66, pega=pe, capa=np.clip(c + p.r.normal(0, .08, len(R)), .15, 1.15), roce=.010); q = C[..., 1] < y1[:, None]; ult = np.where(q.any(1), q.argmax(1), 90) / 90.; ult = np.maximum(ult, .02)
        for d in (-1, 0, 1): p.cintas(C, .0225, p.r.integers(0, 6, len(R)), c, np.clip(s + p.r.normal(0, .05, len(R)), 0, 1), giro=d * .35, desvio=d * .0115, junta=.15, comba=.16, afina=.10, n=13, corta=ult, v1=.86, luz=p.r.uniform(.88, 1.08, len(R)) - .06 * abs(d))
    R = p.linea(90, .097); C = p.crece(R, p.r.uniform(.02, .04, len(R)), meta, lambda P, f: np.full(len(P), .006), K=14, capa=.6); C = C[Y(C[:, -1]) > .145 - .3 * (np.abs(X(R)) > .07)]; p.cintas(C, .012, p.r.integers(4, 8, len(C)), .75, p.r.random(len(C)), n=6, m=2, comba=0)


def _recogido(p, T, alto=.0095, hasta=.012, tira=1.0):
    """Todo el pelo tensado hacia un punto T (coletas, moños, trenza). Devuelve por dónde llega cada mechón."""
    def meta(P, f, n): return norma(T - P) + vec(0, .25 * suave(.10, .20, np.linalg.norm(P - T, axis=-1)) * tira, 0) * (Z(P) > .0)[:, None]
    casquete(p, meta, 260, .07, .003)
    for k, c, w, cc in ((210, .25, .027, (0, 3)), (90, .6, .020, (0, 5)), (80, .95, .017, (3, 6))):
        R = p.raices(k, None, margen=.006); d = np.linalg.norm(R - T, axis=1); C = p.crece(R, np.clip(d * 1.22 - .004, .02, .33), meta, lambda P, f: alto * (.55 + .45 * suave(.16, .05, np.linalg.norm(P - T, axis=-1))), K=30, inercia=.66, capa=np.clip(c + p.r.normal(0, .08, len(R)), .1, 1.1))
        # las puntas se cierran en el nudo
        q = suave(.72, 1, np.linspace(0, 1, C.shape[1]))[None, :, None]; C = C * (1 - q) + (T + (C - T) * .28) * q; s = p.r.random(len(R)); p.cintas(C, w, p.r.integers(*cc, len(C)), .35 + .6 * c, s, n=12, m=3, comba=.14, v1=.62, afina=.45, luz=p.r.uniform(.85, 1.08, len(R)) * (.8 if c < .5 else 1))
    orla(p, meta, 300, (.05, .11), .0065, .013)


def _pelusa(p, n=8, largo=(.05, .10)):
    """Mechones finos que escapan junto a las sienes."""
    for l in (-1, 1):
        R = p.linea(60, .097); R = R[(X(R) * l > .062)][:n * 3:3]
        C = p.crece(R, p.r.uniform(*largo, len(R)), lambda P, f, n: vec(l * (.25 - .1 * f), -1, .15 - .3 * f), lambda P, f: np.full(len(P), .012), K=24, pega=lambda P, f: np.full(len(P), .35), capa=1.); p.cintas(C, .008, p.r.integers(4, 7, len(C)), 1, p.r.random(len(C)), n=11, m=2, comba=0, onda=.0045, vueltas=.55, giro=p.r.normal(0, .6, len(C)))


def coleta(p):
    """Coleta alta: tirante arriba y cola larga con caída."""
    T = ej(0, .250, -.098); _recogido(p, T); a = norma(ej(0, .62, -.78)); X1 = ej(1, 0, 0); Y1 = np.cross(a, X1); t = np.linspace(0, 2 * np.pi, 25)
    for i in range(4): p.cordon(T + a * (.004 + .006 * i) + (X1 * np.cos(t)[:, None] + Y1 * np.sin(t)[:, None]) * (.0165 - .001 * abs(i - 1.5)), np.full(25, .0046), 1, .3 + .12 * i, 6, .75, eje=a)
    B = T + a * .016
    for k, r0, c, w in ((26, .006, .35, .026), (38, .011, .7, .024), (46, .016, 1., .021)):
        an = p.r.uniform(0, 6.283, k); d = X1 * np.cos(an)[:, None] + Y1 * np.sin(an)[:, None]; R = B + d * r0 * p.r.uniform(.6, 1, k)[:, None]; s = p.r.random(k); ab = p.r.uniform(.5, 1.1, k)[:, None]
        C = p.crece(R, p.r.uniform(.40, .50, k), lambda P, f, n: (a * 1.2 + d * .62 * ab) * (1 - suave(.0, .20, f)) + vec(0, -1.5 * suave(.03, .22, f), -.10 * (1 - f)) - np.stack([X(P), 0 * X(P), 0 * X(P)], -1) * 5.5 * suave(.35, .9, f), lambda P, f: np.full(len(P), .02), K=60, inercia=.80, pega=lambda P, f: np.zeros(len(P)), d0=a * .8 + d * .5, capa=c, roce=.016); C[:, :, 0] += .012 * np.sin(np.linspace(0, 4.4, 61))[None]
        p.mechones(C, w, (0, 6), c, s, g0=.30, n=20, sep=.5, junta=.45, comba=.24, onda=.006, vueltas=1.3, luz=p.r.uniform(.85, 1.1, k), normales=lambda q, C=C: norma(q - C.mean(0)[np.clip((np.linspace(0, 1, q.shape[1]) * 60).astype(int), 0, 60)][None] + vec(0, .004, -.012)))
    _pelusa(p)


def trenza(p):
    """Trenza de tres cabos por la espalda."""
    T = ej(0, .052, -.122); _recogido(p, T, .011, tira=1.6); K = 150; R = T[None] + ej(0, -.004, -.006); Cc = p.crece(R, .40, lambda P, f, n: vec(0 * X(P), -1, -.35 * (1 - suave(0, .12, f))), lambda P, f: np.full(len(P), .02), K=K - 1, pega=lambda P, f: np.zeros(len(P)), d0=ej(0, -.5, -.8), capa=1, roce=.0285)[0]
    Cc = ndi.gaussian_filter1d(Cc, 5, axis=0, mode='nearest'); t = np.linspace(0, 1, K); Tt = norma(np.gradient(Cc, axis=0)); S = np.tile(ej(1, 0, 0), (K, 1)); Nn = norma(np.cross(S, Tt)); Nn = Nn * np.sign((Nn * ej(0, 0, -1)).sum(-1, keepdims=True) + 1e-9); g = (.0315 - .0130 * t) * (.72 + .28 * suave(0, .06, t)) * (1 - .35 * suave(.93, 1, t)); ph = t * 2 * np.pi * 5.6
    for i in range(3):
        a = ph + 2 * np.pi * i / 3; C = Cc + S * (np.sin(a) * g * .66)[:, None] + Nn * (np.sin(2 * a) * g * .36)[:, None]
        for j, (dx, r, lz) in enumerate(((0, .62, .92), (.20, .5, 1.02), (-.20, .5, .98))): p.cordon(C + S * (dx * g * np.cos(a))[:, None] + Nn * (.12 * g * (j > 0))[:, None], g * r, i % 3, .25 + .25 * i + .06 * j, 8, lz, achata=.80, rep=4, paso=.055, v0=.05, v1=.55, eje=ej(0, 0, 1), tramo=.30 + .55 * t)
        q = Cc[-1] - Tt[-1] * .012; an = p.r.uniform(0, 6.283, 9); R = q + (S[-1] * np.cos(an)[:, None] + Nn[-1] * np.sin(an)[:, None]) * .007; C = p.crece(R, p.r.uniform(.05, .085, 9), lambda P, f, n: vec(np.cos(an) * .22 * (1 - f), -1, -np.sin(an) * .1), lambda P, f: np.full(len(P), .02), K=16, pega=lambda P, f: np.zeros(len(P)), d0=Tt[-1], capa=1, roce=.012); p.cintas(C, .017, p.r.integers(2, 6, 9), 1, p.r.random(9), n=8, m=3, afina=.6, g0=.85)
    aro = np.linspace(0, 2 * np.pi, 21); q = Cc[-1] - Tt[-1] * .006
    for i in range(3): p.cordon(q + Tt[-1] * .0045 * (i - 1) + (S[-1] * np.cos(aro)[:, None] + Nn[-1] * np.sin(aro)[:, None]) * .0098, np.full(21, .0032), 1, .2, 6, .6, eje=Tt[-1])
    _pelusa(p, 9, (.06, .12))


def _cabos(p, Cc, Nn, g, vueltas, cola=0., frente=0.):
    """Trenza de tres cabos sobre la curva Cc, tumbada según la normal Nn; g es el grueso en cada punto."""
    K = len(Cc); t = np.linspace(0, 1, K); Tt = norma(np.gradient(Cc, axis=0)); S = norma(np.cross(Nn, Tt)); Nn = np.cross(Tt, S); ph = 2 * np.pi * vueltas * t
    for i in range(3):
        a = ph + 2 * np.pi * i / 3; C = Cc + S * (np.sin(a) * g * .66)[:, None] + Nn * (np.sin(2 * a) * g * .36)[:, None]
        for j, (dx, r, lz) in enumerate(((0, .62, .94), (.20, .5, 1.04), (-.20, .5, 1.0))): p.cordon(C + S * (dx * g * np.cos(a))[:, None] + Nn * (.12 * g * (j > 0))[:, None], g * r, i % 3, .25 + .25 * i + .06 * j, 6, lz, achata=.80, rep=4, paso=.055, v0=.05, v1=.55, eje=Nn, tramo=.30 + .4 * t)
    if cola: an = p.r.uniform(0, 6.283, 10); R = Cc[-1] + (S[-1] * np.cos(an)[:, None] + Nn[-1] * np.sin(an)[:, None]) * g[-1] * .5; C = p.crece(R, p.r.uniform(.6, 1, 10) * cola, lambda P, f, n: vec(np.cos(an) * .22 * (1 - f), -1, 0 * an + frente), lambda P, f: np.full(len(P), .03), K=16, pega=lambda P, f: np.zeros(len(P)), d0=ej(0, -1, 0), capa=1); p.cintas(C, .012, p.r.integers(0, 6, 10), .9, p.r.random(10), n=8, m=2, comba=0, afina=.6, g0=.35)


def elfica(p):
    """Larga y hacia atrás, con las orejas al aire: dos trenzas salen de las sienes y se unen detrás en una; dos mechones caen por delante de la oreja."""
    def meta(P, f, n):
        ax = np.abs(X(P)); atras = suave(-.055, -.100, Z(P)); lado = suave(.050, .088, ax) * (1 - atras); m = vec(np.sign(X(P)) * .06 * (1 - atras) - X(P) * 1.2 * atras, .30 * suave(.05, .10, Z(P)) * (1 - lado) + .45 * lado * suave(.155, .13, Y(P)) - 1.5 * atras, -1.0 + .75 * atras); nu = (suave(.130, .095, Y(P)) * suave(-.010, -.034, Z(P)))[:, None]; m = m * (1 - nu) + vec(-X(P) * 1.5, -1, -.42) * nu
        ab = suave(.075, -.02, Y(P)) * suave(-.02, -.05, Z(P)); jala = vec(-(X(P) - xo) * 8, -1.0, -1.1 * suave(-.185, -.115, Z(P))); return m * (1 - ab)[:, None] + jala * ab[:, None]
    xo = 0.; alto = lambda P, f: (.0075 + .0075 * suave(.17, .24, Y(P)) + .004 * suave(-.03, -.09, Z(P))) * (1 - .55 * suave(.055, .085, Z(P)) * suave(.225, .195, Y(P))); pe = LIBRE(.065, .13)
    casquete(p, meta, 270, .07, .003)
    for i, (k, c) in enumerate(((66, .40), (72, .75), (62, 1.))):
        R0 = p.raices(k, None, margen=.003); xo = R0[:, 0] * .85 + p.r.normal(0, .010, len(R0)); s = p.r.random(len(R0)); d = np.linalg.norm(R0 - ej(0, .16, -.115), axis=1); la = (.40 + d * 1.0) * p.r.uniform(.86, 1.04, len(R0)); C = p.crece(R0, la, meta, alto, K=100, inercia=.74, d0='meta', pega=pe, capa=np.clip(c + p.r.normal(0, .09, len(R0)), .15, 1.15), roce=.010)
        p.mechones(C, .024, (0, 6), c, s, n=14 if i == 0 else 18, sep=.5, junta=.45, comba=.20, afina=.42, onda=.0035 * p.r.uniform(.4, 1.3, len(R0)), vueltas=1.2, luz=p.r.uniform(.86, 1.1, len(R0)))
    # nacimiento de la frente, bien tirante
    R0 = np.concatenate([p.linea(70, .0955, .002), p.linea(70, .0955, .005)]); xo = R0[:, 0] * .7; C = p.crece(R0, p.r.uniform(.16, .30, len(R0)), meta, lambda P, f: alto(P, f) * .9 + .001, K=50, inercia=.72, d0='meta', pega=pe, capa=p.r.uniform(.7, 1.1, len(R0))); p.cintas(C, .0145, p.r.integers(0, 6, len(R0)), .9, p.r.random(len(R0)), n=14, m=3, comba=.14, afina=.5, luz=p.r.uniform(.9, 1.1, len(R0)))
    xo = 0.; or_ = lambda q: ~((np.abs(q[:, 0]) > .080) & (q[:, 1] < .140) & (q[:, 2] > -.045) & (q[:, 2] < .030)); orla(p, meta, 300, (.04, .09), .0055, .012, or_)
    R0 = p.raices(150, lambda q: ~or_(q) | ((np.abs(q[:, 0]) > .07) & (q[:, 2] > .02) & (q[:, 1] < .165)), orla=.016); xo = 0.; C = p.crece(R0, p.r.uniform(.06, .10, len(R0)), lambda P, f, n: vec(0 * X(P), .75 * suave(.158, .125, Y(P)), -1), lambda P, f: np.full(len(P), .006), K=18, d0='meta', inercia=.6, capa=p.r.uniform(.4, 1, len(R0))); p.cintas(C, .0135, p.r.integers(2, 7, len(C)), .85, p.r.random(len(C)), n=7, m=2, comba=0)
    # trenzas de las sienes, pegadas al cráneo, y la de la espalda
    U = ej(0, .118, -.128)
    for l in (-1, 1):
        ini = p.n; G = np.array([[l * .090, .143, .008], [l * .096, .1405, -.022], [l * .086, .137, -.060], [l * .058, .130, -.095], [l * .024, .123, -.120], [l * .004, .114, -.130]]); q = np.linspace(0, 5, 60); C = ndi.gaussian_filter1d(np.stack([np.interp(q, range(6), G[:, k]) for k in range(3)], -1), 4, axis=0, mode='nearest')
        for _ in range(6): C = C + LISO.n(C) * (.0075 + .0105 * suave(0, .30, np.linspace(0, 1, len(C))) - LISO(C))[:, None] * .7
        C = ndi.gaussian_filter1d(C, 2, axis=0, mode='nearest'); t = np.linspace(0, 1, 60); _cabos(p, C, LISO.n(C), .0128 * (.22 + .78 * suave(0, .30, t)) * (1 - .15 * suave(.85, 1, t)), 3.6); p.firme.append((ini, p.n))
    K = 96; R = U[None] + ej(0, 0, -.004); C = p.crece(R, .34, lambda P, f, n: vec(0 * X(P), -1, -.45 * (1 - suave(0, .15, f))), lambda P, f: np.full(len(P), .03), K=K - 1, pega=lambda P, f: np.zeros(len(P)), d0=ej(0, -.7, -.6), capa=1, roce=.036)[0]; C = ndi.gaussian_filter1d(C, 4, axis=0, mode='nearest'); t = np.linspace(0, 1, K)
    _cabos(p, C, np.tile(ej(0, .1, -1), (K, 1)), (.0225 - .0095 * t) * (.70 + .30 * suave(0, .07, t)) * (1 - .4 * suave(.93, 1, t)), 5.2, .07); q = C[-1]; an = np.linspace(0, 2 * np.pi, 17)
    for i in range(2): p.cordon(q + ej(0, .004 * i, 0) + np.stack([np.cos(an), 0 * an, np.sin(an)], -1) * .0082, np.full(17, .0030), 1, .2, 6, .6, eje=ej(0, 1, 0))
    # mechones por delante de la oreja, hasta el pecho
    for l in (-1, 1):
        n_ = 15; u = np.linspace(0, 1, n_); R0 = p.linea(200, .0955, .003); R0 = R0[(X(R0) * l > .050) & (X(R0) * l < .080)]; R0 = R0[np.linspace(0, len(R0) - 1, n_).astype(int)] + p.r.normal(0, .001, (n_, 3)); s = p.r.random(n_); zf = p.r.uniform(.052, .072, n_); xf = l * p.r.uniform(.083, .098, n_)
        def cae(P, f, n):
            w = suave(0, .10, f); return vec(l * .75 * (1 - w) + (xf - X(P)) * 9 * w, .55 * (1 - suave(0, .05, f)) - suave(.01, .09, f), -.30 * (1 - w) + (zf - Z(P)) * 9 * w * suave(-.10, .05, Y(P)) + .08 * suave(.05, -.05, Y(P)) * suave(.13, .08, Z(P))) + n * (.55 * (1 - w))
        C = p.crece(R0, p.r.uniform(.34, .43, n_), cae, lambda P, f: np.full(len(P), .016), K=100, inercia=.78, d0='meta', pega=lambda P, f: np.full(len(P), .25 * (1 - suave(.05, .2, f))), capa=p.r.uniform(.5, 1.1, n_), roce=.008); p.mechones(C, .0135, (0, 6), .95, s, n=20, sep=.5, junta=.5, comba=.22, afina=.5, onda=.004, vueltas=1.1, luz=p.r.uniform(.92, 1.1, n_))


def cuero_orco(P, baja=0.0):
    """Nacimiento del pelo del orco: pico en la frente, entradas hondas y patilla (la misma línea que pinta crear_piel_orco.py)."""
    x, y, z = np.abs(P[..., 0]) * 1e3, (P[..., 1] + baja) * 1e3, P[..., 2] * 1e3
    yf = np.interp(x, [0, 10, 25, 45, 58, 66, 74], [200, 202, 207, 209, 204, 192, 165]); zl = np.interp(y, [80, 84, 103, 135, 150, 166, 185, 203, 211], [18, 21, 30, 33, 45, 56, 52, 50, 60])
    return ((z > 40) & (y > yf)) | ((y > 143) & (z < zl)) | ((y > 90) & (y <= 143) & (z < zl) & (z > 11) & (x > 60)) | ((z < -30) & (y > 38))


def orco(p):
    """De guerrero orco: todo hacia atrás, medio recogido en una anilla de la que baja una trenza gruesa; melena suelta por detrás, una trenza por delante de cada hombro y otra fina a cada lado."""
    _medio_recogido(p, cuero_orco)


def cresta(p):
    """Cresta de guerrero: lados rapados y una franja de pelo tieso de la frente a la nuca, más alta en la coronilla y vencida hacia atrás."""
    r = p.r; MED = .023          # los lados los pinta la sombra de pelo de la piel
    perfil = lambda P: (.030 + .050 * suave(.105, .035, Z(P)) - .034 * suave(-.055, -.115, Z(P))) * suave(.045, .10, Y(P)); atras = lambda P: .30 + .55 * suave(.09, -.02, Z(P)); cero = lambda P, f: np.zeros(len(P)); libre = lambda P, f: np.full(len(P), .02)
    sube = lambda P, f, n: n * ej(.25, 1, 1) + vec(-X(P) * 7, .35 * suave(.10, .17, Y(P)), -atras(P) * (.35 + 1.3 * f)); den = lambda q: np.abs(X(q)) < MED
    for k, l, w, luz in ((150, .80, .0145, .62), (170, .92, .0125, .85), (150, 1.05, .0105, 1.05)):
        R = p.raices(k, den); C = p.crece(R, np.maximum(.012, perfil(R)) * l * r.uniform(.82, 1.14, len(R)), sube, libre, K=14, pega=cero, inercia=.8, capa=1); C = C - LISO.n(R)[:, None] * .028 * (1 - suave(0, .45, np.linspace(0, 1, C.shape[1])))[None, :, None]; lado = np.sign(X(R) + 1e-6)[:, None, None] * ej(1, 0, 0) * np.ones(C.shape)
        p.cintas(C, w, r.integers(2, 7, len(C)), .55 + .4 * luz, r.random(len(C)), n=8, m=3, giro=r.normal(0, .5, len(C)), comba=.15, luz=luz, v0=.02, afina=.55, normales=lambda P, L=lado: norma(L[:, :1] + ej(0, .35, 0)) * np.ones(P.shape))


def cuero_halcon(P, baja=0.0):
    """Frente despejada con un pico suave, entradas marcadas y patilla hasta media oreja."""
    x, y, z = np.abs(P[..., 0]) * 1e3, (P[..., 1] + baja) * 1e3, P[..., 2] * 1e3
    yf = np.interp(x, [0, 10, 25, 45, 58, 66, 74], [179, 181, 187, 191, 185, 173, 152]); zl = np.interp(y, [80, 96, 108, 128, 143, 157, 172, 187, 196], [20, 22, 32, 36, 43, 54, 58, 60, 66])
    return ((z > 46) & (y > yf)) | ((y > 138) & (z < zl)) | ((y > 100) & (y <= 138) & (z < zl) & (z > 14) & (x > 60)) | ((z < -30) & (y > 38))


def halcon(p):
    """De explorador del norte: hacia atrás, con una trenza pegada desde cada sien hasta el broche de la nuca; de él baja la trenza gruesa, y la melena, más larga que la del orco, lleva trenzas finas con cuentas."""
    _medio_recogido(p, cuero_halcon, True)


def _medio_recogido(p, linea, humano=False):
    p.cuero = linea; T = ej(0, .158, -.119) if humano else ej(0, .169, -.117); arriba = lambda q: q[:, 1] > .150 + .012 * suave(-.02, -.10, q[:, 2])
    def meta(P, f, n):
        d = np.linalg.norm(P - T, axis=-1); return norma(T - P) + vec(-X(P) * 2.5 * suave(.03, .09, Z(P)), .55 * suave(.12, .20, d), -.30 * suave(.10, .2, d))
    casquete(p, meta, 250, .07, .004, arriba, margen=.014 if humano else .004)
    alto = lambda P, f: .006 + .009 * suave(.185, .245, Y(P)) + .004 * suave(.05, -.03, Z(P)) * suave(.14, .18, Y(P))
    if humano: alto = lambda P, f: (.0050 + .0085 * suave(.195, .245, Y(P)) + .004 * suave(.05, -.03, Z(P)) * suave(.14, .18, Y(P))) * (.45 + .55 * suave(0, .28, f))
    for k, c, w, cc in ((170, .30, .026, (0, 3)), (110, .65, .020, (0, 5)), (100, 1., .016, (3, 6))):
        R = p.raices(k, arriba, margen=.009 if humano else .004); d = np.linalg.norm(R - T, axis=1); C = p.crece(R, np.clip(d * 1.24 - .004, .02, .36), meta, lambda P, f: alto(P, f) * (.45 + .55 * suave(.02, .07, np.linalg.norm(P - T, axis=-1))), K=34, inercia=.70, d0='meta', capa=np.clip(c + p.r.normal(0, .10, len(R)), .1, 1.15))
        q = suave(.74, 1, np.linspace(0, 1, C.shape[1]))[None, :, None]; C = C * (1 - q) + (T + (C - T) * .26) * q; s = p.r.random(len(R)); p.cintas(C, w, p.r.integers(*cc, len(C)), .35 + .6 * c, s, n=14, m=3, comba=.18, v1=.62, afina=.45, luz=p.r.uniform(.80, 1.10, len(R)) * (.8 if c < .5 else 1))
    R = np.concatenate([p.linea(80, .0955, .001), p.linea(80, .0955, .005)]); C = p.crece(R, p.r.uniform(.10, .24, len(R)), meta, lambda P, f: alto(P, f) + .001, K=36, inercia=.75, d0='meta', capa=p.r.uniform(.6, 1.15, len(R))); p.cintas(C, .0125, p.r.integers(*((4, 8) if humano else (0, 7)), len(R)), .9, p.r.random(len(R)), n=12, m=3, comba=.16, afina=.5, luz=p.r.uniform(.9, 1.1, len(R)))
    if humano:                                     # borde de la frente y las sienes: cabello a cabello, sin puntas cuadradas
        for o, w in ((.004, .0065), (.008, .008), (.013, .010)):
            R = p.raices(330, lambda q: arriba(q) & (q[:, 2] > .0), orla=o); C = p.crece(R, p.r.uniform(.05, .11, len(R)), meta, lambda P, f: alto(P, f) * .85, K=22, inercia=.7, d0='meta', capa=p.r.uniform(.3, 1.1, len(R))); p.cintas(C, w, p.r.integers(5, 8, len(R)), .85, p.r.random(len(R)), n=9, m=2, comba=0, giro=p.r.normal(0, .15, len(R)), afina=.5, luz=p.r.uniform(.85, 1.08, len(R)))
    orla(p, meta, 300, (.03, .08), .0055, .011, lambda q: (q[:, 1] > .145) & (q[:, 2] > -.02))
    R = p.raices(230 if humano else 110, lambda q: (np.abs(q[:, 0]) > .06) & (q[:, 2] > .008) & (q[:, 1] < .165)); C = p.crece(R, p.r.uniform(.014, .028, len(R)), lambda P, f, n: vec(0 * X(P), -1, -.42 - .5 * humano), lambda P, f: np.full(len(P), .0045), K=12, d0='meta', inercia=.6, capa=p.r.uniform(.4, 1, len(R))); p.cintas(C, .0058 if humano else .0085, p.r.integers(*((5, 8) if humano else (3, 7)), len(C)), .8, p.r.random(len(C)), n=5, m=2, comba=0, luz=.95)          # patilla
    # melena suelta: nace bajo el recogido, detrás de la oreja, y cae recta con algo de vuelo
    baja = lambda q: (q[:, 1] < .158) & (q[:, 2] < -.028); xo = 0.
    def cae(P, f, n): return vec((xo - X(P)) * 5 * suave(.09, .02, Y(P)) + X(P) * 1.0 * suave(.08, .13, Y(P)), -1., -.34 * suave(.10, .03, Y(P)) * suave(-.17, -.12, Z(P)) - .10)
    casquete(p, cae, 150, .08, .003, baja)
    for k, c in ((60, .40), (70, .75), (66, 1.)):
        if humano: k = int(k * 1.25)
        R = p.raices(k, baja); ax = np.arctan2(np.abs(X(R)), -Z(R)); xo = np.sign(X(R)) * np.interp(np.abs(X(R)), [0, .05, .09], [.0, .068, .118]) + p.r.normal(0, .008, len(R)); s = p.r.random(len(R)); fin = np.where(p.r.random(len(R)) < .5, -.130, -.092) + p.r.normal(0, .022, len(R)) + .02 * suave(.6, 1.3, ax) - .028 * humano
        C = p.crece(R, (Y(R) - fin) * 1.05, cae, lambda P, f: np.full(len(P), .012), K=70, inercia=.80, d0='meta', pega=LIBRE(.10, .15), capa=np.clip(c + p.r.normal(0, .1, len(R)), .15, 1.2), roce=.012); p.mechones(C, .0215, (0, 6), c, s, n=17, sep=.55, junta=.95, comba=.24, afina=.70, onda=.0065 * p.r.uniform(.4, 1.5, len(R)), vueltas=1.5, luz=p.r.uniform(.82, 1.1, len(R)))
    t, t2, t3 = np.linspace(0, 1, 80), np.linspace(0, 1, 58), np.linspace(0, 1, 44)

    def curva(G, hueco, m=80):
        G = np.array(G, float); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))]; C = ndi.gaussian_filter1d(np.stack([np.interp(np.linspace(0, u[-1], m), u, G[:, k]) for k in range(3)], -1), 5, axis=0, mode='nearest')
        for _ in range(8): C = C + p.c.n(C) * np.clip(hueco - p.c(C), 0, .02)[:, None] * suave(0, .1, np.linspace(0, 1, m))[:, None]; C = ndi.gaussian_filter1d(C, 2, axis=0, mode='nearest')
        return C

    def firme(f): a = p.n; f(); p.firme.append((a, p.n))

    # trenza de la espalda, de anilla a anilla, y su cola
    C = curva([T + (ej(0, -.014, -.008) if humano else ej(0, .001, -.012)), (0, .150 - .018 * humano, -.136), (0, .110, -.147), (0, .050, -.155), (0, -.004 + .030 * humano, -.162)], .029 if humano else .034); firme(lambda: _cabos(p, C, np.tile(ej(0, .1, -1), (80, 1)), (.0172 - .0040 * t) * (.70 + .30 * suave(0, .08, t)) * (1 - .30 * suave(.94, 1, t)), 3.6, .125)); p.anilla(T + ej(0, .001, -.008), norma(ej(0, -.42, -.9)), .0190, .019, .8, True) if not humano else p.medalla(T + ej(0, .001, -.0195), ej(0, .16, -1), .0225, .0190); p.anilla(C[-1], C[-1] - C[-6], .0138, .022)
    for l in (-1, 1):
        C1 = curva([(l * .074, .112, -.046), (l * .086, .092, -.041), (l * .093, .055, -.026), (l * .096, .0, .004), (l * .094, -.050, .040)], .017, 58); firme(lambda: _cabos(p, C1, norma(np.tile(ej(l, 0, .35), (58, 1))), .0112 * (.55 + .45 * suave(0, .15, t2)) * (1 - .22 * suave(.6, 1, t2)) * (1 - .3 * suave(.93, 1, t2)), 4.2, .085, .25)); p.anilla(C1[-1], C1[-1] - C1[-6], .0100, .017)
        C2 = curva([(l * .074, .132, -.080), (l * .084, .100, -.090), (l * .089, .060, -.102), (l * .091, .016, -.115)], .030, 44); firme(lambda: _cabos(p, C2, norma(np.tile(ej(l, 0, -.5), (44, 1))), .0070 * (.6 + .4 * suave(0, .15, t3)) * (1 - .3 * suave(.93, 1, t3)), 3.6, .035)); p.anilla(C2[-1], C2[-1] - C2[-6], .0064, .011)
        if humano:
            p.anilla(C2[17], C2[19] - C2[15], .0072, .009); C3 = curva([(l * .040, .128, -.118), (l * .046, .095, -.130), (l * .050, .040, -.142), (l * .054, -.030, -.150)], .034, 44); firme(lambda: _cabos(p, C3, np.tile(ej(l * .3, .1, -1), (44, 1)), .0074 * (.6 + .4 * suave(0, .15, t3)) * (1 - .3 * suave(.93, 1, t3)), 4.6, .05)); p.anilla(C3[-1], C3[-1] - C3[-6], .0064, .010)
            # trenza de la sien al broche, pegada al cráneo
            G = np.array([[l * .084, .166, .034], [l * .094, .160, .006], [l * .094, .157, -.026], [l * .084, .156, -.062], [l * .054, .157, -.098], [l * .016, .158, -.122]]); q = np.linspace(0, 5, 64); Q = ndi.gaussian_filter1d(np.stack([np.interp(q, range(6), G[:, k]) for k in range(3)], -1), 4, axis=0, mode='nearest'); u = np.linspace(0, 1, 64)
            for _ in range(6): Q = Q + LISO.n(Q) * (.0040 + .0085 * suave(.05, .45, u) + .006 * suave(.6, .9, u) - LISO(Q))[:, None] * .7
            Q = ndi.gaussian_filter1d(Q, 2, axis=0, mode='nearest'); firme(lambda: _cabos(p, Q, LISO.n(Q), .0104 * (.20 + .80 * suave(0, .30, u)) * (1 - .25 * suave(.85, 1, u)), 4.4))
            # dos cabellos sueltos sobre la frente
            R = p.linea(120, .0955, .002); R = R[(X(R) * l > .036) & (X(R) * l < .052)][:3]; C = p.crece(R, p.r.uniform(.055, .085, len(R)), lambda P, f, n: vec(l * (.75 - .9 * f), .9 - 2.6 * suave(0, .35, f), .9 * (1 - suave(0, .4, f))), lambda P, f: np.full(len(P), .008), K=26, d0='meta', inercia=.7, capa=1.); p.cintas(C, .0032, p.r.integers(0, 7, len(R)), .9, p.r.random(len(R)), n=14, m=2, comba=0, afina=.8)


def mono(p):
    """Moño alto enroscado."""
    T = ej(0, .262, -.078); _recogido(p, T, .009); a = norma(ej(0, .80, -.60)); X1 = ej(1, 0, 0); Y1 = np.cross(a, X1); O = T + a * .029; r = p.r
    for i in range(13):
        t = np.linspace(0, 2 * np.pi * r.uniform(.85, 1.25), 34); la = np.interp(i, [0, 12], [-.75, 1.05]) + r.normal(0, .06); ra = .042 * np.cos(la) + .003; f0 = r.uniform(0, 6.28); de = r.uniform(-.25, .25); al = np.sin(la) * .033 + de * .02 * np.sin(t + f0)
        C = O + (X1 * np.cos(t + f0)[:, None] + Y1 * np.sin(t + f0)[:, None]) * (ra * (1 + .06 * np.sin(2 * t + i)))[:, None] + a * al[:, None]; p.cordon(C, .0122 * (.55 + .45 * np.sin(np.linspace(.12, np.pi - .12, 34))), int(r.integers(0, 3)), r.random(), 8, r.uniform(.85, 1.1), achata=.85, rep=4, paso=.06, v0=.05, v1=.55, eje=a)
    p.cordon(O - a * .012 + a * np.linspace(0, .049, 8)[:, None], np.r_[.022, .032, .036, .036, .034, .028, .018, .005], 0, .5, 12, .55, rep=8, eje=X1); t = np.linspace(0, 2 * np.pi, 25)
    for i in range(2): p.cordon(T + a * (.001 + .006 * i) + (X1 * np.cos(t)[:, None] + Y1 * np.sin(t)[:, None]) * .022, np.full(25, .005), 1, .3, 6, .6, eje=a)
    k = 22; an = r.uniform(0, 6.283, k); d = X1 * np.cos(an)[:, None] + Y1 * np.sin(an)[:, None]; C = p.crece(O + d * .030, r.uniform(.03, .055, k), lambda P, f, n: d * .8 + a * (.5 - 1.0 * f) + np.cross(a, d) * .7, lambda P, f: np.full(len(P), .02), K=14, pega=lambda P, f: np.zeros(len(P)), d0=np.cross(a, d) + a * .3, capa=1); p.cintas(C, .011, r.integers(5, 8, k), 1, r.random(k), n=8, m=2, afina=.6); _pelusa(p, 8, (.05, .11))


def _rizado(p, vol, largo, nk, rizo=.0075, vueltas=3.2, cae=.0, ancho=.017, bola=False):
    al = lambda P, f: vol * (.55 + .45 * suave(.08, .20, Y(P))) * (.35 + .65 * f) * (1 - .35 * suave(.05, .11, Z(P)))
    def meta(P, f, n): return n * (1.5 - (1.0 + cae) * f) + vec(X(P) * 2, .25 * suave(.16, .24, Y(P)) - cae * f, -.25 * suave(.05, .10, Z(P))) + gi
    gi = 0.; casquete(p, lambda P, f, n: norma(P - CEN), 240, .03, .006, luz=.55)
    for k, c, l in nk:
        R = p.raices(k, None, .001); gi = p.r.normal(0, .55, (len(R), 3)); s = p.r.random(len(R)); pe = suave(.05, .12, Y(R)) * .35 + .65; C = p.crece(R, largo * l * p.r.uniform(.75, 1.2, len(R)) * pe, meta, lambda P, f, l=l: al(P, f) * l, K=22, inercia=.75, pega=lambda P, f: np.full(len(P), .30), capa=np.clip(c + p.r.normal(0, .12, len(R)), .2, 1.2))
        if bola: q = CUERPO(C); lim = al(C.reshape(-1, 3), 1.).reshape(q.shape) * l * p.r.uniform(.86, 1.0, len(R))[:, None]; C = C - CUERPO.n(C) * np.clip(q - lim, 0, None)[..., None]
        for d in (0., .5): p.cintas(C, ancho * p.r.uniform(.8, 1.2, len(R)), p.r.integers(0, 4, len(R)), c, (s + d) % 1, n=12, m=3, comba=.15, rizo=rizo * p.r.uniform(.7, 1.3, len(R)), vueltas=vueltas * p.r.uniform(.8, 1.2, len(R)), afina=.3, giro=p.r.normal(0, .5, len(R)), cols=4, luz=p.r.uniform(.8, 1.12, len(R)))
    if bola:
        O = np.concatenate([p.crece(p.raices(k, None, .001), .06, lambda P, f, n: n, lambda P, f: np.full(len(P), .05), K=6, pega=lambda P, f: 0 * X(P))[:, -1] for k in (520, 520)]); q = CUERPO(O); O = O - CUERPO.n(O) * (q - al(O, 1.) * p.r.uniform(.80, 1.10, len(O)))[:, None]; O = O[CUERPO(O) > .012]
        n = norma(O - CEN); t = norma(np.cross(n, p.r.normal(size=O.shape))); b2 = np.cross(n, t); an = np.linspace(0, 4.4, 9)[None, :, None]; ra = p.r.uniform(.0065, .0105, len(O))[:, None, None]; C = O[:, None] + (t[:, None] * np.cos(an) + b2[:, None] * np.sin(an)) * ra * (1 - .35 * an / 4.4) + n[:, None] * (np.sin(an * .7) * .006); p.cintas(C, .0135, p.r.integers(0, 3, len(O)), p.r.uniform(.8, 1.05, len(O)), p.r.random(len(O)), n=7, m=2, comba=0, giro=p.r.normal(0, .5, len(O)), cols=4, v0=.12, v1=.50, luz=p.r.uniform(.75, 1.1, len(O)), normales=lambda P: norma(P - CEN))
    R = p.linea(70, .097); gi = 0; C = p.crece(R, p.r.uniform(.018, .030, len(R)), lambda P, f, n: n * .5 + vec(X(P) * 3, .8, -.4), lambda P, f: np.full(len(P), .010), K=12, capa=1.); p.cintas(C, .014, p.r.integers(0, 4, len(R)), .8, p.r.random(len(R)), n=9, m=2, rizo=.0035, vueltas=2., cols=4)


def rizos(p): _rizado(p, .040, .075, ((150, .5, .75), (165, .8, 1.), (110, 1., 1.2)), .0030, 1.6, 1.0, .024)


def afro(p): _rizado(p, .060, .074, ((190, .45, .7), (210, .75, .95), (190, 1., 1.15)), .0040, 2.0, .05, .019, True)


ESTILOS = {'corto': corto, 'revuelto': revuelto, 'raya': raya, 'larga': larga, 'ondas': ondas, 'bob': bob, 'coleta': coleta, 'trenza': trenza, 'mono': mono, 'elfica': elfica, 'orco': orco, 'halcon': halcon, 'cresta': cresta, 'rizos': rizos, 'afro': afro}
LARGO = {'corto': 0.075, 'cresta': 0.08, 'revuelto': 0.12, 'raya': 0.17, 'bob': 0.34, 'coleta': 0.6, 'trenza': 0.55, 'mono': 0.55, 'elfica': 0.60, 'orco': 0.42, 'halcon': 0.45, 'rizos': 0.11, 'afro': 0.1, 'larga': 0.62, 'ondas': 0.58}      # hasta dónde llega el degradado de raíz a punta
RIZADOS = ('rizos', 'afro'); TAPAN = ('larga', 'ondas', 'bob')          # éstos cubren las orejas: el estudio las pliega


def formas(P, sep=.00275, res=.115):
    """Las dos formas apretadas: mismo pelo, menos separado del cráneo."""
    P = P.copy(); o, n, y, z = CUERPO(P), CUERPO.n(P), P[:, 1], P[:, 2]; yc = .170 - .011 * suave(.05, -.09, z)
    k = np.exp(-(np.clip(np.abs(y - yc) - .020, 0, None) / .014)**2) * suave(.055, .10, y); ap = np.where(o > sep, sep + (o - sep) * res, o); co = P + n * ((ap - o) * k)[:, None]
    k2 = suave(.05, .09, y); q = P.copy()
    for _ in range(3): d = CUERPO(q); q = q + CUERPO.n(q) * ((np.minimum(d, .0020 + o * .10) - d) * k2)[:, None]
    return co, q


# ---------------------------------------------------------------------------- escritura (posiciones y formas en 16 bits)
def escribir(nombre, sal):
    A, B = Peinado(LISO if nombre in TAPAN + ('elfica', 'orco', 'halcon') else CUERPO, 11), Peinado(ARMADO, 11); A.ref = B.ref = LARGO[nombre]; ESTILOS[nombre](A); ESTILOS[nombre](B); P, Q = np.concatenate(A.P), np.concatenate(B.P); assert P.shape == Q.shape; F, U, O, G, N = (np.concatenate(getattr(A, k)) for k in 'FUOGN'); co, ca = formas(P, *((.0014, .03) if nombre in ('elfica', 'orco', 'halcon') else ()))
    if nombre == 'elfica': co = co - LISO.n(co) * ((LISO(co) - .0002) * suave(.05, .075, co[:, 2]) * suave(.066, .050, np.abs(co[:, 0])) * suave(.210, .195, co[:, 1]))[:, None]          # tirante en la frente, bajo la corona
    for a_, b_ in A.firme: co[a_:b_] = P[a_:b_]          # las trenzas van por debajo del aro: no se aplastan
    E = .5; q16 = lambda v: np.clip(np.round(v / E * 32767), -32767, 32767).astype('<i2'); q8 = lambda v: np.clip(np.round(v * 127), -127, 127).astype('i1'); b, bv, ac = bytearray(), [], []; cero = ej(0, 0, 0); des = lambda v: np.c_[v, np.zeros(len(v), v.dtype)]; mez = {}

    def dato(x, tipo, comp, norm=False, dest=34962, lim=False, paso=None):
        while len(b) % 4: b.append(0)
        v = {'buffer': 0, 'byteOffset': len(b), 'byteLength': x.nbytes, 'target': dest}
        if paso: v['byteStride'] = paso
        bv.append(v); b.extend(x.tobytes()); a = {'bufferView': len(bv) - 1, 'componentType': comp, 'count': len(x), 'type': tipo}
        if norm: a['normalized'] = True
        if lim: a['min'], a['max'] = x[:, :3].min(0).tolist(), x[:, :3].max(0).tolist()
        ac.append(a); return len(ac) - 1
    at = {'POSITION': dato(des(q16(P)), 'VEC3', 5122, True, lim=True, paso=8), 'NORMAL': dato(des(q8(N)), 'VEC3', 5120, True, paso=4), 'TEXCOORD_0': dato(np.round(np.clip(U, 0, 1) * 65535).astype('<u2'), 'VEC2', 5123, True), '_FIBRA': dato(des(q8(G)), 'VEC3', 5120, True, paso=4), '_CAPA': dato(np.c_[np.round(np.clip(O / 1.25, 0, 1) * 255), np.zeros((len(O), 2))].astype('u1'), 'VEC4', 5121, True, paso=4)}
    fo = [('corona', co), ('casco', ca)] + ([('armado', Q)] if np.abs(Q - P).max() > .002 else []); tg = [{'POSITION': dato(des(q16(V - P)), 'VEC3', 5122, True, lim=True, paso=8)} for _, V in fo]; idx = dato(F.astype('<u4' if len(P) > 65535 else '<u2').ravel(), 'SCALAR', 5125 if len(P) > 65535 else 5123, dest=34963)
    while len(b) % 4: b.append(0)
    j = {'asset': {'version': '2.0', 'generator': 'crear_peinados.py'}, 'extensionsUsed': ['KHR_mesh_quantization'], 'extensionsRequired': ['KHR_mesh_quantization'], 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'name': 'Peinado_' + nombre, 'mesh': 0, 'scale': [E, E, E], 'extras': {'textura': 'rizos' if nombre in RIZADOS else 'mechones', 'tapa_orejas': nombre in TAPAN, 'tramo': 1}}],
         'meshes': [{'name': 'Peinado_' + nombre, 'primitives': [{'attributes': at, 'indices': idx, 'targets': tg}], 'weights': [0] * len(tg), 'extras': {'targetNames': [k for k, _ in fo]}}], 'accessors': ac, 'bufferViews': bv, 'buffers': [{'byteLength': len(b)}]}
    if A.anillas:
        X, Y_ = (np.concatenate([q[0] for q in k.anillas]) for k in (A, B)); I_, n_ = [], 0; Cc = np.concatenate([np.where(q[3], q[2] + LISO.n(q[2]) * -.03, q[0]) for q in A.anillas])          # bajo un casco, la de arriba se esconde
        for q in A.anillas: I_.append(q[1] + n_); n_ += len(q[0])
        I_ = np.concatenate(I_); nn = np.zeros_like(X); f = np.cross(X[I_[:, 1]] - X[I_[:, 0]], X[I_[:, 2]] - X[I_[:, 0]])
        for c in range(3): np.add.at(nn, I_[:, c], f)
        t = [('corona', X), ('casco', Cc), ('armado', Y_)]; j['meshes'].append({'name': 'Anillas_' + nombre, 'primitives': [{'attributes': {'POSITION': dato(des(q16(X)), 'VEC3', 5122, True, lim=True, paso=8), 'NORMAL': dato(des(q8(norma(nn))), 'VEC3', 5120, True, paso=4)}, 'indices': dato(I_.astype('<u2').ravel(), 'SCALAR', 5123, dest=34963), 'targets': [{'POSITION': dato(des(q16(V - X)), 'VEC3', 5122, True, lim=True, paso=8)} for _, V in t]}], 'weights': [0] * 3, 'extras': {'targetNames': [k for k, _ in t]}})
        j['nodes'].append({'name': 'Anillas_' + nombre, 'mesh': 1, 'scale': [E, E, E]}); j['scenes'][0]['nodes'].append(1)
        while len(b) % 4: b.append(0)
        j['buffers'][0]['byteLength'] = len(b)
    s = json.dumps(j, separators=(',', ':')).encode(); s += b' ' * (-len(s) % 4); f = os.path.join(sal, nombre + '.glb'); open(f, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(s) + len(b)) + struct.pack('<II', len(s), 0x4E4F534A) + s + struct.pack('<II', len(b), 0x004E4942) + bytes(b))
    print(f'{nombre:9s} {len(F):6d} triángulos {len(P):6d} vértices {os.path.getsize(f) / 1e6:.2f} MB  alto {P[:, 1].min():.3f}…{P[:, 1].max():.3f}  dentro del cuerpo {(CUERPO(P) < -.002).mean() * 100:.1f} %', flush=True)


def texturas(sal):
    """mechones.webp: las hebras lisas ya renderizadas de melena_leon.glb. rizos.webp: cuatro columnas de tirabuzones pintados."""
    import io
    from PIL import Image, ImageDraw
    d = open(os.path.join(sal, 'melena_leon.glb'), 'rb').read(); n = struct.unpack('<I', d[12:16])[0]; j = json.loads(d[20:20 + n]); v = j['bufferViews'][j['images'][0]['bufferView']]; o = 28 + n + v.get('byteOffset', 0); I = Image.open(io.BytesIO(d[o:o + v['byteLength']])).convert('RGBA'); I.save(os.path.join(sal, 'mechones.webp'), quality=82, alpha_quality=88, method=6)
    r = np.random.default_rng(4); W, H, q = 1024, 1024, 3; L = Image.new('LA', (W * q, H * q), (0, 0)); D = ImageDraw.Draw(L); t = np.linspace(0, 1, 150)
    #        tirabuzones por columna, radio, vueltas, hebras por tirabuzón, abertura de la cinta
    for c, (nt, R, vu, nh, ab) in enumerate(((3, .135, 5.0, 46, .85), (2, .20, 4.0, 54, .75), (2, .17, 5.5, 34, .65), (1, .30, 3.2, 60, .70))):
        x0 = c * W / 4; seg = []
        for k in range(nt):
            cx = (k + .5) / nt + r.uniform(-.03, .03); f0 = r.uniform(0, 6.28); y1 = r.uniform(.86, .99); de = r.uniform(-.03, .03)
            for i in range(nh):
                e = r.normal(0, ab * .5); ra = R * r.uniform(.80, 1.08); fin = y1 * r.uniform(.88, 1.0); y = fin * t; th = vu * 6.283 * y + f0 + e + r.normal(0, .06); ap = suave(0, .10, y) * (1 - .35 * suave(.7, 1, y / fin)); x = cx + (cx - .5) * -.15 * y + de * np.sin(y * 5) + ra * ap * np.sin(th) + r.normal(0, .004); z = np.cos(th); y = y + .012 * np.sin(th) * ap; g = r.uniform(.80, 1.1)
                for a in range(len(t) - 1): seg.append((z[a] + r.uniform(-.05, .05), x[a], y[a], x[a + 1], y[a + 1], g * (.30 + .70 * suave(-1, .9, z[a])), t[a]))
            for i in range(7): x = cx + R * 1.15 * np.sin(vu * 6.283 * t * r.uniform(.85, 1.1) + r.uniform(0, 6.3)) * suave(0, .1, t); [seg.append((1.1, x[a], t[a] * .96, x[a + 1], t[a + 1] * .96, .75, .85)) for a in range(len(t) - 1)]
        for z, xa, ya, xb, yb, l, ta in sorted(seg): D.line([(x0 * q + np.clip(xa, .012, .988) * W / 4 * q, ya * H * q), (x0 * q + np.clip(xb, .012, .988) * W / 4 * q, yb * H * q)], fill=(int(np.clip(235 * l, 20, 252)), 255), width=max(1, int(round(q * (2.3 if ta < .7 else 1.5)))))
    A = np.asarray(L).astype(float); al = A[..., 1]; pr = ndi.uniform_filter(A[..., 0] * al / 255, q)[q // 2::q, q // 2::q]; al = ndi.uniform_filter(al, q)[q // 2::q, q // 2::q]; lu = pr / np.maximum(al / 255, 1e-3); ij = ndi.distance_transform_edt(al < 60, return_distances=False, return_indices=True); lu = np.where(al < 60, ndi.gaussian_filter(lu[tuple(ij)], 2), lu); g = np.clip(lu, 0, 255).astype('uint8')
    Image.fromarray(np.dstack([g, g, g, np.clip(al, 0, 255).astype('uint8')])).save(os.path.join(sal, 'rizos.webp'), quality=82, alpha_quality=88, method=6); print('texturas', *(os.path.getsize(os.path.join(sal, k)) // 1000 for k in ('mechones.webp', 'rizos.webp')), 'KB')


if __name__ == '__main__':
    sal = sys.argv[1]; ar = [a for a in sys.argv[2:] if not a.startswith('--')]
    if '--texturas' in sys.argv: texturas(sal)
    for k in ar or ESTILOS: escribir(k, sal)
