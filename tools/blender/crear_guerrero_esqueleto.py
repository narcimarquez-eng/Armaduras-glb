"""Equipo del esqueleto guerrero, pieza a pieza: hierro oxidado y roto, cuero viejo y tela a jirones.

    python tools/blender/crear_guerrero_esqueleto.py yelmo|coraza|hombreras|brazales|cinturones|falda|botas|espada|escudo esqueleto.glb salida.glb [rapido] [mira]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from esqueleto_base import *

ACERO, OXIDO, OXIDO_OSC, PARDO = A([.66, .645, .62]), A([.31, .175, .095]), A([.20, .115, .075]), A([.335, .270, .195])


def chapa(remaches=(), tajos=(), roturas=(), borde=.0, sem=0, oxido=1.0, tono=ACERO, canto=True):
    """Hierro viejo. remaches [(s, t, r)]; tajos [(s0, t0, s1, t1)], golpes de filo; roturas [(s, t, r)], agujeros con el óxido alrededor. En metros."""
    def f(S, T, Lu, Lv):
        a, b, c, e = r2(S, T, 26, sem), r2(S, T, 95, sem + 3), r2(S, T, 420, sem + 5), r2(S * .25 + T, T * .25 - S, 260, sem + 8, 3); d = np.minimum(np.minimum(T, Lv - T), np.minimum(S, Lu - S)) if canto else 9 + 0 * S
        col = np.ones(S.shape + (1,)) * tono * (.80 + .30 * a + .22 * (c - .5))[..., None]; col = mez(col, tono * .60, .5 * suave(.50, .28, b)); H = .0022 * (a - .5) + .0006 * (b - .5) + .00025 * (c - .5)
        ray = suave(.012, .0, np.abs(e - .5)) * suave(.44, .60, r2(S, T, 18, sem + 11)); col = mez(col, tono * 1.55, .55 * ray); H -= .0003 * ray
        q = a * .68 + b * .32 + .10 * suave(.03, .0, d)
        for x, y, r in roturas: q = q + .30 * suave(r * 2.3, r * .7, np.hypot(S - x, T - y))
        for x, y, r in remaches: q = q + .10 * suave(r * 3.5, r, np.hypot(S - x, (T - y) * .6 - .3 * np.abs(T - y)))
        ox = suave(.545, .66, q) * oxido; pic = suave(.50, .62, c) * ox; col = mez(col, OXIDO_OSC * (1 + .5 * c[..., None]), .85 * suave(0, .45, ox)); col = mez(col, OXIDO * (.65 + .75 * c[..., None]), suave(.35, 1, ox) * .9); H += .0007 * pic - .0005 * ox
        me, ru = .86 - .75 * ox, .47 + .20 * (b - .5) + .42 * ox
        for x0, y0, x1, y1 in tajos:
            v = A([x1 - x0, y1 - y0]); L = np.linalg.norm(v); v /= L; u = (S - x0) * v[0] + (T - y0) * v[1]; w = np.abs((T - y0) * v[0] - (S - x0) * v[1]); g = .0042 * np.sin(np.pi * np.clip(u / L, 0, 1)); k = suave(g, g * .3, w) * (g > 1e-5); lab = suave(g + .0035, g, w) * (1 - k) * (g > 1e-5); H = H - .0030 * k + .0012 * lab; col = mez(col, OXIDO_OSC * .5, .9 * k); col = mez(col, tono * 1.30, .6 * lab)
        if borde: g = suave(borde * 1.15, borde * .7, d); H += .0018 * g; col = mez(col, tono * 1.35, .35 * g * (1 - ox)); s = suave(borde * .35, 0, np.abs(d - borde * 1.4)); H -= .0010 * s; col = mez(col, OXIDO_OSC, .75 * s)
        for x, y, r in remaches:
            z = np.hypot(S - x, T - y); k = suave(r, r * .85, z); col = mez(col, OXIDO_OSC * .7, .8 * suave(r * 1.7, r, z)); col = mez(col, tono * (.75 + .55 * c[..., None]), k); H = H * (1 - k) + k * .0032 * np.sqrt(np.clip(1 - (z / r)**2, 0, 1)); me = me * (1 - k) + .8 * k; ru = ru * (1 - k) + .42 * k
        return col, H, np.clip(me, 0, 1), np.clip(ru, .25, 1)
    return f


def fuera(c):
    """Pone la cara buena del último parche mirando hacia fuera del punto c."""
    p = K.P[-1]; V, T = p['V'], p['T']; n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    if (n * (V[T].mean(1) - A(c))).sum() < 0: p['T'] = T[:, ::-1]


def mella(P, amp, sem, paso=.012):
    """Canto comido: mete puntos entre los de P y los mueve."""
    r = np.random.default_rng(sem); P = A(P, float); S = []
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.linalg.norm(b - a) / paso)); S += [a + (b - a) * k / n + (r.normal(size=2) * amp * (1 + 2.2 * (r.random() < .10)) if k else 0) for k in range(n)]
    return [tuple(p) for p in S] + [tuple(P[-1])]


def rotura(x, y, r, sem, alarga=1.0):
    g = np.random.default_rng(sem); n = 9; q = np.arange(n) * 2 * np.pi / n + g.uniform(-.2, .2, n); k = r * g.uniform(.45, 1.15, n); return [(x + alarga * a * np.cos(b), y + a * np.sin(b)) for a, b in zip(k, q)]


def hebilla(h, c, f, t, k, clave, ancho):
    """Hebilla de hierro en c, sobre una correa que va en la dirección t y mira hacia f."""
    f, t = f / np.linalg.norm(f), t / np.linalg.norm(t); W = np.cross(f, t); R = [c + t * x * k + W * z * k + f * .003 for x, z in ((-.017, -.020), (-.011, -.0285), (.014, -.0285), (.020, -.020), (.020, .020), (.014, .0285), (-.011, .0285), (-.017, .020), (-.017, -.020))]
    for p, q in zip(R[:-1], R[1:]): K.tubo(h, metal(A([.50, .47, .43])), [p, q], .0040 * k, 6, 1, clave=clave)
    K.tubo(h, metal(), [c - t * .016 * k + f * .004, c + t * .023 * k + f * .006], [.0030 * k, .0020 * k], 6, 1, clave=clave + '2'); K.banda(h, cuero(CUERO_OSC, .003), [c - t * .040 * k + W * x + f * .0015 for x in (-ancho * 1.12, 0, ancho * 1.12)], [f] * 3, .0075 * k, .0045, 2)


if CUAL == 'yelmo':                                # -------- casco remachado con nasal y cubrenuca roto
    X = lambda a, y, rx, rz: np.stack([rx * np.sin(a), y + 0 * a, .024 + rz * np.cos(a)], -1); C0 = A([0, 1.93, .024]); LA = .118
    def cup(a, v, h=0.0): c = np.cos(v * np.pi / 2)**.86; return X(a, 1.924 + (.118 + h) * np.sin(v * np.pi / 2), (.1025 + h) * c, (.1310 + h) * c)
    K.tira('Head', chapa(tajos=[(.42, .05, .47, .10), (.10, .06, .075, .11)], sem=3, canto=False), lambda U, V: cup(2 * np.pi * U + np.pi, V), 28, 11, 1.2); fuera(C0)
    K.tira('Head', chapa(sem=9, oxido=1.2, tono=ACERO * .5, canto=False), lambda U, V: cup(2 * np.pi * U + np.pi, V * .5, -.004), 20, 3, .3); fuera(C0); K.P[-1]['T'] = K.P[-1]['T'][:, ::-1]
    a = np.linspace(-np.pi, np.pi, 49); P = cup(a, 0 * a + .035); F = X(a, 1.93, .1, .13) - C0; F[:, 1] = 0; K.banda('Head', chapa([(s, .016, .0042) for s in np.arange(.02, .80, .052)], sem=20, canto=False), P, F, .0150, .0040, 48, cerrada=True)
    v = np.linspace(.02, 1, 15); P = np.r_[cup(0 * v, v), cup(0 * v + np.pi, v[::-1])[1:]]; K.banda('Head', chapa([(s, .017, .0042) for s in np.arange(.035, .42, .045)], sem=31, canto=False), P, P - A([0, 1.90, .024]), .0160, .0055, 30, lomo=.35)
    y = np.linspace(1.942, 1.862, 8); z = np.interp(y, [1.862, 1.885, 1.925, 1.942], [.166, .163, .1555, .155]); K.banda('Head', chapa([(.012, .015, .0036)], sem=41, canto=False), np.stack([0 * y, y, z], 1), np.tile([0, 0, 1.], (8, 1)), [.0175, .0145, .0110, .0105, .0115, .0140, .0165, .0150], .0060, 9, lomo=.5)
    g0, g1 = np.radians(50), np.radians(310); hondo = lambda g: np.interp(np.abs(np.degrees(g) - 180), [0, 60, 95, 112, 130], [.158, .146, .118, .098, .070])
    bajo = mella([(g * LA, hondo(g)) for g in np.linspace(g1, g0, 22)], .0022, 6)
    def nuca(S, T, h=0.0): g = S / LA; t = T / .15; k = .004 + .010 * t + .036 * t**2 * suave(50, 100, 180 - np.abs(np.degrees(g) - 180)) + h; return X(g, 1.930, .1025 + k, .1310 + k) - np.stack([0 * T, T, 0 * T], -1)
    H = [rotura(1.95 * LA, .085, .012, 4, 1.4)]
    K.recorte('Head', chapa([(g * LA, .018, .004) for g in np.linspace(1.0, 5.2, 11)], [(3.3 * LA, .05, 3.75 * LA, .10)], [(1.95 * LA, .085, .012)], sem=52, canto=False), nuca, [(g0 * LA, 0), (g1 * LA, 0)] + bajo, g1 * LA + .001, .17, .013, H); fuera(C0)
    K.tubo('Head', chapa(sem=60, tono=ACERO * .9, canto=False), nuca(*A(bajo).T), .0030, 6, 60, tapa=False, detalle=.6)
    fin('Yelmo_EsqueletoG', ('Head',), dist=.05, oscuro=.4)

elif CUAL == 'coraza':                             # -------- peto y espaldar de una pieza, reventados, con bandolera
    Yt, RX, RZ = [1.205, 1.225, 1.250, 1.300, 1.400, 1.500, 1.580, 1.660, 1.720], [.186, .180, .168, .170, .194, .203, .194, .168, .140], [.150, .144, .131, .137, .157, .166, .157, .129, .100]; fx, fz = Pch(Yt, RX), Pch(Yt, RZ); LA = .185; Y1 = 1.722
    def casco(a, y, h=0.0): s, c = np.sin(a), np.cos(a); p = lambda q: np.sign(q) * np.abs(q)**.92; lomo = .012 * np.exp(-(np.angle(np.exp(1j * a)) / .13)**2) * suave(1.24, 1.32, y) * suave(1.66, 1.58, y); return np.stack([(fx(y) + h) * p(s), y, -.002 + (fz(y) + h + lomo) * p(c)], -1)
    arriba = lambda g: np.interp(np.abs(np.degrees(np.angle(np.exp(1j * g)))), [0, 14, 28, 38, 47, 56, 72, 90, 108, 124, 133, 143, 155, 180], [1.638, 1.646, 1.688, 1.712, 1.704, 1.610, 1.505, 1.482, 1.505, 1.610, 1.706, 1.714, 1.690, 1.676])
    a0 = np.pi / 2; G = np.linspace(0, 2 * np.pi, 61); sup = [(g * LA, Y1 - arriba(g + a0)) for g in G]; inf = mella([(g * LA, Y1 - 1.226 + .012 * np.cos(g + a0)**2) for g in G[::-3]], .0016, 8); Lu = 2 * np.pi * LA
    pone = lambda S, T, h=0.0: casco(S / LA + a0, Y1 - T, h); sg = lambda grados: (np.radians(grados) - a0) % (2 * np.pi) * LA
    R = [(sg(27), .140, .030, 1, 1.0), (sg(-24), .372, .017, 2, 1.5), (sg(168), .150, .026, 3, 1.4), (sg(62), .300, .013, 5, .9), (sg(212), .345, .016, 7, 1.0)]
    rem = [(sg(d), Y1 - y, .0050) for d, y in ((-33, 1.675), (33, 1.675), (-147, 1.68), (147, 1.68), (-60, 1.27), (60, 1.27), (-120, 1.27), (120, 1.27), (0, 1.262), (-30, 1.266), (30, 1.266), (180, 1.265), (150, 1.266), (-150, 1.266))]
    taj = [(sg(-31), .285, sg(-14), .325), (sg(-17), .275, sg(-28), .340), (sg(10), .33, sg(24), .40), (sg(200), .22, sg(222), .29), (sg(5), .19, sg(-6), .235)]
    K.recorte('Torso', chapa(rem, taj, [r[:3] for r in R], sem=2, canto=False), pone, sup + inf, Lu, .50, .016, [rotura(*r) for r in R], 1.25); fuera([0, 1.45, 0])
    for r in R:                                    # labios de chapa doblados hacia fuera
        c = A(rotura(*r)); m = c.mean(0); c = np.r_[c, c[:1]]; K.recorte('Torso', chapa(sem=70 + r[3], oxido=1.6, canto=False), lambda S, T, c=c, m=m: (lambda i: pone(*(m + (np.stack([np.interp(S / .1 * 9, np.arange(10), c[:, j]) for j in (0, 1)], -1) - m) * (1 - .22 * T / .01)[..., None]).T, .0085 * T / .01 * (.5 + .5 * np.sin(S * 400))))(0), [(0, 0)] + [(x, .010 * (.35 if k % 2 else 1.)) for k, x in enumerate(np.linspace(0, .1, 19))] + [(.1, 0)], .1, .010, .006, detalle=.7)
    K.tubo('Torso', chapa(sem=80, canto=False), pone(*A(sup).T), .0052, 7, 110, tapa=False, detalle=.6); K.tubo('Torso', chapa(sem=84, canto=False), pone(*A(inf).T), .0048, 7, 90, tapa=False, detalle=.6)
    for sx in (1, -1):                             # correas de los hombros
        P = A([casco(A(sx * .60), A(1.640), .004), casco(A(sx * .60), A(1.672), .004), casco(A(sx * .60), A(1.700), .005), [sx * .098, 1.742, .040], [sx * .098, 1.750, .0], [sx * .098, 1.742, -.040], casco(A(sx * 2.55), A(1.702), .005), casco(A(sx * 2.55), A(1.668), .004), casco(A(sx * 2.55), A(1.636), .004)]); P = curva(P, 25); F = P - A([sx * .098, 1.66, 0]); F[:, 0] = sx * .02; K.banda('Torso', cuero(CUERO, .0045, 0, [(s, .024, .0036) for s in (.02, .055, .245, .28)], sem=90 + sx, ancho_borde=1), P, F, .0205, .0050, 24)
    # correas que cierran los costados
    for sx in (1, -1):
        for y in (1.285, 1.425): q = np.linspace(1.22, 1.92, 9); P = casco(sx * q, 0 * q + y, .003); F = P - A([0, y, 0]); K.banda('Torso', cuero(CUERO * .9, .0035, sem=int(y * 40), ancho_borde=1), P, F, .0110, .0038, 8); t = P[5] - P[3]; hebilla('Torso', P[4] + F[4] / np.linalg.norm(F[4]) * .004, F[4], t, .55, 'hebc', .011)
    # bandolera: del hombro derecho a la cadera izquierda
    q, yy = np.meshgrid(np.linspace(-np.pi, np.pi, 97), np.linspace(1.23, 1.70, 48)); M_ = casco(q, yy, .004).reshape(-1, 3); M_ = np.r_[M_, A([[-.098 + dx, 1.756, dz] for dx in (-.03, 0, .03) for dz in np.linspace(-.05, .05, 9)])]
    p0, p1 = A([-.105, 1.745, 0]), A([.190, 1.275, 0]); n = np.cross(p1 - p0, [0, 0, 1.]); P, F = cincha(M_, (p0 + p1) / 2, n, .004, .016); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); K.banda('Torso', cuero(CUERO * 1.05, .005, .0, [(s, .027, .0036) for s in np.arange(.03, L, .085)], sem=95, ancho_borde=1), P, F, .0235, .0050, 84)
    for y in (1.555, 1.375): j = np.argmin(np.abs(P[:, 1] - y) + 9 * (P[:, 2] < .02)); hebilla('Torso', P[j] + F[j] * .0060, F[j], P[(j + 2) % 96] - P[j - 2], .95, 'heb', .0235)
    fin('Coraza_EsqueletoG', ('Torso', 'Neck'), dist=.05, oscuro=.4)

elif CUAL == 'hombreras':                          # -------- tres launas por hombro y la manga de tela que cuelga debajo
    g = aqui('UpperArm_L'); eje = g(A([-.03, -.02, 0]))
    def lamina(y0, y1, r0, r1, ang, giro=0, dx=0.0, cae=0.0, cupula=0.0):
        def f(U, V, h=0.0): a = np.radians(ang) * (2 * U - 1) + np.radians(giro); r = r0 + (r1 - r0) * V**.8 - cupula * np.clip(1 - V, 0, 1)**2.2 + h; y = y0 + (y1 - y0) * V + cae * np.cos(a - np.radians(giro))**2 * V; return g(np.stack([dx + r * np.cos(a), y, 1.10 * r * np.sin(a)], -1))
        return f
    L3 = [(lamina(-.080, -.158, .088, .1080, 78, 4, -.010, -.012), [(.10, .5), (.90, .5)], 6, 40), (lamina(-.032, -.104, .092, .1100, 84, 4, -.010, -.010), [(.08, .55), (.92, .55)], 6, 60), (lamina(.112, -.046, .080, .1080, 90, 4, -.010, -.014, .050), [(.10, .80), (.90, .80), (.30, .86), (.70, .86), (.5, .87)], 11, 80)]
    for f, R, nv, sem in L3:
        def pinta(S, T, Lu, Lv, R=R, sem=sem): return chapa([(u * Lu, v * Lv, .0052) for u, v in R], [(.30 * Lu, .35 * Lv, .42 * Lu, .60 * Lv)] if sem == 80 else [], [(.66 * Lu, .55 * Lv, .012)] if sem != 40 else [], .0, sem)(S, T, Lu, Lv)
        K.tira('UpperArm_L', pinta, lambda U, V: f(U, V, .004), 22, nv, 1.15); fuera(eje); K.tira('UpperArm_L', chapa(sem=5, tono=ACERO * .45, oxido=1.2, canto=False), lambda U, V: f(U, V, 0 * U), 12, 2, .3); fuera(eje); K.P[-1]['T'] = K.P[-1]['T'][:, ::-1]
        r = np.random.default_rng(sem); u = np.linspace(0, 1, 21); P = np.r_[f(0 * u[:8], np.linspace(0, 1, 8), .002), f(u[1:-1], 1 + r.normal(size=19) * .012, .002), f(0 * u[:8] + 1, np.linspace(1, 0, 8), .002)]; K.tubo('UpperArm_L', chapa(sem=sem + 7, canto=False), P, .0042, 6, 40, detalle=.6)
    def manga(S, T): a = S / .40 * 2 * np.pi; r = .060 + .10 * T + (.003 + .06 * T) * (np.sin(5 * a + 1) * .6 + np.sin(9 * a) * .4) * .5; return g(np.stack([r * np.cos(a), -.045 - T, r * np.sin(a)], -1))
    K.recorte('UpperArm_L', trapo(PARDO * .85, 12, .7), manga, [(0, 0)] + rasgado(10, .40, lambda u: .150 + .012 * np.cos(4 * np.pi * u), .036, 14) + [(.40, 0)], .40, .21, .016, [rotura(.11, .11, .010, 3), rotura(.29, .10, .008, 9)]); fuera(eje)
    for p in K.P: p['espejo'] = True
    fin('Hombrera_EsqueletoG', ('UpperArm_L', 'Forearm_L'), dist=.05)

elif CUAL == 'brazales':                           # -------- cañón de hierro abierto por dentro, con correas
    g = aqui('Forearm_L'); eje = g(A([0, -.14, 0])); LA = .042
    def f(a, y, h=0.0): t = np.clip((-.050 - y) / .19, 0, 1); rx, rz = .0575 - .0195 * t**.8, .0530 - .0165 * t**.8; k = .004 * suave(.90, 1.02, t) + h; return g(np.stack([.001 + (rx + k) * np.cos(a), y, (rz + k) * np.sin(a)], -1))
    ar, ab = [(q * LA, .040 - .034 * np.cos(q * .5)**2) for q in np.linspace(-2.72, 2.72, 19)], mella([(q * LA, .196 + .005 * np.cos(q)) for q in np.linspace(2.72, -2.72, 9)], .0016, 5); ar = [(s + 2.72 * LA, t) for s, t in ar]; ab = [(s + 2.72 * LA, t) for s, t in ab]; pon = lambda S, T, h=0.0: f(S / LA - 2.72, -.040 - T, h); Lu = 5.44 * LA; m = Lu / 2
    H = [(m + .030, .120, .009, 12, .8)]
    K.recorte('Forearm_L', chapa([(m + x, y, .0042) for x in (-.080, .080) for y in (.055, .115, .175)] + [(m, .025, .0042)], [(m - .045, .060, m - .015, .105), (m + .01, .14, m + .045, .165)], [h[:3] for h in H], sem=6, canto=False), pon, ar + ab, Lu, .20, .012, [rotura(*h) for h in H], 1.2); fuera(eje)
    K.tira('Forearm_L', cuero(CUERO_OSC * .7, 0), lambda U, V: f((U * 2 - 1) * np.pi, -.080 - .145 * V, -.0045), 18, 3, .4); fuera(eje)
    for c, s0 in ((ar, 1), (ab, 2)): K.tubo('Forearm_L', chapa(sem=20 + s0, canto=False), pon(*A(c).T), .0036, 6, 34, detalle=.6)
    q = np.linspace(1.9, 2 * np.pi - 1.9, 11)
    for y in (-.105, -.150, -.200): P = f(q, 0 * q + y, .0015); F = P - f(q, 0 * q + y, -.03); K.banda('Forearm_L', cuero(CUERO * .95, .003, ancho_borde=1, sem=int(-y * 90)), P, F, .0088, .0036, 10); hebilla('Forearm_L', P[5] + F[5] / np.linalg.norm(F[5]) * .0035, F[5], P[6] - P[4], .45, 'hebb', .0088)
    for p in K.P: p['espejo'] = True
    fin('Brazal_EsqueletoG', ('Forearm_L', 'hand_L', 'UpperArm_L'), dist=.04)

elif CUAL == 'falda':
    LU = 1.12
    for capa, base, pun, n, sem in ((1, lambda u: .375 + .04 * np.cos(4 * np.pi * u + 1), .070, 15, 18), (0, lambda u: .345 + .045 * np.cos(4 * np.pi * (u - .5)) + .03 * np.sin(6 * np.pi * u + .5), .085, 13, 24)):
        r = np.random.default_rng(sem + 50); hue = []
        for _ in range(8): x, y, w, h = r.uniform(.04, LU - .04), r.uniform(.16, .27), r.uniform(.006, .014), r.uniform(.010, .022); hue.append([(x + w * k * np.cos(q), y + h * k * np.sin(q)) for q, k in zip(np.arange(7) * 2 * np.pi / 7, r.uniform(.6, 1.25, 7))])
        K.recorte('Torso', trapo(PARDO * (.72 if capa else 1.05), 30 * capa + 62, .8), lambda S, T, capa=capa: tela((S / LU - .5) * 2 * np.pi, T, capa), [(0, 0)] + rasgado(n, LU, base, pun, sem) + [(LU, 0)], LU, .56, .027, hue); fuera([0, 1.05, 0])
    a = np.linspace(-np.pi, np.pi, 73); P = tela(a, 0 * a + .004, 0); K.tubo('Torso', trapo(PARDO, 77), P + [0, .003, 0], .0065, 6, 72, tapa=False, detalle=.7)
    fin('Falda_EsqueletoG', ('Torso', 'Thigh_L', 'Thigh_R'), dist=.08, oscuro=.50)

elif CUAL == 'cinturones':                         # -------- dos cinturones, cabo largo y dos bolsas
    a = np.linspace(-np.pi, np.pi, 241); H = np.concatenate([tela(a, 0 * a + d, 0) for d in np.arange(0, .115, .006)])
    for i, (y, n, sep, w) in enumerate(((1.196, [-.03, 1, .03], .006, .0255), (1.160, [.17, 1, .02], .0125, .0205))):
        P, F = cincha(H, [0, y, Cb[1]], n, sep, .016); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); K.banda('Torso', cuero(CUERO * (.95 if i else 1.1), .005, .0095 if i == 0 else 0, [(s, w * 1.1, .0034) for s in np.arange(.02, L, .075)] if i else (), sem=109 + 20 * i, ancho_borde=1), P, F, w, .0050, 84); j = np.argmin(np.abs(P[:, 0] - (.0 if i == 0 else -.095)) + 9 * (P[:, 2] < 0)); hebilla('Torso', P[j] + F[j] * .0065, F[j], P[(j + 2) % 96] - P[j - 2], 1.2 if i == 0 else .85, 'heb', w)
    b0 = .42; N = A([np.sin(b0), .10, np.cos(b0)]); d = np.linspace(.0, .30, 10); P = tela(0 * d + b0, d, 0) + N * .016; r = P[0] + (P[-1] - P[0]) * np.linspace(0, 1, 10)[:, None]; P = r + N * max(0, ((P - r) @ N).max()); K.banda('Torso', cuero(CUERO * 1.05, .0045, .0, [(s, .023, .0028) for s in (.10, .13, .16, .19, .22)], sem=105, ancho_borde=1), P, np.tile(N, (10, 1)), .0195, .0048, 10); u = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]); K.banda('Torso', metal(), [P[-1] - u * .014, P[-1] + u * .008, P[-1] + u * .036], np.tile(N, (3, 1)), [.0212, .0205, .0030], .0066, 5)
    for q, k, cl in ((-.86, 1.12, 'b1'), (1.05, 1.0, 'b2')):      # bolsas
        n = A([np.sin(q), 0, np.cos(q)]); x = np.cross([0, 1., 0], n); c = tela(A([q]), A([.105]), 0)[0] + n * .030 * k; sp = lambda v, e: np.sign(v) * np.abs(v)**e
        def bolsa(U, V, h=0.0): b, t = -2 * np.pi * U, np.pi * (V - .5); w = np.cos(t)**.45; ar = .0025 * np.sin(b * 6 + 3 * V) * np.cos(t); return c + (x * (sp(np.cos(b), .62) * (.050 * k + h + ar) * w * (1 + .10 * np.sin(-t)))[..., None] + n * (sp(np.sin(b), .7) * (.027 * k + h + ar) * w * (1 + .22 * np.sin(-t)))[..., None]) + A([0, 1., 0]) * (np.sin(t) * -(.055 * k + h))[..., None] * -1
        K.tira('Torso', cuero(CUERO * .92, 0, sem=130 + int(q * 9)), bolsa, 22, 11); fuera(c)
        z = np.linspace(-1, 1, 11); tapa = lambda U, V: c + x * ((U * 2 - 1) * .0535 * k)[..., None] + n * (.0325 * k * np.sin(np.clip(V * 2.0, 0, 1) * np.pi / 2)**.7 + .004 - .018 * (1 - np.clip(V * 2.2, 0, 1)) - .006 * (2 * U - 1)**4)[..., None] + A([0, 1., 0]) * (.058 * k - .062 * k * np.clip(V - .30, 0, 1) * (1 + .25 * np.cos((U * 2 - 1) * np.pi / 2)) / .7)[..., None]
        K.tira('Torso', cuero(CUERO, .006, .010, sem=140 + int(q * 9)), tapa, 12, 9, 1.2); fuera(c)
        for sx in (-.024, .024): P = A([tapa(A(.5 + sx / .107), A(v)) for v in np.linspace(.12, 1, 8)]); P = np.r_[P, [P[-1] - [0, .026, 0] + n * -.002]]; K.banda('Torso', cuero(CUERO_OSC * 1.2, .0025, sem=150, ancho_borde=1), P, np.tile(n + A([0, .3, 0]), (9, 1)), .0062, .0040, 9); K.remache('Torso', P[-2] + n * .0045, n, .0050)
    HU['tela'] = [(np.stack([tela(np.linspace(-np.pi, np.pi, 73), np.zeros(73) + d, 0) for d in np.linspace(0, .3, 8)]).reshape(-1, 3), A([[i * 73 + j, i * 73 + j + 1, (i + 1) * 73 + j + 1] for i in range(7) for j in range(72)] + [[i * 73 + j, (i + 1) * 73 + j + 1, (i + 1) * 73 + j] for i in range(7) for j in range(72)]))]
    fin('Cinturon_EsqueletoG', ('tela',), dist=.03)

elif CUAL == 'botas':                              # -------- rodillera, greba y escarpe de launas
    g = aqui('Shin_L'); X0, _, Z0 = sitio('Ankle_L'); eje = g(A([0, -.3, 0]))
    def cop(U, V, h=0.0): a = np.radians(80) * (2 * U - 1); y = .058 - .118 * V; r = .053 + .014 * np.sin(np.pi * np.clip(V, 0, 1))**.8 + .009 * np.exp(-(a / .20)**2) + h; y = y + (.030 * (1 - V)**1.5 - .028 * V**1.5) * np.cos(a)**4; return g(np.stack([r * np.sin(a), y, .006 + 1.10 * r * np.cos(a)], -1))
    K.tira('Shin_L', lambda S, T, Lu, Lv: chapa([(u * Lu, .5 * Lv, .0050) for u in (.09, .91)] + [(u * Lu, .88 * Lv, .0038) for u in (.3, .7)], [(.55 * Lu, .25 * Lv, .68 * Lu, .55 * Lv)], [(.30 * Lu, .65 * Lv, .010)], .0, 4)(S, T, Lu, Lv), cop, 18, 12, 1.2); fuera(g(A([0, 0, -.02])))
    K.tira('Shin_L', chapa(sem=5, tono=ACERO * .45, canto=False), lambda U, V: cop(U, V, -.004), 10, 5, .3); fuera(g(A([0, 0, -.02]))); K.P[-1]['T'] = K.P[-1]['T'][:, ::-1]
    u = np.linspace(0, 1, 12); K.tubo('Shin_L', chapa(sem=11, canto=False), np.r_[cop(u, 0 * u), cop(0 * u + 1, u)[1:], cop(u[::-1], 0 * u + 1)[1:], cop(0 * u, u[::-1])[1:]], .0040, 6, 52, tapa=False, detalle=.6)
    q = np.linspace(np.radians(78), np.radians(282), 12); P = g(np.stack([.056 * np.sin(q), 0 * q - .004, .004 + .056 * np.cos(q)], -1)); K.banda('Shin_L', cuero(CUERO * .9, .003, sem=3, ancho_borde=1), P, P - g(A([0, -.004, 0])), .0100, .0036, 12)
    LA = .055; r_ = lambda d: np.interp(d, [.07, .14, .22, .34, .46, .52, .545], [.0560, .0600, .0615, .0545, .0480, .0500, .0540])
    def greba(a, d, h=0.0): r = r_(d) + .009 * np.exp(-(np.angle(np.exp(1j * a)) / .20)**2) * suave(.52, .40, d) + h; return g(np.stack([.003 + r * np.sin(a), -d, -.003 + 1.08 * r * np.cos(a)], -1))
    G = np.linspace(0, 2 * np.pi, 41); alto = lambda a: .150 - .092 * np.clip(np.cos(a) * 1.15, 0, 1)**1.2; ar = [(q * LA, alto(q + np.pi) - .055) for q in G]; ab = mella([(q * LA, .447) for q in G[::-4]], .0018, 3); pon = lambda S, T: greba(S / LA + np.pi, T + .055); Lu = 2 * np.pi * LA; m = Lu / 2; Hh = [(m + .035, .19, .012, 21, .7), (m - .05, .33, .009, 22, 1.2)]
    K.recorte('Shin_L', chapa([(m + x, y, .0042) for x in (-.095, .095) for y in (.13, .26, .40)], [(m - .02, .11, m - .045, .17), (m + .015, .30, m + .03, .37)], [h[:3] for h in Hh], sem=14, canto=False), pon, ar + ab, Lu, .47, .015, [rotura(*h) for h in Hh], 1.15); fuera(eje)
    for c, s0 in ((ar, 1), (ab, 2)): K.tubo('Shin_L', chapa(sem=20 + s0, canto=False), pon(*A(c).T), .0040, 6, 44, tapa=False, detalle=.6)
    for d in (.215, .440):
        P = greba(G, 0 * G + d, .0015); F = P - greba(G, 0 * G + d, -.03); K.banda('Shin_L', cuero(CUERO * .95, .0035, 0, [(s, .0125, .0028) for s in np.arange(.02, .4, .05)], sem=int(d * 90), ancho_borde=1), P, F, .0110, .0038, 36); j = 14 if d < .3 else 26; hebilla('Shin_L', P[j] + F[j] / np.linalg.norm(F[j]) * .0036, F[j], P[j + 1] - P[j - 1], .55, 'hebg', .011)
    def pie(U, V, h=0.0):
        z = -.1005 + .2705 * (.5 - .5 * np.cos(np.pi * U)); a = np.pi * V; w, t = I(an)(z) + .004 + h, np.minimum(I(al)(z), .100) + .003 + h - .012; t = t * (U > 0); w = w * np.interp(z, [.10, .17], [1, .80]); k = ((z + .012) / .036) % 1; esc = .0052 * (1 - k)**1.5 * suave(-.03, .0, z) * suave(.150, .135, z); c, s_ = np.cos(a), np.sin(a); return np.stack([X0 + I(cx)(z) - (w + esc) * np.sign(c) * np.abs(c)**.62, .010 + (t + esc) * np.abs(s_)**.80 * (1 - .10 * np.abs(c)), Z0 + z * np.interp(z, [.10, .17], [1, 1.06]) + .003], -1)
    K.tira('Ankle_L', chapa([(.16, .02, .004), (.16, .20, .004)], [(.17, .10, .20, .13)], [(.12, .16, .012)], sem=31, canto=False), pie, 40, 14, 1.1); fuera([X0, .04, Z0 + .03])
    def suela(U, V): z = -.106 + .290 * (.5 - .5 * np.cos(np.pi * U)); w = (I(an)(np.clip(z * .95, -.100, .170)) + .0085) * np.sin(np.pi * np.clip(U, 0, 1))**.3 * np.interp(z, [.10, .17], [1, .82]); p = A([[-1, .014], [-1.03, .007], [-1, .0005], [0, .0005], [1, .0005], [1.03, .007], [1, .014]]); j = np.rint(V * 6).astype(int); return np.stack([X0 + I(cx)(np.clip(z, -.1, .17)) + w * p[j, 0], p[j, 1], Z0 + z + .003], -1)
    K.tira('Ankle_L', cuero(CUERO_OSC * .7, 0, sem=33), suela, 18, 6, .7); fuera([X0, .06, Z0 + .03])
    V = np.linspace(.03, .97, 17); P = np.stack([pie(A(np.arccos(1 - 2 * (z + .1005) / .2705) / np.pi), A(v), .0012) for z, v in zip(-.020 + .012 * np.cos(2 * np.pi * V), V)]); K.banda('Ankle_L', cuero(CUERO * .95, .003, sem=17, ancho_borde=1), P, P - A([X0, .02, Z0 - .02]), .0100, .0040, 16)
    for p in K.P: p['espejo'] = True
    fin('Bota_EsqueletoG', ('Shin_L', 'Ankle_L', 'Thigh_L'), dist=.05, nombres={'Ankle_L': 'Bota_EsqueletoG_pie'})

elif CUAL == 'espada':                             # -------- ejes de la mano: la hoja hacia y; el canto, en x
    r = np.random.default_rng(11); n = 84; y = np.linspace(.055, .900, n + 1); an_ = np.interp(y, [.055, .10, .60, .82, .900], [.0265, .0250, .0215, .0165, .0006]); com = [np.clip(r.normal(0, .0004, n + 1), -.002, .001) - .0080 * (r.random(n + 1) < .07) * r.uniform(.3, 1, n + 1) * (y < .86) for _ in range(2)]
    for lado, sg in ((0, 1), (1, -1)):             # dos caras, con el filo mellado
        def cara(U, V): i = np.rint(U * n).astype(int); x = V * 2 - 1; w = np.where(x > 0, np.clip(an_ + com[0], .0004, 1)[i], np.clip(an_ + com[1], .0004, 1)[i]); return np.stack([x * w, y[i], sg * .0058 * np.clip(1 - np.abs(x)**1.4, 0, 1) * np.interp(y[i], [.055, .8, .9], [1, .7, .1])], -1)
        def pinta(S, T, Lu, Lv): col, H, me, ru = chapa(tajos=[(.21, .010, .235, .024), (.47, .034, .50, .020)], sem=5 + 40 * lado, canto=False)(S, T, Lu, Lv); x = np.abs(T / Lv - .5); k = suave(.115, .080, x) * suave(.62, .56, S) * suave(.0, .02, S); f = suave(.38, .44, x); return mez(mez(col, OXIDO_OSC * 1.2, .65 * k), ACERO * 1.45, .55 * f), H - .0016 * k, me, ru
        K.tira('Mano_Espada', pinta, cara, n, 6, 1.4); fuera([0, .4, -sg * .05])
    K.tubo('Mano_Espada', chapa(sem=60, canto=False), [[-.112, .036, 0], [-.085, .050, 0], [-.04, .049, 0], [0, .047, 0], [.04, .049, 0], [.085, .050, 0], [.112, .036, 0]], [.0045, .0120, .0095, .0120, .0095, .0120, .0045], 8, 26, plano=([0, 0, 1], .85))
    for sg in (1, -1): K.tubo('Mano_Espada', chapa(sem=63, canto=False), [[sg * .080, .050, 0], [sg * .086, .064, 0], [sg * .082, .076, 0]], [.0075, .0050, .0006], 6, 5, clave='pico'); K.tubo('Mano_Espada', chapa(sem=63, canto=False), [[sg * .058, .048, 0], [sg * .060, .036, 0], [sg * .056, .028, 0]], [.0065, .0040, .0006], 6, 5, clave='pico2')
    K.tubo('Mano_Espada', chapa(sem=64, canto=False), [[0, .043, 0], [0, .062, 0], [0, .086, 0]], [.0165, .0150, .0050], 8, 6, plano=([0, 0, 1], .62))
    K.tubo('Mano_Espada', vendaje(CUERO * .85, .0125, .3), [[0, -.110, 0], [0, -.06, 0], [0, 0, 0], [0, .042, 0]], [.0125, .0142, .0150, .0138], 10, 16, plano=([0, 0, 1], .86)); K.tubo('Mano_Espada', chapa(sem=66, canto=False), [[0, -.104, 0], [0, -.114, 0]], .0165, 10, 2, detalle=.8)
    ph = lambda U, V: A([0, -.133, 0]) + np.stack([.0235 * np.sin(np.pi * V) * np.cos(2 * np.pi * U), .0225 * np.cos(np.pi * V), .0165 * np.sin(np.pi * V) * np.sin(2 * np.pi * U)], -1); K.tira('Mano_Espada', chapa(sem=67, canto=False), ph, 14, 9); fuera([0, -.133, 0])
    exporta(SAL, K.monta('Espada_EsqueletoG', TAM, dist=.03, muestras=MU), 90)

elif CUAL == 'escudo':                             # -------- redondo, de tablas, con aro de hierro y un bocado
    RR, CX, CY = .300, .0, -.020; ang = np.linspace(0, 2 * np.pi, 73)[:-1]; b0, b1 = np.radians(28), np.radians(82); roto = (ang > b0) & (ang < b1); r = np.random.default_rng(5)
    borde = [(RR + RR * np.cos(q), RR - RR * np.sin(q)) for q in ang if not (b0 < q < b1)]; k = int(np.sum(ang <= b0)); mord = [(.560, .165), (.505, .180), (.512, .150), (.470, .172), (.463, .118), (.428, .140), (.420, .082), (.385, .100), (.372, .030)]; C = borde[:k] + mord + borde[k:]
    def cara(S, T, z=0.0): x, y = S - RR, RR - T; return np.stack([x + CX, y + CY, .072 - .040 * (x * x + y * y) / RR**2 + z], -1)
    def tablas(S, T, Lu, Lv, dorso=False):
        i = np.floor(S / .0755); jj = np.abs((S / .0755) % 1 - .5) * .0755; col, H, me, ru = madera(A([.40, .275, .170]) * .82, 3)(T, S + i * .37, Lu, Lv); tono = .78 + .40 * ((np.sin(i * 37.7) * 43758.5) % 1); col = col * tono[..., None]; j = suave(.0340, .0368, jj); x, y = S - RR, RR - T; R = np.hypot(x, y)
        if not dorso:                              # pintura vieja: cuartos rojo y hueso, muy saltada
            q = r2(S, T * .35, 55, 21) * .6 + r2(S, T, 190, 25) * .4; p = suave(.44, .53, q + .10 * suave(.28, .18, R)); rojo = (x * y > 0)[..., None]; col = mez(col, np.where(rojo, A([.27, .060, .045]), A([.43, .375, .285])) * (.75 + .5 * r2(S, T, 300, 28))[..., None], .82 * p); H = H + .0007 * p
            for a, b, c, d in ((.10, .36, .24, .47), (.40, .30, .47, .44), (.17, .13, .27, .19)): v = A([c - a, d - b]); L = np.linalg.norm(v); v /= L; u = (S - a) * v[0] + (T - b) * v[1]; w = np.abs((T - b) * v[0] - (S - a) * v[1]); g = .0055 * np.sin(np.pi * np.clip(u / L, 0, 1)); m = suave(g, g * .3, w) * (g > 1e-5); H = H - .004 * m; col = mez(col, A([.13, .085, .055]), .9 * m)
        col = mez(col, A([.07, .05, .04]), .92 * j); return col, H - .0035 * j, me, ru
    K.recorte('Mano_Escudo', tablas, cara, C, .6, .6, .034, detalle=1.0); fuera([0, 0, -.5]); K.recorte('Mano_Escudo', lambda S, T, a, b: tablas(S, T, a, b, True), lambda S, T: cara(S, T, -.013), C, .6, .6, .034, detalle=.55); fuera([0, 0, .5])
    Q = A(C + C[:1]); K.tira('Mano_Escudo', madera(A([.44, .31, .20]), 9), lambda U, V: cara(*np.moveaxis(Q[np.rint(U * (len(Q) - 1)).astype(int)], -1, 0), -.013 * V), len(Q) - 1, 1, .5); fuera([0, CY, .06])
    P = A(borde[k:] + borde[:k]); W = cara(P[:, 0], P[:, 1], -.0065); F = W - A([CX, CY, .032]); F[:, 2] = 0; K.banda('Mano_Escudo', chapa([(s, .021, .0045) for s in np.arange(.03, 1.6, .105)], sem=40, canto=False), W, F, .0145, .0050, 60)
    for z in (.004, -.017): N = np.tile([0, 0, 1. if z > 0 else -1.], (len(P), 1)); e = 1 - .042; K.banda('Mano_Escudo', chapa([(s, .017, .0042) for s in np.arange(.03, 1.6, .105)], sem=44, canto=False), cara(RR + (P[:, 0] - RR) * e, RR + (P[:, 1] - RR) * e, z - (.004 if z > 0 else -.004)), N, .0150, .0040, 60, clave='aro' if z > 0 else 'aro2')
    zc = .072; umbo = lambda U, V: np.stack([CX + np.interp(V, [0, .3, .42, .5, .75, .9, 1], [.092, .066, .062, .060, .042, .022, 0]) * np.cos(2 * np.pi * U), CY + np.interp(V, [0, .3, .42, .5, .75, .9, 1], [.092, .066, .062, .060, .042, .022, 0]) * np.sin(2 * np.pi * U), zc + np.interp(V, [0, .02, .3, .42, .5, .75, .9, 1], [-.004, .004, .005, .010, .026, .050, .060, .063])], -1)
    K.tira('Mano_Escudo', lambda S, T, Lu, Lv: chapa([(s * Lu, .012, .0050) for s in np.arange(.0625, 1, .125)], [(.60 * Lu, .06, .72 * Lu, .10)], [], .0, 50, canto=False)(S, T, Lu, Lv), umbo, 24, 14, 1.0); fuera([0, CY, .03])
    K.tubo('Mano_Escudo', vendaje(CUERO * .8, .012, .2), [[0, -.150, .036], [0, -.118, .012], [0, -.05, 0], [0, .035, 0], [0, .098, .012], [0, .125, .036]], [.009, .0110, .0145, .0145, .0110, .009], 9, 22)
    for y in (-.150, .128): K.tubo('Mano_Escudo', madera(A([.34, .235, .15]), 14), [[-.225, y, .014], [0, y, .038], [.225 if y < 0 else .140, y, .014 if y < 0 else .030]], .0140, 6, 8, plano=([0, 0, 1], .7))
    exporta(SAL, K.monta('Escudo_EsqueletoG', TAM, dist=.05, muestras=MU), 90)
print(SAL, os.path.getsize(SAL) // 1024, 'KB')
