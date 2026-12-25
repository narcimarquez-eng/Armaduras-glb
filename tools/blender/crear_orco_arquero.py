"""Equipo del orco arquero, pieza a pieza. Hecho a la medida del cuerpo de orco; las botas son las del chamán.

    python tools/blender/crear_orco_arquero.py correas|hombrera|brazales|cinturon|falda|arco|carcaj referencias/cuerpo_orco.npz salida.glb [rapido] [mira]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from esqueleto_base import *
from scipy.interpolate import PchipInterpolator as Pch

FALDON3 = A([.255, .195, .150])

if CUAL == 'correas':                              # -------- dos correas cruzadas con hebilla, collar de colmillos y pintura
    B_ = Polar(vec('Torso'), (0, .012), 1.10, 1.86, suav=2.6); saca = piel('Torso', 'Neck')
    Y, X = np.meshgrid(np.linspace(1.28, 1.80, 56), np.linspace(-np.pi, np.pi, 121), indexing='ij'); top = saca(A([[sx * x, 1.84, z] for sx in (1, -1) for x in np.linspace(.10, .20, 6) for z in np.linspace(-.09, .06, 9)]), .006); nube = np.r_[B_.en(X, Y, .004).reshape(-1, 3), top]
    for sg, sep, y_, sem in ((1, .004, 1.56, 95), (-1, .0105, 1.50, 98)):
        p0, p1 = A([-sg * .150, 1.84, 0]), A([sg * .180, 1.40, 0]); P, F = cincha(nube, (p0 + p1) / 2, np.cross(p1 - p0, [0, 0, 1.]), sep, .018, 120); F = F * np.stack([1 + 0 * P[:, 0], suave(1.50, 1.70, P[:, 1]), 1 + 0 * P[:, 0]], -1); F /= np.linalg.norm(F, axis=1, keepdims=True); K.banda('Torso', cuero(CUERO * (1.05 if sg > 0 else .92), .006, .0115, [(s, .028, .0040) for s in np.arange(.04, 2, .13)], sem=sem, ancho_borde=1), P, F, .0250, .0056, 100)
        j = np.argmin(np.abs(P[:, 1] - y_) + 9 * (P[:, 2] < .02)); hebilla('Torso', P[j] + F[j] * .0068, F[j], P[(j + 2) % 120] - P[j - 2], 1.10, f'heb{sg}', .026)
    g_ = np.linspace(-1, 1, 41); P = saca(np.stack([.102 * np.sin(g_ * 1.75), 1.850 - .088 * np.cos(g_ * np.pi / 2)**1.1, .080 + .075 * np.cos(g_ * np.pi / 2)], -1), .012); K.tubo('Torso', cuero(CUERO_OSC, 0), P, .0052, 6, 44, tapa=False, detalle=.5)
    for i, u in enumerate(np.linspace(-.42, .42, 7)):
        p = P[int(round((u + 1) * 20))]; l = (.085 if i == 3 else .044) * (1 - .30 * abs(u)); B = saca(A([p + [0, -l * .5, .004], p + [0, -l, .004]]), .021); colmillo('Torso', [p + [0, .002, .003], (p + B[0]) / 2 + [0, 0, .003], B[0], B[1] + [0, 0, .008]], .0110 if i == 3 else .0072, i)
        if i < 6: m = P[int(round((u + .07 + 1) * 20))]; K.tubo('Torso', madera(CUERO * 1.3, 9), [m - [.010, 0, 0], m + [.010, 0, 0]], [.0095, .0095], 8, 2, clave='cuenta')
    for a0, y0, da, dy, L, w in ((-40, 1.66, -.6, -1, .120, .020), (-54, 1.67, -.5, -1, .105, .018), (40, 1.66, .6, -1, .120, .020), (54, 1.67, .5, -1, .105, .018), (-30, 1.44, -1, -.35, .080, .015), (30, 1.44, 1, -.35, .080, .015), (-30, 1.405, -1, -.35, .070, .014), (30, 1.405, 1, -.35, .070, .014)):
        d = A([da, dy]) / np.hypot(da, dy); brocha('Torso', lambda S, T: saca(B_.en(np.radians(a0) + (d[0] * S - d[1] * (T - w / 2)) / .19, y0 + d[1] * S + d[0] * (T - w / 2), .0), .0030), L, w, int(300 + a0 + y0 * 100)); fuera([0, 1.5, 0])
    fin('Correas_CazadorOrco', ('Torso', 'Neck'), dist=.05, oscuro=.42)

elif CUAL == 'hombrera':                           # -------- una sola, a la izquierda: dos placas de cuero grueso sobre piel; pintura en los dos brazos
    g = aqui('UpperArm_L'); eje = g(A([-.03, -.02, 0])); saca = piel('Torso', 'UpperArm_L')
    def placa(y0, y1, r0, r1, ang, cupula, h0):
        def f(U, V, h=0.0): a = np.radians(ang) * (2 * U - 1) + .05; r = r0 + (r1 - r0) * V**.8 - cupula * np.clip(1 - V, 0, 1)**2.4; y = y0 + (y1 - y0) * V - .018 * np.cos(a)**2 * V; q = saca(g(np.stack([-.012 + r * np.cos(a), y, -.010 + 1.04 * r * np.sin(a)], -1)), h0); n = q - eje; n /= np.linalg.norm(n, axis=-1, keepdims=True); return q + n * h
        return f
    PL = (placa(-.040, -.130, .148, .160, 80, 0, .022), [(u, .82) for u in (.06, .28, .5, .72, .94)], 7, 7, .088, 3), (placa(.128, -.062, .108, .165, 84, .054, .036), [(u, .88) for u in (.07, .28, .5, .72, .93)], 8, 11, 0, 11)
    for f, rs, sem, nv, l, s0 in PL:
        def pinta(S, T, Lu, Lv): return cuero(CUERO, .010, .0165, [(u * Lu, v * Lv, .0070) for u, v in rs], sem=sem, vetas=0)(S, T, Lu, Lv)
        K.tira('UpperArm_L', pinta, lambda U, V: f(U, V, .007), 22, nv, 1.15); fuera(eje); K.tira('UpperArm_L', cuero(CUERO_OSC, 0), lambda U, V: f(U, V), 12, 3, .3); fuera(eje); K.P[-1]['T'] = K.P[-1]['T'][:, ::-1]
        v = np.linspace(0, 1, 9); u = np.linspace(0, 1, 21); K.tubo('UpperArm_L', cuero(CUERO * 1.15, 0), np.r_[f(0 * v, v, .0035), f(u[1:], 0 * u[1:] + 1, .0035), f(0 * v[1:] + 1, v[::-1][1:], .0035), f(u[::-1][1:], 0 * u[1:], .0035)], .0062, 7, 72, tapa=False, detalle=.7)
        if not l: continue
        def cae(u, T, e): U = .02 + .96 * u; b = f(U, 0 * U + .97, -.004); d = b - f(U, 0 * U + .80, -.004); d /= np.linalg.norm(d, axis=-1, keepdims=True); return saca(b + d * T[..., None] * .95, .012 + e * .7 + .12 * T)
        mechon('UpperArm_L', cae, .42, l, s0, mez(PARDO, CLARO, A(.5))); fuera_piel(eje)
    nn = len(K.P); Pb = Polar(vec('UpperArm_L'), (0, 0), -.36, .06, (E['UpperArm_L'], sitio('UpperArm_L')), 1.6); s2 = piel('UpperArm_L')
    for i, (y, a0, L, w) in enumerate(((-.205, 25, .150, .022), (-.240, 32, .135, .021), (-.275, 26, .115, .018))): brocha('UpperArm_L', lambda S, T: s2(g(Pb.en(np.radians(a0) + S / .095, y - T - .10 * S, .0)), .0050), L, w, 420 + i); fuera(g(A([0, y, 0])))
    for i, p in enumerate(K.P): p['espejo'] = True if i >= nn else 'no'      # la hombrera, solo a la izquierda
    fin('Hombrera_CazadorOrco', ('UpperArm_L',), dist=.06)

elif CUAL == 'brazales':                           # -------- cuero rígido con cordones cruzados, vueltas en la muñeca y piel en los dos cabos
    g = aqui('Forearm_L'); Pb = Polar(vec('Forearm_L'), (0, 0), -.33, .06, (E['Forearm_L'], sitio('Forearm_L')), 1.6); eje = g(A([0, -.16, 0])); F_ = lambda a, y, h=0.0: g(Pb.en(a, y, h))
    mechon('Forearm_L', lambda u, T, e: F_(2 * np.pi * u - np.pi / 2, -.080 + T * .92, .009 + e * .8 + .26 * T), .42, .062, 4, CLARO); fuera_piel(g(A([0, -.05, 0]))); mechon('Forearm_L', lambda u, T, e: F_(2 * np.pi * u - np.pi / 2, np.maximum(-.272 - T * .9, -.327), .010 + e * .8 + .26 * T), .34, .048, 9, PARDO * 1.1); fuera_piel(g(A([0, -.28, 0])))
    K.tira('Forearm_L', cuero(CUERO * .95, .008, .014, sem=5), lambda U, V: F_(2 * np.pi * U - np.pi / 2, -.072 - .150 * V, .0135 + .003 * np.abs(2 * V - 1)**6), 26, 8); fuera(eje)
    for y in (-.074, -.220): u = np.linspace(0, 1, 25); K.tubo('Forearm_L', cuero(CUERO * 1.15, 0), F_(2 * np.pi * u, 0 * u + y, .0150), .0050, 6, 26, tapa=False, clave='ribete')
    K.tira('Forearm_L', vendaje(CUERO * .85, .014, .2, 3), lambda U, V: F_(2 * np.pi * V - np.pi / 2, -.222 - .056 * U, .0095 + .0035 * np.abs(np.sin(U * 10 + V * 3))), 9, 22); fuera(eje)
    for a0 in (0, np.pi):                          # cordón en zigzag por fuera
        t = np.linspace(0, 1, 9); K.tubo('Forearm_L', cuero(CUERO * .55, 0), F_(a0 + .42 * (np.arange(9) % 2 * 2 - 1), -.088 - .118 * t, .0175), .0032, 5, 32, detalle=.5)
        for i in range(9): c = F_(A(a0 + .42 * (i % 2 * 2 - 1)), A(-.088 - .118 * t[i]), .0160); n = c - F_(A(a0 + .42 * (i % 2 * 2 - 1)), A(-.088 - .118 * t[i]), -.02); n /= np.linalg.norm(n); K.tubo('Forearm_L', metal(), [c - n * .002, c + n * .0035], [.0058, .0045], 7, 1, clave='ojal', detalle=.6)
    for p in K.P: p['espejo'] = True
    fin('Brazal_CazadorOrco', ('Forearm_L', 'hand_L'), dist=.04)

elif CUAL in ('falda', 'cinturon'):
    B_ = Polar(vec('Torso', 'Thigh_L', 'Thigh_R'), (0, .025), .70, 1.45, suav=2.6); ALTO_ = 1.268
    def tela(a, d, capa=0):
        a, d = np.broadcast_arrays(A(a, float), A(d, float)); y = ALTO_ - d; t = np.clip(d / .42, 0, 1.4); pl = np.sin(11 * a + 1.4 * np.sin(3 * a) + capa * 1.7) * .6 + np.sin(19 * a + 1 + capa) * .4; r = np.maximum(B_(a, np.maximum(y, 1.06)), B_(a, y) + .004) + .012 + .009 * capa + .045 * t + .012 * suave(0, .10, d) * np.maximum(0, np.cos(a))**2 + (.0025 + .015 * t**.8) * pl; return np.stack([r * np.sin(a), y, .025 + r * np.cos(a)], -1)
    if CUAL == 'falda':                            # -------- paño a jirones y, encima, otro más largo delante y detrás
        LU = 1.34; r = np.random.default_rng(5); hue = []
        for _ in range(8): x, y, w, h = r.uniform(.04, LU - .04), r.uniform(.24, .34), r.uniform(.006, .014), r.uniform(.010, .026); hue.append([(x + w * k * np.cos(q), y + h * k * np.sin(q)) for q, k in zip(np.arange(7) * 2 * np.pi / 7, r.uniform(.6, 1.25, 7))])
        K.recorte('Torso', trapo(FALDON3 * .82, 75, .8), lambda S, T: tela((S / LU - .5) * 2 * np.pi, T), [(0, 0)] + rasgado(23, LU, lambda u: .390 - .03 * np.cos(4 * np.pi * u), .080, 37) + [(LU, 0)], LU, .56, .027, hue); fuera([0, 1.05, 0])
        for c, w, l, sem in ((0, .30, .500, 41), (np.pi, .62, .430, 43)): L2 = w * .52; K.recorte('Torso', trapo(FALDON3 * 1.12, sem, .8), lambda S, T: tela(c + w * (2 * S / L2 - 1), T, 1), [(0, 0)] + rasgado(6 if c == 0 else 11, L2, lambda u: l + .05 * np.sin(np.pi * u), .085, sem, False) + [(L2, 0)], L2, l + .16, .025); fuera([0, 1.05, 0])
        for g_, l, r_ in ((-24, .080, .0100), (-13, .115, .0125), (-1, .150, .0150), (11, .120, .0125), (22, .085, .0100)):      # colmillos, cosidos al paño
            ga = np.radians(g_); n = A([np.sin(ga), 0, np.cos(ga)]); q = lambda y, k: tela(ga, 1.268 - y, 1) + n * k; y0 = 1.170 - .018 * np.cos(ga * 3); K.tubo('Torso', cuero(CUERO_OSC, 0), [q(y0 + .075, .006), q(y0 - .010, .013)], .0036, 5, 3, detalle=.5); colmillo('Torso', [q(y0 - .010, .015), q(y0 - .010 - l * .35, .022), q(y0 - .010 - l * .72, .022), q(y0 - .010 - l, .017) + A([-.10 * np.sin(ga) * l, 0, 0])], r_, int(g_ + 90))
        fin('Falda_CazadorOrco', ('Torso', 'Thigh_L', 'Thigh_R'), dist=.07, oscuro=.48)
    else:                                          # -------- rollo de piel, cinto grabado con hebilla, cuchillo, zurrones y un colmillo grande
        a = np.linspace(-np.pi, np.pi, 241); H = np.concatenate([tela(a, 0 * a + d, 1) for d in np.arange(-.05, .05, .006)]); C = [0, 1.268, .025]; P, F = cincha(H, C, [0, 1, .03], .012, .045, 120); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        def aro(u, k): i = (A(u) % 1) * 120; return np.stack([np.interp(i, np.arange(121), k[:, j]) for j in range(3)], -1)
        for sube, l, s0 in ((1, .060, 13), (-1, .078, 19)): mechon('Torso', lambda u, T, e: aro(u, P) + aro(u, F) * (-.010 + .7 * e + .34 * T)[..., None] + A([0, 1., 0]) * (sube * (.020 + .92 * T))[..., None], L, l, s0, mez(PARDO, CLARO, A(.65)), .0100); fuera_piel(C)
        def greca(S, T, Lu, Lv): q = np.abs(((S / .046) % 1) - .5) * 2; e = T / Lv; return np.maximum(suave(.11, .05, np.abs(e - .26 - .48 * q)), suave(.11, .05, np.abs(e - .74 + .48 * q)))
        K.banda('Torso', cuero(CUERO * .95, .008, .012, (), greca, sem=109, ancho_borde=1), P, F, .0360, .0080, 96); P2 = P + F * .009
        en = lambda g_: int(np.argmin(np.abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(P[:, 0], P[:, 2] - .025) - np.radians(g_))))))))
        j = en(-10); hebilla('Torso', P2[j] + F[j] * .002, F[j], P[j + 1] - P[j - 1], 1.75, 'hebc', .030)
        for g_, k in ((-78, 1.02), (-112, 1.15), (112, 1.30)):      # zurrones
            j = en(g_); n = F[j] * [1, 0, 1]; n /= np.linalg.norm(n); x = np.cross([0, 1., 0], n); c = tela(np.arctan2(P[j][0], P[j][2] - .025), .105, 1) + n * .036; zurron('Torso', c, x, n, k, int(g_) + 7); fuera(c)
            for s in (1, -1): K.banda('Torso', cuero(CUERO * .8, .004, 0, ancho_borde=1), [c + x * s * .036 * k + A([0, .052 * k, 0]) - n * .004, c + x * s * .036 * k + A([0, .085 * k, 0]) - n * .012, P2[j] + x * s * .036 * k + n * .001, P2[j] + x * s * .036 * k + A([0, .040, 0]) - n * .010], [n] * 4, .0100, .0035, 8, clave='tirante')
        j = en(52); n = F[j] * [1, 0, 1]; n /= np.linalg.norm(n); x = np.cross([0, 1., 0], n); o = P2[j] + n * .016; d = -.42 * x * -1 + A([0, -1., 0]) + n * .10; d /= np.linalg.norm(d); lado = np.cross(d, n); lado /= np.linalg.norm(lado)      # cuchillo en su vaina, cruzado en el cinto
        K.tubo('Torso', cuero(CUERO * .80, 0, sem=51), [o - d * .015, o + d * .06, o + d * .15, o + d * .205 + lado * .006, o + d * .225 + lado * .010], [.0085, .0085, .0078, .0055, .0015], 10, 10, plano=(lado, 2.7), clave='vaina')
        for t in (.000, .075, .170): K.tubo('Torso', vendaje(CUERO * 1.15, .006), [o + d * (t - .007), o + d * (t + .007)], .0100 - .008 * t, 10, 2, plano=(lado, 2.6), clave=f'abr{t}')
        K.tubo('Torso', metal(), [o - lado * .030 - d * .022, o + lado * .030 - d * .022], [.0060, .0060], 7, 3, clave='guarda'); K.tubo('Torso', vendaje(CUERO * .7, .008, .2), [o - d * .022, o - d * .075, o - d * .120], [.0110, .0125, .0110], 9, 8, clave='mango'); K.tubo('Torso', hueso(3), [o - d * .118, o - d * .132, o - d * .142], [.0135, .0145, .0060], 9, 4, clave='pomo')
        for g_, l, r_ in ((-46, .135, .0165), (-57, .100, .0125)):
            j = en(g_); n = F[j] * [1, 0, 1]; ga = np.arctan2(P[j][0], P[j][2] - .025); q = lambda y, k: tela(ga, 1.268 - y, 1) + n * k; y0 = 1.236; K.tubo('Torso', cuero(CUERO_OSC, 0), [P2[j] + n * .004, q(y0 - .012, .022)], .0040, 5, 3, detalle=.5); colmillo('Torso', [q(y0 - .010, .024), q(y0 - .010 - l * .35, .034), q(y0 - .010 - l * .72, .034) + [l * .06, 0, 0], q(y0 - .010 - l, .028) + [l * .24, 0, 0]], r_, 30)
        HU['tela'] = [(tela(*np.meshgrid(np.linspace(-np.pi, np.pi, 73), np.linspace(-.08, .3, 8))).reshape(-1, 3), A([[i * 73 + j, i * 73 + j + 1, (i + 1) * 73 + j + 1] for i in range(7) for j in range(72)] + [[i * 73 + j, (i + 1) * 73 + j + 1, (i + 1) * 73 + j] for i in range(7) for j in range(72)]))]
        fin('Cinturon_CazadorOrco', ('tela',), dist=.04)

elif CUAL == 'carcaj':                             # -------- grande, a la espalda, con la boca hacia el hombro derecho
    B_ = Polar(vec('Torso'), (0, .012), 1.10, 1.86, suav=2.6); fondo = lambda x, y: -max(.0, float(np.max([-B_.en(A(a), A(y))[2] for a in np.linspace(np.pi - .9, np.pi + .9, 19) if abs(B_.en(A(a), A(y))[0] - x) < .07] or [.12])))
    a, b = A([.115, 1.235, 0]), A([-.165, 1.800, 0]); zs = [fondo(*(a + (b - a) * t)[:2]) for t in np.linspace(0, .9, 8)]; a[2] = b[2] = min(zs) - .062; L = np.linalg.norm(b - a); d = (b - a) / L; x = np.cross(d, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(d, x); C = lambda U, r, t: a + d * (t * L)[..., None] + r[..., None] * (x * np.cos(2 * np.pi * U)[..., None] + y * np.sin(2 * np.pi * U)[..., None]); R_ = lambda t: .0560 + .0170 * t + .0014 * np.sin(t * 23)
    def zig(S, T, Lu, Lv): q = np.abs(((S / Lu * 9) % 1) - .5) * 2; e = T / Lv; z = np.maximum(suave(.10, .05, np.abs(e - .24 - .52 * q)), suave(.10, .05, np.abs(e - .76 + .52 * q))); return np.maximum(z, suave(.05, .025, np.minimum(np.abs(e - .10), np.abs(e - .90))))
    K.tira('Torso', cuero(CUERO * 1.10, 0, sem=3), lambda U, V: C(U, R_(V), V), 22, 10, da_vuelta=False); K.tira('Torso', cuero(CUERO_OSC * .5, 0), lambda U, V: C(U, R_(1 - V * .35) - .006, 1 - V * .35), 16, 2, .3); K.tira('Torso', cuero(CUERO_OSC * .4, 0), lambda U, V: C(U, .066 * (1 - V) + .001, 0 * V + .66), 16, 1, .2); K.tira('Torso', cuero(CUERO_OSC, 0), lambda U, V: C(U, .0575 * V + .0005, .012 - .012 * V), 16, 2, .5)
    for t0, t1 in ((.0, .10), (.86, 1.0)): K.tira('Torso', cuero(CUERO * .95, .004, 0, (), zig, sem=11, ancho_borde=1), lambda U, V: C(U, R_(t0 + (t1 - t0) * V) + .0036, t0 + (t1 - t0) * V), 22, 2, 1.3)
    U = np.linspace(0, 1, 25)
    for t in (.003, .10, .86, .998): K.tubo('Torso', cuero(CUERO * 1.05, 0), C(U, R_(0 * U + t) + .0035, 0 * U + t), .0046, 6, 24, tapa=False, clave='aro')
    for t0, t1 in ((.16, .34), (.34, .16), (.38, .56), (.56, .38), (.60, .78), (.78, .60)): t = t0 + (t1 - t0) * (.5 - .5 * np.cos(2 * np.pi * U)); P = C(U, R_(t) + .0010 + .0015 * (t0 > t1), t); F = P - C(U, 0 * U + .001, t); K.banda('Torso', cuero(CUERO * .85, .003, sem=int(t0 * 70), ancho_borde=1), P, F, .0085, .0036, 24)
    for i, (r, w, l, dl) in enumerate(((.036, .3, .165, .05), (.040, 1.4, .190, -.03), (.036, 2.4, .150, .04), (.040, 3.4, .180, -.05), (.037, 4.4, .160, .02), (.038, 5.4, .195, -.02), (.004, 0, .205, 0))):      # flechas de pluma ancha
        o = a + d * (.68 * L) + r * (x * np.cos(w) + y * np.sin(w)); e = d + .10 * (x * np.cos(w) + y * np.sin(w)) + dl * .3 * x; e /= np.linalg.norm(e); l = l + .32 * L; K.tubo('Torso', madera(CUERO * 1.15, 5), [o, o + e * l], [.0050, .0048], 6, 1, clave='asta', detalle=.8); K.tubo('Torso', hueso(2), [o + e * (l - .006), o + e * (l + .012)], [.0062, .0066], 6, 1, clave='culatin'); K.tubo('Torso', vendaje(CUERO_OSC, .003), [o + e * (l - .125), o + e * (l - .108)], [.0060, .0060], 6, 2, clave='hilo')
        s = np.cross(e, x); s /= np.linalg.norm(s); z = np.cross(e, s)
        for j in range(3):
            q = w + j * 2.094; n = s * np.cos(q) + z * np.sin(q); c = [(0, 0), (.006, .006), (.020, .0135), (.045, .0165), (.066, .0170), (.069, .0110), (.074, .0165), (.090, .0160), (.104, .0125), (.100, 0)]; B = o + e * (l - .112); K.recorte('Torso', pluma(sem=4), lambda S, T: B + e * S[..., None] + n * (T * 1.35 + .003)[..., None] + np.cross(e, n) * (.0025 * np.sin(S * 40 + i))[..., None], c, .106, .019, .016, detalle=1.2, clave='pluma')
    fin('Carcaj_CazadorOrco', ('Torso',), dist=.05)

elif CUAL == 'arco':                               # -------- ejes del puño: y arriba, z hacia donde se dispara. Tres mallas: el estudio dobla las palas
    EJE = Pch([0, .045, .090, .140, .200, .280, .360, .440, .510, .560, .583, .615, .670], [.000, .002, .010, .018, .018, .004, -.022, -.060, -.100, -.128, -.134, -.128, -.100]); r = lambda y: np.interp(y, [0, .05, .09, .14, .22, .36, .50, .583, .62, .67], [.0155, .0165, .0175, .0175, .0165, .0145, .0120, .0100, .0085, .0030]) + .0009 * np.sin(y * 70)
    y = np.linspace(-.088, .088, 9); K.tubo('ArcoCentro', vendaje(CUERO, .0125, .2), np.stack([0 * y, y, EJE(np.abs(y))], 1), r(np.abs(y)) * 1.16, 12, 14)
    for s, h in ((1, 'ArcoArriba'), (-1, 'ArcoAbajo')):
        y = np.linspace(.078, .670, 22); K.tubo(h, madera(A([.34, .225, .14]), 3), np.stack([.003 * np.sin(y * 24) * (y < .55), s * y, EJE(y)], 1), r(y), 10, 26, plano=([1, 0, 0], 1.22), clave='pala')
        for y0, y1, e in ((.084, .118, .0055), (.205, .262, .0036), (.330, .352, .0030), (.430, .452, .0030), (.535, .575, .0032)): y = np.linspace(y0, y1, 5); K.tubo(h, vendaje(CUERO * (.75 if y0 < .2 else 1.05), .0075, .1), np.stack([0 * y, s * y, EJE(y)], 1), r(y) + e, 10, 7, clave=f'venda{y0}')
        K.tubo(h, hueso(3), [[0, s * .100, EJE(.10) + .006], [0, s * .140, EJE(.14) + .022], [0, s * .185, EJE(.185) + .036], [0, s * .250, EJE(.25) + .062]], [.0150, .0165, .0120, .0012], 9, 12, plano=([1, 0, 0], .85), clave='pua')
        for x_ in (1, -1): K.tubo(h, hueso(5), [[x_ * .010, s * .236, EJE(.236)], [x_ * .024, s * .250, EJE(.25) + .006], [x_ * .034, s * .275, EJE(.27) + .016]], [.0080, .0055, .0008], 7, 6, clave='pua2')
    exporta(SAL, K.monta('Arco_CazadorOrco', TAM, dist=.02, muestras=MU, nombres={'ArcoCentro': 'Arco_Centro', 'ArcoArriba': 'Arco_Arriba', 'ArcoAbajo': 'Arco_Abajo'}), 90)
print(SAL, os.path.getsize(SAL) // 1024, 'KB')
