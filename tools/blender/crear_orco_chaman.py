"""Equipo del orco chamán, pieza a pieza: pieles, huesos, colmillos y pintura de guerra. Hecho a la medida del cuerpo de orco.

    python tools/blender/crear_orco_chaman.py pieles|hombreras|brazales|cinturon|falda|botas|baculo referencias/cuerpo_orco.npz salida.glb [rapido] [mira]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from esqueleto_base import *

PARDO, CLARO, FALDON2 = A([.40, .315, .225]), A([.56, .465, .345]), A([.275, .195, .140])


def pintura(sem=0):
    """Pintura de guerra: blanco de arcilla gastado, deja ver la piel."""
    def f(S, T, Lu, Lv): a, b = r2(S, T * .25, 260, sem), r2(S, T, 60, sem + 3); c = mez(np.ones(S.shape + (1,)) * A([.80, .79, .72]), A([.42, .47, .32]), .65 * suave(.56, .72, a * .6 + b * .4)); return c, 0 * S, 0 * S, .85 + 0 * S
    return f


def brocha(h, f, L, w, sem):
    """Trazo de brocha con los cabos deshilachados. f(s, t) → puntos sobre la piel, con s a lo largo."""
    r = np.random.default_rng(sem); n = 5; t = np.linspace(0, w, n)
    c = [(L * r.uniform(0, .06) if i % 2 else L * r.uniform(.10, .22), y) for i, y in enumerate(t[::-1])] + [(L * .5, w * r.uniform(-.06, .08))] + [(L * (1 - r.uniform(0, .06)) if i % 2 else L * (1 - r.uniform(.10, .25)), y) for i, y in enumerate(t)] + [(L * .5, w * r.uniform(.92, 1.06))]
    K.recorte(h, pintura(sem), f, c, L, w, .012)


def colmillo(h, P, r, sem=0, **k):
    """Diente curvo con casquillo de cuero en la raíz."""
    P = A(P); K.tubo(h, hueso(sem), P, [r * .85, r, r * .72, r * .06], 8, 9, **k); d = P[1] - P[0]; K.tubo(h, vendaje(CUERO * .9, .005), [P[0] - d * .10, P[0] + d * .12, P[0] + d * .42], [r * .75, r * 1.18, r * 1.12], 8, 4, detalle=.7)


def calavera(h, C, H, ejes, cuernos=(), sem=0):
    """Calavera de carnero. C: coronilla; H: largo; ejes: columnas (derecha, arriba, frente)."""
    C, R = A(C, float), A(ejes, float); tt = [0, .03, .10, .20, .34, .46, .60, .75, .90, .97, 1]
    ax, az, cz = [lambda t, y=y: np.interp(t, tt, y) * H for y in ([0, .13, .235, .285, .330, .285, .185, .135, .125, .085, 0], [0, .11, .215, .265, .255, .220, .165, .125, .095, .060, 0], [-.04, -.03, -.01, 0, .02, .03, .045, .05, .045, .035, .03])]
    def pozo(x, t, a):
        d = np.cos(a) > -.05; o = suave(1.15, .70, np.hypot((np.abs(x) - .215 * H) / (.080 * H), (t - .365 - .10 * (np.abs(x) / H - .215)) / .075)) * d; w = .062 * suave(.55, .75, t) * suave(.97, .80, t) + 1e-4; n = suave(1.1, .6, np.abs(np.abs(x) - .030 * H) / (w * H * .62)) * (t > .56) * (t < .96) * (np.cos(a) > .2); return o, n
    def f(U, V):
        t = V; a = 2 * np.pi * U + np.pi; x = ax(t) * np.sin(a); z = az(t) * np.cos(a) + cz(t); o, n = pozo(x, t, a); ceja = .030 * H * np.exp(-((t - .275) / .030)**2) * np.exp(-((np.abs(x) / H - .20) / .09)**2) * (np.cos(a) > 0); z = z - .13 * H * o - .06 * H * n + ceja; x = x * (1 - .10 * o); return C + np.stack([x, -t * H, z], -1) @ R.T
    def pinta(S, T, Lu, Lv):
        a = 2 * np.pi * S / Lu + np.pi; q = np.linspace(0, 1, 80); arco = np.r_[0, np.cumsum(np.hypot(np.diff(q) * H, np.diff(az(q))))]; t = np.interp(T / Lv, arco / arco[-1], q); x = ax(t) * np.sin(a); o, n = pozo(x, t, a); b, c_ = r2(S, T, 38 / (H / .2), sem), r2(S, T, 330, sem + 3); col = mez(np.ones(S.shape + (1,)) * A([.76, .69, .55]), A([.45, .345, .22]), .75 * suave(.50, .72, b)); g = suave(.0016, .0004, np.abs(x + .008 * np.sin(t * 40))) * (t < .5) * (np.cos(a) > 0); col = mez(col, A([.10, .07, .05]), np.clip(1.25 * o + 1.1 * n + .7 * g, 0, 1)); return col, .0010 * (c_ - .5) - .001 * g, 0 * S, .62 + .2 * o
    K.tira(h, pinta, f, 44, 40, 1.3); fuera(C + R @ [0, -.45 * H, 0])
    for s in (1, -1):
        for i in range(4): x = s * (.060 + .012 * i) * H; t = .93 - .075 * i; p = C + R @ [x * 1.25, -t * H, .02 * H]; K.tubo(h, hueso(sem + i), [p, p + R @ [0, -.055 * H, 0]], [.020 * H, .012 * H], 5, 2, detalle=.5, clave='diente')
        for c in cuernos:
            P = C + (A(c[0]) * [s, 1, 1] * H) @ R.T; L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
            def cuerno(S, T, Lu, Lv): q = S / .011 + .25 * np.sin(T / Lv * 2 * np.pi); an = np.abs(np.sin(q * np.pi)); b = r2(S * .3, T, 240, sem + 9); c2 = np.ones(S.shape + (1,)) * A([.36, .275, .19]) * (.55 + .55 * an + .5 * (b - .5) - .30 * S / Lu)[..., None]; return c2, .0022 * an * (1 - .7 * S / Lu), 0 * S, .5 + 0 * S
            K.tubo(h, cuerno, P, A(c[1]) * H, 9, 22, clave='cuerno'); K.tubo(h, vendaje(CUERO, .010, .2), P[:1] + (P[1] - P[0]) * A([[.02], [.25], [.45]]), A(c[1][:1]) * H * [1.16, 1.15, 1.06], 9, 5, clave='atado')


if CUAL == 'pieles':                               # -------- manto de pieles, correa, broches, collar de colmillos y pintura en el pecho
    B_ = Polar(vec('Torso'), (0, .012), 1.10, 1.86, suav=2.6); saca = piel('Torso', 'Neck')
    q = np.linspace(-np.pi, np.pi, 121); Y, X = np.meshgrid(np.linspace(1.28, 1.80, 56), q, indexing='ij'); nube = B_.en(X, Y, .004).reshape(-1, 3); top = saca(A([[sx * x, 1.84, z] for sx in (1, -1) for x in np.linspace(.10, .20, 6) for z in np.linspace(-.09, .06, 9)]), .006); nube = np.r_[nube, top]
    p0, p1 = A([-.150, 1.84, 0]), A([.180, 1.40, 0]); P, F = cincha(nube, (p0 + p1) / 2, np.cross(p1 - p0, [0, 0, 1.]), .004, .018, 120); F = F * np.stack([1 + 0 * P[:, 0], suave(1.50, 1.70, P[:, 1]), 1 + 0 * P[:, 0]], -1); F /= np.linalg.norm(F, axis=1, keepdims=True); K.banda('Torso', cuero(CUERO * 1.02, .006, .0115, [(s, .029, .0042) for s in np.arange(.04, 2, .11)], sem=95, ancho_borde=1), P, F, .0255, .0056, 100)
    atras = lambda y, w, e0: (lambda u, T, e: B_.en(np.pi + w * (2 * u - 1), y - T * .97 - .05 * (1 - np.abs(2 * u - 1)), .012 + e0 + e + .20 * T))
    for i, (y, w, l) in enumerate(((1.470, .42, .135), (1.545, .72, .135), (1.620, 1.02, .130), (1.690, 1.20, .125), (1.750, 1.25, .115))): mechon('Torso', atras(y, w, .004 * i), 2 * w * .20, l, 40 + i, mez(PARDO, CLARO, A([.55, .15, .45, .10, .35][i])), .0110); fuera_piel([0, y, .05])      # la espalda, en pico
    for i, (y, a0, w, l) in enumerate(((1.545, 44, .20, .140), (1.625, 43, .23, .130), (1.700, 42, .25, .120))): mechon('Torso', lambda u, T, e: B_.en(np.radians(a0) + w * (2 * u - 1), y - T * .97, .010 + .004 * i + e + .16 * T), 2 * w * .21, l, 60 + i, mez(PARDO, CLARO, A([.5, .1, .4][i])), .0110); fuera_piel([0, y, 0])      # caída sobre el pecho izquierdo
    ab = np.radians(30)
    for i, (r0, k, y0, l, s0) in enumerate(((.185, 1.34, 1.775, .135, 1), (.150, 1.24, 1.815, .120, 7), (.122, 1.12, 1.848, .105, 13))):      # vueltas sobre los hombros, abiertas delante
        def cae(u, T, e): a = ab + (2 * np.pi - 2 * ab) * u; ca = np.cos(a); y = y0 - .050 * suave(-.2, 1, ca) + .010 * np.abs(np.sin(a)) - T * (.46 + .30 * np.abs(ca)); r = r0 + e + .85 * T + .006 * np.sin(23 * a + i); return saca(np.stack([r * k * np.sin(a), y, -.004 + r * ca], -1), .012 + .009 * i + .10 * T + e)
        mechon('Torso', cae, .80 + .25 * (2 - i), l, s0, mez(PARDO, CLARO, A([.05, .45, .15][i])), .0105); fuera_piel([0, 1.60, 0])
    for s in (1, -1):                              # broches de hierro que sujetan el manto
        c = saca(A([[s * .118, 1.735, .20]]), .034)[0]; n = c - A([s * .07, 1.66, 0]); n /= np.linalg.norm(n); K.tubo('Torso', hierro(sem=15, canto=False, tono=NEGRO * 1.7), [c - n * .010, c, c + n * .006, c + n * .009], [.034, .036, .030, .012], 14, 5, clave='broche'); K.tubo('Torso', hierro(sem=17, canto=False, tono=NEGRO * 1.7), [c + n * .006, c + n * .016], [.011, .006], 8, 3, clave='boton')
    for j, (caida, sep, nd, l0) in enumerate(((.115, .010, 9, .040), (.215, .014, 5, .070))):      # dos vueltas de collar
        g_ = np.linspace(-1, 1, 41); P = saca(np.stack([(.098 + .018 * j) * np.sin(g_ * 1.75) * (1 - .05 * j), 1.845 - caida * np.cos(g_ * np.pi / 2)**1.1 * 1.0, .10 + .12 * np.cos(g_ * np.pi / 2)], -1), sep); K.tubo('Torso', cuero(CUERO_OSC, 0), P, .0050, 6, 44, tapa=False, detalle=.5)
        for i, u in enumerate(np.linspace(-.62, .62, nd)):
            k = int(round((u + 1) * 20)); p = P[k]; l = l0 * (1 - .45 * abs(u)) * (1.45 if i == nd // 2 else 1); B = saca(A([p + [0, -l * .5, .02], p + [0, -l, .02]]), sep + .003); colmillo('Torso', [p + [0, .002, .003], (p + B[0]) / 2 + [0, 0, .003], B[0], B[1] + [0, 0, .008]], .0062 + .0022 * j + .002 * (i == nd // 2), i)
            if i < nd - 1: m = P[int(round((u + .62 / (nd - 1) + 1) * 20))]; K.tubo('Torso', hueso(9), [m - [.007, 0, 0], m + [.007, 0, 0]], [.0088, .0088], 8, 2, clave='cuenta')
    def trazo(a0, y0, da, dy, L, w, sem): d = A([da, dy]) / np.hypot(da, dy); brocha('Torso', lambda S, T: saca(B_.en(np.radians(a0) + (d[0] * S - d[1] * (T - w / 2)) / .19, y0 + d[1] * S + d[0] * (T - w / 2), .0), .0030), L, w, sem); fuera([0, 1.5, 0])
    for a0, y0, da, dy, L, w in ((-34, 1.655, -1, .25, .115, .017), (-33, 1.622, -1, .12, .125, .017), (-34, 1.589, -1, 0, .105, .015), (-9, 1.455, -1, -.5, .070, .013), (9, 1.455, 1, -.5, .070, .013), (-9, 1.420, -1, -.5, .062, .012), (9, 1.420, 1, -.5, .062, .012), (-9, 1.385, -1, -.5, .052, .011), (9, 1.385, 1, -.5, .052, .011)): trazo(a0, y0, da, dy, L * 1.12, w * 1.35, int(300 + a0 + y0 * 100))
    fin('Pieles_ChamanOrco', ('Torso', 'Neck'), dist=.06, oscuro=.42)

elif CUAL == 'hombreras':                          # -------- la piel cae sobre el hombro; trazos blancos en el brazo
    g = aqui('UpperArm_L'); eje = g(A([-.03, -.02, 0])); saca = piel('Torso', 'UpperArm_L')
    for i, (y, r, ang, l) in enumerate(((-.030, .105, 98, .125), (.030, .092, 102, .125), (.078, .060, 108, .120), (.108, .030, 112, .110))):
        def cae(u, T, e): a = np.radians(ang) * (2 * u - 1) + .05; q = r + T * (.62 if i > 1 else .25); return saca(g(np.stack([-.012 + q * np.cos(a), y - T * (.62 if i > 1 else .95) - .02 * np.cos(a)**2, -.010 + 1.04 * q * np.sin(a)], -1)), .013 + .005 * i + e + .13 * T)
        mechon('UpperArm_L', cae, .46 - .05 * i, l, 20 + i, mez(PARDO, CLARO, A([.45, .10, .40, .15][i])), .0105); fuera_piel(eje)
    Pb = Polar(vec('UpperArm_L'), (0, 0), -.36, .06, (E['UpperArm_L'], sitio('UpperArm_L')), 1.6); s2 = piel('UpperArm_L')
    for i, (y, a0, L, w) in enumerate(((-.185, 25, .150, .020), (-.222, 32, .135, .019), (-.258, 26, .115, .017), (-.300, 100, .090, .014))): brocha('UpperArm_L', lambda S, T: s2(g(Pb.en(np.radians(a0) + S / .095, y - T - .10 * S, .0)), .0028), L * 1.15, w * 1.35, 400 + i); fuera(g(A([0, y, 0])))
    for p in K.P: p['espejo'] = True
    fin('Hombrera_ChamanOrco', ('UpperArm_L',), dist=.06)

elif CUAL == 'brazales':                           # -------- cuero enrollado, cordones cruzados y piel en los dos cabos
    g = aqui('Forearm_L'); Pb = Polar(vec('Forearm_L'), (0, 0), -.33, .06, (E['Forearm_L'], sitio('Forearm_L')), 1.6); eje = g(A([0, -.16, 0])); F_ = lambda a, y, h=0.0: g(Pb.en(a, y, h))
    K.tira('Forearm_L', vendaje(CUERO * .95, .030, .3, 3), lambda U, V: F_(2 * np.pi * V - np.pi / 2, -.075 - .200 * U, .0085 + .0035 * np.abs(np.sin(U * 21 + V * 3))), 18, 22); fuera(eje)
    for s, f0 in ((1, 0), (-1, 1.2), (1, 3.14), (-1, 4.3)): t = np.linspace(0, 1, 40); K.tubo('Forearm_L', cuero(CUERO * .62, 0), F_(f0 + s * t * 4.2, -.085 - .18 * t, .0135), .0038, 5, 40, detalle=.5)
    mechon('Forearm_L', lambda u, T, e: F_(2 * np.pi * u - np.pi / 2, -.092 + T * .92, .010 + e * .8 + .22 * T), .42, .078, 4, CLARO); fuera_piel(g(A([0, -.05, 0]))); mechon('Forearm_L', lambda u, T, e: F_(2 * np.pi * u - np.pi / 2, np.maximum(-.262 - T * .9, -.327), .011 + e * .8 + .26 * T), .34, .060, 9, PARDO * 1.1); fuera_piel(g(A([0, -.28, 0])))
    for p in K.P: p['espejo'] = True
    fin('Brazal_ChamanOrco', ('Forearm_L', 'hand_L'), dist=.04)

elif CUAL in ('falda', 'cinturon'):
    B_ = Polar(vec('Torso', 'Thigh_L', 'Thigh_R'), (0, .025), .70, 1.45, suav=2.6); ALTO_ = 1.268
    def tela(a, d, capa=0):
        a, d = np.broadcast_arrays(A(a, float), A(d, float)); y = ALTO_ - d; t = np.clip(d / .42, 0, 1.4); pl = np.sin(9 * a + 1.2 * np.sin(2 * a) + capa * 1.7) * .6 + np.sin(16 * a + 2 + capa) * .4; r = np.maximum(B_(a, np.maximum(y, 1.06)), B_(a, y) + .004) + .012 - .006 * capa + .045 * t + .012 * suave(0, .10, d) * np.maximum(0, np.cos(a))**2 + (.0025 + .017 * t**.8) * pl; return np.stack([r * np.sin(a), y, .025 + r * np.cos(a)], -1)
    if CUAL == 'falda':                            # -------- cuero crudo a jirones, más largo delante, y delantal de piel detrás
        LU = 1.34; r = np.random.default_rng(12); hue = []
        for _ in range(9): x, y, w, h = r.uniform(.04, LU - .04), r.uniform(.24, .36), r.uniform(.006, .015), r.uniform(.010, .026); hue.append([(x + w * k * np.cos(q), y + h * k * np.sin(q)) for q, k in zip(np.arange(7) * 2 * np.pi / 7, r.uniform(.6, 1.25, 7))])
        K.recorte('Torso', trapo(FALDON2, 72, .8), lambda S, T: tela((S / LU - .5) * 2 * np.pi, T), [(0, 0)] + rasgado(21, LU, lambda u: .430 + .110 * np.exp(-((u - .5) / .085)**2) - .02 * np.cos(8 * np.pi * u), .085, 31) + [(LU, 0)], LU, .66, .027, hue); fuera([0, 1.05, 0])
        for i, (d0, w, l) in enumerate(((.190, .38, .135), (.115, .66, .135), (.040, .92, .130))): mechon('Torso', lambda u, T, e: tela(np.pi + w * (2 * u - 1), d0 + .97 * T + .05 * (1 - np.abs(2 * u - 1))) + (lambda n: n / np.linalg.norm(n, axis=-1, keepdims=True))(tela(np.pi + w * (2 * u - 1), d0) * [1, 0, 1] - [0, 0, .025]) * (.007 + .004 * i + e + .10 * T)[..., None], 2 * w * .21, l, 80 + i, mez(PARDO, CLARO, A([.45, .10, .35][i])), .0110); fuera_piel([0, 1.1, 0])
        for g_, l, r_ in ((-62, .125, .0135), (-44, .100, .0115), (-29, .150, .0150), (27, .155, .0150), (43, .105, .0115), (60, .130, .0135)):      # colmillos cosidos al faldón, para que se muevan con él
            ga = np.radians(g_); n = A([np.sin(ga), 0, np.cos(ga)]); q = lambda y, k: tela(ga, 1.268 - y) + n * k; y0 = 1.238; K.tubo('Torso', cuero(CUERO_OSC, 0), [q(y0 + .02, .012), q(y0 - .012, .020)], .0040, 5, 3, detalle=.5); s = np.sign(g_); lado = np.cross([0, 1., 0], n) * -s; colmillo('Torso', [q(y0 - .010, .022), q(y0 - .010 - l * .35, .030), q(y0 - .010 - l * .72, .030) + lado * l * .06, q(y0 - .010 - l, .026) + lado * l * .24], r_, int(g_ + 90))
        fin('Falda_ChamanOrco', ('Torso', 'Thigh_L', 'Thigh_R'), dist=.07, oscuro=.48)
    else:                                          # -------- rollo de piel, cinto, calavera, colmillos y zurrones
        a = np.linspace(-np.pi, np.pi, 241); H = np.concatenate([tela(a, 0 * a + d) for d in np.arange(-.05, .05, .006)]); C = [0, 1.268, .025]; P, F = cincha(H, C, [0, 1, .03], .012, .045, 120); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        def aro(u, k): i = (A(u) % 1) * 120; return np.stack([np.interp(i, np.arange(121), k[:, j]) for j in range(3)], -1)
        for sube, l, s0 in ((1, .066, 3), (-1, .085, 9)): mechon('Torso', lambda u, T, e: aro(u, P) + aro(u, F) * (-.010 + .7 * e + .34 * T)[..., None] + A([0, 1., 0]) * (sube * (.020 + .92 * T))[..., None], L, l, s0, mez(PARDO, CLARO, A(.5)), .0100); fuera_piel(C)
        K.banda('Torso', cuero(CUERO, .008, .013, [(s, .034, .0058) for s in np.arange(.03, L, .075)], sem=109, ancho_borde=1), P, F, .0340, .0080, 96); P2 = P + F * .009
        en = lambda g_: int(np.argmin(np.abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(P[:, 0], P[:, 2] - .025) - np.radians(g_))))))))
        j = en(0); calavera('Torso', P2[j] + A([0, .075, .028]), .165, np.stack([A([1, 0, 0]), A([0, .985, .17]), A([0, -.17, .985])], 1), (([[.20, -.10, -.02], [.40, -.02, -.02], [.52, .14, .02], [.50, .30, .08]], [.085, .070, .045, .006]),), 5)
        for g_, k, cl in ((-103, 1.30, 'z1'), (108, 1.18, 'z2')):      # zurrones
            j = en(g_); n = F[j] * [1, 0, 1]; n /= np.linalg.norm(n); x = np.cross([0, 1., 0], n); c = tela(np.arctan2(P[j][0], P[j][2] - .025), .105) + n * .040; sp = lambda v, e: np.sign(v) * np.abs(v)**e
            def bolsa(U, V, h=0.0): b, t = -2 * np.pi * U, np.pi * (V - .5); w = np.cos(t)**.45; ar = .0025 * np.sin(b * 6 + 3 * V) * np.cos(t); return c + x * (sp(np.cos(b), .62) * (.050 * k + h + ar) * w * (1 + .10 * np.sin(t)))[..., None] + n * (sp(np.sin(b), .7) * (.027 * k + h + ar) * w * (1 + .22 * np.sin(t)))[..., None] + A([0, 1., 0]) * (-np.sin(t) * (.055 * k + h))[..., None]
            K.tira('Torso', cuero(CUERO * .92, 0, sem=130 + int(g_)), bolsa, 22, 11); fuera(c); K.recorte('Torso', cuero(CUERO * 1.08, .005, .0085, [(.055 * k, .072 * k, .0055)], sem=140 + int(g_)), lambda S, T: c + x * ((S - .055 * k) * .98)[..., None] + n * (np.interp(T, [0, .02 * k, .04 * k, .10 * k], A([-.012, .024, .034, .038]) * k) + .004)[..., None] + A([0, 1., 0]) * (np.interp(T, [0, .02 * k, .04 * k, .10 * k], A([.060, .062, .052, -.010]) * k))[..., None], [(0, 0), (0, .060 * k), (.020 * k, .078 * k), (.055 * k, .088 * k), (.090 * k, .078 * k), (.110 * k, .060 * k), (.110 * k, 0)], .11 * k, .09 * k, .012); fuera(c)
            for s in (1, -1): K.banda('Torso', cuero(CUERO * .8, .004, 0, ancho_borde=1), [c + x * s * .036 * k + A([0, .052 * k, 0]) - n * .004, c + x * s * .036 * k + A([0, .085 * k, 0]) - n * .012, P2[j] + x * s * .036 * k + n * .001, P2[j] + x * s * .036 * k + A([0, .040, 0]) - n * .010], [n] * 4, .0100, .0035, 8, clave='tirante')
        HU['tela'] = [(tela(*np.meshgrid(np.linspace(-np.pi, np.pi, 73), np.linspace(-.08, .3, 8))).reshape(-1, 3), A([[i * 73 + j, i * 73 + j + 1, (i + 1) * 73 + j + 1] for i in range(7) for j in range(72)] + [[i * 73 + j, (i + 1) * 73 + j + 1, (i + 1) * 73 + j] for i in range(7) for j in range(72)]))]
        fin('Cinturon_ChamanOrco', ('tela',), dist=.04)

elif CUAL == 'botas':                              # -------- bota blanda atada con tiras cruzadas, piel en la caña y en el tobillo
    g = aqui('Shin_L'); X0, Yt, Z0 = sitio('Ankle_L'); Pb = Polar(vec('Shin_L'), (0, 0), -.545, .06, (E['Shin_L'], sitio('Shin_L')), 1.8); F_ = lambda a, d, h=0.0: g(Pb.en(a, -A(d, float), h)); eje = g(A([0, -.3, 0])); arr = lambda a, d: .0045 * np.sin(d * 130 + 1.6 * np.sin(a + 1) + .9 * np.sin(2 * a)) * suave(.10, .30, d)
    K.tira('Shin_L', cuero(CUERO * .78, 0, sem=2), lambda U, V: F_(2 * np.pi * U + np.pi, .060 + .460 * V, .011 + arr(2 * np.pi * U + np.pi, .060 + .460 * V)), 26, 22); fuera(eje)
    for s, f0 in ((1, .4), (-1, -.4), (1, 3.5), (-1, 2.7)):      # tiras cruzadas
        t = np.linspace(0, 1, 44); P = F_(f0 + s * t * 5.2, .170 + .29 * t, .0165 + .002 * (s > 0)); n = P - F_(f0 + s * t * 5.2, .170 + .29 * t, -.03); K.banda('Shin_L', cuero(CUERO * (1.12 if s > 0 else .98), .0035, 0, sem=int(20 + f0 * 3), ancho_borde=1), P, n, .0095, .0036, 44, detalle=.8)
    for d0, k, l, s0, c in ((.105, 1, .115, 5, .5), (.042, 1, .130, 8, .1), (.050, -.85, .070, 11, .6), (.415, 1, .080, 14, .4)): mechon('Shin_L', lambda u, T, e: F_(2 * np.pi * u + np.pi, d0 + (.93 if k > 0 else k) * T, .012 + e + (.24 if d0 < .4 else .42) * T), .54 if d0 < .4 else .40, l, s0, mez(PARDO, CLARO, A(c)), .0100); fuera_piel(g(A([0, -d0 - .02, 0])))
    e_ = 1.17
    def pie(U, V, h=0.0, z0=-.1005, z1=.170): z = z0 + (z1 - z0) * (.5 - .5 * np.cos(np.pi * U)); a = np.pi * V; w, t_ = I(an)(z) + .004 + h, np.minimum(I(al)(z), .108) + h - .010 + .012 * suave(.07, .12, z) * suave(.170, .150, z); t_ = t_ * (U > 0) if z0 < -.1 else t_; c, s_ = np.cos(a), np.sin(a); ar = .0025 * np.sin(z * 110 + 2 * c) * s_; return np.stack([X0 + e_ * (I(cx)(z) - w * np.sign(c) * np.abs(c)**.62), .010 + e_ * (t_ + ar) * np.abs(s_)**.80, Z0 + .006 + e_ * z], -1)
    dentro = [X0, .05, Z0 + .03]; K.tira('Ankle_L', cuero(CUERO * .84, 0, sem=31), pie, 28, 14); fuera(dentro); ez = lambda z: np.arccos(np.clip(1 - 2 * (z + .1005) / .2705, -1, 1)) / np.pi; v = np.linspace(.03, .97, 21)
    for za, zb in ((-.02, .045), (.045, -.02), (.060, .070)): P = pie(ez(za + (zb - za) * v), v, .003); n = P - A([X0, .02, Z0 + .02]); n[:, 2] *= .3; K.banda('Ankle_L', cuero(CUERO * 1.1, .0035, 0, ancho_borde=1), P, n, .0090, .0036, 20, detalle=.8)
    c = [pie(ez(z), .5, .004) for z in np.linspace(.075, .155, 7)]; K.tubo('Ankle_L', cuero(CUERO * .55, 0), c, .0035, 5, 8, detalle=.5)
    def suela(U, V): z = -.106 + .283 * (.5 - .5 * np.cos(np.pi * U)); w = (I(an)(np.clip(z * .97, -.100, .170)) + .0095) * np.sin(np.pi * np.clip(U, 0, 1))**.3; p = A([[-1, .016], [-1.03, .008], [-1, .0005], [0, .0005], [1, .0005], [1.03, .008], [1, .016]]); j = np.rint(V * 6).astype(int); return np.stack([X0 + e_ * (I(cx)(np.clip(z, -.1, .17)) + w * p[j, 0]), p[j, 1], Z0 + .006 + e_ * z], -1)
    K.tira('Ankle_L', cuero(CUERO_OSC * .7, 0, sem=33), suela, 18, 6, .7); fuera([X0, .08, Z0 + .03])
    for p in K.P: p['espejo'] = True
    fin('Bota_ChamanOrco', ('Shin_L', 'Ankle_L'), dist=.05, nombres={'Ankle_L': 'Bota_ChamanOrco_pie'})

elif CUAL == 'baculo':                             # -------- ejes de la mano: la vara en y; la calavera mira hacia +x
    h = 'Mano_Espada'; r = np.random.default_rng(4); y = np.linspace(-1.13, .50, 19); vara = np.stack([.013 * np.sin(y * 4.6 + .5) + .005 * np.sin(y * 13), y, .012 * np.sin(y * 3.7 + 2)], -1); vara[:, [0, 2]] *= suave(.09, .35, np.abs(y))[:, None]
    K.tubo(h, madera(A([.36, .255, .165]), 4), vara, .0150 + .0030 * np.sin(y * 21 + 1) * suave(.10, .25, np.abs(y)) + .003 * suave(-.9, -.4, y), 9, 70)
    for yy, s in ((-.62, 1), (-.30, -1), (.24, 1)): p = vara[np.argmin(np.abs(y - yy))]; K.tubo(h, madera(A([.33, .235, .15]), 7), [p, p + [s * .018, .012, .006], p + [s * .027, .026, .010]], [.0125, .0095, .0055], 7, 4, clave='nudo')
    for a, b, e in ((-.085, .095, .003), (.16, .42, .0045), (-.52, -.43, .0035), (-1.13, -1.07, .004)): q = np.linspace(a, b, 6); K.tubo(h, vendaje(CUERO * (1.05 if a > .1 else .85), .0125, .25), np.stack([np.interp(q, y, vara[:, i]) for i in range(3)], -1), .0185 + e, 10, 16)
    T0 = vara[-1]; K.tubo(h, vendaje(CUERO * .8, .010, .3), [T0 - [0, .07, 0], T0, T0 + [0, .04, 0], T0 + [.01, .075, 0]], [.0225, .0270, .0300, .0240], 10, 10)
    calavera(h, T0 + [.005, .205, 0], .255, np.stack([A([0, 0, -1.]), A([-.26, .966, 0]), A([.966, .26, 0])], 1), (([[.22, -.12, -.03], [.42, -.06, -.03], [.60, .10, 0], [.62, .32, .05], [.50, .48, .10]], [.088, .080, .062, .038, .006]),), 21)
    for i, (dx, dz, l) in enumerate(((.030, .036, .135), (.012, -.040, .150), (-.034, .012, .120), (-.028, -.022, .140))):      # plumas y cuentas colgadas
        p = T0 + [dx, -.010, dz]; q = p + A([dx * .5, -.055 - .012 * i, dz * .5]); K.tubo(h, cuero(CUERO_OSC, 0), [p - [dx * .4, 0, dz * .4], (p + q) / 2 + [dx * .1, 0, dz * .1], q], .0026, 5, 6, detalle=.5); K.tubo(h, hueso(i), [q + [0, .010, 0], q, q - [0, .010, 0]], [.0055, .0080, .0055], 7, 4, clave='cuenta'); n = A([dx, 0, dz]); n /= np.linalg.norm(n); w = np.cross(n, [0, 1., 0]); cont = [(0, .0), (.012, .008), (.040, .0160), (l * .55, .0175), (l * .60, .0110), (l * .66, .0165), (l * .85, .0125), (l, 0), (l * .85, -.0125), (l * .5, -.0175), (.035, -.0140), (.010, -.006)]
        for lado in (1, -1): K.recorte(h, lambda S, T, a, b: (lambda c, H, m, ru: (mez(c, A([.10, .075, .06]), suave(l * .55, l * .75, S)), H, m, ru))(*pluma(A([.60, .54, .46]), i)(S, np.abs(T - .0175), a, b)), lambda S, T: q + A([0, -1., 0]) * (S + .006)[..., None] + w * (T - .0175)[..., None] + n * (.0006 * lado + .006 * np.sin(S * 14) - .10 * np.abs(T - .0175))[..., None], [(s, t + .0175) for s, t in cont], l, .035, .012, clave=f'pluma{lado}'); fuera(q - n * lado * 9)
    exporta(SAL, K.monta('Baculo_ChamanOrco', TAM, dist=.03, muestras=MU), 90)
print(SAL, os.path.getsize(SAL) // 1024, 'KB')
