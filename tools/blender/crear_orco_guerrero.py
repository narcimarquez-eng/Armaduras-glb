"""Equipo del orco guerrero, pieza a pieza: hierro negro, cuero, cota de malla y piel. Hecho a la medida del cuerpo de orco.

    python tools/blender/crear_orco_guerrero.py coraza|hombreras|brazales|cinturon|falda|botas|hacha|escudo referencias/cuerpo_orco.npz salida.glb [rapido] [mira]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from esqueleto_base import *

NEGRO, PELAJE, FALDON = A([.345, .335, .330]), A([.50, .405, .290]), A([.255, .185, .135])
def hierro(rem=(), tajos=(), rot=(), borde=.0, sem=0, canto=True, oxido=.55, tono=NEGRO): return chapa(rem, tajos, rot, borde, sem, oxido, tono, canto)
grados = lambda a: np.degrees(np.angle(np.exp(1j * A(a))))


def mechon(h, f, Lu, l, sem, tono=PELAJE, ancho=.0085, capas=((1.0, 0.0, .80), (.80, .007, .97), (.56, .013, 1.14))):
    """Piel tupida: capas de mechones, cada una más corta y más clara. f(u, t, e): u de 0 a 1 a lo largo; t, metros hacia la punta; e, metros por encima."""
    r = np.random.default_rng(sem)
    for q, (k, e, luz) in enumerate(capas):
        n = max(6, int(Lu / ancho / (1 + .25 * (q == 0)))); L = l * k; c = [(0, 0)]; x = 0.0
        for i in range(n): w = Lu / n; m = L * (.70 + .36 * r.random() + .10 * np.sin(i * .9 + q * 2)); c += [(x, L * r.uniform(.42, .60)), (x + w * r.uniform(.25, .85), m)]; x += w
        c += [(Lu, L * .5), (Lu, 0)]; c = [c[0]] + [p for p in c[1:] if p[1] > 0 or p[0] > Lu * .5]
        def pinta(S, T, a, b, L=L, luz=luz): col, H, me, ru = pelo(tono * luz, sem + q)(S, T, a, b); return col * (.52 + .66 * np.clip(T / L, 0, 1)**.8)[..., None], H, me, ru
        K.recorte(h, pinta, lambda S, T, e=e, L=L: f(S / Lu, T, e + .10 * T * (e > 0)), c, Lu, L * 1.25, .013, detalle=.9)


def fuera_piel(c): [fuera(c, -k) for k in (1, 2, 3)]


if CUAL == 'coraza':                               # -------- peto negro con nervio, launas en el vientre, correas en aspa y cuello de piel
    B_ = Polar(vec('Torso'), (0, .012), 1.10, 1.86, suav=2.6); saca = piel('Torso', 'Neck'); Y1, LA = 1.835, .21; a0 = np.pi / 2
    def casco(a, y, h=0.0): d = np.abs(grados(a)); lomo = .013 * np.exp(-(d / 7.)**2) * suave(1.44, 1.50, y) * suave(1.76, 1.70, y); vuelo = .012 * suave(1.34, 1.285, y); return B_.en(a, y, .015 + lomo + vuelo + h)
    arriba = lambda g: np.interp(np.abs(grados(g)), [0, 12, 24, 34, 44, 54, 66, 78, 90, 104, 118, 130, 140, 152, 166, 180], [1.738, 1.746, 1.775, 1.800, 1.800, 1.765, 1.665, 1.590, 1.565, 1.590, 1.670, 1.780, 1.815, 1.815, 1.800, 1.795])
    G = np.linspace(0, 2 * np.pi, 73); sup = [(g * LA, Y1 - arriba(g + a0)) for g in G]; inf = mella([(g * LA, Y1 - 1.285 + .022 * np.exp(-(grados(g + a0) / 26)**2)) for g in G[::-3]], .0010, 8); Lu = 2 * np.pi * LA; pon = lambda S, T, h=0.0: casco(S / LA + a0, Y1 - T, h); sg = lambda d: (np.radians(d) - a0) % (2 * np.pi) * LA
    rem = [(sg(d), Y1 - y, .0058) for d, y in [(s * d, y) for s in (1, -1) for d, y in ((12, 1.715), (12, 1.655), (12, 1.595), (12, 1.535), (40, 1.775), (62, 1.62), (75, 1.545), (150, 1.79), (118, 1.64), (165, 1.70), (165, 1.60), (165, 1.50))]]
    taj = [(sg(-38), .165, sg(-24), .215), (sg(-25), .165, sg(-37), .215), (sg(30), .175, sg(20), .225), (sg(200), .20, sg(222), .27)]
    K.recorte('Torso', hierro(rem, taj, sem=2, canto=False), pon, sup + inf, Lu, .57, .019, detalle=1.25); fuera([0, 1.5, 0])
    for c, s0 in ((sup, 1), (inf, 2)): K.tubo('Torso', hierro(sem=80 + s0, canto=False), pon(*A(c).T), .0060, 7, 120, tapa=False, detalle=.6)
    for i, y in enumerate((1.330, 1.385, 1.440)):  # launas del vientre
        U = np.radians(np.linspace(-68, 68, 29)); yy = y + .030 * np.exp(-(np.degrees(U) / 24)**2) * -1 + .012 * (np.abs(U) / 1.2)**2; P = casco(U, yy, .003 + .003 * i); F = P - A([0, y, .01]); F[:, 1] = -.25 * np.linalg.norm(F, axis=1); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); K.banda('Torso', hierro([(s, .036, .0052) for s in np.linspace(.025, L - .025, 9)], borde=.006, sem=20 + 9 * i), P, F, [.012] + [.0310] * 8 + [.012], .0058, 28)
    q = np.linspace(-np.pi, np.pi, 121); Y, X = np.meshgrid(np.linspace(1.30, 1.80, 56), q, indexing='ij'); nube = casco(X, Y, .004).reshape(-1, 3)
    top = saca(A([[sx * x, y, z] for sx in (1, -1) for x in np.linspace(.10, .20, 6) for y in (1.84,) for z in np.linspace(-.09, .06, 9)]), .016); nube = np.r_[nube, top]; mar = {}
    for sg_, sep in ((1, .005), (-1, .0095)):
        p0, p1 = A([sg_ * .150, 1.84, 0]), A([-sg_ * .178, 1.455, 0]); n = np.cross(p1 - p0, [0, 0, 1.]); P, F = cincha(nube, (p0 + p1) / 2, n, sep, .018, 120); F = F * np.stack([1 + 0 * P[:, 0], suave(1.50, 1.70, P[:, 1]), 1 + 0 * P[:, 0]], -1); F /= np.linalg.norm(F, axis=1, keepdims=True); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); K.banda('Torso', cuero(CUERO * 1.05, .006, .0115, [(s, .031, .0042) for s in np.arange(.04, L, .12)], sem=int(95 + sep * 1e4), ancho_borde=1), P, F, .0270, .0056, 100); mar[sg_] = P, F
    for sg_, y in ((1, 1.52), (-1, 1.66)): P, F = mar[sg_]; j = np.argmin(np.abs(P[:, 1] - y) + 9 * (P[:, 2] < .02)); hebilla('Torso', P[j] + F[j] * .0068, F[j], P[(j + 2) % 120] - P[j - 2], 1.12, 'heb', .027)
    for i, (r0, y0, l, s0) in enumerate(((.124, 1.800, .115, 1), (.108, 1.858, .085, 13))):      # cuello de piel, en tres capas
        def cae(u, T, e, r0=r0, y0=y0, i=i): a = 2 * np.pi * u + np.pi; ca = np.cos(a); y = y0 - .040 * suave(-.2, 1, ca) + .012 * np.abs(np.sin(a)) - T * (.42 + .30 * np.abs(ca)); r = r0 + e + .85 * T + .006 * np.sin(23 * a + i); return saca(np.stack([r * 1.10 * np.sin(a), y, -.004 + r * ca], -1), .014 + .010 * i + .10 * T + e)
        mechon('Torso', cae, .80, l, s0, PELAJE * (.90 + .10 * i)); fuera_piel([0, 1.60, 0])
    K.tubo('Torso', cuero(CUERO_OSC, 0), saca(A([[.112 * np.sin(a), 1.868 - .042 * max(0, np.cos(a)), -.004 + .104 * np.cos(a)] for a in np.linspace(0, 2 * np.pi, 41)]), .010), .0085, 7, 60, tapa=False, detalle=.5)
    fin('Coraza_GuerreroOrco', ('Torso', 'Neck'), dist=.06, oscuro=.42)

elif CUAL == 'hombreras':                          # -------- dos launas con canto, pinchos, piel por debajo y manga de malla
    g = aqui('UpperArm_L'); eje = g(A([-.03, -.02, 0])); saca = piel('Torso', 'UpperArm_L')
    def lamina(y0, y1, r0, r1, ang, cupula, h0):
        def f(U, V, h=0.0): a = np.radians(ang) * (2 * U - 1) + .05; r = r0 + (r1 - r0) * V**.8 - cupula * np.clip(1 - V, 0, 1)**2.4; y = y0 + (y1 - y0) * V - .018 * np.cos(a)**2 * V; P = g(np.stack([-.012 + r * np.cos(a), y, -.010 + 1.04 * r * np.sin(a)], -1)); q = saca(P, h0); n = q - eje; n /= np.linalg.norm(n, axis=-1, keepdims=True); return q + n * h
        return f
    L2 = [(lamina(-.050, -.150, .150, .162, 74, 0, .024), [(u, v) for u in (.07, .28, .5, .72, .93) for v in (.80,)], 7, 40), (lamina(.128, -.070, .110, .168, 80, .060, .030), [(.07, .30), (.93, .30), (.07, .85), (.93, .85), (.30, .88), (.70, .88), (.5, .88), (.07, .58), (.93, .58)], 11, 80)]
    for f, R, nv, sem in L2:
        def pinta(S, T, Lu, Lv, R=R, sem=sem): return hierro([(u * Lu, v * Lv, .0065) for u, v in R], [(.30 * Lu, .40 * Lv, .44 * Lu, .62 * Lv), (.62 * Lu, .50 * Lv, .70 * Lu, .72 * Lv)] if sem == 80 else [], borde=.012, sem=sem)(S, T, Lu, Lv)
        K.tira('UpperArm_L', pinta, lambda U, V: f(U, V, .006), 22, nv, 1.15); fuera(eje); K.tira('UpperArm_L', cuero(CUERO_OSC * .7, 0), lambda U, V: f(U, V), 12, 3, .3); fuera(eje); K.P[-1]['T'] = K.P[-1]['T'][:, ::-1]
        v = np.linspace(0, 1, 9); u = np.linspace(0, 1, 21); P = np.r_[f(0 * v, v, .003), f(u[1:], 0 * u[1:] + 1, .003), f(0 * v[1:] + 1, v[::-1][1:], .003), f(u[::-1][1:], 0 * u[1:], .003)]; K.tubo('UpperArm_L', hierro(sem=sem + 7, canto=False), P, .0062, 7, 72, tapa=False, detalle=.6)
    f = L2[1][0]
    for u, v, r, l in ((.50, .46, .021, .070), (.24, .60, .016, .046), (.76, .60, .016, .046)): c = f(A([u]), A([v]), .006)[0]; e = 1e-2; n = np.cross(f(A([u + e]), A([v]), .006)[0] - c, f(A([u]), A([v + e]), .006)[0] - c); n = n if n @ (c - eje) > 0 else -n; pincho('UpperArm_L', c, n, r, l); K.tubo('UpperArm_L', hierro(sem=9, canto=False), [c - n / np.linalg.norm(n) * .004, c + n / np.linalg.norm(n) * .004], r * 1.45, 10, 2, clave='roseta')
    for (f, _, _, _), l, s0 in ((L2[0], .078, 3), (L2[1], .050, 11)):
        def cae(u, T, e, f=f): U = .03 + .94 * u; b = f(U, 0 * U + .97, -.004); d = f(U, 0 * U + .97, -.004) - f(U, 0 * U + .80, -.004); d /= np.linalg.norm(d, axis=-1, keepdims=True); return saca(b + d * T[..., None] * .95, .012 + e * .7 + .12 * T)
        mechon('UpperArm_L', cae, .42, l, s0); fuera_piel(eje)
    Pb = Polar(vec('UpperArm_L'), (0, 0), -.36, .06, (E['UpperArm_L'], sitio('UpperArm_L')), 1.6)
    K.recorte('UpperArm_L', malla(5), lambda S, T: g(Pb.en(S / .58 * 2 * np.pi + np.pi / 2, -.075 - T, .012 + .03 * T)), [(0, 0)] + [(x, .135 + (.012 if i % 2 else 0)) for i, x in enumerate(np.linspace(0, .58, 45))] + [(.58, 0)], .58, .15, .018, detalle=1.3); fuera(g(A([0, -.14, 0])))
    for p in K.P: p['espejo'] = True
    fin('Hombrera_GuerreroOrco', ('UpperArm_L',), dist=.06)

elif CUAL == 'brazales':                           # -------- cuero enrollado, placa de hierro con púas y piel en el codo
    g = aqui('Forearm_L'); Pb = Polar(vec('Forearm_L'), (0, 0), -.33, .06, (E['Forearm_L'], sitio('Forearm_L')), 1.6); eje = g(A([0, -.16, 0])); F_ = lambda a, y, h=0.0: g(Pb.en(a, y, h))
    K.tira('Forearm_L', vendaje(CUERO * .85, .024, .12, 3), lambda U, V: np.moveaxis(F_(2 * np.pi * V - np.pi / 2, -.055 - .235 * U, .0075 + .002 * np.abs(np.sin(U * 31))), 0, 0), 14, 22); fuera(eje)
    for y in (-.050, -.292): a = np.linspace(0, 2 * np.pi, 25); K.tubo('Forearm_L', cuero(CUERO * 1.1, 0), F_(a, 0 * a + y, .007), .0065, 6, 24, tapa=False, detalle=.6)
    a1 = np.pi / 2; placa = lambda U, V, h=0.0: F_(a1 + np.radians(62 - 8 * V) * (2 * U - 1), -.046 - .232 * V - .020 * (np.cos((2 * U - 1) * 1.5) * (1 - 2 * V)), .015 + .010 * suave(.12, 0, V) + .006 * suave(.9, 1, V) + h)
    K.tira('Forearm_L', lambda S, T, Lu, Lv: hierro([(u * Lu, v * Lv, .0048) for u in (.08, .92) for v in (.08, .36, .64, .92)], [(.35 * Lu, .30 * Lv, .55 * Lu, .42 * Lv)], borde=.010, sem=6)(S, T, Lu, Lv), lambda U, V: placa(U, V, .005), 16, 12, 1.2); fuera(eje)
    t = np.linspace(0, 1, 12); K.tubo('Forearm_L', hierro(sem=12, canto=False), np.r_[placa(t, 0 * t, .002), placa(0 * t + 1, t, .002)[1:], placa(t[::-1], 0 * t + 1, .002)[1:], placa(0 * t, t[::-1], .002)[1:]], .0052, 6, 56, tapa=False, detalle=.6)
    for v in (.20, .42, .64, .85):
        for u in (.30, .70): c = placa(A([u]), A([v]), .005)[0]; n = c - g(A([0, -.046 - .232 * v, 0])); pincho('Forearm_L', c, n, .0105, .030)
    for y in (-.105, -.175, -.245): a = np.linspace(a1 + 1.0, a1 + 2 * np.pi - 1.0, 17); P = F_(a, 0 * a + y, .011); n = P - F_(a, 0 * a + y, -.03); K.banda('Forearm_L', cuero(CUERO * 1.1, .004, sem=int(-y * 90), ancho_borde=1), P, n, .0115, .0042, 16); hebilla('Forearm_L', P[8] + n[8] / np.linalg.norm(n[8]) * .004, n[8], P[9] - P[7], .55, 'hebb', .0115)
    mechon('Forearm_L', lambda u, T, e: F_(2 * np.pi * u - np.pi / 2, -.068 + T * .85, .009 + e * .8 + .22 * T), .42, .060, 4); fuera_piel(g(A([0, -.05, 0])))
    for p in K.P: p['espejo'] = True
    fin('Brazal_GuerreroOrco', ('Forearm_L', 'hand_L'), dist=.04)

elif CUAL in ('falda', 'cinturon'):
    B_ = Polar(vec('Torso', 'Thigh_L', 'Thigh_R'), (0, .025), .70, 1.45, suav=2.6); ALTO_ = 1.268
    def tela(a, d, capa):
        a, d = np.broadcast_arrays(A(a, float), A(d, float)); y = ALTO_ - d; t = np.clip(d / .42, 0, 1.4); pl = np.sin(10 * a + 1.2 * np.sin(2 * a) + capa * 1.7) * .6 + np.sin(17 * a + 2 + capa) * .4; r = np.maximum(B_(a, np.maximum(y, 1.06)), B_(a, y) + .004) + .012 - .006 * capa + .045 * t + .012 * suave(0, .10, d) * np.maximum(0, np.cos(a))**2 + (.0025 + .015 * t**.8) * pl; return np.stack([r * np.sin(a), y, .025 + r * np.cos(a)], -1)
    if CUAL == 'falda':
        LU = 1.34; r = np.random.default_rng(5); hue = []
        for _ in range(8): x, y, w, h = r.uniform(.04, LU - .04), r.uniform(.20, .33), r.uniform(.006, .014), r.uniform(.010, .022); hue.append([(x + w * k * np.cos(q), y + h * k * np.sin(q)) for q, k in zip(np.arange(7) * 2 * np.pi / 7, r.uniform(.6, 1.25, 7))])
        K.recorte('Torso', trapo(FALDON, 62, .7), lambda S, T: tela((S / LU - .5) * 2 * np.pi, T, 0), [(0, 0)] + rasgado(19, LU, lambda u: .435 + .03 * np.cos(4 * np.pi * (u - .5)), .065, 24) + [(LU, 0)], LU, .56, .027, hue); fuera([0, 1.05, 0])
        for i, gr in enumerate((-46, -28.5, -10, 10, 28.5, 46)):      # tiras de cuero con remaches, delante
            a = np.radians(gr); N = A([np.sin(a), .10, np.cos(a)]); L = .385 - .055 * (abs(gr) / 46)**2 + .012 * (i % 2); d = np.linspace(.0, L, 12); P = tela(0 * d + a, d, 0) + N * .012; rr = P[0] + (P[-1] - P[0]) * np.linspace(0, 1, 12)[:, None]; P = rr + N * np.maximum((P - rr) @ N, 0)[:, None] + N * .008; K.banda('Torso', cuero(CUERO * (.72 + .10 * (i % 3)), .006, .0, [(s, .036, .0062) for s in np.arange(.05, L - .03, .052)], sem=105 + 7 * i, ancho_borde=1), P, np.tile(N, (12, 1)), [.0300] * 11 + [.0300], .0058, 11); u = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]); K.banda('Torso', hierro(sem=5, canto=False), [P[-1] - u * .018, P[-1] + u * .010, P[-1] + u * .040], np.tile(N, (3, 1)), [.0325, .0315, .0040], .0080, 5, clave='punta')
        eje = sitio('Thigh_L') - [0, .15, 0]
        for a_, y0, y1, w0, w1, h, s0 in ((82, 1.150, .955, .085, .100, .036, 41), (82, 1.262, 1.085, .070, .092, .046, 47)):      # escarcelas, sobre el muslo
            def f(U, V, k=0.0): w = w0 + (w1 - w0) * V; x = (2 * U - 1) * w; a = np.radians(a_) + x / .20; y = y0 + (y1 - y0) * V - .016 * np.cos((2 * U - 1) * np.pi / 2) * V; q = np.maximum(B_(a, np.maximum(y, 1.06)), B_(a, y)) + h + .030 * V + k; return np.stack([q * np.sin(a), y, .025 + q * np.cos(a)], -1)
            K.tira('Thigh_L', lambda S, T, Lu, Lv: hierro([(u * Lu, v * Lv, .0062) for u in (.09, .91) for v in (.10, .5, .90)] + [(.5 * Lu, .90 * Lv, .0062)], [(.35 * Lu, .35 * Lv, .55 * Lu, .60 * Lv)] if s0 == 47 else [], borde=.012, sem=s0)(S, T, Lu, Lv), lambda U, V: f(U, V, .006), 12, 8, 1.1); fuera(eje); K.tira('Thigh_L', cuero(CUERO_OSC * .7, 0), lambda U, V: f(U, V), 8, 3, .3); fuera(eje); K.P[-1]['T'] = K.P[-1]['T'][:, ::-1]
            t = np.linspace(0, 1, 11); K.tubo('Thigh_L', hierro(sem=s0 + 3, canto=False), np.r_[f(t, 0 * t, .003), f(0 * t + 1, t, .003)[1:], f(t[::-1], 0 * t + 1, .003)[1:], f(0 * t, t[::-1], .003)[1:]], .0058, 6, 52, tapa=False, detalle=.6)
        for p in K.P: p['espejo'] = p['h'] == 'Thigh_L'
        fin('Falda_GuerreroOrco', ('Torso', 'Thigh_L', 'Thigh_R'), dist=.07, oscuro=.48, nombres={'Thigh_L': 'Escarcela_GuerreroOrco'})
    else:                                          # -------- cinto ancho con hebilla redonda, entre dos vueltas de piel
        a = np.linspace(-np.pi, np.pi, 241); H = np.concatenate([tela(a, 0 * a + d, 0) for d in np.arange(-.05, .05, .006)]); C = [0, 1.268, .025]
        P, F = cincha(H, C, [0, 1, .03], .012, .045, 120); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); v = np.linspace(0, 1, 120, endpoint=False)
        def aro(u, k): i = (A(u) % 1) * 120; return np.stack([np.interp(i, np.arange(121), k[:, j]) for j in range(3)], -1)
        for sube, l, s0 in ((1, .052, 3), (-1, .074, 9)): mechon('Torso', lambda u, T, e: aro(u, P) + aro(u, F) * (-.010 + .7 * e + .30 * T)[..., None] + A([0, 1., 0]) * (sube * (.026 + .92 * T))[..., None], L, l, s0, PELAJE); fuera_piel(C)
        K.banda('Torso', cuero(CUERO * 1.05, .008, .015, [(s, .076, .0050) for s in np.arange(.03, L, .085)], sem=109, ancho_borde=1), P, F, .0440, .0070, 96)
        P2, F2 = P + F * .0075, F; K.banda('Torso', cuero(CUERO * .80, .005, .0, sem=131, ancho_borde=1), P2, F2, .0235, .0050, 96)
        j = np.argmin(np.abs(P[:, 0]) + 9 * (P[:, 2] < 0)); f = F[j]; c = P[j] + f * .016; q = np.linspace(0, 2 * np.pi, 33); K.tubo('Torso', hierro(sem=61, canto=False, tono=NEGRO * 1.6), np.stack([c[0] + .056 * np.cos(q), c[1] + .056 * np.sin(q), c[2] + .004 - .22 * (.056 * np.cos(q))**2 / .056], -1), .0090, 8, 40, tapa=False); K.tubo('Torso', hierro(sem=63, canto=False, tono=NEGRO * 1.6), [c + [-.058, 0, .006], c + [0, 0, .012], c + [.062, 0, .008]], [.0070, .0062, .0040], 8, 8)
        for i in list(range(8, 120, 9)):
            if abs(P[i, 0]) > .09 or P[i, 2] < 0: K.tubo('Torso', hierro(sem=9, canto=False), [P2[i] + F[i] * .003, P2[i] + F[i] * .0085], .0125, 4 + 4 * (i % 2), 2, clave='placa'); pincho('Torso', P2[i] + F[i] * .008, F[i], .0080, .016, 'pin2')
        HU['tela'] = [(tela(*np.meshgrid(np.linspace(-np.pi, np.pi, 73), np.linspace(-.08, .3, 8)), 0).reshape(-1, 3), A([[i * 73 + j, i * 73 + j + 1, (i + 1) * 73 + j + 1] for i in range(7) for j in range(72)] + [[i * 73 + j, (i + 1) * 73 + j + 1, (i + 1) * 73 + j] for i in range(7) for j in range(72)]))]
        fin('Cinturon_GuerreroOrco', ('tela',), dist=.04)

elif CUAL == 'botas':                              # -------- bota de cuero, greba de hierro, piel en la rodilla y puntera
    g = aqui('Shin_L'); X0, Yt, Z0 = sitio('Ankle_L'); Pb = Polar(vec('Shin_L'), (0, 0), -.545, .06, (E['Shin_L'], sitio('Shin_L')), 1.8); F_ = lambda a, d, h=0.0: g(Pb.en(a, -A(d, float), h)); eje = g(A([0, -.3, 0])); q = np.linspace(0, 2 * np.pi, 33)
    arr = lambda a, d: .0035 * np.sin(d * 150 + 1.6 * np.sin(a + 1) + .9 * np.sin(2 * a)) * suave(.30, .42, d)
    K.tira('Shin_L', cuero(CUERO * .80, 0, sem=2), lambda U, V: F_(2 * np.pi * U + np.pi, .035 + .485 * V, .010 + arr(2 * np.pi * U + np.pi, .035 + .485 * V)), 26, 18); fuera(eje)
    c1 = np.radians(66); greba = lambda U, V, h=0.0: F_(c1 * (2 * U - 1) * (1 - .10 * V), .000 + .490 * V - .058 * np.cos((2 * U - 1) * np.pi / 2)**1.5 * (1 - V)**3, .020 + .010 * np.exp(-((2 * U - 1) / .16)**2) + .010 * suave(.12, 0, V) + .008 * suave(.93, 1, V) + h)
    K.tira('Shin_L', lambda S, T, Lu, Lv: hierro([(u * Lu, v * Lv, .0055) for u in (.08, .92) for v in (.06, .24, .42, .60, .78, .95)], [(.55 * Lu, .22 * Lv, .72 * Lu, .30 * Lv), (.30 * Lu, .52 * Lv, .42 * Lu, .60 * Lv)], borde=.011, sem=14)(S, T, Lu, Lv), lambda U, V: greba(U, V, .006), 18, 22, 1.2); fuera(eje)
    t = np.linspace(0, 1, 16); K.tubo('Shin_L', hierro(sem=21, canto=False), np.r_[greba(t, 0 * t, .003), greba(0 * t + 1, t, .003)[1:], greba(t[::-1], 0 * t + 1, .003)[1:], greba(0 * t, t[::-1], .003)[1:]], .0058, 6, 70, tapa=False, detalle=.6)
    rod = lambda U, V, h=0.0: F_(np.radians(56) * (2 * U - 1), .018 + .088 * V + .030 * np.cos((2 * U - 1) * np.pi / 2) * (2 * V - 1), .032 + .016 * np.sin(np.pi * np.clip(V, 0, 1))**.8 * np.cos((2 * U - 1) * 1.2) + h)      # copa de la rodilla
    K.tira('Shin_L', lambda S, T, Lu, Lv: hierro([(u * Lu, .5 * Lv, .0062) for u in (.10, .90)], borde=.010, sem=33)(S, T, Lu, Lv), lambda U, V: rod(U, V, .004), 14, 8); fuera(eje); K.tubo('Shin_L', hierro(sem=34, canto=False), np.r_[rod(t, 0 * t, .002), rod(0 * t + 1, t, .002)[1:], rod(t[::-1], 0 * t + 1, .002)[1:], rod(0 * t, t[::-1], .002)[1:]], .0052, 6, 48, tapa=False, detalle=.6); c = rod(A([.5]), A([.5]), .004)[0]; pincho('Shin_L', c, c - g(A([0, -.062, 0])), .0135, .034)
    for d in (.150, .270, .400): a = np.linspace(1.0, 2 * np.pi - 1.0, 19); P = F_(a, 0 * a + d, .014); n = P - F_(a, 0 * a + d, -.03); K.banda('Shin_L', cuero(CUERO * 1.1, .0045, 0, [(s, .016, .0032) for s in np.arange(.02, .5, .05)], sem=int(d * 90), ancho_borde=1), P, n, .0145, .0046, 18); hebilla('Shin_L', P[4] + n[4] / np.linalg.norm(n[4]) * .0045, n[4], P[5] - P[3], .70, 'hebg', .0145)
    for i, (d, l, s0) in enumerate(((.018, .100, 5), (.040, .068, 8))): mechon('Shin_L', lambda u, T, e: F_(2 * np.pi * u + np.pi, d + (.75 * T if i == 0 else -.80 * T), .010 + e + .28 * T), .52, l, s0); fuera_piel(g(A([0, -.05, 0])))
    e_ = 1.17
    def pie(U, V, h=0.0, z0=-.1005, z1=.170): z = z0 + (z1 - z0) * (.5 - .5 * np.cos(np.pi * U)); a = np.pi * V; w, t_ = I(an)(z) + .003 + h, np.minimum(I(al)(z), .108) + h - .010; t_ = t_ * (U > 0) if z0 < -.1 else t_; c, s_ = np.cos(a), np.sin(a); return np.stack([X0 + e_ * (I(cx)(z) - w * np.sign(c) * np.abs(c)**.62), .010 + e_ * t_ * np.abs(s_)**.80, Z0 + .006 + e_ * z], -1)
    dentro = [X0, .05, Z0 + .03]; K.tira('Ankle_L', cuero(CUERO * .80, 0, sem=31), pie, 26, 14); fuera(dentro)
    for z0, z1, h, s0 in ((-.010, .052, .0050, 1), (.036, .098, .0080, 2), (.080, .168, .0110, 3)):      # empeine y puntera de hierro
        f = lambda U, V, k=0.0: pie(np.arccos(np.clip(1 - 2 * (z0 + (z1 - z0) * U + .1005) / .2705, -1, 1)) / np.pi, .10 + .80 * V if s0 < 3 else .02 + .96 * V, h * (1 - .4 * U) + k); K.tira('Ankle_L', lambda S, T, Lu, Lv: hierro([(.014, v * Lv, .0042) for v in (.12, .5, .88)], borde=.0, sem=50 + s0, canto=False)(S, T, Lu, Lv), f, 5 if s0 < 3 else 9, 14, 1.1); fuera(dentro); v = np.linspace(0, 1, 15); K.tubo('Ankle_L', hierro(sem=57, canto=False), f(0 * v, v), .0040, 6, 16, detalle=.6)
    def suela(U, V): z = -.106 + .283 * (.5 - .5 * np.cos(np.pi * U)); w = (I(an)(np.clip(z * .97, -.100, .170)) + .0095) * np.sin(np.pi * np.clip(U, 0, 1))**.3; p = A([[-1, .016], [-1.03, .008], [-1, .0005], [0, .0005], [1, .0005], [1.03, .008], [1, .016]]); j = np.rint(V * 6).astype(int); return np.stack([X0 + e_ * (I(cx)(np.clip(z, -.1, .17)) + w * p[j, 0]), p[j, 1], Z0 + .006 + e_ * z], -1)
    K.tira('Ankle_L', cuero(CUERO_OSC * .7, 0, sem=33), suela, 18, 6, .7); fuera([X0, .08, Z0 + .03])
    LU2 = .36; K.recorte('Shin_L', cuero(CUERO * .86, .0, sem=17), lambda S, T: F_(S / LU2 * 2 * np.pi + np.pi, .468 + T, .014 + .22 * T), [(0, 0)] + rasgado(8, LU2, lambda u: .062, .012, 15) + [(LU2, 0)], LU2, .08, .014); fuera(g(A([0, -.5, 0])))
    for p in K.P: p['espejo'] = True
    fin('Bota_GuerreroOrco', ('Shin_L', 'Ankle_L'), dist=.05, nombres={'Ankle_L': 'Bota_GuerreroOrco_pie'})

elif CUAL == 'hacha':                              # -------- ejes de la mano: el mango en y, el filo hacia +x
    YC = .530; h = 'Mano_Espada'
    K.tubo(h, madera(A([.34, .225, .140]), 4), [[0, -.215, 0], [.004, 0, 0], [0, .30, 0], [0, .615, 0]], [.0165, .0155, .0160, .0170], 10, 22, plano=([0, 0, 1], .82))
    for y0, y1, e in ((-.075, .080, .0028), (.33, .425, .0030), (-.200, -.155, .0026)): K.tubo(h, vendaje(CUERO * .9, .0130, .25), [[.003, y0, 0], [.003, (y0 + y1) / 2, 0], [.001, y1, 0]], .0162 + e, 10, 10, plano=([0, 0, 1], .84))
    K.tubo(h, hierro(sem=3, canto=False), [[0, -.238, 0], [0, -.226, 0], [0, -.206, 0]], [.0130, .0215, .0190], 8, 5); pincho(h, [0, -.232, 0], [0, -1, 0], .0120, .040)
    K.tubo(h, hierro(sem=6, canto=False), [[0, YC - .075, 0], [0, YC - .05, 0], [0, YC + .05, 0], [0, YC + .078, 0]], [.0235, .0290, .0290, .0240], 8, 10, plano=([0, 0, 1], .80)); pincho(h, [0, .612, 0], [0, 1, 0], .0170, .085)
    for y in (YC - .072, YC + .074): K.tubo(h, hierro(sem=8, canto=False), [[0, y - .006, 0], [0, y + .006, 0]], .0290, 8, 2, plano=([0, 0, 1], .82), clave='aro')
    filo = mella([(.150, .158), (.190, .108), (.211, .050), (.217, -.010), (.207, -.075), (.183, -.135), (.140, -.182)], .0014, 3, .010); r = np.random.default_rng(8); filo = [(x - .010 * (r.random() < .10), y) for x, y in filo]
    cont = [(.012, .046), (.060, .056), (.105, .092)] + filo + [(.118, -.120), (.080, -.074), (.045, -.050), (.012, -.046)]; O = A([0, .19])
    for sg in (1, -1):
        def cara(S, T, sg=sg): x, y = S, .19 - T; b = np.interp(y, [-.182, -.135, -.075, -.01, .05, .108, .158], [.140, .183, .207, .217, .211, .190, .150]); k = np.clip(x / np.maximum(b, .02), 0, 1); return np.stack([x, YC + y, sg * (.0170 * (1 - k)**.55 * np.clip(1 - k, 0, 1)**.2 + .0002)], -1)
        def pinta(S, T, Lu, Lv, sg=sg):
            y = .19 - T; b = np.interp(y, [-.182, -.135, -.075, -.01, .05, .108, .158], [.140, .183, .207, .217, .211, .190, .150]); col, H, me, ru = hierro([(.050, .19, .0062), (.080, .165, .0050), (.080, .215, .0050)], [(.12, .10, .165, .13), (.13, .24, .17, .27)], sem=20 + sg, canto=False, oxido=.7)(S, T, Lu, Lv); f = suave(.034, .024, b - S); z = suave(.0024, .0008, np.abs(b - S - .034)); s = suave(.003, .0012, np.abs(np.hypot(S - .02, (y + .005) * .8) - .105)) * (b - S > .045); return mez(mez(col, ACERO * 1.15, .75 * f), OXIDO_OSC * .5, .8 * np.maximum(z, s)), H - .0012 * z - .0012 * s, me, ru
        K.recorte(h, pinta, cara, [(x, .19 - y) for x, y in cont], .22, .38, .017, detalle=1.3); fuera([.1, YC, -sg * .05])
    K.tubo(h, hierro(sem=30, canto=False), [[-.018, YC, 0], [-.060, YC + .006, 0], [-.105, YC - .006, 0], [-.150, YC - .040, 0]], [.0260, .0190, .0125, .0006], 8, 9, plano=([0, 0, 1], .75))
    P = [[.0, .610, .0], [-.02, .60, .015]]; exporta(SAL, K.monta('Hacha_GuerreroOrco', TAM, dist=.03, muestras=MU), 90)

elif CUAL == 'escudo':                             # -------- tablas, aro remachado y aspa de hierro
    RR, CX, CY = .330, .0, -.020; ang = np.linspace(0, 2 * np.pi, 73)[:-1]; C = [(RR + RR * np.cos(q), RR - RR * np.sin(q)) for q in ang]; h = 'Mano_Escudo'
    def cara(S, T, z=0.0): x, y = A(S) - RR, RR - A(T); return np.stack([x + CX, y + CY, .078 - .045 * (x * x + y * y) / RR**2 + z], -1)
    def tablas(S, T, Lu, Lv, dorso=False):
        i = np.floor(T / .083); jj = np.abs((T / .083) % 1 - .5) * .083; col, H, me, ru = madera(A([.43, .275, .155]) * (.62 if dorso else 1.), 3)(S, T + i * .37, Lu, Lv); col = col * (.72 + .50 * ((np.sin(i * 37.7) * 43758.5) % 1))[..., None]; j = suave(.0375, .0405, jj); k = 0 * S
        for a, b, c, d in () if dorso else ((.12, .37, .25, .46), (.43, .36, .50, .50), (.18, .15, .29, .20), (.40, .12, .52, .20)): v = A([c - a, d - b]); L = np.linalg.norm(v); v /= L; u = (S - a) * v[0] + (T - b) * v[1]; w = np.abs((T - b) * v[0] - (S - a) * v[1]); q = .0060 * np.sin(np.pi * np.clip(u / L, 0, 1)); k = np.maximum(k, suave(q, q * .3, w) * (q > 1e-5))
        sucio = suave(.52, .72, r2(S, T, 9, 71)); col = col * (1 - .45 * sucio[..., None]); col = mez(mez(col, A([.13, .080, .050]), .9 * k), A([.05, .035, .028]), .92 * j); return col, H - .0035 * j - .004 * k, me, ru
    K.recorte(h, tablas, cara, C, .66, .66, .036); fuera([0, 0, -.5]); K.recorte(h, lambda S, T, a, b: tablas(S, T, a, b, True), lambda S, T: cara(S, T, -.015), C, .66, .66, .036, detalle=.5); fuera([0, 0, .5])
    P = A(C + C[:1]); W = cara(P[:, 0], P[:, 1], -.0075); F = W - A([CX, CY, .032]); F[:, 2] = 0; K.banda(h, hierro([(s, .023, .0050) for s in np.arange(.03, 2.1, .115)], sem=40, canto=False), W, F, .0165, .0060, 72, cerrada=True)
    e = 1 - .055
    for z in (.004, -.019): K.banda(h, hierro([(s, .026, .0062) for s in np.arange(.03, 2.1, .115)], sem=44, canto=False), cara(RR + (P[:, 0] - RR) * e, RR + (P[:, 1] - RR) * e, z - (.004 if z > 0 else -.004)), np.tile([0, 0, 1. if z > 0 else -1.], (len(P), 1)), .0225, .0048, 72, clave='aro' if z > 0 else 'aro2', cerrada=True)
    for i in range(18): q = 2 * np.pi * i / 18; c = cara(RR + RR * e * np.cos(q), RR - RR * e * np.sin(q), .004); pincho(h, c, [0, 0, 1], .0105, .014, 'clavo')
    for q in np.radians([45, 135, 225, 315]):      # aspa
        t = np.linspace(.085, RR * .90, 9); P = cara(RR + t * np.cos(q), RR - t * np.sin(q), .0005); K.banda(h, hierro([(s, .026, .0060) for s in (.03, .09, .15, .19)], sem=60, borde=.0), P, np.tile([0, 0, 1.], (9, 1)), [.0300, .0230, .0205, .0230, .0300], .0050, 9, clave='brazo')
    r_ = [.105, .078, .072, .070, .050, .026, 0]; v_ = [0, .3, .42, .5, .75, .9, 1]; umbo = lambda U, V: np.stack([CX + np.interp(V, v_, r_) * np.cos(2 * np.pi * U), CY + np.interp(V, v_, r_) * np.sin(2 * np.pi * U), .080 + np.interp(V, [0, .02, .3, .42, .5, .75, .9, 1], [-.006, .005, .007, .012, .028, .056, .067, .071])], -1)
    K.tira(h, lambda S, T, Lu, Lv: hierro([(s * Lu, .014, .0060) for s in np.arange(.0625, 1, .125)], [(.60 * Lu, .06, .72 * Lu, .10)], sem=50, canto=False)(S, T, Lu, Lv), umbo, 24, 14); fuera([0, CY, .03]); pincho(h, [CX, CY, .148], [0, 0, 1], .0180, .048)
    K.tubo(h, vendaje(CUERO * .8, .012, .2), [[0, -.150, .038], [0, -.118, .012], [0, -.05, 0], [0, .035, 0], [0, .098, .012], [0, .125, .038]], [.009, .0110, .0145, .0145, .0110, .009], 9, 22)
    for y in (-.150, .128): K.tubo(h, madera(A([.30, .205, .13]), 14), [[-.245, y, .018], [0, y, .042], [.245, y, .018]], .0150, 6, 8, plano=([0, 0, 1], .7))
    exporta(SAL, K.monta('Escudo_GuerreroOrco', TAM, dist=.05, muestras=MU), 90)
print(SAL, os.path.getsize(SAL) // 1024, 'KB')
