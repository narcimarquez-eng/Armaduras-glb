"""Equipo del esqueleto arquero, pieza a pieza.

    python tools/blender/crear_arquero_esqueleto.py correas|hombrera|brazales|cinturones|falda|botas|arco|carcaj esqueleto.glb salida.glb [rapido]
"""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prendas_parches import *

CUAL, ESQ, SAL = sys.argv[1:4]; RAPIDO = 'rapido' in sys.argv[4:]; AQUI = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True); M = {k: np.array(v).reshape(4, 4).T for k, v in json.load(open(os.path.join(AQUI, 'referencias', 'huesos_reposo.json'))).items()}
E = {h: m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0) for h, m in M.items()}
def sitio(h): return M[h][:3, 3]
def aqui(h): return lambda P: A(P, float) @ E[h].T + sitio(h)
HU = {}
if CUAL != 'arco':                                 # los huesos, en su sitio, para apoyar las piezas y hacer sombra
    bpy.ops.import_scene.gltf(filepath=ESQ)
    for o in list(bpy.data.objects):
        if o.type == 'MESH' and o.parent and o.parent.name in M:
            me = o.data; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); me.calc_loop_triangles(); t = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', t); v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1); m = M[o.parent.name]; HU.setdefault(o.parent.name, []).append((v @ m[:3, :3].T + m[:3, 3], t.reshape(-1, 3)))
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
pts = lambda *h: np.concatenate([v for k in h for v, _ in HU[k]]); vec = lambda *h: [q for k in h for q in HU[k]]
K = Prenda(); TAM = 512 if RAPIDO else 1024; MU = 8 if RAPIDO else 48; az = np.random.default_rng(3)
def fin(nombre, vecinos=(), tam=TAM, **k): return exporta(SAL, K.monta(nombre, tam, vec(*vecinos), M, muestras=MU, **k), 90)
def rasgado(n, Lu, base, puntas, sem, cierra=True):
    """Bajo hecho jirones: n picos a lo largo de Lu; base: altura media; puntas: cuánto cuelgan."""
    r = np.random.default_rng(sem); x = np.linspace(0, Lu, n * 2 + 1); x[1:-1] += r.uniform(-.28, .28, n * 2 - 1) * Lu / n / 2; y = [base(a / Lu) + (puntas * r.uniform(.25, 1) if i % 2 else -puntas * r.uniform(.1, .7)) for i, a in enumerate(x)]; y[-1] = y[0]
    P = [];
    for i in range(len(x) - 1): d = np.array([x[i + 1] - x[i], y[i + 1] - y[i]]); P += [(x[i], y[i]), (x[i] + d[0] * .5 + r.normal() * .10 * abs(d[0]), y[i] + d[1] * r.uniform(.35, .65))]
    return P + [(x[-1], y[-1])]

if CUAL == 'correas':                              # -------- dos correas cruzadas, tensas sobre las costillas
    T = pts('Torso'); T = T[(T[:, 1] > 1.28)]; marcas = {}
    for i, (sg, sep) in enumerate(((1, .0045), (-1, .0085))):
        a, b = A([sg * .088, 1.70, .0]), A([-sg * .168, 1.385, .0]); d = b - a; n = np.cross(d, [0, 0, 1.]); n /= np.linalg.norm(n); P, F = cincha(T, (a + b) / 2, n, sep, .024); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        K.banda('Torso', cuero(CUERO * .92, .0045, .0, [(s, .024, .0034) for s in np.arange(.03, L, .115)], sem=i * 20, ancho_borde=1), P, F, .0205, .0042, 72); marcas[sg] = (P, F, n)
    for sg, y in ((1, 1.435),):                    # hebilla y punta de la correa que baja a la derecha
        P, F, n = marcas[sg]; j = np.argmin(np.abs(P[:, 1] - y) + 9 * (P[:, 2] < .02)); c, f = P[j] + F[j] * .0055, F[j]; t = P[(j + 2) % 96] - P[j - 2]; t /= np.linalg.norm(t); w = np.cross(f, t); R = [c + t * x + w * z + f * .003 for x, z in ((-.013, -.026), (-.013, .026), (.015, .026), (.015, -.026), (-.013, -.026))]
        for p, q in zip(R[:-1], R[1:]): K.tubo('Torso', metal(), [p, q], .0033, 6, 1, clave='hebilla')
        K.tubo('Torso', metal(), [c - t * .012 + f * .004, c + t * .018 + f * .005], [.0024, .0018], 6, 1, clave='hebilla2')
        for s in (.040, .062): K.banda('Torso', cuero(CUERO_OSC, .003), [c + t * s * -1 + w * x + f * .0015 for x in (-.024, 0, .024)], [f] * 3, .006, .004, 2)
    P, F, n = marcas[1]; j = np.argmin(np.abs(P[:, 0]) + 9 * (P[:, 2] < 0)); K.remache('Torso', P[j] + F[j] * .009, F[j], .0085)
    fin('Correas_Esqueleto', ('Torso', 'Neck'), dist=.03)

elif CUAL == 'hombrera':                           # -------- tres láminas remachadas sobre el hombro izquierdo, forradas de piel
    g = aqui('UpperArm_L')
    def lamina(y0, y1, r0, r1, ang, giro=0, dx=0.0, cae=0.0, cupula=0.0):
        """u alrededor del brazo; v de arriba abajo."""
        def f(U, V, h=0.0):
            a = np.radians(ang) * (2 * U - 1) + np.radians(giro); r = r0 + (r1 - r0) * V**.8 - cupula * (1 - V)**2.2 + h; y = y0 + (y1 - y0) * V + cae * np.cos(a - np.radians(giro))**2 * V; return g(np.stack([dx + r * np.cos(a), y, 1.06 * r * np.sin(a)], -1))
        return f
    def pon(f, gr, nu, nv, pinta):
        """Lámina con grueso: cara, vuelta por el canto y revés."""
        K.tira('UpperArm_L', pinta, lambda U, V: f(U, V, gr), nu, nv, 1.15); K.tira('UpperArm_L', cuero(CUERO_OSC, 0), lambda U, V: f(U, V, 0 * U), nu // 2, 2, .35, da_vuelta=True)
        ruta = [(u, 1) for u in np.linspace(0, 1, 17)]; P = A([f(A(u), A(v), gr * .5) for u, v in [(0, v) for v in np.linspace(0, 1, 6)] + ruta[1:-1] + [(1, v) for v in np.linspace(1, 0, 6)]]); K.tubo('UpperArm_L', cuero(CUERO * 1.15, 0), P, gr * .62 + .0016, 6, 34, detalle=.8)
    def rem(u, v): return lambda Lu, Lv: (u * Lu, v * Lv, .0062)
    def pinta(R, sem):
        def f(S, T, Lu, Lv): return cuero(CUERO, .010, .0165, [(u * Lu, v * Lv, .0060) for u, v in R], sem=sem, vetas=0)(S, T, Lu, Lv)
        return f
    p1, p2, p3 = lamina(.098, -.058, .070, .090, 84, 6, -.004, -.012, .040), lamina(-.042, -.112, .080, .0935, 80, 6, -.004, -.008), lamina(-.092, -.158, .076, .0905, 74, 6, -.004, -.010)
    for f, R, sem in ((p3, [(.12, .5), (.88, .5)], 40), (p2, [(.10, .55), (.90, .55), (.5, .62)], 60), (p1, [(.13, .24), (.87, .24), (.10, .80), (.90, .80), (.36, .84), (.64, .84)], 80)): pon(f, .0062, 20, 6 if f is not p1 else 9, pinta(R, sem))
    for f, y, sem, l in ((p3, .92, 1, .050), (p2, .93, 5, .036), (p1, .95, 9, .034)):      # piel por debajo de cada canto
        Lu = .27; c = [(0, 0)] + rasgado(30, Lu, lambda u: l * .8, l * .35, sem) + [(Lu, 0)]
        def cae(S, T, f=f, y=y, l=l): U, t = S / Lu, T / l; q = f(U, 0 * U + y, -.004 + .010 * np.sin(np.clip(t, 0, 1.5) * 1.6)); d = f(U, 0 * U + 1., 0.) - f(U, 0 * U + .8, 0.); d /= np.linalg.norm(d, axis=-1, keepdims=True); return q + d * T[..., None]
        K.recorte('UpperArm_L', pelo(PELO * .9, sem), cae, c, Lu, l * 1.3, .012, detalle=.9)
    Lu = .22; c = [(0, 0)] + rasgado(24, Lu, lambda u: .015, .006, 21) + [(Lu, 0)]; K.recorte('UpperArm_L', pelo(PELO * .9, 13), lambda S, T: p1(S / Lu, 0 * S + .02, .002 + .55 * T) + g(np.stack([0 * S, T, 0 * S], -1)) - sitio('UpperArm_L'), c, Lu, .036, .012, detalle=.8)
    fin('Hombrera_Esqueleto', ('UpperArm_L', 'Torso', 'Forearm_L'), dist=.05)

elif CUAL == 'brazales':                           # -------- brazales de cuero abiertos por arriba, con correas y piel en la muñeca
    g = aqui('Forearm_L')
    def r_(a, t): return (.0560 - .0185 * suave(0, 1, t)) * (1 + .10 * np.cos(a)**2 * (1 - t)), .0525 - .0155 * suave(0, 1, t)
    def f(U, V, h=0.0): a = 2 * np.pi * U + np.pi; rx, rz = r_(a, V); y = -.052 - .176 * V + .034 * np.cos(a) * (1 - V)**2; return g(np.stack([.001 + (rx + h) * np.cos(a), y, (rz + h) * np.sin(a)], -1))
    K.tira('Forearm_L', cuero(CUERO_OSC * 1.25, 0, sem=3), lambda U, V: f(U, V, .0), 24, 5, da_vuelta=False); K.tira('Forearm_L', cuero(CUERO_OSC * .6, 0), lambda U, V: f(U, V, -.005), 16, 2, .3, da_vuelta=True); K.tubo('Forearm_L', cuero(CUERO, 0), f(np.linspace(0, 1, 25), np.zeros(25), -.002), .0044, 6, 24, tapa=False)
    q = lambda U, V, h=0.0: f(.5 + (U - .5) * (.60 - .10 * V), .015 + .93 * V, .0025 + h)      # chapa de fuera
    def adorno(S, T, Lu, Lv): x, y = S / Lu - .5, T / Lv; z = np.abs(np.abs(x) * .55 + (y % .30) - .15); return suave(.012, .004, z) * (np.abs(x) < .30) * (y > .10) * (y < .92) * .8
    K.tira('Forearm_L', lambda S, T, Lu, Lv: cuero(CUERO, .009, .0145, [(u * Lu, v * Lv, .0048) for u in (.13, .87) for v in (.12, .50, .90)], adorno, sem=9)(S, T, Lu, Lv), lambda U, V: q(U, V, .0055), 14, 7, 1.3)
    ruta = [(u, 0) for u in np.linspace(0, 1, 9)] + [(1, v) for v in np.linspace(0, 1, 7)[1:]] + [(u, 1) for u in np.linspace(1, 0, 9)[1:]] + [(0, v) for v in np.linspace(1, 0, 7)[1:]]; K.tubo('Forearm_L', cuero(CUERO * 1.15, 0), A([q(A(u), A(v), .003) for u, v in ruta]), .0044, 6, 34, tapa=False)
    for v in (.24, .52, .80):                      # correas por dentro
        U = np.linspace(-.27, .27, 13); P = f(U, 0 * U + v, .0012); F = P - f(U, 0 * U + v, -.02); K.banda('Forearm_L', cuero(CUERO * .95, .003, ancho_borde=1, sem=int(v * 90)), P, F, .0088, .0036, 12); c, n = P[7], F[7] / np.linalg.norm(F[7]); K.remache('Forearm_L', c + n * .003, n, .0048)
    for lado, v, l, s0 in ((1, .97, .030, 2), (-1, .03, .015, 6)):
        Lu = .235 if lado > 0 else .33; c = [(0, 0)] + rasgado(27, Lu, lambda u: l * .75, l * .35, s0) + [(Lu, 0)]; K.recorte('Forearm_L', pelo(PELO * .95, s0), lambda S, T: f(S / Lu, 0 * S + v, -.004 + .35 * T * (1 - T / .07)) + g(np.stack([0 * S, -lado * T * .9, 0 * S], -1)) - sitio('Forearm_L'), c, Lu, l * 1.25, .011, detalle=.9)
    for p in K.P: p['espejo'] = True
    fin('Brazal_Esqueleto', ('Forearm_L', 'hand_L', 'UpperArm_L'), dist=.04)

elif CUAL in ('falda', 'cinturones'):
    Bm = json.load(open(os.path.join(AQUI, 'referencias', 'cuerpo_nuevo.json')))['tronco']; Yb, Rb, Cb = A(Bm['y']), A(Bm['r'])[:, :-1], Bm['centro']
    def cadera(a, y): t = (np.degrees(a) + 180) % 360 / (360 / Rb.shape[1]); return ndi.map_coordinates(ndi.gaussian_filter(Rb, (1.2, 1.2), mode=('nearest', 'wrap')), [np.clip((y - Yb[0]) / (Yb[1] - Yb[0]), 0, len(Yb) - 1), t], order=1, mode='grid-wrap')
    ALTO = 1.222
    def tela(a, d, capa):
        """a: vuelta (0, delante); d: metros que cuelga."""
        y = ALTO + .006 * np.sin(3 * a + 1) - d; t = np.clip(d / .42, 0, 1.4); r = cadera(a, np.maximum(y, 1.10)) + .008 * (1 - capa) + .003; pl = np.sin(11 * a + 1.3 * np.sin(2 * a) + capa * 1.7) * .6 + np.sin(17 * a + 2 + capa) * .4
        r = r + .050 * t**.9 * (1 + .25 * np.cos(2 * a)) + (.0025 + .017 * t**.8) * pl - .010 * capa * t; return np.stack([Cb[0] + r * np.sin(a), y, Cb[1] + r * np.cos(a)], -1)
    if CUAL == 'falda':
        LU = 1.12
        for capa, base, pun, n, sem in ((1, lambda u: .300 + .05 * np.cos(4 * np.pi * u + 1), .075, 17, 8), (0, lambda u: .335 + .085 * np.cos(4 * np.pi * (u - .5))**2 * (np.abs(u - .5) < .125) + .04 * np.sin(6 * np.pi * u + .5), .095, 15, 4)):
            r = np.random.default_rng(sem + 50); hue = []
            for _ in range(9): x, y, w, h = r.uniform(.04, LU - .04), r.uniform(.20, .31), r.uniform(.006, .015), r.uniform(.008, .020); hue.append([(x + w * k * np.cos(q), y + h * k * np.sin(q)) for q, k in zip(np.arange(7) * 2 * np.pi / 7, r.uniform(.6, 1.25, 7))])
            K.recorte('Torso', trapo(TELA * (1.0 if capa else 1.30), 30 * capa + 2, .75), lambda S, T, capa=capa: tela((S / LU - .5) * 2 * np.pi, T, capa), [(0, 0)] + rasgado(n, LU, base, pun, sem) + [(LU, 0)], LU, .56, .026, hue)
        a = np.linspace(-np.pi, np.pi, 73); P = tela(a, 0 * a + .004, 0); K.tubo('Torso', trapo(TELA * 1.1, 77), P + [0, .003, 0], .0065, 6, 72, tapa=False, detalle=.7)
        a0 = .34; d = np.linspace(.02, .265, 9); P = tela(0 * d + a0, d, 0) + A([np.sin(a0), 0, np.cos(a0)]) * .010; P = np.stack([np.interp(d, [d[0], d[-1]], [P[0, i], P[-1, i]]) for i in range(3)], 1) + A([np.sin(a0), 0, np.cos(a0)]) * np.maximum(0, ((P - np.stack([np.interp(d, [d[0], d[-1]], [P[0, i], P[-1, i]]) for i in range(3)], 1)) @ A([np.sin(a0), 0, np.cos(a0)])).max()); F = np.tile(A([np.sin(a0), .12, np.cos(a0)]), (9, 1))      # cabo del cinturón
        K.banda('Torso', cuero(CUERO, .0045, .0, [(s, .021, .0026) for s in (.05, .08, .11, .14)], sem=5, ancho_borde=1), P, F, .0180, .0045, 10); u = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]); K.banda('Torso', metal(), [P[-1] - u * .012, P[-1] + u * .006, P[-1] + u * .036], F[:3], [.0195, .0190, .0025], .0062, 5)
        fin('Falda_Esqueleto', ('Torso', 'Thigh_L', 'Thigh_R'), dist=.08, oscuro=.50)
    else:
        a = np.linspace(-np.pi, np.pi, 241); H = np.concatenate([tela(a, 0 * a + d, 0) for d in np.arange(0, .115, .006)]); C = A([0, 0, Cb[1]])
        for i, (y, n, sep, w) in enumerate(((1.196, [.045, 1, .05], .006, .0235), (1.168, [-.20, 1, .02], .0118, .0215))):
            P, F = cincha(H, [0, y, Cb[1]], n, sep, .016); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); K.banda('Torso', cuero(CUERO * (1 if i else 1.1), .005, .0095 if i == 0 else 0, [(s, w * 1.1, .0032) for s in np.arange(.02, L, .09)] if i else (), sem=9 + 20 * i, ancho_borde=1), P, F, w, .0048, 84)
            j = np.argmin(np.abs(P[:, 0] - (-.012 if i == 0 else .115)) + 9 * (P[:, 2] < 0)); f = F[j]; t = P[(j + 2) % 96] - P[j - 2]; t /= np.linalg.norm(t); W = np.cross(f, t); c = P[j] + f * .0065; k = 1.15 if i == 0 else .8; R = [c + t * x * k + W * z * k + f * .003 for x, z in ((-.017, -.020), (-.011, -.0285), (.014, -.0285), (.020, -.020), (.020, .020), (.014, .0285), (-.011, .0285), (-.017, .020), (-.017, -.020))]
            for p, q in zip(R[:-1], R[1:]): K.tubo('Torso', metal(A([.50, .47, .43])), [p, q], .0040 * k, 6, 1, clave='heb')
            K.tubo('Torso', metal(), [c - t * .016 * k + f * .004, c + t * .023 * k + f * .006], [.0030, .0020], 6, 1, clave='heb2'); K.banda('Torso', cuero(CUERO_OSC, .003), [c - t * .040 * k + W * x + f * .0015 for x in (-w * 1.12, 0, w * 1.12)], [f] * 3, .0075, .0045, 2)
            if i == 0: Q = P[(j + 4 + np.arange(16)) % 96] if t[0] > 0 else P[(j - 4 - np.arange(16)) % 96]; FF = F[(j + 4 + np.arange(16)) % 96] if t[0] > 0 else F[(j - 4 - np.arange(16)) % 96]; K.banda('Torso', cuero(CUERO * 1.05, .0045, .0, [(s, .021, .0026) for s in np.arange(.03, .16, .022)], sem=61, ancho_borde=1), Q + FF * .0045, FF, [.0205] * 12 + [.004], .0045, 14)
        v, t = malla = (lambda P, n: (P.reshape(-1, 3), A([[i * 73 + j, i * 73 + j + 1, (i + 1) * 73 + j + 1] for i in range(n - 1) for j in range(72)] + [[i * 73 + j, (i + 1) * 73 + j + 1, (i + 1) * 73 + j] for i in range(n - 1) for j in range(72)])))(np.stack([tela(np.linspace(-np.pi, np.pi, 73), 0 * np.linspace(0, 1, 73) + d, 0) for d in np.linspace(0, .3, 8)]), 8); HU['tela'] = [(v, t)]
        fin('Cinturon_Esqueleto', ('tela',), dist=.03)

elif CUAL == 'botas':                              # -------- botas blandas con vuelta rota y correas
    g = aqui('Shin_L'); X0, _, Z0 = sitio('Ankle_L'); Lp = .523
    def cana(U, V, h=0.0):
        a = 2 * np.pi * U + np.pi; d = .262 + .272 * V; ar = .0045 * np.sin(d * 190 + 1.6 * np.sin(a + 1) + .9 * np.sin(2 * a)) * suave(.05, .3, V) * (1 - .3 * V) + .0022 * np.sin(d * 330 + 3 * a); r = .0600 - .0075 * suave(0, .7, V) + ar + h; return g(np.stack([.004 + r * np.sin(a), -d, -.004 + 1.10 * r * np.cos(a) - .003 * V], -1))
    K.tira('Shin_L', cuero(CUERO * .88, 0, sem=2), cana, 22, 15); K.tira('Shin_L', cuero(CUERO_OSC * .6, 0), lambda U, V: cana(U, V * .3, -.004), 16, 2, .3, da_vuelta=True)
    LU = .42                                       # la vuelta: sale por arriba, dobla y cuelga a jirones
    def vuelta(S, T): a = S / LU; q = cana(a, 0 * a, .002 + .010 * suave(0, .014, T) + .13 * T * (1 + .5 * np.sin(6 * np.pi * a + 1)) + .0035 * np.sin(a * 10 * np.pi) * suave(.02, .08, T)); return q + (g(np.stack([0 * a, .004 - T, 0 * a], -1)) - sitio('Shin_L'))
    K.tubo('Shin_L', cuero(CUERO * 1.05, 0), cana(np.linspace(0, 1, 25), np.zeros(25), .003) + (g([0, .003, 0]) - sitio('Shin_L')), .0062, 6, 24, tapa=False)
    K.recorte('Shin_L', cuero(CUERO * 1.02, .0, vetas=.0, sem=7), vuelta, [(0, 0)] + rasgado(9, LU, lambda u: .076 + .016 * np.cos(4 * np.pi * u), .027, 5) + [(LU, 0)], LU, .13, .013)
    for v0, v1, s0 in ((.50, .66, 1), (.68, .52, 2), (.80, .80, 3)):
        U = np.linspace(0, 1, 25); vv = v0 + (v1 - v0) * (.5 - .5 * np.cos(2 * np.pi * U)); P = cana(U, vv, .0015); F = P - cana(U, vv, -.03); K.banda('Shin_L', cuero(CUERO * .95, .003, sem=s0 * 9, ancho_borde=1), P, F, .0085, .0038, 24)
    # el pie
    zs = np.array([-.1005, -.092, -.075, -.045, -.010, .030, .070, .105, .135, .158, .170]); an = np.array([.002, .030, .0405, .0425, .0405, .0420, .0480, .0500, .0455, .0330, .0015]); al = np.array([.030, .090, .112, .122, .118, .098, .078, .066, .057, .046, .014]); cx = np.array([0, 0, 0, 0, 0, .001, .003, .005, .006, .005, .004]); I = lambda a: Pch(zs, a)
    def pie(U, V, h=0.0, z0=-.1005, z1=.170):
        z = z0 + (z1 - z0) * (.5 - .5 * np.cos(np.pi * U)) if z1 - z0 > .2 else z0 + (z1 - z0) * U; a = np.pi * (V * 1.0) ; w, t = I(an)(z) + h, I(al)(z) + h - .012; ar = .0022 * np.sin(z * 210 + 2 * np.cos(a)) * suave(-.02, .03, z) * suave(.12, .08, z) * np.sin(a); c, s_ = np.cos(a), np.sin(a); return np.stack([X0 + I(cx)(z) - w * np.sign(c) * np.abs(c)**.62, .010 + (t + ar) * np.abs(s_)**.80, Z0 + .021 * 0 + z + .003], -1)
    K.tira('Ankle_L', cuero(CUERO * .88, 0, sem=31), pie, 22, 14)
    def suela(U, V): z = -.106 + .283 * (.5 - .5 * np.cos(np.pi * U)); w = (I(an)(np.clip(z * .97, -.100, .170)) + .0055) * np.sin(np.pi * np.clip(U, 0, 1))**.3; p = A([[-1, .014], [-1.03, .007], [-1, .0005], [0, .0005], [1, .0005], [1.03, .007], [1, .014]]); j = np.rint(V * 6).astype(int); return np.stack([X0 + I(cx)(np.clip(z, -.1, .17)) + w * p[j, 0], p[j, 1], Z0 + z + .003], -1)
    K.tira('Ankle_L', cuero(CUERO_OSC * .8, 0, sem=33), suela, 18, 6, .8, da_vuelta=True)
    for z0, inc, w in ((.022, .030, .0095), (.074, .012, .0085)):
        V = np.linspace(.03, .97, 17); z = z0 + inc * np.cos(2 * np.pi * V) * -.5; P = np.stack([pie(A((np.arccos(1 - 2 * (q + .100) / .270)) / np.pi), A(v), .0012) for q, v in zip(z, V)]); F = P - A([X0, .02, Z0 + z0]); K.banda('Ankle_L', cuero(CUERO * .95, .003, sem=int(z0 * 900), ancho_borde=1), P, F, w, .0038, 16)
    # faldón roto que tapa la unión del tobillo
    LU2 = .36; K.recorte('Shin_L', cuero(CUERO * .95, .0, sem=17), lambda S, T: cana(S / LU2, 0 * S + .84 + T * 2.4, .0035 + .16 * T), [(0, 0)] + rasgado(8, LU2, lambda u: .042, .015, 15) + [(LU2, 0)], LU2, .07, .013)
    for p in K.P: p['espejo'] = True
    fin('Bota_Esqueleto', ('Shin_L', 'Ankle_L'), dist=.05, nombres={'Ankle_L': 'Bota_Esqueleto_pie'})

elif CUAL == 'carcaj':                             # -------- a la espalda, con la boca hacia el hombro derecho
    a, b = A([.088, 1.205, -.186]), A([-.128, 1.690, -.196]); L = np.linalg.norm(b - a); d = (b - a) / L; x = np.cross(d, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(d, x); C = lambda U, r, t: a + d * (t * L)[..., None] + r[..., None] * (x * np.cos(2 * np.pi * U)[..., None] + y * np.sin(2 * np.pi * U)[..., None]); R_ = lambda t: .0505 + .0115 * t + .0012 * np.sin(t * 23)
    def zig(S, T, Lu, Lv): q = np.abs(((S / Lu * 9) % 1) - .5) * 2; e = T / Lv; z = suave(.10, .05, np.abs(e - .24 - .52 * q)); return np.maximum(z, suave(.05, .025, np.minimum(np.abs(e - .13), np.abs(e - .87))))
    K.tira('Torso', cuero(CUERO * 1.12, 0, sem=3), lambda U, V: C(U, R_(V), V), 20, 10, da_vuelta=False); K.tira('Torso', cuero(CUERO_OSC * .5, 0), lambda U, V: C(U, R_(1 - V * .35) - .006, 1 - V * .35), 16, 2, .3); K.tira('Torso', cuero(CUERO_OSC * .4, 0), lambda U, V: C(U, .058 * (1 - V) + .001, 0 * V + .66), 16, 1, .2); K.tira('Torso', cuero(CUERO_OSC, 0), lambda U, V: C(U, .052 * V + .0005, .012 - .012 * V), 16, 2, .5)
    for t0, t1, g_ in ((.0, .125, zig), (.865, 1.0, zig)): K.tira('Torso', cuero(CUERO * .95, .004, 0, (), g_, sem=11, ancho_borde=1), lambda U, V: C(U, R_(t0 + (t1 - t0) * V) + .0036, t0 + (t1 - t0) * V), 20, 2, 1.3)
    U = np.linspace(0, 1, 25)
    for t in (.003, .125, .865, .998): K.tubo('Torso', cuero(CUERO * 1.05, 0), C(U, R_(0 * U + t) + .0035, 0 * U + t), .0042, 6, 24, tapa=False, clave='aro')
    for t0, t1 in ((.34, .44), (.66, .56), (.74, .74)): t = t0 + (t1 - t0) * (.5 - .5 * np.cos(2 * np.pi * U)); P = C(U, R_(t) + .0010, t); F = P - C(U, 0 * U + .001, t); K.banda('Torso', cuero(CUERO * .95, .003, sem=int(t0 * 70), ancho_borde=1), P, F, .0095, .0038, 24)
    for i, (r, w, l, dl) in enumerate(((.030, .3, .150, .05), (.034, 1.5, .175, -.03), (.030, 2.7, .135, .04), (.033, 3.9, .165, -.05), (.031, 5.1, .145, .02), (.004, 0, .190, 0))):      # flechas
        o = a + d * (.68 * L) + r * (x * np.cos(w) + y * np.sin(w)); e = d + .10 * (x * np.cos(w) + y * np.sin(w)) + dl * .3 * x; e /= np.linalg.norm(e); l = l + .32 * L; K.tubo('Torso', madera(CUERO_OSC * 1.1, 5), [o, o + e * l], [.0042, .0040], 6, 1, clave='asta', detalle=.8); K.tubo('Torso', cuero(CUERO_OSC * .7, 0), [o + e * (l - .006), o + e * (l + .010)], [.0052, .0056], 6, 1, clave='culatin')
        s = np.cross(e, x); s /= np.linalg.norm(s); z = np.cross(e, s)
        for j in range(3):
            q = w + j * 2.094; n = s * np.cos(q) + z * np.sin(q); c = [(0, 0), (.006, .006), (.020, .0135), (.045, .0165), (.066, .0170), (.069, .0110), (.074, .0165), (.090, .0160), (.104, .0125), (.100, 0)]; B = o + e * (l - .112); K.recorte('Torso', pluma(sem=4), lambda S, T: B + e * S[..., None] + n * (T * 1.15 + .003)[..., None] + np.cross(e, n) * (.0025 * np.sin(S * 40 + i))[..., None], c, .106, .019, .016, detalle=1.2, clave='pluma')
    fin('Carcaj_Esqueleto', ('Torso',), dist=.05)

elif CUAL == 'arco':                               # -------- ejes del puño: y arriba, z hacia donde se dispara. Tres mallas: el estudio dobla las palas
    EJE = Pch([0, .045, .090, .140, .200, .280, .360, .440, .510, .560, .583, .615, .650], [.000, -.001, .004, .010, .012, .002, -.022, -.060, -.100, -.128, -.134, -.130, -.112]); r = lambda y: np.interp(y, [0, .05, .09, .14, .22, .36, .50, .583, .62, .65], [.0135, .0140, .0145, .0135, .0130, .0115, .0098, .0085, .0070, .0025])
    y = np.linspace(-.088, .088, 9); K.tubo('ArcoCentro', vendaje(CUERO * .9, .0115, .2), np.stack([0 * y, y, EJE(np.abs(y))], 1), r(np.abs(y)) * 1.16, 12, 14)
    for s, h in ((1, 'ArcoArriba'), (-1, 'ArcoAbajo')):
        y = np.linspace(.078, .650, 18); K.tubo(h, madera(), np.stack([0 * y, s * y, EJE(y)], 1), r(y), 10, 22, plano=([1, 0, 0], 1.18), clave='pala'); 
        for y0, y1, e in ((.084, .108, .0050), (.196, .232, .0032), (.545, .578, .0030)): y = np.linspace(y0, y1, 4); K.tubo(h, vendaje(CUERO * (.75 if y0 < .2 else 1), .0070, .1), np.stack([0 * y, s * y, EJE(y)], 1), r(y) + e, 10, 6, clave=f'venda{y0}')
        for y0, y1, z, l in ((.135, .205, .020, 0), ): K.tubo(h, hueso(3), [[0, s * .112, EJE(.112) + .006], [0, s * .140, EJE(.14) + .019], [0, s * .172, EJE(.17) + .030], [0, s * .232, EJE(.21) + .046]], [.0120, .0125, .0085, .0012], 9, 12, plano=([1, 0, 0], .85), clave='pua')
        K.tubo(h, hueso(5), [[0, s * .118, EJE(.118) + .012], [0, s * .100, EJE(.1) + .030], [0, s * .080, EJE(.08) + .036]], [.0095, .0060, .0010], 8, 7, clave='pua2')
    exporta(SAL, K.monta('Arco_Esqueleto', TAM, dist=.02, muestras=MU, nombres={'ArcoCentro': 'Arco_Centro', 'ArcoArriba': 'Arco_Arriba', 'ArcoAbajo': 'Arco_Abajo'}), 90)
print(SAL, os.path.getsize(SAL) // 1024, 'KB')
