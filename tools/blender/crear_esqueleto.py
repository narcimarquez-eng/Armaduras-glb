"""Esqueleto completo, hueso a hueso, sobre el mismo esqueleto de animación que el resto de personajes.

    python tools/blender/crear_esqueleto.py salida.glb [rapido]
"""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from esculpir import *

RAPIDO = 'rapido' in sys.argv[2:]                    # borrador
bpy.ops.wm.read_factory_settings(use_empty=True); R_ = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'referencias', 'huesos_reposo.json')))
M = {k: np.array(v).reshape(4, 4).T for k, v in R_.items()}
def eje(h): m = M[h][:3, :3]; return m / np.linalg.norm(m, axis=0)
def sitio(h): return M[h][:3, 3]
def local(h): R, t = eje(h), sitio(h); return lambda *p: R @ np.array(p, float) + t
PIEZAS = []                                        # (hueso, campo, caras)
def campo(lo, hi, paso, gordo=1.0): return Campo(np.array(lo) - .012, np.array(hi) + .012, paso * (1.35 if RAPIDO else 1), gordo)
az = np.random.default_rng(5)

# ---------------------------------------------------------------- calavera
C = campo([-.105, 1.735, -.09], [.105, 2.02, .16], .0014)
C.elip([0, 1.921, .020], [.0865, .088, .099]); C.elip([0, 1.928, .060], [.070, .063, .066], .02); C.elip([0, 1.895, -.040], [.060, .055, .045], .02)
C.elip([0, 1.850, .092], [.040, .046, .040], .015); C.elip([0, 1.825, .100], [.036, .020, .035], .010)
for s in (1, -1):
    C.tubo([[s * .008, 1.908, .128], [s * .032, 1.918, .126], [s * .062, 1.908, .103]], [.0085, .0095, .007], .016)
    C.elip([s * .052, 1.866, .098], [.020, .013, .022], .012); C.tubo([[s * .056, 1.866, .092], [s * .0735, 1.868, .062], [s * .0765, 1.872, .020]], [.0095, .0060, .0062], .010, plano=([0, 1, 0], .75)); C.tubo([[s * .063, 1.906, .098], [s * .062, 1.886, .100], [s * .055, 1.868, .098]], .0068, .010)
    C.elip([s * .066, 1.838, .008], [.013, .024, .016], .010)
for s in (1, -1):
    C.elip([s * .100, 1.898, .072], [.027, .034, .034], .012, True)
    e = np.array([[np.cos(.18), s * np.sin(.18), 0], [-s * np.sin(.18), np.cos(.18), 0], [0, 0, 1]]); C.elip([s * .0355, 1.8905, .128], [.0235, .0190, .040], .005, True, e); C.elip([s * .036, 1.892, .100], [.018, .016, .030], .006, True)
    C.elip([s * .0065, 1.853, .140], [.0085, .0135, .034], .003, True); C.elip([s * .030, 1.835, .134], [.010, .014, .010], .010, True)
C.elip([0, 1.866, .142], [.007, .014, .030], .004, True); C.tubo([[0, 1.910, .126], [0, 1.892, .136], [0, 1.879, .142]], [.0072, .0068, .0055], .010)
C.elip([0, 1.800, .035], [.045, .030, .045], .010, True)      # hueco de la base, detrás de la boca
arco = lambda a, rx, z0, rz: np.array([np.sin(a) * rx, 0, z0 + rz * np.cos(a)])
C.tubo([arco(a, .0325, .070, .058) + [0, 1.819, 0] for a in np.linspace(-1.55, 1.55, 11)], .0095, .006); C.tubo([arco(a, .0300, .070, .057) + [0, 1.7735, 0] for a in np.linspace(-1.5, 1.5, 11)], .0085, .006)
for s in (1, -1):                                  # quijada: cuerpo, y rama en lámina
    C.tubo([[0, 1.757, .121], [s * .020, 1.756, .118], [s * .043, 1.764, .085], [s * .056, 1.777, .050]], [.0125, .0120, .0110, .0115], .008, plano=([1, 0, 0], 1.3))
    for t in np.linspace(0, 1, 6): C.tubo([[s * (.056 + .001 * t), 1.774 + .012 * t, .036 + .026 * t], [s * .0620, 1.825, .030 + .026 * t], [s * .0640, 1.864 - .014 * np.sin(np.pi * t), .024 + .034 * t]], [.0062, .0048, .0052], .008, n=8)
    C.tubo([[s * .054, 1.783, .070], [s * .056, 1.774, .040], [s * .060, 1.792, .024], [s * .064, 1.862, .022]], [.0070, .0088, .0070, .0072], .006)
C.elip([0, 1.758, .126], [.017, .012, .010], .006)
for i in range(14):                                # dientes
    a = (i - 6.5) * .205; w = [.0052, .0044, .0047, .0045, .0046, .0052, .0054][int(abs(i - 6.5))]
    for y, rx, rz, alto, g in ((1.8055, .0350, .0605, .0085, 1.0), (1.7875, .0325, .0590, .0080, .90)):
        p = arco(a, rx, .070, rz) + [0, y + .0006 * az.normal(), 0]; n = np.array([np.sin(a) / rx, 0, np.cos(a) / rz]); n /= np.linalg.norm(n); C.caja(p, [w * g, alto, .0044], [[n[2], 0, -n[0]], [0, 1, 0], n], .0024, .0012)
for s in (1, -1): C.tubo([[s * .02, 1.7965, .16], [s * .052, 1.7965, .10], [s * .056, 1.7965, .070]], .0011, .0012, True)
PIEZAS.append(('Head', C, 3300))

# ---------------------------------------------------------------- columna
CURVA = np.array([[1.10, -.050], [1.17, -.028], [1.24, -.016], [1.31, -.024], [1.40, -.050], [1.50, -.070], [1.59, -.072], [1.68, -.048], [1.72, -.034], [1.77, -.014], [1.84, .000]])
zc = lambda y: float(Pch(CURVA[:, 0], CURVA[:, 1])(y)); dz = lambda y: (zc(y + .01) - zc(y - .01)) / .02
def vertebra(C, y, rx, rz, h, es, tr, cae):
    z = zc(y); t = np.array([0, 1, dz(y)]); t /= np.linalg.norm(t); f = np.array([0, -t[2], t[1]]); c = np.array([0, y, z])
    C.elip(c, [rx * .86, h * 1.05, rz * .86], .003, ejes=[[1, 0, 0], t, f])
    for g in (1, -1): C.elip(c + t * h * .72 * g, [rx, h * .40, rz], .004, ejes=[[1, 0, 0], t, f])
    C.tubo([c - f * rz * .8, c - f * (rz + es * .55) - t * cae * .4, c - f * (rz + es) - t * cae], [.0065, .0055, .0065], .005, plano=([1, 0, 0], 1.3))
    for s in (1, -1): C.tubo([c - f * rz * .9, c - f * (rz * 1.2) + np.array([s * tr * .6, .002, 0]), c - f * (rz * 1.45) + np.array([s * tr, .004, 0])], [.006, .0055, .0062], .005); C.elip(c - f * rz * 1.25 + t * h + np.array([s * .012, 0, 0]), [.007, .009, .006], .004)
K = campo([-.03, 1.700, -.085], [.03, 1.875, .04], .0014)
for i, y in enumerate((1.722, 1.746, 1.770, 1.794, 1.818)): vertebra(K, y, .0200, .0165, .0098, .026 - .002 * i, .024, .006)
K.tubo([[0, y, zc(y)] for y in np.linspace(1.706, 1.835, 8)], .0145, .004); K.elip([0, 1.842, .004], [.024, .011, .018]); PIEZAS.append(('Neck', K, 650))

T = campo([-.225, 1.055, -.135], [.225, 1.72, .15], .0022)
for i in range(5): vertebra(T, 1.183 + .0345 * i, .0265 - .0008 * i, .0205, .0128, .032, .044, .010)
YT = [1.354 + .0297 * i for i in range(12)]
for y in YT: vertebra(T, y, .0205, .0175, .0108, .028, .026, .020)
T.tubo([[0, y, zc(y)] for y in np.linspace(1.17, 1.345, 8)], .0200, .005); T.tubo([[0, y, zc(y)] for y in np.linspace(1.34, 1.70, 14)], .0150, .004)
T.tubo([[0, 1.160, -.034], [0, 1.115, -.058], [0, 1.080, -.050]], [.034, .024, .008], .010, plano=([0, 0, 1], 1.7))
for s in (1, -1):                                  # pelvis
    cresta = curva([[s * .030, 1.190, -.068], [s * .070, 1.232, -.056], [s * .115, 1.240, -.008], [s * .134, 1.218, .040], [s * .128, 1.186, .062]], 30); base = curva([[s * .036, 1.128, -.052], [s * .070, 1.140, -.036], [s * .100, 1.160, -.010], [s * .112, 1.166, .012], [s * .116, 1.160, .030]], 30)
    T.tubo(cresta, .0105, .008)
    for a, b in zip(cresta, base): m = (a + b) / 2 + [-s * .006, 0, -.004]; T.tubo([a, m, b], [.008, .0058, .010], .006, n=6)
    c = np.array([s * .107, 1.150, .002]); T.elip(c, .036, .012); T.tubo([c + [0, -.01, .02], [s * .060, 1.140, .068], [s * .010, 1.122, .078]], [.014, .010, .013], .010); T.tubo([c + [-s * .006, -.02, -.01], [s * .084, 1.082, -.012], [s * .060, 1.080, .020], [s * .014, 1.108, .070]], [.015, .016, .010, .010], .008); T.elip([s * .118, 1.150, .001], .0310, .004, True)
esterno = lambda y: .098 + .020 * suave(1.64, 1.53, y)
T.tubo([[0, 1.650, .094], [0, 1.632, .100]], [.024, .020], .008, plano=([0, 0, 1], 2.4)); T.tubo([[0, 1.622, .103], [0, 1.560, .115], [0, 1.512, .120]], [.0165, .0185, .0165], .006, plano=([0, 0, 1], 2.2)); T.tubo([[0, 1.505, .120], [0, 1.478, .118]], [.010, .005], .006)
ANCHO = [.082, .112, .134, .149, .159, .166, .168, .165, .157, .143, .124, .104]; FRENTE = [1.640, 1.618, 1.594, 1.570, 1.547, 1.527, 1.511, 0, 0, 0, 0, 0]; CAE = [.030, .044, .054, .062, .068, .074, .080, .080, .076, .068, .050, .034]
puntas = {}
for i in range(12):
    y0 = YT[11 - i] + .006; w = ANCHO[i]; zb = zc(y0) - .018; fr = .098 + .012 * min(i, 4) / 4; zm = (zb - .026 + fr) / 2; rz = (fr - zb + .026) / 2
    for s in (1, -1):
        fin = {7: 2.36, 8: 2.12, 9: 1.88, 10: 1.50, 11: 1.10}.get(i, 2.45); L = [[s * .018, y0, zb]]
        for a in np.linspace(.32, fin, 9): t = a / 2.45; L.append([s * w * np.sin(a)**.82 if a < np.pi else 0, y0 - CAE[i] * 1.25 * np.sin(min(t, 1) * 1.45), zm - rz * np.cos(a)])
        j = az.normal(size=3) * .0014; L = np.array(L); L[3:] += j
        for d in (.0042, -.0042): T.tubo(L + [0, d, 0], np.interp(np.linspace(0, 1, 10), [0, .15, .85, 1], [.0072, .0060, .0064, .0066]), .0035, plano=([0, 1, 0], .9), n=26)
        p = L[-1]; puntas[i, s] = p
        if i < 7: q = np.array([s * .013, FRENTE[i], esterno(FRENTE[i])]); T.tubo([p, (p + q) / 2 + [0, -.010 if i > 2 else -.002, .006], q], [.0072, .0062, .0068], .004)
        elif i < 10: q = puntas[i - 1, s]; T.tubo([p, (p * .45 + q * .55) + [-s * .012, 0, .004], q + [-s * .020, .002, .006]], [.0068, .0055, .0055], .004)
    # la 6.ª a la 9.ª terminan pegadas al cartílago de arriba
for s in (1, -1):
    T.tubo([[s * .016, 1.652, .094], [s * .070, 1.672, .092], [s * .130, 1.682, .050], [s * .178, 1.690, .004]], [.0125, .0085, .0085, .0110], .005)
    a, b, g = np.array([s * .072, 1.655, -.098]), np.array([s * .092, 1.485, -.118]), np.array([s * .172, 1.640, -.030])
    for t in np.linspace(0, 1, 20): p = a * (1 - t) + b * t; q = g * (1 - .8 * t) + (b + [s * .012, .01, .01]) * .8 * t; T.tubo([p, (p + q) / 2 + [0, 0, -.004], q], [.0062, .0042, .0062], .008, n=6)
    T.tubo([[s * .070, 1.628, -.104], [s * .130, 1.660, -.092], [s * .180, 1.688, -.040], [s * .196, 1.692, -.006]], [.006, .0075, .009, .0115], .006); T.elip(g + [s * .002, .002, .012], [.012, .021, .017], .008); T.tubo([[s * .150, 1.655, -.025], [s * .160, 1.655, .012], [s * .168, 1.645, .030]], [.008, .007, .0075], .005)
PIEZAS.append(('Torso', T, 6600))

# ---------------------------------------------------------------- brazos y piernas (lado izquierdo; el otro es su reflejo)
def hueso(h, y0, y1, ancho, paso, gordo):
    p = local(h); q = np.array([p(x, y, z) for x in (-ancho, ancho) for y in (y0, y1) for z in (-ancho, ancho)]); return p, eje(h), campo(q.min(0), q.max(0), paso, gordo), 0
p, E, C, n = hueso('UpperArm_L', -.325, .035, .045, .0018, 1.14); X, Y, Z = E.T
C.elip(p(-.004, .002, 0), [.0285, .0275, .0275]); C.elip(p(.018, -.006, .004), [.017, .024, .021], .008); C.tubo([p(.004, -.02, 0), p(.006, -.08, .002), p(.003, -.17, .003), p(.001, -.24, 0), p(0, -.282, -.001)], [.0215, .0150, .0128, .0145, .0185], .010)
C.tubo([p(-.026, -.283, -.002), p(0, -.292, .002), p(.024, -.286, .004)], [.0145, .0140, .0150], .006); C.elip(p(-.030, -.276, -.003), [.010, .012, .009], .006); C.elip(p(0, -.272, -.018), [.012, .016, .007], .005, True); C.tubo([p(.014, -.045, .010), p(.013, -.09, .010), p(.010, -.13, .008)], [.006, .007, .004], .008); PIEZAS.append(('UpperArm_L', C, 650))
p, E, C, n = hueso('Forearm_L', -.292, .030, .045, .0016, 1.2)
C.tubo([p(-.008, .016, -.019), p(-.007, -.020, -.014), p(-.010, -.11, -.014), p(-.008, -.20, -.015), p(-.006, -.262, -.017)], [.0140, .0140, .0090, .0078, .0085], .006); C.elip(p(-.006, -.020, .002), [.013, .012, .012], .006); C.elip(p(-.006, -.268, -.018), [.0095, .012, .0095], .004)
C.elip(p(.012, -.016, .007), [.0125, .0085, .0125]); C.tubo([p(.013, -.02, .008), p(.010, -.055, .006), p(.013, -.13, .013), p(.005, -.21, .015), p(.001, -.262, .011)], [.0095, .0085, .0092, .0098, .0150], .006); C.elip(p(0, -.264, .012), [.0165, .0115, .0195], .006); C.elip(p(.010, -.048, .000), [.007, .012, .007], .006); PIEZAS.append(('Forearm_L', C, 800))

F = [f'Hand_L_Finger{i}' for i in range(1, 5)]; pm = local('hand_L'); q = np.array([sitio(f) for f in F] + [sitio('hand_L'), sitio('Hand_L_Thumb')]); C = campo(q.min(0) - .022, q.max(0) + .022, .0011, 1.18)
raiz = [pm(.004 + .001 * i, -.032 - .001 * abs(i - 1), .020 - .0125 * i) for i in range(4)]
for i in range(4):                                 # carpo en dos filas y metacarpianos
    C.elip(pm(.000 + .0015 * i, -.009, .015 - .0105 * i), [.0095, .0095, .0072], .0025, ejes=eje('hand_L').T); C.elip(pm(.003 + .001 * i, -.0235, .018 - .0115 * i), [.0090, .0085, .0070], .0025, ejes=eje('hand_L').T)
    a, b = raiz[i], sitio(F[i]); C.tubo([a, a * .75 + b * .25, a * .4 + b * .6, b], [.0072, .0050, .0046, .0072], .0025)
C.elip(sitio('Hand_L_Thumb'), .0085, .004); C.tubo([pm(.0, -.020, .022), sitio('Hand_L_Thumb')], [.0085, .0075], .005); PIEZAS.append(('hand_L', C, 650))
PUNTA = {1: .026, 2: .029, 3: .027, 4: .022}
def falange(h, a, b, r, punta=False):
    a, b = np.array(a), np.array(b); C = campo(np.minimum(a, b) - .012, np.maximum(a, b) + .012, .0009, 1.18); d = b - a; L = np.linalg.norm(d)
    if punta: C.tubo([a, a + d * .35, a + d * .8, b], [r * 1.12, r * .66, r * .60, r * .42], .002)
    else: C.tubo([a, a + d * .3, a + d * .7, a + d * .93], [r * 1.16, r * .74, r * .70, r * .98], .002)
    PIEZAS.append((h, C, 100))
for i in range(1, 5):
    h = f'Hand_L_Finger{i}'; r = .0068 if i < 4 else .0060; falange(h, sitio(h), sitio(h + '_Mid'), r); falange(h + '_Mid', sitio(h + '_Mid'), sitio(h + '_Distal'), r * .90); falange(h + '_Distal', sitio(h + '_Distal'), sitio(h + '_Distal') - eje(h + '_Distal')[:, 1] * PUNTA[i], r * .82, True)
falange('Hand_L_Thumb', sitio('Hand_L_Thumb'), sitio('Hand_L_Thumb_Distal'), .0076); falange('Hand_L_Thumb_Distal', sitio('Hand_L_Thumb_Distal'), sitio('Hand_L_Thumb_Distal') - eje('Hand_L_Thumb_Distal')[:, 1] * .030, .0068, True)

p, E, C, n = hueso('Thigh_L', -.570, .040, .055, .0022, 1.12)
C.elip(p(0, 0, 0), .0275); C.tubo([p(0, 0, 0), p(.026, -.018, -.002), p(.032, -.034, -.004)], [.0175, .0170, .0190], .010); C.elip(p(.034, -.014, -.008), [.012, .022, .016], .010); C.elip(p(.016, -.072, -.012), [.010, .012, .009], .010)
C.tubo([p(.030, -.045, -.003), p(.026, -.12, .004), p(.014, -.26, .010), p(.004, -.40, .008), p(.000, -.500, .002)], [.0230, .0190, .0172, .0195, .0290], .012)
for s in (1, -1): C.elip(p(s * .0255, -.532, -.006), [.0205, .0285, .0330], .008); C.elip(p(s * .040, -.515, -.004), [.009, .014, .014], .008)
C.elip(p(0, -.545, -.030), [.0085, .026, .020], .006, True); C.elip(p(0, -.520, .036), [.012, .024, .010], .008, True); PIEZAS.append(('Thigh_L', C, 850))
p, E, C, n = hueso('Shin_L', -.545, .040, .055, .0020, 1.14)
for s in (1, -1): C.elip(p(s * .0215 - .002, -.014, -.002), [.0250, .0125, .0270], .006)
C.tubo([p(-.003, -.022, 0), p(-.004, -.060, .003), p(-.006, -.16, .006), p(-.006, -.32, .002), p(-.004, -.46, 0), p(-.003, -.515, 0)], [.0330, .0235, .0165, .0140, .0150, .0195], .010); C.elip(p(-.002, -.052, .025), [.010, .017, .009], .010); C.tubo([p(-.003, -.07, .018), p(-.006, -.20, .018), p(-.007, -.34, .012)], [.007, .0065, .004], .010)
C.elip(p(-.020, -.528, .002), [.0095, .017, .012], .006); C.elip(p(.034, -.036, -.014), [.0125, .0150, .0130]); C.tubo([p(.034, -.04, -.014), p(.032, -.10, -.013), p(.034, -.28, -.012), p(.030, -.44, -.010), p(.025, -.510, -.008)], [.0095, .0072, .0066, .0070, .0095], .005); C.elip(p(.026, -.525, -.008), [.0095, .020, .0115], .006)
C.elip(p(-.001, .014, .044), [.0230, .0255, .0125], .003); PIEZAS.append(('Shin_L', C, 1000))
x0, y0, z0 = sitio('Ankle_L'); C = campo([x0 - .05, .0, -.095], [x0 + .06, .105, .16], .0018); a = lambda x, y, z: np.array([x0 + x, y, z])
C.elip(a(0, .078, -.012), [.0205, .0170, .0270]); C.tubo([a(0, .066, -.020), a(0, .042, -.055), a(0, .030, -.075)], [.0160, .0175, .0185], .006); C.elip(a(-.012, .058, .022), [.0155, .0140, .0190], .005); C.elip(a(.016, .048, .020), [.0135, .0125, .0190], .005)
for i in range(5):
    q = a(-.024 + .0125 * i, .046 - .005 * i, .040 - .003 * i); b = a(-.030 + .0160 * i, .018, [.090, .095, .090, .082, .073][i]); r = .0095 if i == 0 else .0070; C.tubo([q, (q + b) / 2 + [0, .004, 0], b], [r, r * .72, r], .003); L = [.038, .031, .028, .024, .020][i]; g = b + [.0015 * i, -.006, L]
    C.tubo([b + [0, 0, .008], (b + g) / 2 + [0, .002, 0], g], [r * .92, r * .72, r * .80], .001); C.tubo([g + [0, 0, .003], g + [0, -.002, .014]], [r * .75, r * .45], .001)
PIEZAS.append(('Ankle_L', C, 700))

# ---------------------------------------------------------------- mallas y texturas
TAM = 1024 if RAPIDO else 2048; mallas = [c.malla(n) for _, c, n in PIEZAS]; print('caras de media figura', sum(len(t) for _, t in mallas)); o, G = desplegar(mallas, 'Esqueleto', .0025, detalle=[{'Head': 2.0, 'Neck': 1.1, 'Torso': 1.0}.get(h, 1.6 if 'and' in h else 1.15) for h, _, _ in PIEZAS]); V, F_, U, N = datos(o)
# el lado derecho sólo hace sombra
dcha = [i for i, (h, _, _) in enumerate(PIEZAS) if '_L' in h]; q = np.isin(G, dcha); me = bpy.data.meshes.new('r'); me.from_pydata(V * [-1, 1, 1], [], F_[q][:, ::-1]); bpy.context.scene.collection.objects.link(bpy.data.objects.new('reflejo', me))
Pos, Nor, Tan, Bit, Car = texeles(V, F_, U, N, TAM); m = Car >= 0; g = np.where(m, G[Car], -1); AO = cv2.resize(oclusion(o, TAM // 2, .10, 12 if RAPIDO else 40).astype(np.float32), (TAM, TAM)); P, n0 = Pos[m], Nor[m]; gm = g[m]
gr, cav, lej = np.zeros_like(P), np.zeros(len(P)), np.zeros(len(P))
for i, (h, c, _) in enumerate(PIEZAS):
    k = gm == i
    if k.any(): gr[k] = c.grad(P[k]); u = gr[k]; cav[k] = c.mide(P[k] + u * .0035) - .0035; lej[k] = c.mide(P[k] - u * .0035) + .0035
hueco = np.clip(-cav / .0012, 0, 1); filo = np.clip(lej / .0012, 0, 1)      # rincones y aristas
macro, medio, fino = fbm(P, 28, 3, 1), fbm(P, 130, 3, 5), fbm(P, 700, 2, 9); poros = suave(.80, .90, ruido(P, 1100, 21)) * suave(.50, .70, ruido(P, 60, 22))
HUESO, CLARO, SUCIO, NEGRO = np.array([.74, .675, .545]), np.array([.86, .81, .69]), np.array([.40, .315, .205]), np.array([.13, .092, .06])
mez = lambda a, b, t: a * (1 - t[:, None]) + b * t[:, None]; ao = AO[m]
c = mez(np.tile(HUESO, (len(P), 1)), CLARO, .75 * suave(.42, .70, macro)); c = mez(c, SUCIO, .55 * suave(.52, .74, medio)); c = mez(c, SUCIO, .45 * suave(.60, .35, macro) * suave(.35, .6, fino)); c = mez(c, CLARO, .55 * filo); c = mez(c, SUCIO, .75 * hueco); c = mez(c, NEGRO, .55 * suave(.4, 1, hueco) * suave(.35, .6, medio)); c = mez(c, NEGRO, .5 * poros)
# grietas: líneas quebradas sobre la calavera y los huesos largos
alto = .00035 * (medio - .5) + .00018 * (fino - .5) - .0004 * poros; cab = gm == 0
def grieta(L, sem, k, w=.0015):
    r = np.random.default_rng(sem); Q = [np.array(p, float) for p in L]
    for _ in range(4): Z = [Q[0]]; [Z.extend([(a + b) / 2 + r.normal(size=3) * np.linalg.norm(b - a) * .16, b]) for a, b in zip(Q[:-1], Q[1:])]; Q = Z
    d = np.full(k.sum(), 9.); X = P[k]
    for i, (a, b) in enumerate(zip(Q[:-1], Q[1:])): v = b - a; t = np.clip(((X - a) @ v) / (v @ v), 0, 1); e = np.linalg.norm(X - a - t[:, None] * v, axis=1); d = np.minimum(d, e / np.interp(i / len(Q), [0, .1, .6, 1], [.6, 1, .9, .35]))
    q = suave(w * 1.35, w * .35, d); c[k] = mez(c[k], NEGRO * .6, .92 * q); c[k] = mez(c[k], SUCIO, .35 * suave(w * 5, w, d) * (1 - q)); alto[k] -= .0011 * q
cr = lambda th, ph: np.array([0, 1.921, .022]) + np.array([.088 * np.sin(np.radians(th)) * np.cos(np.radians(ph)), .090 * np.sin(np.radians(ph)), .102 * np.cos(np.radians(th)) * np.cos(np.radians(ph))])
sup = cab & (P[:, 1] > 1.87)
for i, L in enumerate(([cr(35, 20), cr(30, 38), cr(12, 52), cr(20, 72)], [cr(30, 38), cr(55, 42), cr(70, 35)], [cr(12, 52), cr(-10, 50)], [cr(95, 12), cr(110, 30), cr(100, 48), cr(130, 62)], [cr(110, 30), cr(135, 28), cr(150, 12)], [cr(180, 78), cr(172, 55), cr(185, 38), cr(178, 20)], [cr(185, 38), cr(205, 34), cr(222, 18), cr(238, 20)], [cr(172, 55), cr(150, 45)], [cr(250, 40), cr(268, 30), cr(262, 12)], [cr(-35, 30), cr(-50, 45)])): grieta(L, 30 + i, sup)
idx = {h: i for i, (h, _, _) in enumerate(PIEZAS)}
for j, (h, a, b, x) in enumerate((('UpperArm_L', -.09, -.19, .012), ('Thigh_L', -.18, -.33, .02), ('Thigh_L', -.40, -.48, -.01), ('Shin_L', -.08, -.20, -.012), ('Forearm_L', -.06, -.13, .015))): p = local(h); grieta([p(x, a, .016), p(x - .006, (a + b) / 2, .017), p(x + .005, b, .015)], 60 + j, gm == idx[h], .0012)
# dientes más claros y amarillos en la raíz; cuencas y nariz a oscuras
d = cab & (P[:, 2] > .085) & (P[:, 1] < 1.8155) & (P[:, 1] > 1.7785); t = suave(.019, .006, np.abs(P[:, 1] - 1.7965)) * d; c[:] = mez(c, np.array([.88, .82, .66]), .75 * t); c[:] = mez(c, NEGRO, d * suave(.0016, .0004, np.abs(P[:, 1] - 1.7965)) * .9)
for s in (1, -1): q = np.linalg.norm((P - [s * .036, 1.891, .098]) / [.021, .0175, .026], axis=1); c[:] = mez(c, np.array([.055, .02, .015]), cab * suave(1.12, .72, q))
c[:] = mez(c, NEGRO * .5, cab * suave(1.25, .85, np.linalg.norm((P - [0, 1.857, .118]) / [.013, .020, .024], axis=1)))
ao2 = np.clip(ao, 0, 1); c = c * (.30 + .70 * ao2**1.15)[:, None] * mez(np.tile([1., .90, .78], (len(P), 1)), np.ones(3), suave(.2, .85, ao2))
# relieve fino: gradiente de la altura en el atlas
H = np.zeros((TAM, TAM)); H[m] = alto; H = rellena(H, m); gy, gx = np.gradient(ndi.gaussian_filter(H, .6)); tx, ty = Tan[m], Bit[m]; lu, lv = np.maximum(np.linalg.norm(tx, axis=1), 1e-9), np.maximum(np.linalg.norm(ty, axis=1), 1e-9)
nn = gr - tx / lu[:, None]**2 * gx[m][:, None] + ty / lv[:, None]**2 * gy[m][:, None]; nn /= np.linalg.norm(nn, axis=1, keepdims=True); tn = a_tangente(nn, n0, tx, ty); tn[:, 2] = np.maximum(tn[:, 2], .15); tn /= np.linalg.norm(tn, axis=1, keepdims=True)
COL, NOR, ORM = np.zeros((TAM, TAM, 3)), np.zeros((TAM, TAM, 3)), np.zeros((TAM, TAM, 3)); COL[m] = c; NOR[m] = tn * .5 + .5; ORM[m] = np.stack([ao2, np.clip(.62 + .22 * hueco + .12 * (medio - .5) - .10 * filo, 0, 1), 0 * ao], 1); COL, NOR, ORM = (rellena(q, m) for q in (COL, NOR, ORM))
mat = material('Huesos', imagen('h_color', tono_estudio(COL)), imagen('h_normal', cv2.resize(NOR.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_AREA), False), imagen('h_orm', cv2.resize(ORM.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA), False))
yy, xx = np.mgrid[0:128, 0:128] / 127.; r = np.hypot(xx - .5, yy - .5) * 2; ojo = np.stack([np.interp(r, [0, .22, .5, 1], [1, .85, .42, .06]), np.interp(r, [0, .22, .5, 1], [.55, .16, .012, .0]), np.interp(r, [0, .22, .5, 1], [.14, .02, .0, .0])], -1); fuego = material('Ojos_Fuego', imagen('ojos', tono_estudio(ojo * [.92, .6, .6])), rug=.4, emite=1.)

# ---------------------------------------------------------------- por huesos, en sus ejes
nodos = {}
def anade(h, nombre, V, T, U, N, m): I = np.linalg.inv(M[h]); B = np.linalg.inv(M[h][:3, :3]).T; n = N @ np.linalg.inv(M[h][:3, :3]); n = N @ M[h][:3, :3]; n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); nodos.setdefault(h, []).append((nombre, V @ I[:3, :3].T + I[:3, 3], T, U, n, m))
for i, (h, _, _) in enumerate(PIEZAS):
    k = G == i; b = 'Hueso_' + h; anade(h, b, V, F_[k], U[k], N[k], mat)
    if '_L' in h: h2 = h.replace('_L', '_R'); anade(h2, 'Hueso_' + h2, V * [-1, 1, 1], F_[k][:, ::-1], U[k][:, ::-1], N[k][:, ::-1] * [-1, 1, 1], mat)
th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, 17), np.linspace(0, 1.35, 7)); D = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)], -1); I = np.arange(119).reshape(7, 17); Q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4); Q = np.concatenate([Q[:, [0, 1, 2]], Q[16:, [0, 2, 3]]]); uv = np.stack([.5 + .5 * np.sin(ph) * np.cos(th), .5 + .5 * np.sin(ph) * np.sin(th)], -1).reshape(-1, 2)
for s, n in ((1, 'i'), (-1, 'd')): v = np.array([s * .0355, 1.8895, .098]) + D.reshape(-1, 3) * [.0130, .0118, .0130]; anade('Head', 'Ojo_Fuego_' + n, v, Q, uv[Q], D.reshape(-1, 3)[Q], fuego)
print('caras', sum(len(q[2]) for L in nodos.values() for q in L)); exporta(sys.argv[1], nodos); print(os.path.getsize(sys.argv[1]) // 1024, 'KB')
