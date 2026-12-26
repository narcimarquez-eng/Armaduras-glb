"""Escudos por grados: los 20 temas de las armas x 2 tipos (escudo grande y rodela) = 40.  python crear_escudos_grados.py salida/ [tema|tipo|número|D C B A S ...]

Se construyen planos (x a los lados, y arriba, z hacia el enemigo) y al final se comban. La mano cierra sobre un asa vertical en z = -.052, donde el estudio pone el puño izquierdo.
"""
import sys

from scipy.spatial import cKDTree

from arma_base import *
from crear_armas_grados import NEGRO, T, Tema

PRIMERO = 53       # piezas/shield/53.glb …: tema * 2 + tipo
CLASES = ['escudo', 'rodela']
nombre = lambda k, i: ['Escudo', 'Rodela'][i] + ' ' + T[k]['n']

# Medio contorno derecho, de arriba al centro hasta abajo al centro, por tramos suaves
SILUETA = dict(
    recluta=[[(0, .30), (.12, .31), (.225, .325)], [(.225, .325), (.24, .08), (.17, -.17), (0, -.37)]],
    cazador=[[(0, .34), (.13, .27), (.205, .08), (.20, -.10), (.12, -.27), (0, -.35)]],
    legion=[[(0, .35), (.17, .35)], [(.17, .35), (.212, .33), (.225, .29)], [(.225, .29), (.225, -.29)], [(.225, -.29), (.212, -.33), (.17, -.35)], [(.17, -.35), (0, -.35)]],
    norte=[[(0, .29), (.205, .205), (.29, 0), (.205, -.205), (0, -.29)]],
    lobo=[[(0, .25), (.09, .26), (.21, .37)], [(.21, .37), (.215, .26), (.25, .16)], [(.25, .16), (.205, .06), (.20, -.03)], [(.20, -.03), (.15, -.20), (0, -.39)]],
    dunas=[[(0, .37), (.10, .27), (.225, .22)], [(.225, .22), (.19, 0), (.225, -.20)], [(.225, -.20), (.10, -.26), (0, -.38)]],
    cruzado=[[(0, .33), (.13, .31), (.22, .19), (.19, -.05), (.10, -.27), (0, -.43)]],
    vibora=[[(0, .36), (.09, .24), (.20, .22)], [(.20, .22), (.23, .10), (.17, 0)], [(.17, 0), (.20, -.10), (.12, -.20)], [(.12, -.20), (.09, -.31), (0, -.42)]],
    leon=[[(0, .34), (.05, .29), (.12, .28), (.23, .35)], [(.23, .35), (.25, .10), (.19, -.15), (0, -.40)]],
    carmesi=[[(0, .26), (.10, .27), (.24, .40)], [(.24, .40), (.20, .22), (.28, .13)], [(.28, .13), (.19, .06), (.23, -.06)], [(.23, -.06), (.14, -.12), (.15, -.23)], [(.15, -.23), (.07, -.28), (0, -.45)]],
    jade=[[(0, .39), (.07, .27), (.17, .20), (.225, .05), (.18, -.14), (.08, -.28), (0, -.42)]],
    glaciar=[[(0, .34), (.10, .39)], [(.10, .39), (.15, .27)], [(.15, .27), (.25, .22)], [(.25, .22), (.22, -.04)], [(.22, -.04), (.24, -.14)], [(.24, -.14), (.09, -.30)], [(.09, -.30), (0, -.45)]],
    dragon=[[(0, .28), (.09, .26), (.27, .42)], [(.27, .42), (.25, .22), (.30, .12)], [(.30, .12), (.22, .05), (.235, -.08)], [(.235, -.08), (.14, -.14), (.13, -.26)], [(.13, -.26), (.06, -.30), (0, -.46)]],
    cristal=[[(0, .42), (.06, .28)], [(.06, .28), (.19, .38)], [(.19, .38), (.20, .17)], [(.20, .17), (.29, .08)], [(.29, .08), (.18, -.12)], [(.18, -.12), (.17, -.24)], [(.17, -.24), (0, -.47)]],
    tormenta=[[(0, .32), (.11, .28)], [(.11, .28), (.26, .39)], [(.26, .39), (.21, .12)], [(.21, .12), (.27, .10)], [(.27, .10), (.16, -.14)], [(.16, -.14), (.20, -.17)], [(.20, -.17), (0, -.46)]],
    fenix=[[(0, .30), (.08, .24), (.16, .29), (.21, .42)], [(.21, .42), (.24, .27), (.28, .22)], [(.28, .22), (.24, .08), (.255, -.03)], [(.255, -.03), (.17, -.15), (.16, -.26)], [(.16, -.26), (.08, -.32), (0, -.46)]],
    serafin=[[(0, .42), (.07, .31), (.23, .32)], [(.23, .32), (.21, .15), (.255, .04)], [(.255, .04), (.18, -.10), (.11, -.27), (0, -.48)]],
    abismo=[[(0, .36), (.055, .39), (.10, .33)], [(.10, .33), (.17, .33), (.19, .26)], [(.19, .26), (.25, .22), (.245, .15)], [(.245, .15), (.28, .07), (.24, 0)], [(.24, 0), (.20, -.18), (.10, -.24), (0, -.42)]],
    vacio=[[(0, .20), (.09, .24), (.17, .46)], [(.17, .46), (.27, .30), (.28, .06), (.18, -.14)], [(.18, -.14), (.19, -.24), (.13, -.27)], [(.13, -.27), (.05, -.30), (0, -.48)]],
    soberano=[[(0, .37), (.06, .28), (.14, .30), (.27, .45)], [(.27, .45), (.255, .26), (.31, .15)], [(.31, .15), (.24, .07), (.265, -.05)], [(.265, -.05), (.17, -.13), (.17, -.25)], [(.17, -.25), (.08, -.30), (0, -.49)]])
# Rodela: puntas, cuánto salen, y si son picos (p), ondas (o) o caras rectas (r)
RUEDA = dict(recluta=(0, 0, 'o'), cazador=(7, .05, 'r'), legion=(0, 0, 'o'), norte=(8, .0, 'r'), lobo=(6, .16, 'p'), dunas=(8, .13, 'p'), cruzado=(4, .12, 'o'), vibora=(5, .10, 'o'), leon=(12, .06, 'o'), carmesi=(7, .32, 'p'), jade=(6, .13, 'o'), glaciar=(6, .28, 'p'),
             dragon=(5, .30, 'p'), cristal=(8, .30, 'p'), tormenta=(4, .36, 'p'), fenix=(9, .24, 'p'), serafin=(12, .17, 'p'), abismo=(10, .12, 'o'), vacio=(3, .34, 'p'), soberano=(8, .32, 'p'))
CAMPO = dict(recluta='tablas', cazador='piel', legion='rayos', norte='cuartos', lobo='partido', dunas='estrella', cruzado='cruz', vibora='escamas', leon='cuartos', carmesi='galones', jade='nervios', glaciar='facetas', dragon='escamas', cristal='facetas', tormenta='galones', fenix='plumas', serafin='plumas', abismo='concha', vacio='noche', soberano='escamas')
TELA = dict(recluta=([.36, .25, .15], [.46, .10, .08]), cazador=([.46, .32, .20], [.26, .17, .10]), legion=([.50, .07, .06], [.74, .52, .22]), norte=([.16, .24, .34], [.62, .56, .44]), lobo=([.14, .22, .40], [.52, .58, .68]), dunas=([.04, .34, .34], [.78, .60, .26]), cruzado=([.80, .80, .80], [.08, .16, .56]), vibora=([.14, .34, .10], [.50, .50, .16]),
            leon=([.52, .04, .06], [.14, .05, .08]), carmesi=([.13, .11, .14], [.40, .02, .06]), jade=([.10, .46, .32], [.80, .64, .28]), glaciar=([.36, .62, .86], [.80, .92, 1.]), dragon=([.30, .15, .13], [.66, .16, .06]), cristal=([.19, .14, .36], [.50, .34, .86]), tormenta=([.10, .18, .46], [.40, .52, .74]), fenix=([.72, .16, .05], [1., .66, .20]),
            serafin=([.86, .85, .84], [1., .82, .46]), abismo=([.04, .24, .28], [.14, .52, .50]), vacio=([.07, .04, .15], [.36, .16, .60]), soberano=([.40, .06, .03], [.92, .56, .14]))


def dentro(C, d):
    """Contorno metido d metros hacia dentro."""
    if d <= 0: return A(C)
    C = A(C); lo = C.min(0) - .01; e = 2200; M = np.zeros(np.ceil((C.max(0) + .01 - lo) * e).astype(int)[::-1], np.uint8); cv2.fillPoly(M, [np.round((C - lo) * e).astype(np.int32).reshape(-1, 1, 2)], 255); D = ndi.gaussian_filter(cv2.distanceTransform(M, cv2.DIST_L2, 5), 2)
    c = max(cv2.findContours((D >= d * e).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea); return cv2.approxPolyDP(c, 1.6, True).reshape(-1, 2) / e + lo


def silueta(k, i, t):
    d = T[k]['id']
    if i == 0: R = np.concatenate([curva(q, 20) if len(q) > 2 else A(q) for q in SILUETA[d]]); R = R[np.r_[True, np.linalg.norm(np.diff(R, axis=0), axis=1) > 1e-6]]; return np.concatenate([R, (R * [-1, 1])[::-1][1:-1]]) * t * .94
    n, h, q = RUEDA[d]; a = np.linspace(0, 2 * np.pi, 145)[:-1]
    if not n: r = 1 + 0 * a
    elif q == 'r': w = np.pi / n; r = np.cos(w) / np.cos((a + w) % (2 * w) - w) * 1.04
    else: v = np.abs(((a * n / 2 / np.pi) % 1) - .5) * 2; r = 1 - h * .5 + h * (v**2.2 if q == 'p' else .5 + .5 * np.cos((1 - v) * np.pi))
    return np.c_[np.sin(a) * r, np.cos(a) * r] * .205 * t


def campo(k, lo, tam):
    """Pintura del centro: dibujo del tema, con luz a partir del grado A."""
    d = T[k]; g, c1, c2, q, lz, sem = d['g'], *map(A, TELA[d['id']]), CAMPO[d['id']], A(d['ge'] or [0, 0, 0]), k * 3; brillo = [0, 0, 0, .8, 1.1][g]; r = np.random.default_rng(k); P = r.uniform(-.5, .5, (90, 2)) * [.62, 1.0]; P[:45] = P[:45] * [1, 1]; arb = cKDTree(np.r_[P, P * [-1, 1]]); tono = r.uniform(.6, 1.3, 180); tono[90:] = tono[:90]
    def f(u, t, S, T_, D):
        X, Y = S + lo[0], T_ + lo[1]; a, b = ruido(S, T_, 16, sem), ruido(S, T_, 120, sem + 1); R = np.hypot(X, Y); an = np.arctan2(X, Y); lin = lambda v, w: suave(w, w * .4, np.abs(v)); c = np.ones(u.shape + (1,)) * c1 * (.80 + .45 * (a - .5) + .20 * (b - .5) + .25 * t)[..., None]; H = .0004 * b; me = .30; ru = .42 + .25 * (a - .5); luz = 0 * X
        if q in ('tablas', 'cuartos') and g == 0:
            x = X / .062 + 100.5; v = np.abs(x % 1 - .5) * 2; f1 = ruido(S * 7, T_ * .4 + np.floor(x) * .37, 50, sem); c = np.ones_like(c) * c1 * (.55 + .8 * f1 + .35 * (tono[np.floor(x).astype(int) % 90] - 1))[..., None]
            m = suave(.036, .034, np.abs(Y + X * .8)) if q == 'tablas' else ((X > 0) ^ (Y > 0)) * 1.; c = mez(c, c2 * (.55 + .7 * f1)[..., None], .9 * m * suave(.24, .42, a)); s = suave(.90, .97, v); c = mez(c, c * .15, s); H = -.0016 * s + .0007 * f1; me, ru = 0., .66
        elif q == 'piel':
            m = suave(.44, .60, a + .25 * (b - .5)); c = mez(c * 1.15, c2, m); c = c * (.75 + .5 * ruido(S * 5, T_, 90, sem + 2))[..., None]; H = .001 * a; me, ru = 0., .78
            for y0 in (-.15, .13): s = lin(Y - y0 - .02 * np.sin(X * 14), .004); z = suave(.013, .009, np.abs(Y - y0 - .02 * np.sin(X * 14))) * (np.abs((X / .022) % 1 - .5) < .14); c = mez(c, A([.10, .06, .04]), np.maximum(s, .0)); c = mez(c, A([.72, .62, .44]), z); H = H + .001 * z - .001 * s
        elif q == 'rayos':
            for j in range(4): s = lin(np.abs(np.abs(X) - .035 - .022 * j - .10 * (np.abs(Y) - .10) * (j - 1.5) * .5), .0045) * suave(.09, .12, np.abs(Y)) * suave(.30 - .03 * j, .27 - .03 * j, np.abs(Y)); c = mez(c, c2, s); H = H + .0009 * s
        elif q == 'cuartos':
            m = ((X > 0) ^ (Y > 0)) * 1.; c = mez(c, c2 * (.9 + .3 * t)[..., None], m); x, y = (X + Y) / .046, (X - Y) / .046; v = np.maximum(np.abs(x % 1 - .5), np.abs(y % 1 - .5)) * 2; w = suave(.86, .96, v); z = suave(.26, .12, np.hypot(x % 1 - .5, y % 1 - .5)); c = mez(c, A(d['ad']) * .8, np.maximum(w * .55, z * .8)); H = H + .0008 * z + .0004 * w
        elif q == 'partido':
            m = suave(-.003, .003, X + .035 * np.sign(np.sin(Y * 48)) * 0 + .03 * (np.abs((Y / .10) % 1 - .5) * 2 - .5)); c = mez(c, c2 * (.75 + .5 * ruido(S * 6, T_, 60, sem))[..., None], m); s = lin(X + .03 * (np.abs((Y / .10) % 1 - .5) * 2 - .5), .004); c = mez(c, A([.86, .90, .96]), s); H = H + .001 * s
        elif q == 'estrella':
            for n_, r_ in ((8, .19), (8, .13), (16, .24)): v = R * np.cos((an + np.pi / n_) % (2 * np.pi / n_) - np.pi / n_) ; w = R * np.cos((an) % (2 * np.pi / n_) - np.pi / n_); s = np.maximum(lin(v - r_, .003), lin(w - r_, .003)); c = mez(c, c2, .9 * s); H = H + .0008 * s
            s = suave(.6, .4, np.abs(((an * 16 / np.pi / 2) % 1) - .5) * 2) * suave(.135, .125, R); c = mez(c, c2 * .55, .7 * s)
        elif q == 'cruz':
            v = np.minimum(np.abs(X), np.abs(Y - .06)); w = .034 + .03 * suave(.05, .24, np.maximum(np.abs(X), np.abs(Y - .06))); s = suave(w + .001, w - .001, v); c = mez(c, c2, s); z = lin(v - w, .0035); c = mez(c, A(d['ad']), z); H = H + .0009 * z; me = .1
        elif q == 'escamas':
            e = [.05, .044, .046, .046, .052][g]; x, y = X / e + 50, Y / e * 1.35 + 50; F = np.floor(y); s = 0 * X; 
            for dy in (1, 0): fy = F + dy; xx = (x + .5 * (fy % 2)); i = np.floor(xx); w = np.sqrt(((xx - i) - .5)**2 * 3.2 + np.clip(fy + 1 - y - (0), 0, 9)**2 * .42) if False else np.hypot((xx - i - .5) * 1.9, (y - fy - .25) * .95); m = (w < .98) & (s == 0); s = np.where(m, 1.02 - w, s); c = np.where(m[..., None], c1 * ((.35 + 1.3 * (1 - w)) * tono[((i * 7 + fy * 13) % 90).astype(int)])[..., None] + c2 * (suave(.62, .95, w) * .55)[..., None], c)
            c = mez(c, c1 * .12, suave(.07, 0, s)); H = .0035 * np.clip(s, 0, 1)**.6; me = .45; luz = suave(.06, .0, s) * (g > 2)
        elif q == 'galones':
            v = Y + .75 * np.abs(X); m = (np.floor(v / .062) % 2); c = mez(c, c2, m * .85); s = lin((v / .062) % 1 - .5 - 0, .5); z = suave(.08, .02, np.minimum((v / .062) % 1, 1 - (v / .062) % 1)); c = mez(c, c * .15 if g < 3 else c, z); H = H + .0016 * (1 - z) + .0008 * ((v / .062) % 1); luz = z * (g > 2) * suave(.0, .12, R); me = .4
        elif q == 'nervios':
            n_ = np.abs(np.abs(X) * .8 - (Y + .5)); v = (Y - .55 * np.abs(X)) / .058; z = suave(.11, .04, np.minimum(v % 1, 1 - v % 1)); s = np.maximum(z * suave(.0, .02, np.abs(X)), lin(X, .006)); vet = suave(.05, 0, np.abs(ruido(S, T_, 7, sem + 2) - .5)); c = c * (.75 + .5 * (v % 1))[..., None]; c = mez(c, c1 * 1.9, .35 * vet); c = mez(c, c2, .85 * s); H = H + .0012 * s + .001 * (v % 1); me, ru = .15, .24 + 0 * X
        elif q == 'facetas':
            dd, ii = arb.query(np.c_[X.ravel(), Y.ravel()], k=2); w = (dd[:, 1] - dd[:, 0]).reshape(X.shape); i = ii[:, 0].reshape(X.shape); n_ = tono[i % 90]; dx, dy = X - arb.data[i][..., 0], Y - arb.data[i][..., 1]; h = dx * np.cos(i * 2.4) + dy * np.sin(i * 2.4); c = np.ones_like(c) * c1 * (n_ * (.72 + 5 * h) + .2 * (a - .5))[..., None]; s = suave(.0045, .001, w); c = mez(c, c2, .9 * s); H = .10 * h - .001 * s; me, ru = .12, .17 + 0 * X; luz = (s if g > 2 else 0) + .10 * (g == 2) * s
        elif q == 'plumas':
            y0 = Y - .30; r_ = np.hypot(X, y0); w_ = np.arctan2(X, -y0); F = r_ / .062; i = np.floor(F); m_ = 5 + 2 * i; v = (w_ * m_ / np.pi * 1.6 + .5 * (i % 2)) % 1 - .5; e = (F % 1); q_ = e - 1 + 1.1 * v**2 * 2.2; s = suave(.02, -.10, q_); c = np.ones_like(c) * c1 * (.40 + .75 * (1 - e) + .3 * tono[(i * 11 + np.floor(w_ * m_ / np.pi * 1.6 + .5 * (i % 2)) * 7).astype(int) % 90])[..., None]; k_ = suave(.09, .02, np.abs(q_ + .02)); c = mez(c, c2, .85 * k_); z = suave(.06, .01, np.abs(v)); c = mez(c, c2, .5 * z * (e < .8)); H = .002 * e * s + .0005 * np.sin((v * 9 + e * 2) * 6.28) * s; me, ru = .2, .38 + 0 * X; luz = k_ * .75
        elif q == 'concha':
            w_ = np.arctan2(X, Y + .42); v = np.abs((w_ / .115 + .5) % 1 - .5) * 2; c = c * (.45 + .9 * (1 - v**2))[..., None]; an2 = np.hypot(X, Y + .42); z = np.sin(an2 * 150 + 5 * a) * .5 + .5; c = mez(c, c2, .45 * z * (1 - v)); H = .004 * (1 - v**2) + .0005 * z; s = suave(.80, .96, v); luz = s; me, ru = .3, .28 + 0 * X
        elif q == 'noche':
            esp = ruido(S, T_, 5, sem + 1, 4); w_ = np.sin(an * 3 + R * 34 + 5 * esp); c = mez(c, c2, suave(.1, 1, w_) * suave(.35, .65, esp)); s = suave(.24, 0, np.abs(w_ - .55)) * suave(.05, .16, R) * .55; est = suave(.80, .88, ruido(S, T_, 75, sem, 1)); c = mez(c, A([1, .92, 1]), est); luz = s + est * 1.3; me, ru = .2, .22 + 0 * X
        if g > 2 and q in ('escamas', 'galones'): n1 = np.abs(ruido(S, T_, 5.5, sem + 2, 3) - .5); s = suave(.016, .004, n1) * suave(.40, .60, ruido(S, T_, 3, sem)); luz = np.maximum(luz * .8, s); H = H - .0015 * s
        c = c * (1 - .45 * suave(.040, .018, D))[..., None]; luz = np.broadcast_to(luz, X.shape) * suave(.012, .03, D); c = mez(c, lz * .7 + .3, .75 * np.clip(luz, 0, 1)) if g > 2 else c; return c, H, me, ru, (luz * brillo)[..., None] * lz
    return f


class Escudo(Tema):
    def __init__(s, k, i): super().__init__(k, 0); s.c = i; s.W.h = 'Mano_Escudo'; s.t = ([.88, .92, .95, .97, .97] if i == 0 else [.88, .94, 1, 1.05, 1.10])[s.g]

    def aro(s, C, a, b, g, z, p, **o): s.W.chapa(dentro(C, a), g, p, huecos=[dentro(C, b)], z=z, **o)

    def disco(s, r, g, z, p, n=24, x=0, y=0, bisel=None): a = np.linspace(0, 2 * np.pi, n + 1)[:-1]; s.W.chapa(np.c_[x + np.sin(a) * r, y + np.cos(a) * r], g, p, bisel=bisel or r * .9, z=z, comba=lambda x, y: 0 * x, paso=r * .35, canto=.05)

    def hace(s):
        W, g, id_, G = s.W, s.g, s.d['id'], s.c == 0; C = silueta(s.k, s.c, s.t); lo = C.min(0) - .004; ce = lambda x, y: 0 * x; alto = C[:, 1].max(); ancho = C[:, 0].max(); bajo = C[:, 1].min(); esc = 1. if G else .72; an = .024 * esc**.5
        # plancha, revés de cuero y canto de metal
        W.chapa(dentro(C, .004), .007, campo(s.k, dentro(C, .004).min(0) - .004, None), comba=ce, paso=.035, det=1.15, clave='campo'); W.chapa(dentro(C, .007), .003, cuero(A(s.d['pu']) * .7 + .02, .05, sem=s.sem) if g else madera([.26, .18, .11], s.sem), z=-.0085, comba=ce, paso=.05, det=.35, clave='reves')
        s.aro(C, 0, an, .011, .0035, s.adl if g > 2 else s.ad, bisel=.007, canto=.5, paso=.015, clave='canto')
        if g > 0 and id_ != 'cruzado': s.aro(C, an + .014 * esc, an + .020 * esc, .0040, .0068, s.ge if g > 3 else s.ad, bisel=.0025, canto=.45, paso=.016, clave='filete')
        # remaches del canto
        if g < 3:
            b = dentro(C, an * .5); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[b, b[:1]], axis=0), axis=1))]; n = 14 if G else 10; bb = np.r_[b, b[:1]]
            for v in (np.arange(n) + .5) / n * l[-1]: W.gema((np.interp(v, l, bb[:, 0]), np.interp(v, l, bb[:, 1]), .013), (.0058, .0058, .0058, .0055), s.ad if s.ge is None or g < 2 else s.ge, 6, det=.6, clave='remache')
        # centro
        yc = 0.0 if not G else dict(legion=0, norte=0, dunas=0).get(id_, .035 if g < 2 else .05); r = (.050 + .004 * g) * (1 if G else .86)
        with W.con(lleva(0, yc, 0)):
            L = (.115 if G else .078) * (.86 + .07 * g)
            if g == 0: s.disco(r * 1.35, .006, .008, s.ad, bisel=.004); s.disco(r, .034, .012, s.ad); [W.gema((np.sin(q) * r * 1.17, np.cos(q) * r * 1.17, .015), (.005, .005, .005, .005), s.ad, 6, det=.6, clave='remache') for q in np.arange(6) * np.pi / 3]
            else:
                with W.con(lleva(0, 0, .011)):
                    for abajo in (False, True):
                        with W.con(np.diag([1., -1, 1, 1]) if abajo else np.eye(4)): s.par(0, r * .35, L * (1.15 if not abajo else .95), 12, 88, .8 if g < 4 else .62)
                s.disco(r * .92, .012, .013, s.adl if g > 2 else s.ad, bisel=.010); 
                with W.movil('latido', (0, 0, .024)) if g > 3 else W.con(np.eye(4)): s.gema(0, 0, r * (.46 + .035 * g), 1.25 if G else 1.0, z=.024, gr=.62)
                if g > 1: [s.W.gema((np.sin(q) * r * .76, np.cos(q) * r * .76, .024), (.0052, .0052, .0052, .005), s.ge, 6, det=.6, clave='perla') for q in np.arange(8) * np.pi / 4 + .39]
        # adornos de los bordes: nacen bajo el canto y salen de la silueta
        if G and g == 0 and id_ == 'cazador': s.par(0, bajo * .86, .10, 100, 150, 1, z=.002); s.par(.02, alto * .80, .11, 20, 70, 1, z=.002)
        if G and g == 1:
            with W.con(lleva(0, alto * .84 if id_ in ('dunas', 'vibora', 'cruzado') else .225 * s.t, .010)): s.par(0, 0, .062, 25, 95, .8)
        if g > 1:
            L = (.105 if G else .070) * (.80 + .13 * (g - 1)); j = int(np.argmax(C[:, 0] * .8 + C[:, 1])) if G else 0; x, y = C[j]
            if G:
                s.par(x * .80, y * .84, L * 1.15, -5, 75, 1, z=-.002); s.gema(0, C[np.abs(C[:, 0]) < .004][:, 1].max() * .90, .013 + .002 * g, 1.4, z=.016)
                with W.con(np.diag([1., -1, 1, 1])): s.par(.010, -bajo * .80, L * .85, 5, 60, .7, z=.004)
                if g > 2: s.par(ancho * .84, .0, L * .95, 55, 115, .8, z=-.003); s.gema(0, bajo * .80, .013 + .002 * g, 1.5, z=.018)
            else:
                n = {2: 4, 3: 4, 4: 6}[g]
                for q in range(n):
                    with W.con(lleva(0, 0, -.002, 360 / n * q + (45 if n == 4 else 0)) @ lleva(0, .175 * s.t, 0)): s.par(.004, 0, L * .70, -4, 55, .5)
        if g > 3:       # aro de luz por detrás y esquirlas sueltas
            R = .305 if G else .272; yh = .02 if G else 0; n = 16 if G else 12
            with W.movil('z', (0, yh, -.045), n=n):
                a = np.linspace(0, 2 * np.pi, 4 * n + 1 if G else 61); W.cinta(np.c_[np.sin(a) * R, yh + np.cos(a) * R], .0072, .004, s.ge, 'rombo', len(a) - 1, clave='halo', z=-.045)
                for q in np.arange(n) * 2 * np.pi / n + .2:
                    with W.con(lleva(np.sin(q) * (R + .032), yh + np.cos(q) * (R + .032), -.045, -np.degrees(q))): W.gema((0, 0, 0), (.0085, .030, .020, .006), s.ge if id_ in ('vacio', 'abismo') else s.adl, 4, clave='esquirla', det=.8)
        # se comba todo lo hecho y luego se pone el asa, que va recta
        kx, ky = (1.55, .22) if id_ == 'legion' and G else (.85, .42) if G else (.62, .62); z0 = .092 if G else .080; lim = lambda v, m: np.where(np.abs(v) < m, v * v, m * (2 * np.abs(v) - m)); P = []
        for m in s.W.mov.values(): m['piv'] = m['piv'] + [0, 0, z0 - (ky * float(lim(m['piv'][1], .30)) if m['ex']['mov'] == 'latido' else 0)]
        for h, V, N, T_, q, cl in s.W.P:
          if h == 'Mov_z': V = V.copy(); V[:, 2] += z0
          else: V, N = V.copy(), N.copy(); dx = -kx * 2 * np.clip(V[:, 0], -.22, .22); dy = -ky * 2 * np.clip(V[:, 1], -.30, .30); V[:, 2] += z0 - kx * lim(V[:, 0], .22) - ky * lim(V[:, 1], .30); N[:, 0] -= dx * N[:, 2]; N[:, 1] -= dy * N[:, 2]; N /= np.linalg.norm(N, axis=1, keepdims=True)
          P.append((h, V, N, T_, q, cl))
        s.W.P = P; W.tubo([(0, -.088, z0 - .012), (0, -.088, .0), (0, -.052, -.050), (0, 0, -.053), (0, .052, -.050), (0, .088, .0), (0, .088, z0 - .012)], [.010, .010, .0135, .015, .0135, .010, .010], s.mango, 8, 18, det=.6)
        for y in (-.088, .088): W.gema((0, y, z0 - .013), (.017, .015, .015, .005), s.ad, 8, det=.5, clave='chapita')


def hace(k, i, sal):
    q = Escudo(k, i); q.hace(); n = T[k]['id'].capitalize(); q.W.guarda(f'{sal}/{PRIMERO + k * 2 + i}.glb', f'{CLASES[i].capitalize()}_Grado_{n}', fuerza=[1, 1, 1.2, 1.6, 2.0][q.g])


if __name__ == '__main__':
    for k in range(len(T)):
        for i in range(2):
            if len(sys.argv) < 3 or {T[k]['id'], CLASES[i], str(PRIMERO + k * 2 + i), 'DCBAS'[T[k]['g']]} & set(sys.argv[2:]): hace(k, i, sys.argv[1])
