"""Tema «dunas» (★ Escorpión de las Dunas, ligera de grado C): lino de arena, cuero, bronce y seda turquesa, turbante con velo y cimitarras."""
import sys

import numpy as np

import formas
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import Sombra as Base
from temas import copia

SUF, HOJA = 'Dunas', .00086
TURQUESA, TEJA, ARENA = (np.array(c) for c in ((.012, .150, .165), (.260, .070, .024), (.400, .300, .185)))


class Sombra(Base):
    def cuero_(s, m, nivel=0.0, bisel=8, caida=4.0, tono=1.0, cosido=11, ribete=0):
        """Las piezas grandes de encima son de lino, con una cenefa turquesa."""
        if tono < 1.1: return Base.cuero_(s, m, nivel, bisel, caida, tono * 1.1, cosido, ribete)
        s.pano(m, ARENA, nivel, bisel, caida, contra=1.25); d = dentro(m); b = m > .5; o = np.sin(s.C / 23 + 1.6 * np.sin(s.F / 47)) + .6 * np.sin(s.F / 15 + s.C / 60); s.h += np.where(b, 1.3 * o, 0); s.col = np.where(b[..., None], s.col * (1 + .07 * o)[..., None], s.col)
        z = b & (d > ribete + 3) & (d < ribete + 24); t = np.abs(((s.C + s.F) / 26) % 1 - .5) + np.abs(((s.C - s.F) / 26) % 1 - .5); s.col = np.where(z[..., None], np.where((t < .5)[..., None], TURQUESA * 1.2, TEJA), s.col)
        if ribete: s.ribete(m, ribete, ribete * .5)

    def tajos(s, x, y, ang, largo, n=3, sep=20, ancho=6, donde=None):
        """En vez de zarpazos, una hilera de rombos de bronce."""
        a = np.radians(ang); v, w = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); q = max(3, int(largo / 48)); r = largo / q * .46
        for i in range(q):
            k = r * (1 - .45 * abs(i - (q - 1) / 2) / q * 2); p = np.array([x, y]) + v * largo * ((i + .5) / q - .5); m = s.poli([tuple(p + v * k), tuple(p + w * k * .7), tuple(p - v * k), tuple(p - w * k * .7)]) * (1 if donde is None else donde)
            if m.max() > .5: s.placa(m, float(s.h[int(np.clip(p[1], 0, s.AL - 1)), int(np.clip(p[0], 0, s.AN - 1))]) + 5, 6, 5, 'oro', ORO * .85)

    def emblema(s, x, y, r, donde=None, alas=2):
        """Escorpión visto desde arriba, con la cola en alto."""
        z = float(s.h[int(y), int(x)]); q = 1 if donde is None else donde
        def ovalo(cx, cy, a, b, g=0.0, n=9, col=ORO * .88): m = s.poli([(cx + a * np.cos(t) * np.cos(g) - b * np.sin(t) * np.sin(g), cy + a * np.cos(t) * np.sin(g) + b * np.sin(t) * np.cos(g)) for t in np.linspace(0, 2 * np.pi, 40)[:-1]]) * q; s.placa(m, z + n, min(a, b) * .8, min(a, b) * .5, 'oro', col)
        for k in (1, -1):
            for i in range(4): a = -.05 + .20 * i; s.trazo(bez((x + k * r * .12, y + r * a), (x + k * r * .42, y + r * (a - .16)), (x + k * r * .62, y + r * (a + .02)), (x + k * r * .70, y + r * (a + .30)), 14), np.linspace(r * .055, r * .02, 14), 6, donde)
            s.trazo(bez((x + k * r * .14, y + r * .62), (x + k * r * .46, y + r * .60), (x + k * r * .60, y + r * .78), (x + k * r * .44, y + r * .98), 16), r * .07, 7, donde)
            for g, l in ((95 + k * 22, .40), (95 - k * 30, .30)): s.garra(x + k * r * .44, y + r * .94, g, r * l, k * 46, r * .11, z + 9, donde=donde)
        for i, (dy, a) in enumerate(((.48, .24), (.30, .25), (.13, .23), (-.03, .19))): ovalo(x, y + r * dy, r * a, r * .13, 0, 10 + i)
        P = np.array(bez((x, y - r * .14), (x - r * .10, y - r * .62), (x + r * .16, y - r * 1.02), (x + r * .44, y - r * .78), 7))
        for i, p in enumerate(P[:-1]): d = P[i + 1] - p; ovalo(p[0], p[1], r * .115, r * (.095 - .006 * i), np.arctan2(d[1], d[0]), 12 + i)
        s.garra(P[-1][0] - r * .03, P[-1][1] - r * .04, 62, r * .36, 60, r * .09, z + 18, donde=donde); s.joya(x, y + r * .30, r * .08, r * .13, 3)


B = copia('laminas_asesino', Sombra=Sombra, CARMESI=TURQUESA, SOMBRA=TEJA, GRANATE=TEJA * .7)
GRANATE, SOMBRA = TEJA * .7, TURQUESA


def daga():
    """Cimitarra: hoja ancha y curva con grabados, y guarda en ese. La punta, arriba."""
    D = Sombra(620, 1100, 114); cx = 300; t = np.linspace(0, 1, 90); L = 822; x = cx - 52 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) + 168 * t**2.6; y = 884 - L * t; iz = np.interp(t, [0, .3, .62, .80, 1], [25, 26, 31, 37, 2.5]); de = np.interp(t, [0, .3, .62, .72, .86, 1], [25, 27, 36, 30, 18, 2.5])
    m = D.poli(np.concatenate([np.stack([x - iz, y], 1), np.stack([x + de, y], 1)[::-1]]).tolist()); D.placa(m, 0, 22, 12, 'plata', np.array([.64, .66, .70])); xx = np.interp(D.F, y[::-1], x[::-1]); v = np.interp(D.F, y[::-1], t[::-1]); c = np.exp(-((D.C - xx - 8) / 5.5)**2) * suave(.02, .06, v) * suave(.74, .66, v) * (m > .5); D.h -= 5 * c; D.col *= (1 - .55 * c)[..., None]
    onda = np.sin(D.F / 9 + 2.4 * np.sin(D.C / 7 + D.F / 31)) * (m > .5) * suave(4, 10, dentro(m)); D.col *= (1 + .09 * onda)[..., None]
    for k in np.linspace(.06, .30, 6): i = int(k * 89); p = (x[i] - 6, y[i]); q = D.poli([(p[0], p[1] - 13), (p[0] + 8, p[1]), (p[0], p[1] + 13), (p[0] - 8, p[1])]); D.placa(q, 9, 4, 3, 'oro', ORO * .85)
    for s in (1, -1):
        G = np.array(bez((cx, 904), (cx + s * 60, 900 - s * 14), (cx + s * 108, 904 + s * 4), (cx + s * 102, 904 - s * 50), 26)); T_ = np.gradient(G, axis=0); N_ = np.stack([-T_[:, 1], T_[:, 0]], 1) / np.maximum(np.hypot(*T_.T), 1e-6)[:, None] * np.linspace(17, 9, 26)[:, None]; g = D.poli(np.concatenate([G + N_, (G - N_)[::-1]]).tolist()); g = np.maximum(g, np.clip(15 - np.hypot(D.C - G[-1][0], D.F - G[-1][1]), 0, 1)); D.placa(g, 12, 12, 10, 'oro', ORO * .85)
    q = D.poli(espejar([(0, 838), (24, 872), (34, 906), (22, 938), (0, 960)], cx)); D.placa(q, 18, 14, 11, 'oro', ORO * .85); D.joya(cx, 904, 11, 20, 5)
    from scipy import ndimage as ndi
    a = D.al.copy(); lab, n = ndi.label(a); a = lab == 1 + int(np.argmax(ndi.sum(a, lab, range(1, n + 1)))); e = dentro(a * 1.0); D.h = np.where(a, np.clip(D.h + 12, 0, None) * np.clip(e / 9, 0, 1), 0); return {'c': D}, {'c': a}      # las dos caras se cierran en el filo


def capucha():
    """Turbante («t»: fila 0, el borde; columna 550, la frente), velo («m») y la caída de tela de la nuca («p»)."""
    V, M = {}, {}; D = Sombra(1100, 520, 112); P = D.poli([(0, 0), (1100, 0), (1100, 520), (0, 520)]); D.pano(P, ARENA, 0, 2, 0, contra=1.2); a = (D.C - 550) / 550; v = D.F / 520; g = 1.7 * np.abs(a) + .5 * (a > 0) * (1 - np.abs(a)); q = 3.6 * v**.85 + g + .05 * np.sin(D.C / 60); b = q % 1; w = suave(1.0, .90, np.abs(a)); f = np.sin(np.pi * b)**.55 * w + .80 * (1 - w); r = np.sin(b * 25 + 3 * np.sin(D.C / 90)) * f * .8
    D.h += 26 * f + 2.6 * r; D.col *= (.62 + .42 * f + .05 * r)[..., None]; z = (np.floor(q).astype(int) % 2 == 1) & (b > .62) & (b < .86); D.col = np.where(z[..., None], TURQUESA * (.6 + .7 * f)[..., None], D.col); D.ribete(P, 7, 4, 1.0 * (D.F < 30)); V['t'], M['t'] = D, P > .5
    E = Sombra(1100, 900, 113); c = 550; Q = E.poli(espejar([(0, 34), (70, 22), (150, 58), (300, 60), (440, 40), (470, 60), (470, 420), (0, 460)], c)); E.pano(Q, TURQUESA, 0, 6, 3, contra=1.25); o = np.sin((E.F + .0009 * (E.C - c)**2) / 23 + .6 * np.sin(E.C / 120)); E.h += np.where(Q > .5, 5 * o, 0); E.col = np.where((Q > .5)[..., None], E.col * (1 + .24 * o)[..., None], E.col); E.ribete(Q, 9, 5)
    for x in range(-420, 421, 60): E.remache(c + x, 74 if abs(x) > 100 else 60, 8)
    V['m'], M['m'] = E, Q > .5
    H = Sombra(1100, 900, 115); K = H.poli([(100, 0), (1000, 0), (1000, 720), (850, 800), (700, 740), (550, 830), (400, 740), (250, 800), (100, 720)]); H.pano(K, ARENA, 0, 5, 2, contra=1.2); w = np.sin((H.C - 550) / 43 + .7 * np.sin(H.F / 190)); H.h += np.where(K > .5, 9 * w, 0); H.col = np.where((K > .5)[..., None], H.col * (1 + .22 * w)[..., None], H.col); d = dentro(K) * (H.F > 60); z = (K > .5) & (d > 12) & (d < 62) & (H.F > 60); H.col = np.where(z[..., None], TURQUESA * (1 + .22 * w)[..., None], H.col); H.ribete(K, 9, 5, 1.0 * (H.F > 40)); V['p'], M['p'] = H, K > .5; return V, M


TODAS = {**B.TODAS, 'daga': daga, 'capucha': capucha}


def _turbante(k):
    from enrollar import N, cuerpo, malla_cuerpo, polar, rad
    from scipy.interpolate import PchipInterpolator as Pch
    T, M, H = k.T, k.M, k.H; T.unidad = u = .0005; T.colocar('t', 8, 8, 1.84, (0, 0, 1100, 520)); T.colocar('m', 8, 1000, 1.30, (60, 10, 1040, 480)); T.colocar('p', 1330, 1000, .62, (90, 0, 1010, 850)); MET, GEM, TEL = k.r4(1330, 1560, 300, 200), k.r4(1660, 1560, 200, 200), k.r4(8, 1660, 900, 130); k.metal(MET); k.tela(TEL, ARENA * .5); x, y, w, hh = GEM; T.pegar(x, y, np.ones((hh, w, 3)) * [.05, .6, .6], gema=np.ones((hh, w)))
    cab, C0 = cuerpo(N['cabeza']), N['cabeza']['centro']; Rr, Zz = Pch([0, .14, .34, .58, .80, .93, 1], [1.04, 1.24, 1.36, 1.24, .84, .42, .01]), Pch([0, .14, .34, .58, .80, .93, 1], [0, .026, .066, .112, .144, .154, .157])
    def turb(c, f, h):
        th = (c - 550) / 550 * 180.4; v = np.clip(f / 520., 0, 1); p = lambda v: (Rr(v) * (cab(th, 1.945) + .010), 1.916 + Zz(v) + (.016 * np.cos(rad(th)) + .012 * np.sin(rad(th)) * v) * (1 - v * .6)); (a, z), (a1, z1), (a2, z2) = p(v), p(np.clip(v + .01, 0, 1)), p(np.clip(v - .01, 0, 1)); dr, dz = a1 - a2, z1 - z2; n = np.maximum(np.hypot(dr, dz), 1e-6); return polar(th, np.maximum(a + dz / n * h * u, .0004), z - dr / n * h * u, C0)
    T.mapas['t'] = turb; k.cara('t', 't', M['t'], 6000); B_ = N['craneo']; cr = cuerpo(dict(y=B_['y'], r=np.maximum(np.array(B_['r']), 0).tolist()), True, 1.4); e = .00027
    T.mapas['m'] = lambda c, f, h: (lambda th, y: polar(th, np.maximum(cr(th, y), .066) + .007 - .030 * suave(1.800, 1.752, y) + h * .00042, y))((c - 550) / 470 * 102, 1.880 - f * e - .004 * (1 - np.cos(rad((c - 550) / 470 * 102)))); k.cara('m', 'm', M['m'], 3000, canto=7)
    def caida(c, f, h): th = 180 + (c - 550) / 450 * 62; t = f / 830.; return polar(th, .104 + .050 * suave(.05, .75, t) + .010 * np.cos(rad(2 * (th - 180))) + h * .0005, 1.958 - .285 * t, C0)
    T.mapas['p'] = caida; k.cara('p', 'p', M['p'], 1800, canto=5); k.cara('pd', 'p', M['p'], 700, h=H['p'] * .9 - 7, voltear=True)
    p = turb(np.array([[550.]]), np.array([[92.]]), np.array([[16.]]))[0, 0]; formas.esfera(T, 'engaste', p, (.021, .008, .026), MET); formas.esfera(T, 'piedra', p + (0, -.005, 0), (.0135, .0085, .018), GEM)
    for i, (dx, l) in enumerate(((0, .135), (-.012, .10), (.012, .10))): formas.rama(T, f'pluma{i}', [p + (dx * .5, .002, .016), p + (dx * 1.4, -.004, .016 + l * .5), p + (dx * 3.2, .018, .016 + l)], (.0060, .0012), MET, lados=7, n=9)
    T.montar('Capucha_Asesino' + SUF, k.igual, distancia_ao=.06, cuerpo=malla_cuerpo(cuerpo(B_), 1.69, 1.99), px=u * 2.2); T.pintar(tinta=k.TINTAS); k.al_hueso('Head')


FORMAS = {'capucha': _turbante}


def rampas(T):
    T.ORO_R = [(0, '#1f1003'), (.3, '#6a4210'), (.58, '#b57e26'), (.8, '#e2b355'), (.94, '#f8df9a'), (1, '#fff6d8')]                       # latón
    T.ACERO_R = [(0, '#120903'), (.35, '#241207'), (.62, '#482812'), (.84, '#784a23'), (1, '#c08e58')]                                     # bronce
    T.CUERO_R = [(0, '#060302'), (.35, '#150a05'), (.65, '#301a0e'), (.88, '#55331d'), (1, '#94683f')]
    T.GEMA_R = [(0, '#012024'), (.5, '#0a8d94'), (.85, '#43dccf'), (1, '#d2fff4')]
    cual = next(a for a in sys.argv[1:] if a in TODAS); r4 = lambda *q: tuple(int(v * T.ESC) for v in q)
    def cola():                                    # la cola del escorpión sube por detrás del hombro izquierdo y apunta hacia delante
        from enrollar import cordon
        from scipy.interpolate import PchipInterpolator as Pch
        R = r4(560, 1560, 430, 440); x, y, w, h = R; F, C = np.mgrid[0:h, 0:w] / float(h); T.pegar(x, y, (ORO * .8) * (.94 + .06 * np.sin(F * 60))[..., None], oro=np.ones((h, w))); T.ALTURA[y:y + h, x:x + w] = 3 * T.ESC * np.sin(F * 60)
        Q = np.array([(.090, .070, .040), (.150, .120, .090), (.196, .135, .165), (.210, .085, .245), (.200, .005, .280), (.182, -.075, .262)]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); c = Pch(L / L[-1], Q); n = 8
        for i in range(n):
            a, b = i / n, (i + 1.28) / n; t = np.linspace(a, min(b, 1), 7); g = .0320 - .0120 * (i / n); T.anadir_tira(f'cola{i}', cordon(c(t), g * np.array([.62, .92, 1.0, .98, .92, .80, .45])), (8, 13), (31, 49), R); T.piezas[-1]['grupo'] = ''
        p = c(1.0); T.anadir_tira('aguijon', cordon([p + (0, .008, .004), p + (-.004, -.022, -.006), p + (-.008, -.046, -.032), p + (-.010, -.048, -.072), p + (-.010, -.028, -.118)], [.012, .0270, .0225, .0100, .0006]), (13, 13), (41, 49), R); T.piezas[-1]['grupo'] = ''
    if cual == 'hombrera': T.antes = cola
