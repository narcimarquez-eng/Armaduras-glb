"""Tema «samurai» (★ Shogun de la Luna Roja, pesada de grado B): laca negra atada con cordón carmesí, oro, seda índigo; kabuto con media luna y máscara, y nodachi."""
import numpy as np

import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_arquero import curva, simetrica
from laminas_centinela import Dragon as Base
from temas import copia

SUF, SIN_CUERNOS = 'Samurai', True
INDIGO, TINTA, CARMESI, LACA = (np.array(c) for c in ((.026, .036, .110), (.016, .016, .026), (.440, .024, .036), (.034, .032, .042))); SANGRE, NOCHE = TINTA, TINTA


class Dragon(Base):
    def laca(s, m, nivel=0.0, bisel=10, caida=7, rib=0, col=LACA): s.placa(m, nivel, bisel, caida, 'tela', col); s.ribete(m, rib, rib * .6) if rib else None

    def hierro(s, m, nivel=0.0, bisel=12, caida=8, clavos=0, r=6, hueco=20, donde=None): s.laca(m, nivel, bisel, caida, 7)

    def lamas(s, m, y0, y1, filas, nivel=6, w=22, col=LACA, cordon=CARMESI, curva_=0.0, X=None):
        """Hileras de laminillas lacadas, cada una colgada de la de arriba con su cordón."""
        a = (y1 - y0) / filas; x = s.C - (s.AN / 2 if X is None else X); F = s.F - curva_ * x * x; j = np.clip(np.floor((F - y0) / a), 0, filas - 1); t = (F - y0 - j * a) / a; b = (m > .5) & (F >= y0); u = np.abs((x / w) % 1 - .5) * 2; q = np.sqrt(np.clip(1 - u**4, 0, 1)); canto = suave(.80, .90, t); s.placa(m, nivel, 6, 4, 'tela', col); s.col = np.where(b[..., None], np.asarray(col) * (.55 + .75 * q * (.45 + .55 * t))[..., None], s.col); s.h += np.where(b, 11 * t + 3.5 * q, 0)
        k = b * canto; s._capa(k, ORO * .80 * np.ones((s.AL, s.AN, 1)), oro=1.0); c = np.abs(((x / w / 2) % 1) - .5) * 2; z = b * suave(.40, .32, c) * suave(.80, .74, t) * suave(.06, .12, t); n = np.sin((t * 5 + np.abs(c) * 1.2) * 2 * np.pi) * .5 + .5; s._capa(z, np.asarray(cordon) * (.55 + .6 * n)[..., None], tela=1.0); s.h += 5 * z * (.6 + .4 * n); s.col *= np.where(b, 1 - .55 * suave(.05, .0, t), 1)[..., None]

    def malla_(s, m, nivel=0.0): s.seda_(m, nivel)

    def seda_(s, m, nivel=0.0, col=INDIGO):
        """Seda índigo con olas de abanico en oro apagado."""
        s.pano(m, col, nivel, 5, 3, contra=1.2); w = 44; j = np.floor(s.F / (w * .5)); d = np.full((s.AL, s.AN), 9.)
        for k in (0, 1): jj = j + k; x = (s.C / w + .5 * (jj % 2)) % 1 - .5; y = s.F / w - jj * .5; r = np.hypot(x, y); d = np.where((r < .5) & (d > 8), r, d)
        e = np.minimum(np.abs(d - .46), np.minimum(np.abs(d - .30), np.abs(d - .14))); k = suave(.045, .02, e) * (m > .5) * .55; s._capa(k, np.asarray(col) * 3.4 * np.ones((s.AL, s.AN, 1)), tela=1.0)

    def sobrevesta(s, m, nivel, bajo=False, borde=26): s.lamas(m, 0, s.AL * .96, max(int(s.AL / 104), 3), nivel, 24); s.ribete(m, 9, 5)

    def torre(s, X, Y, K, donde=None):
        """Blasón: tres comas que giran dentro de un aro."""
        q = 1 if donde is None else donde; r = 84 * K; z = float(s.h[int(Y), int(X)]) + 4; s.trazo([(X + r * np.cos(t), Y + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 60)], r * .085, 6, donde)
        for i in range(3): a = 2.0944 * i - 1.2; t = np.linspace(0, 1, 26); R = r * (.42 + .42 * t); b = a + 2.3 * t; P = np.stack([X + R * np.cos(b), Y + R * np.sin(b)], 1); s.trazo(P, r * np.interp(t, [0, .12, 1], [.27, .25, .01]), 9, donde)


def peto():
    """Dō de láminas atadas: pecho de cuero dorado, blasón y faja anudada."""
    def f(d, m, X):
        d.lamas(m, 330, 1008, 6, 4, 24); t = d.poli(simetrica(X, [(0, 66), (180, 44), (300, 0)], curva([(300, 0), (316, 150), (344, 256), (430, 330)]), curva([(430, 330), (300, 384), (0, 396)]))) * m; d.laca(t, 26, 14, 10, 12, CARMESI * .75); I = 1.0 * (dentro(t) > 20); d.torre(X, 240, 1.15, I)
        for s in (1, -1): [d.voluta(X + s * 150, 270 - 60 * i, s * 0 + (0 if s > 0 else 180), 170, -s * (300 - 60 * i), 7, 6, donde=I) for i in range(2)]; d.banda([(X + s * 262, -20), (X + s * 236, 70), (X + s * 222, 150)], 54, .9, None, m, 12, 0, CARMESI); n = pt.disco(d, X + s * 224, 150, 26); d.placa(n, 46, 12, 9, 'oro', ORO)
        P = d.poli([(4, 700), (956, 700), (956, 776), (4, 776)]) * m; d.pano(P, CARMESI, 40, 10, 8); o = np.sin(d.F / 4.4 + d.C / 90); d.h += np.where(P > .5, 3 * o, 0); d.col = np.where((P > .5)[..., None], d.col * (1 + .15 * o)[..., None], d.col)
        for s in (1, -1): q = d.poli(curva([(X, 738), (X + s * 60, 690), (X + s * 130, 700), (X + s * 120, 752), (X, 742)])) * m; d.pano(q, CARMESI * 1.2, 54, 12, 9); q = d.poli([(X + s * 4, 744), (X + s * 40, 752), (X + s * 74, 930), (X + s * 24, 940)]) * m; d.pano(q, CARMESI * 1.1, 50, 9, 7); d.ribete(q, 5, 3)
        c = pt.disco(d, X, 738, 26); d.pano(c, CARMESI * 1.2, 66, 12, 9)
    def b(d, m, X):
        d.lamas(m, 60, 1008, 8, 4, 24); d.torre(X, 330, 1.5, m); P = d.poli([(4, 700), (956, 700), (956, 776), (4, 776)]) * m; d.pano(P, CARMESI, 40, 10, 8); o = np.sin(d.F / 4.4 + d.C / 90); d.h += np.where(P > .5, 3 * o, 0); d.col = np.where((P > .5)[..., None], d.col * (1 + .15 * o)[..., None], d.col)
    return pt.peto(Dragon, f, b)


def gola():
    d = Dragon(1100, 460, 173); m = d.poli([(0, 60), (1100, 60), (1100, 456), (0, 456)]); d.seda_(m); q = d.poli([(-10, 470), (1110, 470)] + curva([(1110, 210), (820, 204), (550, 276), (280, 204), (-10, 210)])) * m; d.lamas(q, 190, 456, 3, 12, 24); d.ribete(q, 10, 6, 1.0 * (d.F < 330)); return dict(g=d), dict(g=m > .5)


def hombrera():
    """Remate de laca («a»); el gran sode cuadrado se monta en volumen."""
    X = 310; d = Dragon(620, 560, 174); m = d.poli(simetrica(X, [(0, 4), (300, 4)], [(300, 4), (300, 440)], [(300, 440), (0, 470)])); d.lamas(m, 90, 470, 4, 0, 26); q = d.poli(simetrica(X, [(0, 4), (292, 4)], [(292, 4), (280, 120)], curva([(280, 120), (150, 170), (0, 180)]))); d.laca(q, 22, 14, 10, 11, CARMESI * .75); d.torre(X, 92, .62, 1.0 * (dentro(q) > 14)); l = Dragon(420, 420, 175); z = l.poli([(24, 4), (396, 4), (396, 400), (24, 400)]); l.lamas(z, 10, 400, 5, 0, 24); return dict(a=d, l=l), dict(a=m > .5, l=z > .5)


B = copia('laminas_centinela', Dragon=Dragon, OXIDO=CARMESI, CARBON=TINTA, SUF=SUF)


def corona():
    """Kabuto: cuenco de gajos («c»), faldón de láminas («n») y máscara con bigote («z»)."""
    d = Dragon(1100, 520, 194); m = d.poli([(0, 0), (1100, 0), (1100, 520), (0, 520)]); d.laca(m, 0, 2, 1); [(d.trazo([(x, 60), (x, 500)], [8, 3], 9, None, ORO * .85), [d.remache(x + 26, y, 6) for y in range(110, 440, 62)]) for x in range(0, 1101, 55)]; q = d.poli([(0, -9), (1100, -9), (1100, 62), (0, 62)]); d.laca(q, 14, 9, 7, 9, CARMESI * .7)
    g = Dragon(1100, 460, 195); a = g.poli([(20, 0), (1080, 0), (1090, 456), (10, 456)]); g.lamas(a, 0, 456, 5, 0, 26); g.ribete(a, 9, 5)
    e = Dragon(1100, 620, 196); c = 550; z = e.poli(simetrica(c, curva([(0, 206), (60, 230), (128, 196), (250, 180)]), curva([(250, 180), (330, 170), (372, 210)]), curva([(372, 210), (330, 400), (200, 540), (0, 590)]))); e.laca(z, 0, 16, 10, 0, CARMESI * .55); n = np.exp(-((e.C - c) / 44)**2); e.h += np.where(z > .5, 58 * n * suave(196, 330, e.F) * suave(380, 356, e.F), 0)
    b = e.poli(simetrica(c, curva([(0, 436), (60, 426), (126, 446)]), curva([(126, 446), (70, 492), (0, 498)]))) * z; e._capa(b, TINTA * .5, tela=1.0); e.h -= 12 * b
    for s in (1, -1): [e.trazo(curva([(c + s * (70 + 60 * i), 246 + 14 * i), (c + s * (150 + 60 * i), 300 + 10 * i), (c + s * (160 + 50 * i), 420 - 16 * i)]), np.linspace(9, 3, 28)[:len(curva([(0, 0), (1, 1), (2, 1)]))], 14, z, CARMESI * .7, 'tela') for i in range(3)]; [e.placa(e.poli([(c + s * (14 + 26 * i) - 11, 430), (c + s * (14 + 26 * i) + 11, 430), (c + s * (14 + 26 * i) + 8, 458 if i else 470), (c + s * (14 + 26 * i) - 8, 458 if i else 470)]) * b, 4, 5, 4, 'oro', ORO) for i in range(4)]; pt.pluma(e, pt.linea((c + s * 14, 396), (c + s * 190, 420), -s * 22, 20), 15, 34, np.array([.55, .53, .50]), donde=z)
    e.ribete(z, 9, 6); return dict(c=d, n=g, z=e), dict(c=m > .5, n=a > .5, z=z > .5)


def espada():
    """Hoja de nodachi: curva, con la línea del temple."""
    D = Dragon(420, 1960, 197); t = np.linspace(0, 1, 120); L = 1930; y = 1948 - L * t; x = 250 - 150 * t**2; w = np.interp(t, [0, .95, .985, 1], [36, 30, 22, 2]); r = np.interp(t, [0, .95, .985, 1], [36, 30, 12, 2]); m = D.poli(np.concatenate([np.stack([x - w, y], 1), np.stack([x + r, y], 1)[::-1]]).tolist()); D.placa(m, 0, 24, 13, 'plata', np.array([.58, .61, .66])); xx = np.interp(D.F, y[::-1], x[::-1]); q = (D.C - xx) - 2 + 6 * np.sin(D.F / 23) + 3 * np.sin(D.F / 9.1); D.col *= (1 + .50 * suave(2, 6, q) * (m > .5))[..., None]; D.trazo(np.stack([x - 12, y], 1)[2:104].tolist(), 3, -4, m, np.array([.2, .21, .24]), 'plata', 0); e = dentro(m); D.h = np.where(m > .5, np.clip(D.h + 13, 0, None) * np.clip(e / 9, 0, 1), 0); return dict(h=D), dict(h=m > .5)


def falda(): return pt.falda(B.TODAS['falda'], Dragon, lambda d, m, w, y: (d.lamas(m, 0, y, 7, 0, 24), d.ribete(m, 9, 5), d.torre(w / 2, y * .47, .95 if w < 500 else 1.25, m)) and None)


TODAS = {**B.TODAS, 'falda': falda, 'peto': peto, 'gola': gola, 'hombrera': hombrera, 'corona': corona, 'espada': espada}; TODAS.pop('escudo')


def rampas(T):
    T.BRASA = False
    T.ORO_R = [(0, '#1f0f02'), (.3, '#68400a'), (.58, '#b47f1c'), (.8, '#e4b34a'), (.94, '#fbdf98'), (1, '#fff7dc')]
    T.ACERO_R = [(0, '#060608'), (.35, '#141418'), (.62, '#2a2a32'), (.84, '#52525e'), (1, '#9a9aa8')]
    T.PLATA_R = [(0, '#12161c'), (.35, '#3a434e'), (.62, '#74818e'), (.84, '#b8c4ce'), (1, '#f6fafc')]
    T.CUERO_R = [(0, '#040304'), (.35, '#100c0e'), (.65, '#241c20'), (.88, '#45383e'), (1, '#80707a')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':                     # el sode: ocho láminas curvas que cuelgan por fuera del brazo, con su cordón y su borla
            LA, OR_, CO = vo.zonas(T, 'hombrera_dragon', 3); vo.pinta(T, LA, 'laca', LACA * 1.1); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, CO, 'trenza', CARMESI * 1.4)
            for i in range(7):
                z = .068 - .037 * i; x0 = .150 + .0035 * i; an = .108 + .003 * i; arco = lambda y, x0=x0: x0 - 1.7 * y * y
                T.anadir_tira(f'lama{i}', lambda U, V, z=z, arco=arco, an=an: (lambda y, q: np.stack([arco(y) + .0045 * np.sign(np.cos(q)) * np.abs(np.cos(q))**.5 + .004 * np.sin(q), y, z + .0225 * np.sin(q)], -1))((U * 2 - 1) * an, 2 * np.pi * V), (15, 9), (61, 41), LA); T.piezas[-1]['grupo'] = ''
                vo.tubo(T, f'canto{i}', [(arco(y) + .0045, y, z - .0215) for y in np.linspace(-an, an, 9)], .0032, OR_, '', 6, 13)
                for j in range(-4, 5): y = j * .0245; vo.tubo(T, f'atado{i}{j}', [(arco(y) + .0075, y, z + .016), (arco(y) + .0085, y, z), (arco(y) + .0078, y, z - .015)], .0036, CO, '', 5, 4)
            vo.tubo(T, 'remate', [(.150 - 1.7 * y * y, y, .096) for y in np.linspace(-.110, .110, 9)], .0090, OR_, '', 9, 15); [vo.tubo(T, f'nudo{s}', [(.128, s * .040, .098), (.092, s * .028, .118), (.050, s * .020, .112)], .0060, CO, '', 7, 9) for s in (1, -1)]
    T.antes = antes


def _kabuto(k):
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('c', 8, 8, 1.15, (0, 0, 1100, 520)); T.colocar('n', 8, 620, 1.15, (0, 0, 1100, 460)); T.colocar('z', 1290, 8, .92, (150, 150, 950, 610)); OR_, LA, CO, FO = vo.zonas(T, (8, 1170, 2030, 860), 4); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, LA, 'laca', LACA * 1.2); vo.pinta(T, CO, 'trenza', CARMESI * 1.4); vo.pinta(T, FO, 'laca', CARMESI * .8)
    pto = vo.yelmo_pesado(k, [(0, 1.0, 0), (.28, 1.02, .052), (.58, .88, .102), (.84, .50, .134), (1, .006, .144)], sep=.028); cab, C0 = vo.cabeza()
    def nuca(c, q, h): th = 180 + (c - 550) / 530 * 116; t = np.clip(q / 456., 0, 1); a = np.abs(th - 180) / 116; return vo.polar(th, cab(th, 1.945) + .022 + (.085 + .030 * a**2) * t**.9 + np.asarray(h) * T.unidad, 1.958 - (.150 - .055 * a**3) * t, C0)
    T.mapas['n'] = nuca; k.cara('n', 'n', M['n'], 5200, canto=8); vo.mascara(k, 'z', tris=3600, y0=1.932, sep=.010, e=.00027)
    vo.tubo(T, 'visera', [vo.en_cabeza(t, 1.950 - .012 * np.cos(np.radians(t * 1.3)), .034 + .030 * np.cos(np.radians(t * 1.25))) for t in np.linspace(-70, 70, 13)], .0052, OR_, '', 8, 25)
    def vis(U, V): t = (U - .5) * 140; w = V; P = np.array([[vo.en_cabeza(a, 1.955, .024) for a in t[0]]]); Q = np.array([[vo.en_cabeza(a, 1.950 - .012 * np.cos(np.radians(a * 1.3)), .034 + .030 * np.cos(np.radians(a * 1.25))) for a in t[0]]]); return P * (1 - w[..., None]) + Q * w[..., None]
    T.anadir_tira('ala', vis, (25, 4), (61, 9), FO); T.piezas[-1]['grupo'] = ''
    p = pto(550, 90, 16); H = p + (0, -.012, .090); u = np.linspace(-205, 25, 41); W = .030 * np.sin(np.pi * np.linspace(0, 1, 41))**.8 + .0008; R = .108      # la media luna de la frente
    def luna(U, V): a = np.interp(U, np.linspace(0, 1, 41), u); w = np.interp(U, np.linspace(0, 1, 41), W); q = 2 * np.pi * V; r = R + w * np.sign(np.cos(q)) * np.abs(np.cos(q))**1.6; b = np.radians(a); return np.stack([H[0] + r * np.cos(b), H[1] + .0052 * np.sin(q) - .10 * r * np.sin(b), H[2] + r * np.sin(b)], -1)
    vo._anade(T, 'luna', luna, (41, 9), (161, 33), OR_, ''); import formas; formas.esfera(T, 'sol', p + (0, -.012, .010), (.021, .009, .021), FO, '', (11, 17)); vo.aro(T, 'cerco', p + (0, -.014, .010), .022, .0036, OR_, '', 'y', 25, 7); t = pto(550, 505, 0); vo.tubo(T, 'tehen', [t + (0, 0, -.004), t + (0, 0, .004), t + (0, 0, .012), t + (0, 0, .020)], [.024, .020, .014, .003], OR_, '', 13, 6)
    for s in (1, -1): q = nuca(np.array([[550. + s * 520]]), np.array([[60.]]), np.array([[14.]]))[0, 0]; vo.hoja(T, f'aleta{s}', [q + (0, .010, -.020), q + (s * .020, -.012, .010), q + (s * .044, -.012, .052)], [.022, .032, .016], [.004, .004, .002], LA, (0, -.55, .8), '', 8, 10, .1, 1.2); [vo.tubo(T, f'cordon{s}{j}', [vo.en_cabeza(s * 74, 1.935, .014), vo.en_cabeza(s * 62, 1.840, .010 + .006 * j), np.array([s * .012, vo.en_cabeza(0, 1.76, .02)[1] + .010, 1.742])], .0042, CO, '', 7, 12) for j in (0, 1)]
    vo.a_la_cabeza(k, 'Capucha_Dragon' + SUF, .05, 2.0)


def _nodachi(k):
    T, M = k.T, k.M; T.unidad = .0005; T.colocar('h', 8, 8, 1.03, (0, 0, 420, 1960)); CU, OR_, BO = vo.zonas(T, (470, 8, 1560, 1100), 3); vo.pinta(T, CU, 'trenza', INDIGO * 3); vo.pinta(T, OR_, 'metal', ORO); vo.pinta(T, BO, 'pluma', CARMESI * 1.5); vo.chapa_plana(k, 'h', 250, 1948, .00054, .135, 1.0, 3000, 9, 'hoja'); vo.mango(T, -.27, .112, .0155, CU, OR_, (.108, -.268)); vo.tubo(T, 'tsuba', [(0, 0, .114), (0, 0, .119), (0, 0, .127), (0, 0, .131)], [.040, .052, .052, .036], OR_, '', 21, 6); vo.tubo(T, 'habaki', [(0, 0, .128), (0, 0, .150), (0, 0, .164)], [.021, .020, .016], OR_, '', 9, 5); vo.tubo(T, 'pomo', [(0, 0, -.268), (0, 0, -.284), (0, 0, -.298), (0, 0, -.304)], [.018, .019, .016, .003], OR_, '', 11, 6)
    for j in range(3): vo.tubo(T, f'borla{j}', [(.018, 0, -.270), (.034, .006 * (j - 1), -.330), (.030 + .012 * (j - 1), .010 * (j - 1), -.440)], [.0035, .0060, .0085], BO, '', 7, 9)
    vo.a_la_mano(k, 'Espada_Dragon' + SUF, ao=.03)


FORMAS = {'corona': _kabuto, 'espada': _nodachi}
