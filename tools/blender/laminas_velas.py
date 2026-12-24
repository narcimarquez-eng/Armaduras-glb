"""Tema «velas» (★ Novicio de las Velas, mago de grado D): sayal de lana parda y lino, cordones, velas encendidas en los hombros y en la corona, y un farol por báculo."""
import numpy as np

import formas
import patrones as pt
import volumen as vo
from dibujo import ORO, bez, dentro, espejar
from hoja_placas import suave
from laminas_asesino import Sombra as Base
from temas import copia

SUF = 'Velas'
SAYAL, VINO, LINO, SOGA = (np.array(c) for c in ((.205, .098, .046), (.105, .022, .020), (.50, .415, .285), (.60, .47, .29)))


class Lienzo(Base):
    def trama(s, du, dv, r, a): return .35 * suave(.16, .05, np.abs(np.abs(du) - .5)) + .35 * suave(.16, .05, np.abs(np.abs(dv) - .5))

    def ribete(s, m, w=12, alto=5.0, donde=None):
        """Cordón de soga en lugar de oro."""
        d = dentro(m); z = 1.0 if donde is None else donde * 1.0; w = w * .85; p = np.sqrt(np.sin(np.pi * np.clip(d / w, 0, 1))); b = np.sin((s.C + s.F) / 5.2) * .5 + .5; k = suave(w + .7, w - .7, d) * (m > .5) * z; s._capa(k, SOGA * ((.45 + .55 * p) * (.62 + .45 * b))[..., None], tela=1.0); s.h += alto * p * (.7 + .5 * b) * (m > .5) * z; s._entintar(np.where((m > .5) * (z > .5), d - w, 0))

    def cenefa(s, m, w=12, banda=34, alto=6, fondo=VINO, donde=None, paso=46):
        z = 1.0 if donde is None else donde * 1.0; d = dentro(m)
        if banda: b = suave(w, w + 2, d) * suave(w + banda, w + banda - 2, d) * z * (m > .5); s._capa(b, VINO * np.ones((s.AL, s.AN, 1)), tela=1.0); s.pespunte(m, w + banda * .5, paso * .4, paso * .22, donde)
        s.ribete(m, w, alto, donde)

    def voluta(s, x, y, ang, largo, giro, w=6.0, alto=4.5, cola=.30, donde=None, bola=True):
        """Hilo de humo bordado."""
        t = np.linspace(0, 1, 50); a = np.radians(ang + np.sign(giro) * 70 * np.sin(t * 5.2)); L = largo * .62; P = np.stack([x + np.cumsum(np.cos(a)) * L / 49, y + np.cumsum(np.sin(a)) * L / 49], 1); s.trazo(P, w * .55 * np.sin(np.pi * (.12 + .84 * t)) + .5, 2.5, donde, SOGA * .9, 'tela', .4); return P

    def hojas(s, *a, **k): pass

    def joya(s, x, y, rx, ry, marco=8):
        if rx < 13: s.trazo([(x, y), (x + .1, y)], max(rx * .8, 4), 5, None, SOGA * .5, 'cuero'); return
        s.trazo([(x + (rx + 4) * np.cos(t), y + (rx + 4) * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 30)], marco * .55, 5); pt.fuego(s, x, y + rx * .8, rx * 1.9)

    def media_luna(s, x, y, r, donde=None, giro=0.0):
        """La vela encendida dentro de su resplandor."""
        s.trazo([(x + r * 1.18 * np.cos(t), y + r * 1.18 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 60)], r * .05, 4, donde)
        for i in range(20): t = 2 * np.pi * i / 20; q = 1.62 if i % 2 == 0 else 1.40; s.trazo([(x + r * 1.27 * np.cos(t), y + r * 1.27 * np.sin(t)), (x + r * q * np.cos(t), y + r * q * np.sin(t))], [r * .05, .7], 3, donde)
        m = s.poli([(x - r * .19, y + r * .02), (x + r * .19, y - r * .02), (x + r * .21, y + r * .80), (x - r * .21, y + r * .80)]); s.placa(m if donde is None else m * donde, float(s.h[int(y), int(x)]) + 4, r * .18, r * .14, 'tela', LINO * 1.35); q = s.poli(espejar([(0, y + r * .74), (r * .46, y + r * .74), (r * .34, y + r * .98), (0, y + r * 1.02)], x)); s.placa(q if donde is None else q * donde, float(s.h[int(y), int(x)]) + 5, r * .1, r * .08, 'oro', ORO * .8)
        for dx, l in ((-.17, .34), (.12, .24)): s.trazo([(x + r * dx, y), (x + r * dx, y + r * l)], [r * .05, r * .08], 5, donde, LINO * 1.45, 'tela', .3)
        pt.fuego(s, x, y + r * .02, r * .92, donde)

    def runas(s, *a, **k): pass


B = copia('laminas_mago', Lienzo=Lienzo, VIOLETA=SAYAL, NOCHE=VINO, MARFIL=LINO, LARGO=.90)
VIOLETA, NOCHE, MARFIL = SAYAL, VINO, LINO


def esclavina():
    """Escapulario de lino y muceta de lana con botones."""
    def lino(D, P, Q): D.pano(P, LINO, 0, damasco=20, contra=.88); D.ribete(P, 8, 5); D.pespunte(P, 20, 16, 9)
    def lana(D, P, Q):
        D.pano(P, SAYAL * 1.05, 12, 7, 3, damasco=18, contra=1.25); D.cenefa(P, 11, 26, 7); I = 1.0 * (dentro(P) > 40)
        for i, (x, y) in enumerate(Q[::2]): D.media_luna(x, y * .50, 34, I)
        for x, y in Q[1::2]: D.voluta(x, y * .72, -90, 150, 1, 7, donde=I)
    return pt.esclavina(B, Lienzo, [(1.05, 9, 15, pt.recto, lino), (.80, 8, 13, pt.ondas, lana)])


def hombrera():
    def capa(col, c): return lambda D, P, cx, Q: (D.pano(P, col, 0, 10, 4, damasco=18, contra=c), D.cenefa(P, 13, 24 if col is not LINO else 0, 7), D.pespunte(P, 50 if col is not LINO else 24, 16, 9))
    def lana(D, P, cx, Q): capa(SAYAL * 1.1, 1.2)(D, P, cx, Q); D.media_luna(cx, 170, 58, 1.0 * (dentro(P) > 38))
    return pt.hombrera(Lienzo, [('c', 600, 440, 6, pt.ondas, capa(SAYAL, 1.2), 65), ('q', 470, 425, 5, pt.recto, capa(LINO, .88), 66), ('a', 330, 405, 1, pt.recto, lana, 67)])


def tunica():
    """Sayal con escapulario de lino: la vela grande en el pecho y cordón cruzado hasta la cintura."""
    def f(D, C, cx):
        D.pano(C, SAYAL, damasco=26, contra=1.2)
        for i in range(7): D.h += np.where(C > .5, 5 * np.exp(-((np.abs(D.C - cx) - 210 - 34 * i - 9 * np.sin(D.F / 120 + i)) / 9)**2), 0)
        S = D.poli(espejar([(0, 150), (60, 118), (150, 20), (166, 16), (150, 400), (140, 1010), (0, 1010)], cx)) * C; D.pano(S, LINO, 8, 6, 3, damasco=20, contra=.88); D.ribete(S, 11, 7); D.pespunte(S, 24, 16, 9); D.media_luna(cx, 300, 88, S)
        for y in range(520, 960, 84):
            for s in (1, -1): D.trazo([(cx - s * 96, y), (cx + s * 96, y + 60)], 7, 7, S, SOGA * .9, 'tela'); D.trazo([(cx - s * 96, y), (cx - s * 95.9, y)], 11, 5, S, ORO * .6)
        for s in (1, -1): D.trazo(bez((cx + s * 230, 20), (cx + s * 260, 360), (cx + s * 300, 560), (cx + s * 250, 980), 40), 6, 5, C, SOGA * .8, 'tela')
        D.ribete(C, 10, 5, 1.0 * (D.F > 300))
    return pt.tunica(B, Lienzo, f)


TODAS = {**B.TODAS, 'tunica': tunica, 'esclavina': esclavina, 'hombrera': hombrera}


def rampas(T):
    T.BRASA = True
    T.ORO_R = [(0, '#0c0a08'), (.3, '#2e2821'), (.58, '#5e5344'), (.8, '#94866f'), (.94, '#c9bb9f'), (1, '#efe6d0')]                      # hierro forjado
    T.CUERO_R = [(0, '#070302'), (.35, '#1c0f08'), (.65, '#402513'), (.88, '#734a29'), (1, '#b48a5c')]
    T.GEMA_R = [(0, '#5a1400'), (.35, '#c24a04'), (.7, '#ffa028'), (.9, '#ffd874'), (1, '#fff6cf')]
    cual = vo.pieza(TODAS)
    def antes():
        if cual == 'hombrera':                     # tres velas sobre un platillo de hierro
            CE, LL, HI = vo.zonas(T, 'hombrera_mago', 3); vo.pinta(T, CE, 'cera', (.80, .71, .52)); vo.pinta(T, LL, 'llama', (1., .86, .6)); vo.pinta(T, HI, 'metal', ORO * .8)
            for i, (x, y, al, r) in enumerate(((.052, -.030, .070, .0125), (.078, .014, .105, .0140), (.040, .040, .055, .0115))):
                z = .098 - .55 * max(x - .03, 0); vo.tubo(T, f'plato{i}', [(x, y, z - .016), (x, y, z - .006), (x, y, z), (x, y, z + .004)], [.004, .010, .0215, .0225], HI, '', 12, 5); vo.vela(T, i, (x, y, z), al, r, CE, LL)
    T.antes = antes


def _corona(k):
    """Aro de hierro con siete velas encendidas."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; HI, CE, LL = vo.zonas(T, (8, 8, 2030, 2030), 3); vo.pinta(T, HI, 'metal', ORO * .8); vo.pinta(T, CE, 'cera', (.80, .71, .52)); vo.pinta(T, LL, 'llama', (1., .86, .6)); cab, C0 = vo.cabeza()
    for j, (y, a) in enumerate(((1.948, .0042), (1.972, .0036))): P = [vo.en_cabeza(t, y + .004 * np.cos(np.radians(t)), .013) for t in np.linspace(0, 360, 41)]; T.anadir_tira(f'aro{j}', vo.cordon(P, a), (37, 8), (201, 33), HI); T.piezas[-1]['grupo'] = ''
    for i, t in enumerate((0, 38, -38, 78, -78, 122, -122, 180)):
        a, b = vo.en_cabeza(t, 1.946, .014), vo.en_cabeza(t, 1.974, .014); f = vo.afuera(t); vo.tubo(T, f'barra{i}', [a, (a + b) / 2 + f * .004, b], .0030, HI, '', 6, 4); c = b + f * .010 + (0, 0, .004); vo.tubo(T, f'plato{i}', [c - (0, 0, .010), c - (0, 0, .004), c, c + (0, 0, .003)], [.003, .008, .0165, .0172], HI, '', 12, 5); vo.vela(T, i, c, (.058, .044, .044, .036, .036, .044, .044, .050)[i], .0088, CE, LL, '', .82)
    vo.a_la_cabeza(k, 'Tiara_Mago' + SUF, .03, 1.6)


def _farol(k):
    """Cayado de fresno con un farol de hierro colgado del gancho."""
    k = vo.caras(k); T = k.T; T.unidad = .0005; MA, CU, HI, CE, LL = vo.zonas(T, (8, 8, 2030, 2030), 5); formas.madera(T, MA, (.42, .29, .17)); vo.pinta(T, CU, 'cuerda', SOGA); vo.pinta(T, HI, 'metal', ORO * .8); vo.pinta(T, CE, 'cera', (.80, .71, .52)); vo.pinta(T, LL, 'llama', (1., .86, .6))
    vo.asta(T, -1.15, .30, .0145, MA, HI, ((-.62, .021), (.145, .021), (-.145, .021), (.28, .022), (-1.10, .022)), CU)
    vo.tubo(T, 'gancho', [(0, 0, .27), (0, 0, .42), (-.012, 0, .54), (.030, 0, .640), (.105, 0, .665), (.160, 0, .620), (.158, 0, .560)], [.0135, .0125, .0110, .0095, .0085, .0070, .0055], MA, '', 10, 22); vo.tubo(T, 'rizo', [(.158, 0, .570), (.150, 0, .546), (.128, 0, .548), (.130, 0, .566)], [.0058, .0048, .0036, .0020], HI, '', 7, 10)
    X, Z = .152, .392; vo.aro(T, 'argolla', (X, 0, .540), .013, .0026, HI, '', 'y', 17, 6); vo.tubo(T, 'tejado', [(X, 0, .526), (X, 0, .516), (X, 0, .500), (X, 0, .478), (X, 0, .474)], [.003, .010, .028, .062, .058], HI, '', 7, 7); vo.tubo(T, 'suelo', [(X, 0, Z - .010), (X, 0, Z - .006), (X, 0, Z), (X, 0, Z + .004), (X, 0, Z + .006)], [.020, .050, .056, .050, .012], HI, '', 7, 7)
    for i in range(6): a = 2 * np.pi * (i + .5) / 6; q = np.array([np.cos(a), np.sin(a), 0]); vo.tubo(T, f'barrote{i}', [np.array([X, 0, Z]) + q * .046, np.array([X, 0, Z + .042]) + q * .051, np.array([X, 0, .478]) + q * .050], .0032, HI, '', 6, 5)
    vo.vela(T, 0, (X, 0, Z + .004), .040, .0170, CE, LL, '', .75); vo.vela(T, 1, (X + .020, .008, Z + .004), .022, .0090, CE, LL, '', .6); vo.a_la_mano(k, 'Baculo_Mago' + SUF, ao=.05)


FORMAS = {'tiara': _corona, 'baculo': _farol}
