"""Libros y orbes de mago por grados: los 20 temas de las armas x 2 tipos = 40.  python crear_libros_grados.py salida/ [tema|tipo|número|D C B A S ...]

Van en la mano izquierda (nodo Mano_Escudo: x a los lados, y arriba, z hacia el enemigo), con el báculo en la derecha.
El libro va cerrado y de cara, delante del puño; el orbe, sobre un soporte cuyo mango cierra la mano. En SR giran un aro con hojas de luz y los anillos del orbe, que flota.
"""
import sys

from arma_base import *
from arma_base import _runas
from crear_armas_grados import T
from crear_escudos_grados import TELA, Escudo, campo

PRIMERO = 93       # piezas/shield/93.glb …: tema * 2 + tipo
CLASES = ['libro', 'orbe']
nombre = lambda k, i: ['Libro', 'Orbe'][i] + ' ' + T[k]['n']
VIDRIO = dict(recluta=[.38, .50, .58], cazador=[.70, .42, .14], legion=[.62, .16, .10], norte=[.24, .44, .60])      # grado D: vidrio sin luz


def hojas(luz=None, brillo=0., sem=0):
    """Canto de las hojas: rayas finas a lo largo de S."""
    def f(u, t, S, T_, D):
        a = ruido(S * 14, T_ * .5, 60, sem); c = np.ones(u.shape + (1,)) * A([.80, .72, .54]) * (.45 + .85 * a)[..., None]; e = 0 * c
        if luz is not None and brillo: q = suave(.46, .62, a) * suave(1, .55, np.abs(u)); c = mez(c, A(luz) * .6 + .4, .8 * q); e = (q * brillo)[..., None] * A(luz)
        return c, .0010 * a, 0., .75 + 0 * u, e
    return f


def hoja_luz(luz, sem=0):
    """Página suelta hecha de luz, con sus renglones de signos."""
    R = _runas(5, sem); luz = A(luz)
    def f(u, t, S, T_, D):
        q = ndi.map_coordinates(R, [np.clip(t * 1.1 - .05, 0, 1) * (R.shape[0] - 1), (u / .62 * .5 + .5) * 63], order=1, cval=0) * (np.abs(u) < .62); b = np.maximum(suave(.80, .92, np.abs(u)), suave(.93, .97, np.abs(t * 2 - 1))); k = np.clip(.24 + q * .9 + b * .8, 0, 1)
        return luz * .35 + (luz * .55 + .45) * k[..., None] * .8, 0 * u, 0., .4 + 0 * u, luz * (k * 1.25)[..., None]
    return f


def esfera(tono, g, sem=0):
    """Vidrio con humo dentro; con el grado gana núcleo, vetas y chispas de luz."""
    tono = A(tono)
    def f(u, t, S, T_, D):
        lon, lat = u * np.pi, (t - .5) * np.pi; x, y, z = np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon); n = lambda fr, k: (ruido(x * .1 + .2 + z * .05, y * .1 + .2, fr, sem + k, 4) + ruido(z * .1 + .2, y * .1 + .2 + x * .05, fr, sem + k + 2, 4)) / 2
        a, b = n(9, 0), n(22, 1); r = np.sin(3 * lat + 9 * a + 2 * x); h = suave(.35, .68, a + .15 * r); c = np.ones(u.shape + (1,)) * tono * (.16 + .75 * h)[..., None]; v = suave(.035, .004, np.abs(b - .5)) * suave(.38, .56, a); bri = suave(.2, .95, .55 * y + .45 * z) * .30; c = mez(c, tono * .4 + .6, np.clip(.75 * v + bri * (.5 if g else .8), 0, 1)); ch = suave(.80, .88, ruido(S, T_, 95, sem, 1)) if g > 2 else 0 * a; c = mez(c, A([1, 1, 1.]), .9 * ch)
        e = np.clip([0, .10, .34, .62, .85][g] * h**1.6 + [0, .25, .6, 1., 1.3][g] * v + 1.1 * ch, 0, 1.6); return c, 0 * a, 0., .10 + .05 * a, e[..., None] * (tono if g else 0 * tono)
    return f


class Mano(Escudo):
    def __init__(s, k, i): super().__init__(k, 0); s.c = i; s.t = [.90, .95, 1.0, 1.06, 1.12][s.g]

    def caja(s, x0, x1, y0, y1, z0, z1, p, clave, det=1.0, tapas='xXyYzZ'):
        c = dict(x=[(x0, y0, z0), (x0, y0, z1), (x0, y1, z0), (x0, y1, z1)], X=[(x1, y0, z0), (x1, y0, z1), (x1, y1, z0), (x1, y1, z1)], y=[(x0, y0, z0), (x0, y0, z1), (x1, y0, z0), (x1, y0, z1)], Y=[(x0, y1, z0), (x0, y1, z1), (x1, y1, z0), (x1, y1, z1)], z=[(x0, y0, z0), (x1, y0, z0), (x0, y1, z0), (x1, y1, z0)], Z=[(x0, y0, z1), (x1, y0, z1), (x0, y1, z1), (x1, y1, z1)])
        for t in tapas: P = A(c[t]).reshape(2, 2, 3); s.W._rejilla(P, A([(0, 0), (1, 0), (0, 1), (1, 1)]), (np.linalg.norm(P[0, 1] - P[0, 0]), np.linalg.norm(P[1, 0] - P[0, 0])), p, det, clave + ('h' if t in 'zZ' else 'v' if t in 'xX' else 'c'))

    def aro_xy(s, c, r, gr, p, n=48, clave='anillo'): a = np.linspace(0, 2 * np.pi, n + 1); s.W.cinta(np.c_[c[0] + np.sin(a) * r, c[1] + np.cos(a) * r], gr, gr * .6, p, 'rombo', n, clave=clave, z=c[2])

    def libro(s):
        W, g, id_ = s.W, s.g, s.d['id']; w, h, e, zc = .098 * s.t, .132 * s.t, .021 + .002 * g, .070; zf = zc + e; R = .012 if g < 2 else .004
        q = lambda x, y, a: [(x + R * np.sin(v), y + R * np.cos(v)) for v in np.radians(np.linspace(a, a + 90, 5))]; C = A(q(w - R, h - R, 0) + q(w - R, -h + R, 90) + q(-w + R, -h + R, 180) + q(-w + R, h - R, 270)); K = 2.1; f = campo(s.k, C.min(0) * K, None); tela = lambda u, t, S, T_, D: (lambda r: (r[0], r[1] / K, *r[2:]))(f(u, t, S * K, T_ * K, D * K))
        W.chapa(C, .0040, tela, z=zf, det=1.5, bisel=.003, canto=.4, paso=.03, clave='tapa'); W.chapa(C, .0040, cuero(A(s.d['pu']) * .75 + .02, .05, sem=s.sem), z=zc - e, det=.6, bisel=.003, canto=.4, paso=.05, clave='contra')
        s.caja(-w + .006, w - .006, -h + .007, h - .007, zc - e + .002, zf - .002, hojas(s.lz, [0, 0, 0, .9, 1.3][g], s.sem), 'hojas', .9, 'XyY'); y = np.linspace(-h, h, 5); W.torno(y, [e + .003] * 5, cuero(A(s.d['pu']) * .9 + .02, .05, sem=s.sem + 1), 12, det=.8, x=-w + .003, z=zc, plano=1.0, clave='lomo')
        for y in np.linspace(-.72, .72, 3 + (g > 1)) * h: W.torno([y - .005, y - .003, y + .003, y + .005], [e + .003, e + .0062, e + .0062, e + .003], s.ad, 12, x=-w + .003, z=zc, det=.7, clave='nervio')
        # marco, cantoneras y cierre
        z = zf + .0045
        if g: s.aro(C, .004, .010 + .001 * g, .0030, z, s.adl if g > 2 else s.ad, bisel=.003, canto=.4, paso=.02, clave='marco')
        if g > 1: s.aro(C, .018, .0205, .0022, z, s.ge if g > 2 else s.ad, bisel=.0012, canto=.45, paso=.02, clave='filete')
        m = (.030 + .005 * g) * s.t
        for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            with W.con(np.diag([x, y, 1., 1])): W.chapa([(w + .002, h + .002), (w + .002, h - m), (w - m * .42, h - m * .42), (w - m, h + .002)], .0042, s.ad, z=z + .0006, bisel=.004, canto=.35, paso=.02, det=1.2, clave='cantonera'); W.gema((w - m * .24, h - m * .24, z + .006), (.0048, .0048, .0048, .0042), s.ge if g > 1 else s.ad, 6, det=.7, clave='remache')
        for y in ((0,) if g < 2 else (-.42 * h, .42 * h)): s.caja(w - .024, w + .005, y - .009, y + .009, zc - e - .005, z + .003, s.ad if g else cuero(A(s.d['pu']) * .6, .05), 'cierre', 1.0); W.gema((w - .012, y, z + .004), (.0062, .0062, .0062, .005), s.ge if g else s.ad, 6, det=.7, clave='remache')
        # emblema del centro
        r = (.021 + .003 * g) * s.t
        with W.con(lleva(0, 0, z)):
            for ab in (False, True):
                with W.con(np.diag([1., -1, 1, 1]) if ab else np.eye(4)): s.par(0, r * .4, (.050 + .006 * g) * s.t, 10, 85, .8 if g else 1, z=.001)
            s.disco(r, .007, .003, s.adl if g > 2 else s.ad, bisel=.006)
            with W.movil('latido', (0, 0, .010)) if g > 3 else W.con(np.eye(4)): s.gema(0, 0, r * (.55 + .05 * g), 1.35, z=.010, gr=.7) if g else W.gema((0, 0, .009), (r * .5, r * .5, r * .5, .006), s.ad, 8)
        W.cinta([(-.02, -h + .01), (-.022, -h - .035), (-.012, -h - .075)], .0065, .0012, cuero(A(TELA[id_][1]) * .8, .05), 'plano', 8, z=zc, clave='marcador')
        if g > 1:       # el motivo asoma por las esquinas de arriba, entre las tapas
            L = (.050 + .012 * g) * s.t; s.par(w * .80, h * .86, L, 0, 75, .8, z=zc)
            if g > 2:
                with W.con(np.diag([1., -1, 1, 1])): s.par(w * .80, h * .86, L * .7, 10, 70, .6, z=zc)
        if g > 3:
            Q, n = .212, 8; p = hoja_luz(s.lz, s.sem)
            with W.movil('z', (0, 0, zc), n=n):
                s.aro_xy((0, 0, zc), Q, .0050, s.ge, 48, 'halo')
                for j in range(n):
                    with W.con(lleva(0, 0, 0, 360 * j / n) @ lleva(0, Q + .016, 0)): W.cinta([(0, 0), (0, .062)], .0215, .0012, p, 'plano', 4, z=zc, clave='hojaluz', det=1.6)
                    with W.con(lleva(0, 0, 0, 360 * (j + .5) / n) @ lleva(0, Q + .010, 0)): W.gema((0, 0, zc), (.0060, .020, .010, .005), s.ge, 4, clave='cuenta')

    def orbe(s):
        W, g, id_, zm = s.W, s.g, s.d['id'], ZM; r = [.054, .060, .068, .075, .080][g]; al = .064; aire = .026 if g > 3 else .004; cy = al + .016 + aire + r; tono = s.lz or VIDRIO[id_]
        with W.con(lleva(0, 0, zm)):
            W.torno([-.058, -.045, 0, .045, .058], [.0125, .0145, .0155, .0145, .0125], s.mango, 10, 8, clave='mango'); W.torno([.052, .058, .066, .074], [.014, .021, .018, .026], s.ad, 12, clave='copa'); W.torno([-.080, -.070, -.060, -.052], [.006, .017, .020, .014], s.ad, 12, clave='pomo')
            if g > 0: W.gema((0, -.088, 0), (.011, .010, .018, .011), s.ge, 6, clave='remate')
            # garras que abrazan la esfera
            n = [3, 4, 4, 5, 6][g]; top = [20, 35, 25, 15, -20][g]
            for j in range(n):
                a = np.radians(np.linspace(-78, top, 7)); rr = r + .005 + aire * .6; P = np.c_[np.cos(a) * rr, cy + np.sin(a) * rr, 0 * a]; P = np.r_[[(.016, al + .002, 0)], P]; P[-1, 0] += .007
                with W.con(lleva(gy=360 * j / n + 90 / n)): W.tubo(P, [.0062, .0060, .0056, .0050, .0040, .0012], s.ad, 6, 12, clave='garra')
            if g:       # motivo del tema a los lados del soporte
                L = (.040 + .013 * g) * s.t
                with W.con(lleva(0, al + .002, 0)): s.par(.012, 0, L, 40 if g < 3 else 30, 105, .8)
                with W.con(lleva(0, al + .002, 0, gy=90)): s.par(.012, 0, L * .7, 50, 105, .5)
            esf = lambda: W.torno(cy - r * np.cos(np.linspace(0, np.pi, 19)), np.maximum(r * np.sin(np.linspace(0, np.pi, 19)), 1e-5), esfera(tono, g, s.sem), 26, det=1.5, tapa=False, clave='esfera')
            if g < 4: esf()
            else:
                with W.movil('sube', (0, cy, 0), f=0): esf()
            if g in (2, 3):     # anillo fijo inclinado
                with W.con(lleva(0, cy, 0, 24) @ A([[1, 0, 0, 0], [0, .26, -.966, 0], [0, .966, .26, 0], [0, 0, 0, 1.]])): s.aro_xy((0, 0, 0), r * 1.42, .0055, s.ad if g < 3 else s.adl, 40); [W.gema((np.sin(q) * r * 1.42, np.cos(q) * r * 1.42, 0), (.006, .008, .008, .007), s.ge, 6, det=.7, clave='perla') for q in np.arange(4 if g < 3 else 8) * 2 * np.pi / (4 if g < 3 else 8)]
            if g > 3:           # dos anillos que giran cruzados y las esquirlas en órbita
                with W.movil('y', (0, cy, 0), n=2):
                    s.aro_xy((0, cy, 0), r * 1.42, .0060, s.adl, 48)
                    for q in np.arange(8) * np.pi / 4: W.gema((np.sin(q) * r * 1.42, cy + np.cos(q) * r * 1.42, 0), (.0062, .009, .009, .0075), s.ge, 6, det=.7, clave='perla')
                m = 8
                with W.movil('z', (0, cy, 0), n=m):
                    s.aro_xy((0, cy, 0), r * 2.0, .0050, s.ge, 48, 'halo')
                    for j in range(m):
                        with W.con(lleva(0, cy, 0, 360 * j / m) @ lleva(0, r * 2.0 + .012, 0)): W.gema((0, 0, 0), (.0085, .030, .014, .007), s.ge, 4, clave='cuenta')
                s.flota(cy, r * 1.72, 6, .040)


ZM = -.052


def hace(k, i, sal):
    q = Mano(k, i); getattr(q, CLASES[i])(); q.W.guarda(f'{sal}/{PRIMERO + k * 2 + i}.glb', f'{CLASES[i].capitalize()}_Grado_{T[k]["id"].capitalize()}', fuerza=[1, 1, 1.2, 1.6, 2.0][q.g])


if __name__ == '__main__':
    for k in range(len(T)):
        for i in range(2):
            if len(sys.argv) < 3 or {T[k]['id'], CLASES[i], str(PRIMERO + k * 2 + i), 'DCBAS'[T[k]['g']]} & set(sys.argv[2:]): hace(k, i, sys.argv[1])
