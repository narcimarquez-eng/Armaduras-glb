"""Armas por grados: 20 temas (4 por grado) x 8 tipos = 160.  python crear_armas_grados.py salida/ [tema|tipo|número ...]

Cuanto más grado, más silueta, más adornos y más luz: D sin brillo, C con piedra, B con gemas, A con runas y cantos encendidos, SR con halo y piezas flotantes.
"""
import sys

from arma_base import *

PRIMERA = 121      # piezas/weapon/121.glb …: tema * 8 + tipo
TIPOS = ['espada', 'mandoble', 'dagas', 'hacha', 'maza', 'lanza', 'baculo', 'arco']
ACERO, PLATA, ORO, BRONCE, NEGRO, HIERRO = [.50, .53, .58], [.72, .76, .84], [.80, .55, .18], [.62, .40, .19], [.10, .10, .13], [.30, .30, .32]
CUERO, OSCURO = [.34, .20, .12], [.13, .10, .10]
# hoja: forma y pintura; m: motivo de guardas y remates; hach: silueta del hacha; una: hacha y maza de una mano
T = [
    dict(id='recluta', g=0, n='del Recluta', hoja='recta', ac=ACERO, ad=HIERRO, pu=CUERO, ge=None, m='liso', hach='barba', una=True),
    dict(id='cazador', g=0, n='de Hueso', hoja='dentada', ac=[.42, .40, .38], ad=None, pu=[.42, .27, .16], ge=None, m='hueso', hach='tosca', una=False),
    dict(id='legion', g=0, n='de Bronce', hoja='foliada', ac=[.66, .46, .25], ad=BRONCE, pu=[.42, .10, .08], ge=None, m='voluta', hach='luna', una=True),
    dict(id='norte', g=0, n='del Norte', hoja='ancha', ac=[.40, .43, .48], ad=[.46, .40, .32], pu=[.22, .17, .14], ge=None, m='nudo', hach='barba', una=False),
    dict(id='lobo', g=1, n='del Lobo', hoja='garfio', ac=[.50, .56, .64], ad=PLATA, pu=[.18, .24, .36], ge=[.20, .55, 1.], m='colmillo', hach='barba', una=True),
    dict(id='dunas', g=1, n='de las Dunas', hoja='sable', ac=[.62, .62, .60], ad=ORO, pu=[.05, .32, .32], ge=[.05, .85, .75], m='luna', hach='luna', una=False),
    dict(id='cruzado', g=1, n='del Cruzado', hoja='ancha', ac=PLATA, ad=[.76, .58, .26], pu=[.08, .16, .50], ge=[.15, .35, 1.], m='lis', hach='cuadrada', una=True),
    dict(id='vibora', g=1, n='de la Víbora', hoja='onda', ac=[.42, .52, .36], ad=[.55, .48, .16], pu=[.10, .26, .08], ge=[.45, 1., .12], m='serpiente', hach='garra', una=False),
    dict(id='leon', g=2, n='del León Real', hoja='recta', ac=PLATA, ad=[.90, .62, .18], pu=[.50, .06, .06], ge=[1., .12, .10], m='ala', hach='luna', una=True),
    dict(id='carmesi', g=2, n='Carmesí', hoja='barbada', ac=[.17, .15, .18], ad=[.30, .27, .32], pu=[.42, .02, .05], ge=[1., .05, .12], m='puas', hach='garra', una=False),
    dict(id='jade', g=2, n='de Jade', hoja='sable', ac=[.30, .66, .50], ad=[.82, .62, .24], pu=[.04, .22, .16], ge=[.12, 1., .50], m='hojas', hach='luna', una=True),
    dict(id='glaciar', g=2, n='del Glaciar', hoja='hielo', ac=[.52, .74, .92], ad=[.66, .74, .84], pu=[.10, .18, .36], ge=[.35, .80, 1.], m='hielo', hach='cristal', una=False),
    dict(id='dragon', g=3, n='del Dragón', hoja='dragon', ac=[.15, .12, .13], ad=[.36, .10, .07], pu=[.12, .05, .05], ge=[1., .32, .04], m='dragon', hach='garra', una=False),
    dict(id='cristal', g=3, n='de Cristal Oscuro', hoja='partida', ac=[.20, .20, .34], ad=[.44, .40, .60], pu=[.10, .06, .20], ge=[.55, .22, 1.], m='cristal', hach='cristal', una=True),
    dict(id='tormenta', g=3, n='de la Tormenta', hoja='rayo', ac=[.42, .52, .72], ad=[.78, .72, .46], pu=[.06, .10, .34], ge=[.25, .65, 1.], m='rayo', hach='cuadrada', una=False),
    dict(id='fenix', g=3, n='del Fénix', hoja='onda', ac=[.86, .62, .34], ad=[.94, .56, .12], pu=[.50, .05, .03], ge=[1., .42, .05], m='llama', hach='luna', una=True),
    dict(id='serafin', g=4, n='del Serafín', hoja='alada', ac=[.88, .88, .92], ad=[.96, .76, .34], pu=[.86, .84, .80], ge=[1., .82, .35], m='serafin', hach='luna', una=True),
    dict(id='abismo', g=4, n='del Abismo', hoja='garfio', ac=[.07, .24, .28], ad=[.16, .46, .46], pu=[.03, .10, .13], ge=[.08, 1., .85], m='tentaculo', hach='garra', una=False),
    dict(id='vacio', g=4, n='del Vacío', hoja='partida', ac=[.13, .09, .22], ad=[.46, .36, .66], pu=[.08, .04, .14], ge=[.80, .25, 1.], m='vacio', hach='cristal', una=False),
    dict(id='soberano', g=4, n='del Dragón Soberano', hoja='dragon', ac=[.30, .20, .10], ad=[.98, .66, .16], pu=[.30, .03, .02], ge=[1., .22, .03], m='soberano', hach='garra', una=True),
]
NOMBRE = dict(espada='Espada', mandoble='Mandoble', dagas='Dagas', lanza='Lanza', baculo='Báculo', arco='Arco')
nombre = lambda k, i: (NOMBRE.get(TIPOS[i]) or (('Hacha' if T[k]['una'] else 'Gran Hacha') if TIPOS[i] == 'hacha' else ('Maza' if T[k]['una'] else 'Gran Martillo'))) + ' ' + T[k]['n']


def hebra(L, cur=0, onda=0, ciclos=1.0, zig=0, n=13):
    """Eje que nace en el origen hacia arriba: cur, giro total en grados (+ hacia x); onda y zig, vaivén."""
    t = np.linspace(0, 1, n * 4); a = np.radians(cur) * t + onda * np.sin(t * 2 * np.pi * ciclos); p = np.c_[np.cumsum(np.sin(a)), np.cumsum(np.cos(a))] * L / len(t); p -= p[0]
    if zig: i = np.arange(len(t)); w = np.abs(((t * ciclos) % 1) - .5) * 4 - 1; p[:, 0] += zig * L * (w + 1) * (t > 0) * (1 - t * .5) * .5
    return p[np.linspace(0, len(p) - 1, n).round().astype(int)]


ANCHO = dict(
    punta=lambda t: 1 - t**1.4, pluma=lambda t: np.interp(t, [0, .15, .55, .82, .94, 1], [.35, .62, 1, .86, .5, 0]), llama=lambda t: np.interp(t, [0, .12, .35, .7, 1], [.45, .8, 1, .45, 0]), cristal=lambda t: np.interp(t, [0, .12, .70, 1], [.45, .75, 1, 0]), hoja=lambda t: np.sin(np.pi * np.clip(t * .93 + .07, 0, 1)**.8)**.8 * .96 + .04 * (1 - t), tenta=lambda t: (1 - t)**.75 * .92 + .08 * (t < .98))


class Tema:
    def __init__(s, k, i):
        s.k, s.i, s.d, s.tipo = k, i, T[k], TIPOS[i]; s.g, s.W = s.d['g'], Arma(); s.t = [.82, .92, 1.0, 1.18, 1.34][s.g]; d = s.d; g = s.g; lz = d['ge']; s.lz = lz; s.sem = k * 3
        s.ad = hueso(s.sem) if d['ad'] is None else adorno(d['ad'], sem=s.sem); s.adl = s.ad if d['ad'] is None else adorno(d['ad'], sem=s.sem, luz=lz, brillo=.9 if g > 2 else 0); s.pluma = None if d['ad'] is None else adorno(d['ad'], estrias=11, sem=s.sem, luz=lz, brillo=[0, 0, 0, .35, .55][g]); s.esc = s.ad if d['ad'] is None else adorno(d['ad'], escamas=.011, sem=s.sem)
        s.hoja_p = acero(d['ac'], luz=lz, runas=[0, 0, 0, 7, 0][g] if d['hoja'] not in ('partida', 'rayo') else 0, vena=[0, 0, 0, 0, 1.1][g] if d['hoja'] != 'partida' else 0, brillo=[0, 0, 0, .75, 1.0][g], damasco=.6 if d['id'] in ('norte', 'dunas') else 0, sem=s.sem, punta=[None, None, A(d['ac']) * .5 + A(lz or [0, 0, 0]) * .35, A(d['ac']) * .4 + A(lz or [0, 0, 0]) * .45, A(d['ac']) * .3 + A(lz or [0, 0, 0]) * .6][g], filo=None if g < 2 else (A(lz) * .45 + .55))
        s.filo_p = acero(d['ac'], luz=lz, brillo=[0, 0, 0, .8, 1.0][g], ancho=.012, sem=s.sem + 1, filo=None if g < 2 else (A(lz) * .45 + .55)); s.ge = None if lz is None else cristal(lz, [0, .12, .5, 1.0, 1.4][g], s.sem); s.mango = cuero(d['pu'], .012 if g < 3 else .016, cruz=d['id'] in ('dunas', 'jade', 'leon', 'cristal', 'soberano', 'serafin'), sem=s.sem); s.vara = madera(d['pu'], s.sem) if g < 1 or d['id'] in ('jade',) else (s.esc if g > 2 and d['id'] in ('dragon', 'abismo', 'soberano') else adorno(A(d['pu']) * .9 + .03, sem=s.sem, me=.35))

    # ---- motivo: lo que da carácter. Crece desde el origen hacia arriba y se abre hacia +x
    def abanico(s, n, a0, a1, L, w, pint, cur=0, onda=0, zig=0, ciclos=1.0, an='punta', perfil='rombo', gr=.0055, z=0.0, caida=.75, clave=None, m=9, sep=0.0):
        for j in range(n):
            u = j / max(1, n - 1); l = L * (1 - (1 - caida) * u)
            with s.W.con(lleva(sep * j, 0, z + (.0012 * (j % 2) if n > 1 else 0), -(a0 + (a1 - a0) * u))): s.W.cinta(hebra(l, cur, onda, ciclos, zig, m), lambda t: w * ANCHO[an](t), lambda t: gr * (.35 + .65 * (1 - t)) * (ANCHO[an](t) > .001), pint, perfil, m - 1 if not zig else 12, clave=clave or f'ab{an}{L:.3f}{w:.3f}{cur}')

    def motivo(s, L, a0=20, a1=95, denso=1.0):
        """Ramillete del tema, de tamaño L."""
        m, W, g = s.d['m'], s.W, s.g; f = s.abanico; N = lambda n: max(2, int(round(n * denso)))
        if m == 'liso': f(1, a1 - 8, 0, L * .85, L * .13, s.ad, cur=-14, an='tenta', perfil='plano', gr=.008); b = hebra(L * .85, -14)[-1]; r = np.radians(a1 - 8); W.gema((b[0] * np.cos(r) + b[1] * np.sin(r), b[1] * np.cos(r) - b[0] * np.sin(r), 0), (.010, .011, .011, .010), s.ad, det=1)
        elif m == 'hueso': f(1, a1 - 10, 0, L * 1.0, L * .15, s.ad, cur=-75, perfil='redondo', gr=L * .11); f(1, (a0 + a1) / 2, 0, L * .55, L * .10, s.ad, cur=-50, perfil='redondo', gr=L * .08)
        elif m == 'voluta': f(1, a1, 0, L * 1.05, L * .13, s.ad, cur=-250, an='tenta', perfil='redondo', gr=.008, m=16)
        elif m == 'nudo': f(1, a1, 0, L * .8, L * .20, s.ad, cur=-20, an='pluma', perfil='plano', gr=.009); f(1, a0 + 25, 0, L * .42, L * .13, s.ad, cur=60, an='tenta', perfil='redondo', gr=.007)
        elif m == 'colmillo': f(N(3), a0 + 5, a1 + 5, L, L * .13, s.ad, cur=-45, an='punta', perfil='redondo', gr=.008, caida=.95)
        elif m == 'luna': f(1, a1 + 10, 0, L * 1.25, L * .20, s.ad, cur=-125, an='llama', perfil='rombo', gr=.008, m=14); f(1, a1 + 20, 0, L * .55, L * .10, s.ad, cur=70, an='tenta', perfil='redondo', gr=.006)
        elif m == 'lis': f(1, a1 - 6, 0, L * .95, L * .14, s.ad, an='cristal', perfil='plano', gr=.009); f(1, a1 - 45, 0, L * .62, L * .11, s.ad, cur=95, an='llama', gr=.006, m=11); f(1, a1 + 28, 0, L * .5, L * .10, s.ad, cur=-85, an='llama', gr=.006, m=11)
        elif m == 'serpiente': f(2, a0 + 10, a1, L * 1.2, L * .11, s.esc, onda=.95, cur=-30, an='tenta', perfil='redondo', gr=.009, caida=.85, m=18)
        elif m == 'ala': f(N(5), a0, a1, L * 1.1, L * .115, s.pluma, cur=-18, an='pluma', gr=.005, caida=.62); f(N(4), a0 + 12, a1 + 6, L * .62, L * .10, s.pluma, cur=-18, an='pluma', gr=.006, z=.004, caida=.7)
        elif m == 'puas': f(N(4), a0 - 5, a1 + 12, L * 1.05, L * .10, s.filo_p, cur=38, an='punta', gr=.007, caida=.6)
        elif m == 'hojas': f(N(4), a0, a1 + 5, L * 1.0, L * .17, s.pluma, cur=22, an='hoja', gr=.005, caida=.62); f(1, a1 + 10, 0, L * .9, L * .05, s.ad, cur=-230, an='tenta', perfil='redondo', gr=.005, m=16)
        elif m == 'hielo': f(N(4), a0 - 5, a1 + 8, L * 1.05, L * .11, s.ge, an='cristal', gr=.010, caida=.5)
        elif m == 'dragon': f(N(4), a0 - 8, a1 + 5, L * 1.15, L * .13, s.esc, cur=-55, an='punta', perfil='redondo', gr=.011, caida=.62, m=11); f(N(3), a0 + 8, a1, L * .6, L * .10, s.filo_p, cur=40, an='punta', gr=.006, z=.004, caida=.7)
        elif m == 'cristal': f(N(5), a0 - 8, a1 + 10, L * 1.15, L * .115, s.ge, an='cristal', gr=.013, caida=.48); f(N(3), a0 + 10, a1, L * .62, L * .13, s.adl, an='cristal', gr=.013, z=0, caida=.7)
        elif m == 'rayo': f(N(3), a0, a1, L * 1.15, L * .09, s.adl, zig=.16, ciclos=2.5, an='punta', gr=.007, caida=.72); f(2, a0 + 25, a1 - 15, L * .8, L * .05, s.ge, zig=.18, ciclos=2.5, an='punta', gr=.005, z=.003)
        elif m == 'llama': f(N(5), a0 - 5, a1 + 5, L * 1.2, L * .125, s.pluma, onda=.55, cur=-30, an='llama', gr=.006, caida=.6, m=13); f(N(4), a0 + 6, a1, L * .7, L * .10, s.ge, onda=.55, cur=-30, an='llama', gr=.006, z=.004, caida=.7, m=11)
        elif m == 'serafin': f(N(7), a0 - 8, a1 + 5, L * 1.3, L * .105, s.pluma, cur=-26, an='pluma', gr=.005, caida=.52); f(N(6), a0, a1 + 10, L * .85, L * .10, s.pluma, cur=-26, an='pluma', gr=.006, z=.0045, caida=.6); f(N(4), a0 + 10, a1 + 10, L * .46, L * .085, s.ge, cur=-20, an='pluma', gr=.006, z=.009, caida=.7)
        elif m == 'tentaculo': f(N(4), a0 - 5, a1 + 10, L * 1.35, L * .10, s.esc, cur=-150, onda=.45, an='tenta', perfil='redondo', gr=.011, caida=.65, m=20); f(N(3), a0 + 8, a1, L * .75, L * .065, s.ge, cur=120, onda=.4, an='tenta', perfil='redondo', gr=.007, z=.004, m=16)
        elif m == 'vacio': f(N(4), a0 - 8, a1 + 8, L * 1.25, L * .12, s.filo_p, cur=-70, an='llama', gr=.007, caida=.62, m=13); f(N(3), a0 + 4, a1, L * .72, L * .085, s.ge, cur=-70, an='llama', gr=.007, z=.004, m=11)
        elif m == 'soberano': f(N(5), a0 - 10, a1 + 5, L * 1.3, L * .125, s.esc, cur=-62, an='punta', perfil='redondo', gr=.012, caida=.6, m=13); f(N(5), a0, a1 + 8, L * .85, L * .10, s.pluma, onda=.4, cur=-25, an='llama', gr=.006, z=.005, m=11); f(N(3), a0 + 12, a1, L * .5, L * .07, s.ge, cur=-25, an='llama', gr=.006, z=.009)

    def par(s, x, y, L, a0=20, a1=95, denso=1.0, g=0, k=1.0, z=0):
        for e in (False, True):
            with s.W.con(lleva(0, y, z, 0, 1, e) @ lleva(x, 0, 0, g, k)): s.motivo(L, a0, a1, denso)

    def gema(s, x, y, r, alto=1.35, z=0.0, engaste=True, gr=.75):
        if s.ge is None: s.W.gema((x, y, z), (r * .9, r * .9, r * .9, r * .8), s.ad, 8, det=1.0); return
        s.W.gema((x, y, z), (r, r * alto, r * alto, r * gr), s.ge, 8 if s.g > 1 else 6)
        if engaste: a = np.linspace(0, 2 * np.pi, 15); s.W.tubo(np.c_[x + np.cos(a) * r * 1.06, y + np.sin(a) * r * alto * .92, 0 * a + z], r * .18, s.ad, 5, 14, clave=f'eng{r:.3f}')

    def puno(s, y0, y1, r=.0152, pomo=True, n=3):
        W = s.W; W.torno([y0, y0 + .004, (y0 + y1) / 2, y1 - .004, y1], [r * .92, r, r * 1.05, r, r * .92], s.mango, 10, 6, clave='mango')
        for j in range(n): y = y0 + (y1 - y0) * (j / max(1, n - 1)); W.torno([y - .005, y - .002, y + .002, y + .005], [r * 1.08, r * 1.30, r * 1.30, r * 1.08], s.ad, 10, clave='virola')
        if pomo:
            b = .018 * (.85 + .15 * s.g); W.torno([y0 - b * 1.5, y0 - b * 1.2, y0 - b * .5, y0 - .002], [b * .5, b * 1.0, b * .95, r * .9], s.ad, 10, clave='pomo')
            if s.g > 0: s.gema(0, y0 - b * 1.9, b * .72, 1.3, engaste=False, gr=1)
            if s.g > 1:
                for e in (False, True):
                    with W.con(lleva(0, y0 - b * .8, 0, 0, 1, e) @ lleva(b * .55, 0, 0, 180, .30 + .06 * s.g, True)): s.motivo(.095, 20, 70, .5)

    # ---- hojas
    def hoja(s, y0, L, w, gr=.0085, forma=None):
        """Hoja de largo L y medio ancho w que nace en y0."""
        W, f, p = s.W, forma or s.d['hoja'], s.hoja_p; c = dict(det=1.25, clave='hoja'); G = lambda t: gr * np.clip(1.05 - .75 * t, .1, 1) * (t < .999); base = lambda t: np.interp(t, [0, .04, .5, .86, 1], [.92, 1, .90, .72, 0])
        if s.g > 3: s.destello(y0 + L * .04, L, w, gr, f)
        def pinchos(ts, l, a, lados=(1, -1), cur=-35, pint=None):
            for t in ts:
                for q in lados:
                    with W.con(lleva(q * w * .72 * float(base(t)), y0 + L * t, 0, 0, 1, q < 0) @ lleva(0, 0, 0, -a)): W.cinta(hebra(l, cur), lambda u: l * .20 * (1 - u**1.4), gr * .7, pint or s.filo_p, 'rombo', 8, clave='pincho')
        if f == 'recta': W.cinta([(0, y0), (0, y0 + L)], base, 0, p) if False else W.cinta([(0, y0), (0, y0 + L)], lambda t: w * base(t), G, p, 'canal', 18, **c)
        elif f == 'ancha': W.cinta([(0, y0), (0, y0 + L * .97)], lambda t: w * 1.28 * np.interp(t, [0, .05, .80, .90, 1], [.86, 1, .92, .66, 0]), G, p, 'canal', 18, **c)
        elif f == 'foliada': W.cinta([(0, y0), (0, y0 + L * .95)], lambda t: w * 1.25 * np.interp(t, [0, .15, .35, .62, .82, 1], [.80, .66, .72, 1.05, .82, 0]), G, p, 'rombo', 22, **c)
        elif f == 'dentada':
            W.cinta([(0, y0), (w * .15, y0 + L * .5), (-w * .3, y0 + L * .95)], lambda t: w * 1.15 * base(t), G, p, 'sable', 22, wl=lambda t: w * .9 * base(t), **c)
            for j in range(7): 
                t = .16 + j * .11
                with W.con(lleva(w * .85 * float(base(t)), y0 + L * t, 0, -62)): W.cinta(hebra(w * 1.0, 20), lambda u: w * .32 * (1 - u**1.3), gr * .75, hueso(3), 'redondo', 6, clave='diente')
        elif f == 'sable': c_ = [(0, y0), (w * .55, y0 + L * .28), (w * .35, y0 + L * .62), (-w * 2.2, y0 + L * .98)]; W.cinta(c_, lambda t: w * np.interp(t, [0, .3, .68, .85, 1], [.85, .95, 1.35, 1.0, 0]), G, p, 'sable', 24, wl=lambda t: w * np.interp(t, [0, .3, .7, 1], [.75, .7, .75, 0]), **c)
        elif f == 'onda': W.cinta(np.c_[w * .42 * np.sin(np.linspace(0, 1, 26) * 2 * np.pi * 3) * np.linspace(1, .4, 26), y0 + L * np.linspace(0, 1, 26)], lambda t: w * 1.05 * base(t), G, p, 'rombo', 38, **c)
        elif f == 'garfio': W.cinta([(0, y0), (0, y0 + L)], lambda t: w * 1.08 * np.interp(t, [0, .10, .24, .6, .84, 1], [1.05, 1.15, .74, .95, .80, 0]), G, p, 'canal', 24, **c); pinchos((.10,) + ((.22,) if s.g > 2 else ()), w * 2.0, 48); s.g > 2 and pinchos((.40, .56), w * 1.5, 40, (1,))
        elif f == 'barbada': W.cinta([(0, y0), (0, y0 + L)], lambda t: w * base(t), G, p, 'canal', 20, **c); pinchos((.06, .24, .42, .60), w * 1.5, 42)
        elif f == 'hielo':
            W.cinta([(0, y0), (0, y0 + L)], lambda t: w * 1.1 * np.interp(t, [0, .12, .16, .48, .52, .84, 1], [.75, 1.1, .82, 1.05, .78, .74, 0]), lambda t: G(t) * 1.4, p, 'rombo', 26, **c)
            for t, q, l in ((.05, 1, 3.6), (.10, -1, 2.9), (.30, 1, 2.6), (.42, -1, 2.3), (.58, 1, 1.8)):
                with W.con(lleva(q * w * .45, y0 + L * t, 0, 0, 1, q < 0) @ lleva(0, 0, 0, -26)): W.cinta(hebra(w * l), lambda u: w * .42 * ANCHO['cristal'](u), gr * 1.2, s.ge, 'rombo', 8, clave='esq')
        elif f == 'dragon':
            W.cinta([(0, y0), (w * .5, y0 + L * .35), (0, y0 + L * .72), (-w * 1.1, y0 + L)], lambda t: w * 1.25 * np.interp(t, [0, .08, .30, .66, .84, 1], [.85, 1.1, .85, 1.18, .82, 0]), G, p, 'canal', 28, **c); pinchos((.05, .20, .34), w * 2.1, 34, (-1,), -40); pinchos((.10, .66), w * 1.8, 48, (1,), -45)
            W.cinta([(-w * .75, y0), (-w * .35, y0 + L * .34), (-w * .85, y0 + L * .60)], lambda t: w * .30 * (1 - t**2), gr * 1.25, s.esc, 'redondo', 14, clave='lomo')
        elif f == 'rayo':
            y = np.linspace(0, 1, 9); x = A([0, .55, -.45, .55, -.40, .45, -.3, .2, 0]) * w; W.cinta(np.c_[np.interp(np.linspace(0, 1, 41), y, x), y0 + L * np.linspace(0, 1, 41)], lambda t: w * .92 * base(t), G, p, 'canal', 40, **c)
            for q in (1, -1): W.cinta(np.c_[np.interp(np.linspace(0, .62, 25), y, x) + q * w * 1.25 * np.interp(np.linspace(0, 1, 25), [0, .15, 1], [.7, 1, .7]), y0 + L * np.linspace(.0, .62, 25)], lambda t: w * .16 * (1 - t**3), gr * .5, s.ge, 'rombo', 24, clave='chispa')
        elif f == 'partida':
            for q in (False, True):
                with W.con(ESPEJO if q else np.eye(4)): W.cinta([(w * .62, y0), (w * .92, y0 + L * .3), (w * .60, y0 + L * .75), (w * .10, y0 + L * (.90 if q else 1))], lambda t: w * .62 * np.interp(t, [0, .1, .45, .8, 1], [.7, 1, .8, .75, 0]), G, p, 'sable', 24, wl=lambda t: w * .30 * (1 - t**3), **c)
            W.cinta([(0, y0), (0, y0 + L * .80)], lambda t: w * .30 * ANCHO['cristal'](t), gr * .9, s.ge, 'rombo', 14, clave='nucleo'); pinchos((.12, .30), w * 1.5, 40)
            if s.g > 3: [W.gema((q * w * (2.2 - .3 * j), y0 + L * (.30 + .17 * j), 0), (w * .20, w * .75, w * .75, w * .14), s.ge, 4) for j in range(4) for q in (1, -1)]
        elif f == 'alada':
            W.cinta([(0, y0), (0, y0 + L)], lambda t: w * 1.1 * np.interp(t, [0, .06, .25, .62, .85, 1], [.8, 1.1, .82, .98, .8, 0]), G, p, 'canal', 24, **c)
            for q in (False, True):
                for j in range(4):
                    with W.con(lleva(0, y0 + L * (.02 + .075 * j), 0, 0, 1, q) @ lleva(w * .7, 0, .001 * j, -20)): W.cinta(hebra(L * (.30 - .045 * j), -22), lambda t: w * .40 * ANCHO['pluma'](t), .004, s.pluma, 'rombo', 9, clave='plumah')

    def halo(s, y, r, x=0, z=0, rayos=0, pl=None):
        """Aro de luz suelto, que gira; rayos: puntas alrededor (si no hay, lleva cuentas de cristal)."""
        n, sr = rayos // 2 or 8, s.g > 3; m = 48 if sr else 40      # solo gira en grado SR
        with s.W.movil('z', (x, y, z), n=n, giro=-1 if 'Mov_z' in s.W.mov else 1) if sr else s.W.con(np.eye(4)):
            a = np.linspace(0, 2 * np.pi, m + 1); s.W.cinta(np.c_[x + np.sin(a) * r, y + np.cos(a) * r], r * .055, .004, s.ge, 'rombo', m, clave='halo', z=z)
            for j in range(rayos):
                with s.W.con(lleva(x, y, z, 360 * j / rayos) @ lleva(0, r * 1.10, 0)): s.W.cinta(hebra(r * (.52 if j % 2 else .32)), lambda t: r * .075 * ANCHO['cristal'](t), .004, s.adl, 'rombo', 5, clave='rayoh')
            for j in range(0 if rayos or not sr else n):
                with s.W.con(lleva(x, y, z, 360 * j / n) @ lleva(0, r * 1.02, 0)): s.W.gema((0, 0, 0), (r * .085, r * .20, r * .12, .007), s.ge, 4, clave='cuenta')

    def flota(s, y, r, n, alto):
        """Esquirlas en órbita alrededor del arma, sin tocarla."""
        with s.W.movil('y', (0, y, 0), n=n // 2):
            for j in range(n):
                a = 2 * np.pi * j / n + .4; c, e = np.cos(a), np.sin(a)
                with s.W.con(A([[c, 0, e, 0], [0, 1, 0, 0], [-e, 0, c, 0], [0, 0, 0, 1.]])): s.W.gema((0, y + alto * (.25 if j % 2 else -.25), r), (alto * .16, alto * .55, alto * .55, alto * .12), s.ge, 4, clave='esquirla')

    def destello(s, y0, L, w, gr, f):
        """Chispa de luz que sube por la hoja."""
        C = A([(0, 0), (w * .5, .35), (0, .72), (-w * .35, .82)]) if f == 'dragon' else A([(0, 0), (0, .8)]); C = C * [1, L] + [0, y0]; h = min(.13, L * .16)
        with s.W.movil('destello', (0, y0, 0), camino=[[round(float(v), 4) for v in c] for c in C]): s.W.cinta([(0, y0 - h), (0, y0 + h)], lambda t: w * .60 * ANCHO['cristal'](t), gr * 1.9, s.ge, 'rombo', 8, clave='destello')

    # ---- tipos
    def espada(s, y0=-.115, largo=None, w=None, tam=None, puno=.058):
        L = largo or [.76, .80, .84, .90, .95][s.g]; w = w or [.026, .028, .031, .036, .040][s.g]; tam = tam or .105 * s.t; s.puno(y0, puno, n=2 if s.tipo != 'mandoble' else 4); y = puno + .018; r = .017 + .003 * s.g; s.W.torno([puno, y - .010, y + .010, y + .030], [.016, r * 1.15, r * 1.2, w * .72], s.ad, 10, plano=.62, clave='cruceta'); s.par(r * .5, y, tam); s.gema(0, y + .002, r * .80, 1.25, gr=1.0) if s.g else None; s.hoja(y + .018, L, w)
        if s.g > 1: s.par(w * .35, y + .012, tam * .62, 8, 50, .6, z=.0)
        if s.g > 3: s.halo(y + .030 + tam * .80, tam * .80, rayos=16 if s.d['id'] in ('serafin', 'soberano') else 0); s.flota(y + L * .16, w * 2.6, 6, .045)

    def mandoble(s): s.espada(-.285, [.92, .98, 1.04, 1.12, 1.18][s.g], [.036, .040, .045, .053, .060][s.g], .135 * s.t, .058)

    def dagas(s): s.espada(-.105, [.32, .35, .38, .42, .45][s.g], [.022, .024, .027, .031, .034][s.g], .062 * s.t, .052)

    def asta(s, y0, y1, r=.0145, n=4, manos=()):
        s.W.torno([y0, y0 + .02, y1], [r * .9, r, r], s.vara, 9, 10, clave='asta')
        for a, b in manos: s.W.torno([a, a + .004, b - .004, b], [r * 1.0, r * 1.12, r * 1.12, r], s.mango, 10, clave=f'mano{b - a:.2f}')
        for y in np.linspace(y0 + .03, y1 - .03, n): s.W.torno([y - .010, y - .006, y + .006, y + .010], [r * 1.05, r * 1.42, r * 1.42, r * 1.05], s.ad, 9, clave='anilla')

    def cabeza_hacha(s, k):
        """Un lado del hacha; el filo, hacia +x. k: tamaño."""
        h = s.d['hach']; e = .35
        C = dict(barba=lambda: forma([(0, .036), (.05, .030), (.115, .072)], [(.115, .072), (.150, .010), (.135, -.060), (.100, -.125)], [(.100, -.125), (.078, -.060), (.045, -.030), (0, -.034)], [(0, -.034), (0, .036)]),
                 tosca=lambda: forma([(0, .040), (.06, .050), (.10, .085)], [(.10, .085), (.138, .055), (.125, .030)], [(.125, .030), (.156, .0), (.128, -.028)], [(.128, -.028), (.142, -.060), (.095, -.088)], [(.095, -.088), (.055, -.045), (0, -.040)], [(0, -.040), (0, .040)]),
                 luna=lambda: forma([(0, .034), (.050, .036), (.082, .075), (.080, .145)], [(.080, .145), (.140, .085), (.162, 0), (.140, -.085), (.080, -.145)], [(.080, -.145), (.082, -.075), (.050, -.036), (0, -.034)], [(0, -.034), (0, .034)]),
                 cuadrada=lambda: forma([(0, .040), (.045, .036), (.075, .062)], [(.075, .062), (.130, .098)], [(.130, .098), (.150, 0), (.130, -.098)], [(.130, -.098), (.075, -.062)], [(.075, -.062), (.045, -.036), (0, -.040)], [(0, -.040), (0, .040)]),
                 garra=lambda: forma([(0, .036), (.055, .050), (.100, .110), (.105, .165)], [(.105, .165), (.150, .095), (.150, .035)], [(.150, .035), (.172, .012), (.146, -.012)], [(.146, -.012), (.158, -.075), (.118, -.150), (.050, -.185)], [(.050, -.185), (.088, -.115), (.055, -.045), (0, -.036)], [(0, -.036), (0, .036)]),
                 cristal=lambda: forma([(0, .040), (.050, .046)], [(.050, .046), (.085, .150)], [(.085, .150), (.128, .072)], [(.128, .072), (.176, .035)], [(.176, .035), (.142, -.010)], [(.142, -.010), (.168, -.070)], [(.168, -.070), (.085, -.150)], [(.085, -.150), (.055, -.048)], [(.055, -.048), (0, -.040)], [(0, -.040), (0, .040)]))[h]()
        hu = []
        if s.g > 1: a = np.linspace(0, 2 * np.pi, 13)[:-1]; hu = [np.c_[.066 + .012 * np.cos(a), .020 * np.sin(a)]]
        s.W.chapa(C * k, .0115, s.filo_p, .026 * k**.5, [q * k for q in hu], det=1.25, clave='filo')
        if s.g > 1: s.gema(.066 * k, 0, .0085 * k, 1.5, engaste=False, gr=.7)
        if s.g > 0:
            with s.W.con(lleva(.004, 0, .0085, -90)): s.motivo(.075 * k, -48, 48, .7)
            with s.W.con(lleva(.004, 0, -.0085, -90)): s.motivo(.075 * k, -48, 48, .7)

    def hacha(s):
        u = s.d['una']; y = .40 if u else .62; y0 = -.13 if u else -.36; k = (.86 if u else 1.22) * [.92, .98, 1.05, 1.18, 1.32][s.g]; s.asta(y0, y + .045 * k, .0148 if u else .0162, 3 if u else 5, ((-.07, .07),) if u else ((-.09, .07), (.18, .36))); W = s.W; W.torno([y - .060 * k, y - .050 * k, y, y + .050 * k, y + .060 * k], [.017, .023, .021 * k**.5, .023, .017], s.ad, 10, clave='casquillo')
        with W.con(lleva(.010, y)): s.cabeza_hacha(k)
        doble = s.k in (2, 5, 8, 11, 13, 15, 16, 18)
        if doble:
            with W.con(lleva(-.010, y, 0, 0, 1, True)): s.cabeza_hacha(k * .92)
        else:
            with W.con(lleva(-.012, y, 0, 0, 1, True) @ lleva(0, 0, 0, -8)): s.motivo(.105 * k, 55, 118, .7)
        with W.con(lleva(0, y + .050 * k)): W.cinta(hebra((.05 + .035 * s.g) * k), lambda t: .015 * k * ANCHO['cristal'](t), .009, s.filo_p, 'rombo', 8, clave='pica')
        if s.g > 2: s.par(.006, y + .045 * k, .085 * k, 12, 60, .7)
        s.remate(y0)
        if s.g > 3: s.halo(y, .115 * k, z=0, rayos=0); s.flota(y - .12 * k, .055 * k, 6, .05)

    def remate(s, y0):
        s.W.torno([y0 - .022, y0 - .016, y0 - .004, y0 + .006], [.008, .019, .021, .016], s.ad, 9, clave='regaton')
        if s.g > 0: s.gema(0, y0 - .034, .012, 1.5, engaste=False, gr=1)
        if s.g > 1:
            for e in (False, True):
                with s.W.con(lleva(0, y0 - .008, 0, 0, 1, e) @ lleva(.008, 0, 0, 180, .42, True)): s.motivo(.11, 18, 62, .5)

    def maza(s):
        W, u, g = s.W, s.d['una'], s.g; y = .40 if u else .60; y0 = -.13 if u else -.36; k = (.92 if u else 1.12) * [.90, .97, 1.05, 1.17, 1.30][g]; s.asta(y0, y, .0148 if u else .0162, 3 if u else 5, ((-.07, .07),) if u else ((-.09, .07), (.18, .36)))
        if u:                                        # maza de aletas
            W.torno([y - .075 * k, y - .060 * k, y - .03 * k, y + .03 * k, y + .060 * k, y + .080 * k], [.018, .030 * k, .026 * k, .026 * k, .030 * k, .012], s.ad, 10, clave='nucleo_m'); n = [6, 6, 6, 7, 8][g]
            f = forma([(.018, .060), (.050, .068), (.068, .034)], [(.068, .034), (.078, 0), (.068, -.034)], [(.068, -.034), (.050, -.068), (.018, -.060)], [(.018, -.060), (.018, .060)]) if g < 2 else forma([(.018, .075), (.055, .062), (.094, .094)], [(.094, .094), (.078, .040), (.112, .0)], [(.112, .0), (.078, -.034), (.070, -.062)], [(.070, -.062), (.045, -.078), (.018, -.066)], [(.018, -.066), (.018, .075)])
            for j in range(n):
                with W.con(lleva(0, y, 0, gy=360 * j / n)): W.chapa(f * k, .0065, s.filo_p, .015, det=1.0, clave='aleta')
            for j in range(n if g > 0 else 0): a = 2 * np.pi * (j + .5) / n; W.gema((.030 * k * np.cos(a), y, .030 * k * np.sin(a)), (.009 * k, .024 * k, .024 * k, .009 * k), s.ge, 5, clave='gemam')
            if g > 1:
                for j in range(4):
                    with W.con(lleva(0, y - .070 * k, 0, gy=90 * j + 22) @ lleva(.010, 0, 0, -10)): s.motivo(.062 * k, 55, 95, .5)
        else:                                        # gran martillo: dos bocas a lo largo de x
            caja = lambda x0, x1, a, b, r, cl, p: W.cinta([(x0, 0), (x1, 0)], [a, b], r, p, 'plano', 3, clave=cl, det=1.1); r = .050 * k; oct_ = lambda x: (x)
            with W.con(lleva(0, y)):
                with W.con(lleva(0, 0, 0, -90)):
                    W.torno([-.052 * k, -.045 * k, .045 * k, .052 * k], [r * .80, r * .88, r * .88, r * .80], s.ad if g else adorno(HIERRO, sem=2), 8, clave='centro'); 
                    for q in (1, -1):
                        with W.con(np.eye(4) if q > 0 else lleva(0, 0, 0, 180)): W.torno([.048 * k, .058 * k, .088 * k, .098 * k, .128 * k, .138 * k], [r * .70, r * .92, r * .98, r * 1.24, r * 1.30, r * 1.12], s.hoja_m(), 8, clave='boca'); W.torno([.092 * k, .096 * k, .106 * k, .110 * k], [r * 1.2, r * 1.36, r * 1.38, r * 1.28], s.ad, 8, clave='cerco')
                        if g > 1:
                            with W.con(np.eye(4) if q > 0 else lleva(0, 0, 0, 180)): W.gema((0, .136 * k, 0), (r * .62, .030 * k * (.6 + .2 * g), .004, r * .62), s.ge, 6, clave='boca_g')
                for z in (1, -1): s.gema(0, 0, .021 * k, 1.2, z=z * r * .84, gr=.6) if g else W.torno([0, .01], [.01, .01], s.ad, 6, clave='tope')
                W.torno([-r * 1.25, -r * 1.1, -r * .7], [.018, .027, .030], s.ad, 10, clave='cuello'); W.torno([r * .7, r * 1.1, r * 1.3], [.030, .026, .012], s.ad, 10, clave='corona')
            s.par(.012, y + r * .9, (.085 if g else .06) * k, 5, 62, .9)
            if g > 1: s.par(.030 * k, y - r * .95, .07 * k, 95, 150, .7)
        with W.con(lleva(0, y + (.072 if u else .060) * k)): W.cinta(hebra((.035 + .030 * g) * k), lambda t: .013 * k * ANCHO['cristal'](t), .012, s.ge if g > 1 else s.filo_p, 'rombo', 7, clave='pica')
        if u and g > 2: s.par(.008, y + .070 * k, .075 * k, 10, 60, .6)
        s.remate(y0)
        if g > 3: s.halo(y, .155 * k if u else .19 * k, rayos=0); s.flota(y - .13 * k, .05 * k, 6, .05)

    def hoja_m(s): return adorno(s.d['ac'], sem=s.sem + 1, luz=s.lz, brillo=0, estrias=0)

    def lanza(s):
        W, g = s.W, s.g; y = .80; L = [.36, .40, .45, .52, .58][g]; w = [.034, .038, .044, .052, .060][g]; s.asta(-.93, y, .0140, 6, ((-.10, .08), (.24, .42))); r = .020 + .002 * g; W.torno([y - .07, y - .05, y - .01, y + .012, y + .035], [.0155, r, r * .85, r * 1.15, w * .6], s.ad, 10, plano=.8, clave='cubo'); f = s.d['hoja']; f = dict(sable='sable', ancha='foliada', recta='foliada').get(f, f) if s.d['id'] != 'cruzado' else 'ancha'; s.hoja(y + .02, L, w, .010, f); s.par(.010, y + .004, .145 * s.t, 15, 88, .9); s.gema(0, y + .004, r * .75, 1.3, gr=1.05) if g else None
        if s.k in (3, 5, 9, 14, 18):      # alabarda: media hacha al pie de la hoja
            with W.con(lleva(.010, y - .02)): s.cabeza_hacha([.85, .95, 1.05, 1.18, 1.28][g])
        if g > 0:                         # borla o cinta
            for e in (0, 1, 2): W.cinta([(.012 * (e - 1), y - .055), (.03 * (e - 1) + .012, y - .13), (.05 * (e - 1), y - .20 - .02 * (e == 1))], lambda t: .011 * (1 - .5 * t), .0014, cuero(A(s.d['pu']) * 1.4, .05), 'plano', 8, clave='cinta', z=.012 * (e - 1))
        with W.con(lleva(0, -.925, 0, 180)): W.cinta(hebra(.09 + .02 * g), lambda t: .017 * ANCHO['cristal'](t), .012, s.filo_p, 'rombo', 7, clave='regat')
        if g > 1: s.par(.008, -.90, .085 * s.t, 95, 150, .5)
        if g > 3: s.halo(y + .06, .125 * s.t, rayos=12 if s.k in (16, 19) else 0); s.flota(y + .24, .12, 6, .05)

    def baculo(s):
        W, g, m = s.W, s.g, s.d['m']; y = .46; s.asta(-1.12, y - .03, .0140, 6, ((-.10, .08), (-.40, -.24))); k = [1.0, 1.20, 1.35, 1.50, 1.55][g]; W.torno([y - .10, y - .08, y - .04, y - .02, y + .01], [.0155, .022, .018, .027, .016], s.ad, 10, clave='cubo'); c = y + .115 * k      # la cabeza rodea la piedra
        if g == 0:
          with W.con(lleva(0, y - .4 * y * 0, 0) @ np.diag([1.45, 1.45, 1.45, 1]) @ lleva(0, -y, 0)):
            if m == 'liso': W.tubo(np.c_[np.sin(np.linspace(0, 5.2, 14)) * .055 - .0, y + .06 - np.cos(np.linspace(0, 5.2, 14)) * .06, 0 * np.linspace(0, 5.2, 14)], [.013, .012, .007], s.vara, 8, 24); W.gema((0, y + .062, 0), (.020, .026, .026, .018), cristal([.55, .60, .62], 0, 1), 7)
            elif m == 'hueso': W.gema((0, y + .055, 0), (.030, .040, .046, .028), s.ad, 8); s.par(.010, y + .01, .15, 25, 70)
            elif m == 'voluta': s.halo_solido(c, .058); W.gema((0, c, 0), (.024, .026, .026, .022), adorno(BRONCE), 8); s.par(.012, y - .01, .07, 40, 80)
            else: s.halo_solido(c, .062); W.cinta([(0, c - .06), (0, c + .06)], .007, .006, s.ad, 'redondo', 4); W.cinta([(-.06, c), (.06, c)], .007, .006, s.ad, 'redondo', 4); s.par(.010, y - .01, .06, 40, 90)
        else:
            s.par(.008, y - .015, .175 * k, -4, 46, .8); s.par(.010, y - .02, .085 * k, 60, 110, .7); 
            with W.movil('latido', (0, c, 0)) if g > 3 else W.con(np.eye(4)): s.gema(0, c, [0, .031, .038, .045, .050][g], 1.55, gr=.9, engaste=g < 3)
            if m in ('luna', 'vacio', 'lis', 'ala', 'cristal'): 
                for e in (False, True):
                    with W.con(lleva(0, c, 0, 0, 1, e)): a = np.linspace(np.pi, .45, 15); W.cinta(np.c_[np.sin(a) * .082 * k, np.cos(a) * .092 * k], lambda t: .017 * k * np.sin(np.pi * np.clip(t * .9 + .05, 0, 1))**.7 * (t < .99), .008, s.ad if g < 3 else s.filo_p, 'rombo', 16, clave='creciente')
            if g > 2: s.halo(c, .070 * k, rayos=12 if m in ('serafin', 'soberano', 'llama') else 0)
            if g > 3: s.halo(c, .150 * k, rayos=24 if m in ('serafin', 'soberano') else 0); s.flota(c, .105 * k, 6, .055); s.par(.006, y - .10, .09, 20, 80, .6)
        s.remate(-1.12)

    def halo_solido(s, y, r): a = np.linspace(0, 2 * np.pi, 33); s.W.tubo(np.c_[np.sin(a) * r, y - np.cos(a) * r, 0 * a], .009, s.ad, 7, 32)

    def arco(s):
        """Plano yz: la x del dibujo pasa a z, hacia donde se dispara. Tres mallas: el estudio dobla las palas."""
        W, g, m = s.W, s.g, s.d['m']; Y = [0, .045, .090, .140, .200, .280, .360, .440, .510, .560, .583, .615, .660]; Z = [.000, .002, .010, .018, .018, .004, -.022, -.060, -.100, -.128, -.134, -.126, -.096]; e = lambda y: np.interp(y, np.linspace(0, .66, 60), CubicSpline(Y, Z)(np.linspace(0, .66, 60))); w = [.0125, .014, .016, .019, .022][g]; W.h = 'ArcoCentro'; W.torno([-.090, -.070, 0, .070, .090], [.0145, .0165, .0158, .0165, .0145], s.mango, 10, 6, clave='mango'); r = .0165
        for y in (-.082, .082): W.torno([y - .008, y - .004, y + .004, y + .008], [r, r * 1.3, r * 1.3, r], s.ad, 10, clave='virola')
        for q, h in ((1, 'ArcoArriba'), (-1, 'ArcoAbajo')):
            W.h = h; B = A([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1.]])      # x → z
            B = A([[0, 0, -1, 0], [0, q, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.]])
            with W.con(B):
                y = np.linspace(.078, .66, 16); pala = s.vara if g == 0 else (s.esc if m in ('serpiente', 'dragon', 'tentaculo', 'soberano') else s.pala_p()); W.cinta(np.c_[e(y), y], lambda t: w * np.interp(t, [0, .10, .30, .75, .9, 1], [.95, 1.25, 1.35, .8, .62, .25]), lambda t: .0125 * (1 - .45 * t), pala, 'redondo' if g == 0 or m in ('serpiente', 'tentaculo') else 'plano', 26, det=1.2, clave='pala')
                for y1 in (.105, .30, .545): W.torno([y1 - .012, y1 - .008, y1 + .008, y1 + .012], [w * .9, w * 1.2, w * 1.2, w * .9], s.ad, 8, clave=f'abraz', x=float(e(y1)), plano=.9)
                if m == 'liso': continue
                k = [.13, .15, .155, .175, .19][g]
                with W.con(lleva(float(e(.15)) + w * .5, .125, 0, 0)): s.motivo(k * (1.15 if g > 1 else .8), 8, 62 if g > 1 else 40, .9)
                if g > 0:
                    with W.con(lleva(float(e(.62)), .615, 0, 0, .62)): s.motivo(k, -20, 45, .6)
                    s.gema(float(e(.16)), .160, .013 + .002 * g, 1.6, gr=1.15, engaste=False)
                if g > 1:
                    with W.con(lleva(float(e(.33)) + w * .5, .315, 0, 6, .72)): s.motivo(k, 5, 55, .7)
                if g > 2: W.cinta(np.c_[e(np.linspace(.12, .56, 12)) + w * 1.9, np.linspace(.12, .56, 12)], lambda t: .0055 * np.sin(np.pi * np.clip(t, .02, .98)), .004, s.ge, 'rombo', 18, clave='nervio')
                for j, y1 in enumerate((.36, .44, .52) if g > 3 else ()):
                    with W.movil('sube', (float(e(y1)) + .10 - .05 * j, y1, 0), f=round(j * 1.3 + (q < 0) * .8, 2)): W.gema((float(e(y1)) + .10 - .05 * j, y1, 0), (.008, .030, .030, .006), s.ge, 4, clave='esquirla')

    def pala_p(s): return adorno(A(s.d['ac']) * .8 + A(s.d['ad']) * .2, sem=s.sem, luz=s.lz, brillo=.35 if s.g > 2 else 0)


def hace(k, i, sal):
    q = Tema(k, i); getattr(q, TIPOS[i])(); tipo = TIPOS[i]; n = ''.join(w.capitalize() for w in T[k]['id'].split('_')); q.W.guarda(f'{sal}/{PRIMERA + k * 8 + i}.glb', f'{tipo.capitalize()}_{n}', nombres={'ArcoCentro': 'Arco_Centro', 'ArcoArriba': 'Arco_Arriba', 'ArcoAbajo': 'Arco_Abajo'}, fuerza=[1, 1, 1.4, 2.0, 2.4][q.g])


if __name__ == '__main__':
    for k in range(len(T)):
        for i in range(8):
            if len(sys.argv) < 3 or {T[k]['id'], TIPOS[i], str(PRIMERA + k * 8 + i), 'DCBAS'[T[k]['g']]} & set(sys.argv[2:]): hace(k, i, sys.argv[1])
