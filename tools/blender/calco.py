"""Calca una hoja de diseño (color + mapa de metal + normales) a un Dibujo de placas.

Cada punto de la hoja se clasifica por material (esmalte, oro, gema, tela, cuero, malla); las líneas de tinta se apartan y se
rellenan con lo que tienen al lado, y las zonas se amplían suavizando su borde, así que el dibujo sale nítido aunque la
hoja sea pequeña. El relieve nace de las zonas (el oro sobresale, redondeado) más el detalle fino de las normales.
"""
import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from dibujo import ACERO, GEMA, ORO, dentro
from hoja_placas import suave
from laminas_asesino import Sombra

HOJA = os.environ.get('HOJA_ARQUERO', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'referencias', 'arquero'))
MARFIL, AZUL, PARDO, NEGRO = (np.array(c) for c in ((.62, .585, .515), (.045, .072, .165), (.20, .105, .060), (.030, .028, .034)))
CLASES = ('esmalte', 'oro', 'gema', 'tela', 'cuero', 'malla')
_cache = {}


def hoja():
    if not _cache:
        f = lambda n: np.asarray(Image.open(os.path.join(HOJA, n + '.webp')).convert('RGBA'), np.float32) / 255
        c, m, n = f('color'), f('metal'), f('normal'); al = c[..., 3] > .5; c, m, n = c[..., :3], m[..., :3].mean(-1), n[..., :3] * 2 - 1
        L = c @ [.3, .59, .11]; r, g, b = c[..., 0], c[..., 1], c[..., 2]; tinta = (L < .20) & (ndi.uniform_filter(L, 9) > .155) | (m < .30) & (L < .36) & (ndi.maximum_filter(m, 5) > .42) & (b < r * 1.25)
        cl = np.full(L.shape, 5); cl[m > .74] = 0; cl[(m > .28) & (m <= .74)] = 1; cl[(b > r * 1.7) & (b > .42)] = 2; cl[(m <= .28) & (b > r * 1.15)] = 3; cl[(m <= .28) & (r > b * 1.25) & (L > .16)] = 4
        _cache.update(col=c, L=L, nor=n, al=al, tinta=tinta & al, cl=cl)
    return _cache


class Calco(Sombra):
    """Dibujo cuya chapa base es esmalte marfil y que sabe copiar trozos de la hoja."""

    def __init__(s, an, al, semilla=1):
        super().__init__(an, al, semilla); s.base = s.base / ACERO * MARFIL; s.col = s.base.copy()

    def trazo(s, pts, w=5.0, *a, **k):
        """Como en Dibujo, pero los anchos se reparten a lo largo de la curva tenga los puntos que tenga."""
        if np.ndim(w) and len(w) != len(pts): w = np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(w)), w)
        super().trazo(pts, w, *a, **k)

    def calco(s, m, org, en, K=4.0, giro=0.0, lado=0, nivel=0.0, bisel=7, caida=4.0, oro=5.0, relieve=1.0, limpiar=1.0, placa=True, solo=None, fino=1.0, cambia=None):
        """Copia la hoja dentro de la máscara m: el punto `org` de la hoja cae en `en` (columna, fila), ampliado K veces.

        giro: grados que está inclinada la pieza en la hoja. lado: 1 o -1 usa sólo esa mitad y la refleja; 0, las dos.
        solo: materiales que se copian (el resto se deja como esté); placa=False no levanta chapa nueva; cambia={clase: clase} junta materiales."""
        s._en(m, lambda v, w, q: Calco._calcar(v, w, org, en, K, giro, lado, nivel[q] if isinstance(nivel, np.ndarray) else nivel, bisel, caida, oro, relieve, limpiar, placa, solo, fino, cambia))

    def _calcar(s, m, org, en, K, giro, lado, nivel, bisel, caida, oro, relieve, limpiar, placa, solo, fino, cambia):
        W = hoja(); kx, ky = K if isinstance(K, tuple) else (K, K); a = np.radians(giro); u, v = (s.C - en[0]) / kx, (s.F - en[1]) / ky; signo = np.where(u * lado < 0, -1.0, 1.0) if lado else np.ones_like(u); u = u * signo
        X, Y = org[0] + u * np.cos(a) - v * np.sin(a), org[1] + u * np.sin(a) + v * np.cos(a); b = m > .5; g = 8
        x0, x1, y0, y1 = int(X[b].min()) - g, int(X[b].max()) + g, int(Y[b].min()) - g, int(Y[b].max()) + g; r = (slice(max(y0, 0), y1), slice(max(x0, 0), x1)); X, Y = X - r[1].start, Y - r[0].start
        al, tin, cl, L, nor = (W[k][r] for k in ('al', 'tinta', 'cl', 'L', 'nor')); am = lambda q, o=3: ndi.map_coordinates(q.astype(float), [Y, X], order=o, mode='nearest')
        bien = al & ~tin; i = ndi.distance_transform_edt(~bien, return_distances=False, return_indices=True); cl, Ll = cl[i[0], i[1]].copy(), L[i[0], i[1]]
        gem = ndi.binary_fill_holes(ndi.binary_closing(np.pad(cl == 2, 6), iterations=5))[6:-6, 6:-6]; cl[gem] = 2
        for k, v_ in (cambia or {}).items(): cl[cl == k] = v_
        gana = np.stack([am(ndi.gaussian_filter((cl == k) * 1.0, limpiar)) for k in range(6)]).argmax(0)
        negro = np.clip(ndi.gaussian_filter(Ll, 2.5) - L, 0, 1) * al; surco = suave(.10, .30, am(ndi.gaussian_filter(negro, .85))) * b * relieve; det = am(ndi.gaussian_filter(Ll, .7) - ndi.gaussian_filter(Ll, 4))
        if placa: s.placa(m, nivel, bisel, caida)
        for k, nom, col in ((3, 'tela', AZUL), (4, 'cuero', PARDO), (5, 'tela', NEGRO), (1, 'oro', ORO), (2, 'gema', GEMA)):
            if solo and nom not in solo: continue
            w = ndi.gaussian_filter((gana == k) * 1.0, 1.6) * m; z = (w > .5) & b
            if z.sum() < 12: continue
            d = dentro(w); s._capa(np.clip((w - .5) * 2.0 + .5, 0, 1) * b, col * np.ones((s.AL, s.AN, 1)), **{nom: 1.0})
            if k == 1: p = np.sqrt(np.clip(d / 10, 0, 1)); s.h += np.where(z, oro * p, 0); s.col = np.where(z[..., None], s.col * (.66 + .34 * p)[..., None], s.col); s._entintar(np.where(b & ~z, ndi.distance_transform_edt(~z), 0), 2.4, .60)
            if k == 2:                             # tallada en cuatro caras
                f, c = np.nonzero(z); cx, cy = (c.min() + c.max()) / 2, (f.min() + f.max()) / 2; e = np.clip(np.abs(s.C - cx) / max(np.ptp(c) / 2, 1) + np.abs(s.F - cy) / max(np.ptp(f) / 2, 1), 0, 1); luz = np.where((s.C < cx) == (s.F < cy), 1.15, .78) * (1.05 - .3 * e)
                s.col = np.where(z[..., None], GEMA * luz[..., None], s.col); s.h += np.where(z, 2 + 9 * (1 - e), 0); s._entintar(np.where(z, d - .5, 0), 1.8, .8)
        o = s.oro > .5; s.h -= (3.0 * o + 1.6 * ~o) * surco * fino * b; s.col = s.col * (1 - (.70 * o + .42 * ~o) * surco * fino)[..., None]
        s.col = np.where((b & o)[..., None], np.clip(s.col * (1 + 1.8 * np.clip(det, -.2, .2))[..., None], 0, 1), s.col); s.h += np.where(b & o, 10 * np.clip(det, -.2, .2) * relieve, 0)
