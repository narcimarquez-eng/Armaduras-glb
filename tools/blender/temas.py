"""Temas: el mismo patrón de costura (crear_conjunto_*.py) con otros dibujos, colores y piezas.

Cada tema es un módulo laminas_<tema>.py que ofrece TODAS (sus dibujos), SUF (lo que se añade a los nombres de las piezas),
rampas(T) (colores de metales, cuero y gemas) y, si alguna pieza tiene otra forma, FORMAS[pieza](g), donde g son las
herramientas del conjunto. Se elige con --tema <tema>.
"""
import importlib
import importlib.util
import sys
from types import SimpleNamespace


def elegir(defecto):
    n = 'laminas_' + sys.argv[sys.argv.index('--tema') + 1] if '--tema' in sys.argv else defecto
    L = importlib.import_module(n); L.SUF = getattr(L, 'SUF', ''); L.FORMAS = getattr(L, 'FORMAS', {}); L.rampas = getattr(L, 'rampas', lambda T: None); return L


def copia(nombre, **cambios):
    """Copia aparte de un módulo de dibujos, con otros colores u otras herramientas."""
    e = importlib.util.find_spec(nombre); m = importlib.util.module_from_spec(e); e.loader.exec_module(m); m.__dict__.update(cambios); return m


def herramientas(g): return SimpleNamespace(**g)
