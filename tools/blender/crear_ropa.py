#!/usr/bin/env python3
"""Ropa de los aldeanos: tela simulada, cosida y horneada (costura.py). Las prendas están en prendas_*.py.

Uso: python tools/blender/crear_ropa.py <prenda> salida.glb [--rapido | --media]     (--media: textura de 1024 bien horneada, para mangas, calzones, cintos y botas)
"""
import importlib
import os
import sys

import bpy  # noqa: F401  (antes que mathutils)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from costura import Costura

PRENDAS, HOY = {}, set()
for m in ('prendas_aldea', 'prendas_aldea2', 'prendas_hoy', 'prendas_hoy2'): q = importlib.import_module(m).PRENDAS; PRENDAS.update(q); HOY |= set(q) if 'hoy' in m else set()

if __name__ == '__main__':
    cual = next(a for a in sys.argv[1:] if a in PRENDAS); sal = os.path.abspath(next(a for a in sys.argv[1:] if a.endswith('.glb'))); k = Costura(sal, '--rapido' in sys.argv); k.media = '--media' in sys.argv; k.tinte = cual in HOY; PRENDAS[cual](k)
