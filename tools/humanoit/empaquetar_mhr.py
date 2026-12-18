"""Empaqueta el Momentum Human Rig (Meta, Apache-2.0) LOD1 para el estudio de armaduras.

Basado en scripts/body/pack.py de Humanoit (MIT). Genera
public/assets/humanoit/mhr-lod1.bin (gzip) con:
  - malla base LOD1 (cm), UVs con costuras, triángulos
  - 45 vectores de identidad (int16 cuantizados por vector)
  - pesos de piel (8 influencias, u8) e índices de articulación
  - rig: padres, offsets, prerotaciones, inverse bind pose, parameter_transform (204 columnas, disperso)

Uso:
  python3 tools/humanoit/empaquetar_mhr.py <carpeta con rig.npz y lod1.npz>
Los .npz salen de mhr-assets-v1-common.zip y mhr-assets-v1-lod1.zip
(https://github.com/facebookresearch/MHR/releases).
"""
import gzip
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public/assets/humanoit"


class Archive:
    def __init__(self):
        self.chunks, self.offset = [], 0
        self.desc = {"source": "MHR v1 LOD1 (Meta, Apache-2.0)", "format": 1, "arrays": {}}

    def add(self, key, a):
        a = np.ascontiguousarray(a)
        kind = {"float32": "f32", "uint32": "u32", "int16": "i16", "uint16": "u16", "uint8": "u8", "int8": "i8"}[a.dtype.name]
        self.desc["arrays"][key] = [kind, self.offset, int(a.size)]
        pad = (-a.nbytes) % 4
        self.chunks += [a.tobytes(), bytes(pad)]
        self.offset += a.nbytes + pad

    def write(self, path):
        head = json.dumps(self.desc, separators=(",", ":")).encode()
        head += b" " * ((-len(head)) % 4)
        raw = struct.pack(">I", 0x464D5231) + struct.pack("<I", len(head)) + head + b"".join(self.chunks)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.GzipFile(str(path), "wb", 9, mtime=0) as f:
            f.write(raw)
        print(f"{path.relative_to(ROOT)}: {len(raw):,} bytes -> {path.stat().st_size:,} gzip")


def main(src):
    src = Path(src)
    a = Archive()
    with np.load(src / "rig.npz", allow_pickle=False) as rig:
        a.desc["jointNames"] = [str(n) for n in rig["joint_names"]]
        a.add("parents", rig["joint_parents"].astype("<i2"))
        a.add("offset", rig["joint_offsets"].astype("<f4"))
        a.add("preRot", rig["joint_prerotations"].astype("<f4"))
        a.add("inverse", rig["inverse_bind_pose"].astype("<f4"))
        t = rig["parameter_transform"][:, :204]
        i, j = np.nonzero(t)
        a.add("paramRow", i.astype("<u2"))
        a.add("paramCol", j.astype("<u2"))
        a.add("paramData", t[i, j].astype("<f4"))
    with np.load(src / "lod1.npz", allow_pickle=False) as m:
        faces, uvFaces, uv = m["faces"], m["texcoord_faces"], m["texcoords"]
        remap = np.full(len(uv), -1, dtype=np.int64)
        remap[uvFaces.ravel()] = faces.ravel()
        assert remap.min() >= 0 and np.array_equal(remap[uvFaces], faces)
        base = m["base_shape"].astype("<f4")
        a.add("base", base)
        a.add("uv", uv.astype("<f4"))
        a.add("baseIndex", remap.astype("<u2"))
        a.add("indices", uvFaces.astype("<u2"))
        w = m["skin_weights"]
        a.add("weights", np.round(np.clip(w, 0, 1) * 255).astype("u1"))
        a.add("jointIds", m["skin_indices"].astype("u1"))
        shapes = m["shape_vectors"][:45].astype("<f4")
        scales = np.maximum(np.abs(shapes).max(axis=(1, 2)) / 32767.0, 1e-9).astype("<f4")
        q = np.round(shapes / scales[:, None, None]).astype("<i2")
        a.add("shapeScales", scales)
        a.add("shapes", q)
        a.desc["vertexCount"] = int(len(base))
    a.write(OUT / "mhr-lod1.bin")
    shutil.copyfile(src / "LICENSE.txt", OUT / "LICENSE-MHR.txt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
