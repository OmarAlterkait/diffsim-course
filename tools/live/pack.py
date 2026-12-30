"""Turn the results of ink.py and glass.py into the small files read by site/live/live.js.

    python tools/live/pack.py RESULTS_DIR
"""
import gzip
import json
import pathlib
import sys

import numpy as np

INK = dict(partial="partial derivative", nabla="nabla", infinity="infinity", butterfly="butterfly")
GLASS = dict(knot="knot", lorenz="Lorenz attractor", butterfly="butterfly", waves="waves")
OUT = pathlib.Path(__file__).parents[2] / "site" / "live"


def encode(a, scale):
    """Integers, second differences, low bytes before high bytes, gzip."""
    q = np.round(a / scale).astype(np.int64)
    d = q.copy(); d[:, :, 1:] -= q[:, :, :-1]
    e = d.copy(); e[:, 1:] -= d[:, :-1]
    assert abs(e).max() < 32768
    e = ((e << 1) ^ (e >> 63)).astype(np.uint16)
    return gzip.compress(((e & 255).astype(np.uint8).tobytes() + (e >> 8).astype(np.uint8).tobytes()), 9, mtime=0)


def coarser(a, f=4):
    """The same smooth field with f times fewer cells along each side."""
    n, m = a.shape[0] // f, a.shape[1] // f
    A = np.fft.rfft2(a)
    B = np.concatenate([A[:n // 2], A[-n // 2:]])[:, :m // 2 + 1].copy()
    B[n // 2] = 0; B[:, -1] = 0
    shift = np.exp(1j * np.pi * (f - 1) * (np.fft.fftfreq(n)[:, None] / f + np.fft.rfftfreq(m)[None] / f))
    return np.fft.irfft2(B * shift, s=(n, m)) / f**2


def write(kind, names, field, scale):
    shapes = []
    for key, name in names.items():
        a = field(np.load(f"{sys.argv[1]}/{kind}_{key}.npz"))
        s = scale or float(abs(a).max() / 12000)
        data = encode(a, s)
        (OUT / f"{kind}_{key}.bin").write_bytes(data)
        shapes.append(dict(name=name, file=f"{kind}_{key}", shape=a.shape, scale=s))
        print(kind, key, len(data))
    return shapes


ink = write("ink", INK, lambda z: np.stack([coarser(a) for a in z["flow"]]), None)
glass = write("glass", GLASS, lambda z: (z["h"] - z["h"].mean())[None], 3e-6)
for shape in ink:
    shape["R"] = float(np.load(f"{sys.argv[1]}/{shape['file']}.npz")["R"])
D = float(np.load(f"{sys.argv[1]}/glass_knot.npz")["D"])
(OUT / "shapes.json").write_text(json.dumps(dict(ink=dict(shapes=ink), glass=dict(D=D, shapes=glass))))
