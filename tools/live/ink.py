"""Stir a round drop of ink into a shape: the front page figure.

    python tools/live/ink.py partial OUT_DIR      # about 2 minutes on a GPU

A fluid at rest on a 1 x 2 periodic box is stirred 12 times. The unknowns are the stirrings, given by a
stream function on the simulation grid (12 x 256 x 512 numbers). The loss is the difference between the ink
at the end and the wanted shape, compared at a scale that shrinks from 25 cells to 0.6 cells.
"""
import sys

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N, NX = 256, 512          # cells: height 1, width 2
STEPS, STIRS = 60, 12     # time steps, and how many of them begin with a stirring
DT = 1 / STEPS
VISCOSITY = 3e-4
AREA = 0.122              # the fluid keeps the area of the ink, so all shapes have the same
ITERATIONS = 3000


def glyph(name, size=1024):
    fig = plt.figure(figsize=(4, 4), dpi=size / 4, facecolor="k")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-1, 1), ylim=(-1, 1))
    ax.axis("off")
    symbols = dict(partial=r"$\partial$", nabla=r"$\nabla$", infinity=r"$\infty$")
    t = np.linspace(0, 2 * np.pi, 3000)
    if name in symbols:
        ax.text(0, 0, symbols[name], color="w", fontsize=170, ha="center", va="center", math_fontfamily="cm")
    elif name == "butterfly":
        r = np.exp(np.sin(t)) - 2 * np.cos(4 * t)
        ax.fill(0.2 * r * np.cos(t), 0.2 * r * np.sin(t), "w")
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[::-1, :, 0] / 255.0
    plt.close(fig)
    return image


def target(name):
    """The shape on the grid, scaled and thickened until it has the area of the drop."""
    g = glyph(name)
    r, c = np.nonzero(g > 0.5)
    g = zoom(g, min(np.sqrt(AREA / (g > 0.5).mean()), 0.80 * 1024 / (np.ptp(r) + 1), 1.05 * 1024 / (np.ptp(c) + 1)), order=1)
    m = max(g.shape[0], 1400)
    big, o = np.zeros((m, m)), (m - g.shape[0]) // 2
    big[o:o + g.shape[0], o:o + g.shape[1]] = g
    r, c = np.nonzero(big > 0.5)
    big = np.roll(big, (m // 2 - (r.min() + r.max()) // 2, m // 2 - (c.min() + c.max()) // 2), (0, 1)) > 0.5
    distance = (distance_transform_edt(big) - distance_transform_edt(~big))[m // 2 - 512:m // 2 + 512, m // 2 - 512:m // 2 + 512]
    low, high = -60.0, 60.0
    for _ in range(40):
        offset = (low + high) / 2
        low, high = (offset, high) if (distance > -offset).mean() < AREA else (low, offset)
    fine = np.clip(distance + offset + 0.5, 0, 1)
    shape = gaussian_filter(fine.reshape(N, 4, N, 4).mean((1, 3)), 0.8)
    return jnp.asarray(np.pad(shape, ((0, 0), (N // 2, N // 2))), jnp.float32), np.sqrt(shape.mean() / np.pi)


Y, X = jnp.meshgrid((jnp.arange(N) + 0.5) / N, (jnp.arange(NX) + 0.5) / N, indexing="ij")
KY, KX = jnp.meshgrid(jnp.fft.fftfreq(N, 1 / N) * 2 * jnp.pi, jnp.fft.rfftfreq(NX, 1 / N) * 2 * jnp.pi, indexing="ij")
K2 = (KX**2 + KY**2).at[0, 0].set(1.0)
fft = jnp.fft.rfft2


def ifft(a):
    return jnp.fft.irfft2(a, s=(N, NX))


def sample(field, x, y):
    return jax.scipy.ndimage.map_coordinates(field, [y * N - 0.5, x * N - 0.5], 1, mode="wrap")


# Smooth stirrings: the unknowns are multiplied by a filter that favours large scales.
SMOOTH = 1 / (K2 + 100.0) ** 1.6
SMOOTH = SMOOTH * jnp.sqrt(jnp.mean(K2 / (K2 + 100.0) ** 2.2) / jnp.mean(K2 * SMOOTH**2))


def simulate(stirs, drop):
    """Ink at the end, and the stream function at every step."""
    stirs = jax.vmap(lambda a: fft(a) * SMOOTH)(stirs)
    every = STEPS // STIRS

    @jax.checkpoint
    def step(state, n):
        flow, ink = state
        flow = flow + (n % every == 0) * stirs[n // every]
        u, v = ifft(1j * KY * flow), ifft(-1j * KX * flow)
        xm, ym = X - 0.5 * DT * u, Y - 0.5 * DT * v                             # where the fluid came from
        xb, yb = X - DT * sample(u, xm, ym), Y - DT * sample(v, xm, ym)
        ink = sample(ink, xb, yb)
        u, v = fft(sample(u, xb, yb)), fft(sample(v, xb, yb))
        new = (-1j * KY * u + 1j * KX * v) / K2 * jnp.exp(-VISCOSITY * K2 * DT)  # incompressible, viscous
        return (new.at[0, 0].set(0), ink), ifft(flow)

    (_, ink), flows = jax.lax.scan(step, (fft(0 * X), drop), jnp.arange(STEPS))
    return ink, flows


def loss(stirs, drop, shape, scale):
    s2 = K2 * (scale / N) ** 2
    difference = fft(simulate(stirs, drop)[0] - shape) * jnp.exp(-s2 / 2) / jnp.sqrt(s2 + 0.05)
    return jnp.mean(ifft(difference) ** 2)


def solve(name):
    shape, radius = target(name)
    drop = jax.nn.sigmoid((radius - jnp.hypot(X - 1, Y - 0.5)) * N / 1.2)

    @jax.jit
    def update(w, m, v, n):       # Adam
        f = n / ITERATIONS
        g = jax.grad(loss)(w, drop, shape, 25 * (0.6 / 25) ** jnp.minimum(f / 0.7, 1))
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2
        rate = 0.12 * (1 - f) + 0.003
        return w - rate * (m / (1 - 0.9 ** (n + 1))) / (jnp.sqrt(v / (1 - 0.99 ** (n + 1))) + 1e-12), m, v

    w = m = v = jnp.zeros((STIRS, N, NX))
    for n in range(ITERATIONS):
        w, m, v = update(w, m, v, float(n))
    ink, flows = jax.jit(simulate)(w, drop)
    mismatch = float(jnp.mean((ink - shape) ** 2) / jnp.mean((drop - shape) ** 2))
    return np.asarray(flows, np.float32), radius, mismatch


if __name__ == "__main__":
    name, out = sys.argv[1:3]
    flows, radius, mismatch = solve(name)
    print(name, "mismatch relative to the unstirred drop:", mismatch)
    np.savez(f"{out}/ink_{name}.npz", flow=flows, R=radius, mismatch=mismatch)
