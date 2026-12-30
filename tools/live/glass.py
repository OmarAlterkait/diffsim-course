"""Shape a glass plate so that the light passing through it draws a picture.

    python tools/live/glass.py knot OUT_DIR       # about 1 minute on a GPU

Parallel light enters the flat face of a plate of width 1, is refracted at the shaped face (index 1.5) and
falls on a screen at distance 2.5. The unknowns are the heights of the shaped face. The loss compares the
light on the screen with the wanted picture, at a scale that shrinks from 40 pixels to 0.6 pixels, and adds
penalties for light that misses the screen, for steep slopes and for deep relief.
"""
import sys

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 512                    # pixels of the screen
M = 1024                   # rays, along each side
CELLS = 256                # heights, along each side of the plate
PAD = CELLS // 4           # the surface is computed on a larger square, so that its edges are free
FULL = CELLS + 2 * PAD
DISTANCE, INDEX = 2.5, 1.5
MAX_SLOPE, MAX_RELIEF = 0.1405, 0.035
ITERATIONS = 4000


def picture(name):
    fig = plt.figure(figsize=(4, 4), dpi=N / 4, facecolor="k")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-1, 1), ylim=(-1, 1))
    ax.axis("off")
    if name == "knot":
        t = np.linspace(0, 2 * np.pi, 6000)
        for k in np.linspace(0.16, 0.34, 4):
            r = 1.25 * (0.48 + k * np.cos(7 * t))
            ax.plot(r * np.cos(3 * t), r * np.sin(3 * t), "w", lw=1.5)
    elif name == "lorenz":
        def velocity(p):
            return np.array([10 * (p[1] - p[0]), p[0] * (28 - p[2]) - p[1], p[0] * p[1] - 8 / 3 * p[2]])
        p, path = np.array([1.0, 1.0, 20.0]), []
        for _ in range(16000):
            p = p + 0.002 * velocity(p + 0.001 * velocity(p))
            path.append(p)
        path = np.array(path)[2000:]
        ax.plot(path[:, 0] / 21, (path[:, 2] - 25) / 27, "w", lw=1.1)
    elif name == "butterfly":
        t = np.linspace(0, 12 * np.pi, 12000)
        r = np.exp(np.sin(t)) - 2 * np.cos(4 * t) + np.sin((2 * t - np.pi) / 24) ** 5
        x, y = r * np.cos(t), r * np.sin(t)
        y = y - (y.max() + y.min()) / 2
        k = 0.84 / max(abs(x).max(), abs(y).max())
        ax.plot(k * x, k * y, "w", lw=1.4)
    elif name == "waves":
        x = np.linspace(-0.84, 0.84, 800)
        for k in range(-9, 10):
            ax.plot(x, k * 0.085 + 0.16 * np.exp(-6 * x**2) * np.cos(9 * x + k * 0.35), "w", lw=1.4)
    fig.canvas.draw()
    image = gaussian_filter(np.asarray(fig.canvas.buffer_rgba())[::-1, :, 0] / 255.0, 0.9)
    plt.close(fig)
    image = image / image.max() + 0.02            # a little light everywhere
    return jnp.asarray(image / image.mean(), jnp.float32)


def wavenumbers(n):
    return jnp.fft.fftfreq(n, 1 / n)[:, None] * 2 * jnp.pi, jnp.fft.rfftfreq(n, 1 / n)[None] * 2 * jnp.pi


QY, QX = wavenumbers(FULL)
Q2 = (QX**2 + QY**2) * (CELLS / FULL) ** 2
KY, KX = wavenumbers(N)
K2 = KX**2 + KY**2
GRID = (jnp.arange(M) + 0.5) / M
Y, X = jnp.meshgrid(GRID, GRID, indexing="ij")


def surface(w):
    """Heights of the plate, with two extra cells on each side."""
    h = jnp.fft.irfft2(jnp.fft.rfft2(w) / (Q2 + 30.0) ** 0.9, s=(FULL, FULL))
    return h[PAD - 2:PAD + CELLS + 2, PAD - 2:PAD + CELLS + 2]


def spline(t):
    value = (1 - t) ** 3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6
    slope = -(1 - t) ** 2 / 2, (3 * t**2 - 4 * t) / 2, (-3 * t**2 + 2 * t + 1) / 2, t**2 / 2
    return value, slope


def slopes(h):
    """Slopes of the cubic spline surface at every ray."""
    u, v = X * CELLS + 1.5, Y * CELLS + 1.5
    i, j = jnp.floor(u).astype(int), jnp.floor(v).astype(int)
    (bx, dx), (by, dy) = spline(u - i), spline(v - j)
    sx = sy = 0.0
    for a in range(4):
        for b in range(4):
            c = h[jnp.clip(j + b - 1, 0, CELLS + 3), jnp.clip(i + a - 1, 0, CELLS + 3)]
            sx, sy = sx + c * dx[a] * by[b], sy + c * bx[a] * dy[b]
    return sx * CELLS, sy * CELLS


def land(sx, sy):
    """Where the refracted rays meet the screen (Snell's law)."""
    c = 1 / jnp.sqrt(1 + sx**2 + sy**2)
    bend = jnp.sqrt(jnp.maximum(1 - INDEX**2 * (1 - c**2), 1e-3)) - INDEX * c
    along = INDEX + bend * c
    return X + DISTANCE * bend * c * sx / along, Y + DISTANCE * bend * c * sy / along


def screen(x, y):
    """Light on the screen; each ray is shared between the four nearest pixels."""
    u, v = x * N - 0.5, y * N - 0.5
    i, j = jnp.floor(u), jnp.floor(v)
    a, b = u - i, v - j
    i, j = i.astype(int), j.astype(int)
    light = jnp.zeros((N, N))
    for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
        inside = (i + di >= 0) & (i + di < N) & (j + dj >= 0) & (j + dj < N)
        light = light.at[jnp.clip(j + dj, 0, N - 1), jnp.clip(i + di, 0, N - 1)].add(jnp.where(inside, w, 0.0))
    return light * (N / M) ** 2


def loss(w, wanted, scale):
    h = surface(w)
    sx, sy = slopes(h)
    x, y = land(sx, sy)
    s2 = K2 * (scale / N) ** 2
    difference = jnp.fft.rfft2(screen(x, y) - wanted) * jnp.exp(-s2 / 2) / jnp.sqrt(s2 + 0.02)
    missed = jnp.maximum(jnp.abs(x - 0.5) - 0.5, 0) ** 2 + jnp.maximum(jnp.abs(y - 0.5) - 0.5, 0) ** 2
    steep = jnp.maximum(jnp.sqrt(sx**2 + sy**2 + 1e-12) - 0.98 * MAX_SLOPE, 0) ** 2
    deep = jnp.maximum(jnp.abs(h - jnp.mean(h)) - 0.49 * MAX_RELIEF, 0) ** 2
    return (jnp.mean(jnp.fft.irfft2(difference, s=(N, N)) ** 2)
            + 200 * jnp.mean(missed) + 3e4 * jnp.mean(steep) + 3e6 * jnp.mean(deep))


def solve(name):
    wanted = picture(name)

    @jax.jit
    def update(w, m, v, n):       # Adam
        f = n / ITERATIONS
        g = jax.grad(loss)(w, wanted, 40 * (0.6 / 40) ** jnp.minimum(f / 0.75, 1))
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2
        rate = 0.02 / DISTANCE * jnp.minimum(1, (n + 5) / 60) * ((1 - f) ** 0.7 + 0.02)
        return w - rate * (m / (1 - 0.9 ** (n + 1))) / (jnp.sqrt(v / (1 - 0.99 ** (n + 1))) + 1e-12), m, v

    w = m = v = jnp.zeros((FULL, FULL))
    for n in range(ITERATIONS):
        w, m, v = update(w, m, v, float(n))
    h = surface(w)
    sx, sy = slopes(h)
    error = jnp.sqrt(jnp.mean((screen(*land(sx, sy)) - wanted) ** 2)) / jnp.std(wanted)
    return np.asarray(h, np.float32), float(error), float(jnp.sqrt(sx**2 + sy**2).max()), float(jnp.ptp(h))


if __name__ == "__main__":
    name, out = sys.argv[1:3]
    h, error, slope, relief = solve(name)
    print(name, "error", error, "steepest slope", slope, "relief", relief)
    np.savez(f"{out}/glass_{name}.npz", h=h, D=DISTANCE, error=error, slope=slope, relief=relief)
