import time

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
plt.rcParams.update({
    "figure.dpi": 130, "figure.figsize": (7.2, 3.1), "figure.constrained_layout.use": True,
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 10, "lines.linewidth": 2, "legend.frameon": False,
})


def check(name, value, expected, tol=1e-3):
    """Compare your result with the expected one."""
    if value is None or value is ...:
        raise AssertionError(f"{name}: not filled in yet")
    if not np.allclose(value, expected, atol=tol, rtol=tol):
        raise AssertionError(f"{name}: expected {np.asarray(expected)}, got {np.asarray(value)}")
    print(f"✓ {name}")
