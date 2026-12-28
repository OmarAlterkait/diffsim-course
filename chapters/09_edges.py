# title: Moving boundaries
# number: 9
# summary: Boundary terms and changes of variables for parameter-dependent domains
# time: 45 minutes
# needs: chapters 5 to 7
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# In a design problem we may want to know how much light passes through a hole if we make it a little larger. The result is an integral over a region, and the boundary of the region depends on the parameter. When the boundary moves, some points change from outside to inside. Differentiating the integrand at fixed points misses this contribution, which is the third term of the general formula in chapter 2.
#
# The relaxation of chapter 7 would apply here, at the cost of a bias. We can do better, because we usually know where the boundary is and how it moves. This chapter derives the missing term and presents two unbiased ways to compute it.

# %% setup

# %% [markdown]
# ## Differentiating an integral over a moving region
#
# Let $\Omega(\theta)$ be the region of integration and $\partial\Omega$ its boundary. If $\theta$ increases by $d\theta$, a point of the boundary moves by some small vector. Only the component along the outward normal changes the region, since a displacement along the boundary maps the boundary onto itself. The **normal velocity** $v_n$ is this component per unit of $\theta$, positive where the region grows. A boundary element of size $dS$ then sweeps over the volume $v_n\,dS\,d\theta$, which contributes $f\,v_n\,dS\,d\theta$ to the integral. Together with the change of the integrand inside, we obtain
#
# $$
# \frac{d}{d\theta} \int_{\Omega(\theta)} f_\theta(x)\,dx = \int_{\Omega(\theta)} \frac{\partial f_\theta}{\partial \theta}\,dx + \int_{\partial\Omega(\theta)} f_\theta\,v_n\,dS.
# $$
#
# In one dimension this is the *Leibniz rule*, and in general it is known as the *Reynolds transport theorem*; Flanders (1973) gives an accessible derivation. The second integral is the **boundary term**. It vanishes if the boundary does not move or if $f_\theta$ is zero there.
#
# A Monte Carlo estimate draws points at fixed positions and tests which of them lie inside. Automatic differentiation of this program returns only the first integral. If $f_\theta$ depends on $\theta$ as well, the result is a plausible number from which a part is missing, and this is harder to notice than a gradient of zero.
#
# One way to obtain the complete derivative is to compute the boundary term separately, by sampling points on the boundary. The other is a **change of variables** that makes the region independent of $\theta$. We write $x = g(\theta, z)$, where $z$ runs over a fixed region $\Omega_0$ and $g(\theta, \cdot)$ maps $\Omega_0$ one-to-one onto $\Omega(\theta)$:
#
# $$
# \int_{\Omega(\theta)} f_\theta(x)\,dx = \int_{\Omega_0} f_\theta\big(g(\theta, z)\big)\,\left|\det\frac{\partial g}{\partial z}\right| dz.
# $$
#
# The Jacobian determinant is the factor by which the map changes volumes. No boundary moves on the right-hand side, so automatic differentiation is correct if $f_\theta$ is continuous inside the region. This is the idea of reparameterisation from chapter 5, applied to the points of a region.
#
# ## Example: light through a circular aperture
#
# A beam of light falls on a screen with a circular hole of radius $r$. We measure lengths in units of the beam width. The beam is centred at $x_0 = (0.5, 0)$, slightly to the right of the centre of the hole, and its intensity is $I(x) = e^{-|x - x_0|^2}$. The transmitted power and its derivative follow from the general formula, with $v_n = 1$ and an intensity that does not depend on $r$:
#
# $$
# P(r) = \int_{|x| < r} I(x)\,dx, \qquad \frac{dP}{dr} = \int_{|x| = r} I(x)\,dS.
# $$
#
# The code estimates $P$ with random points on a square screen of area 16. A sum over a fine polar grid serves as the exact value.

# %%
def intensity(x):
    return jnp.exp(-jnp.sum((x - jnp.array([0.5, 0.0])) ** 2, -1))


def power(radius, key, n=100_000):
    x = jax.random.uniform(key, (n, 2), minval=-2, maxval=2)     # a screen of area 16
    inside = jnp.sum(x ** 2, -1) < radius ** 2
    return 16 * jnp.mean(jnp.where(inside, intensity(x), 0.0))


def exact(radius):
    """The same integral on a fine polar grid."""
    a = jnp.linspace(0, 2 * jnp.pi, 400, endpoint=False)
    s = (jnp.arange(400) + 0.5) / 400
    x = radius * s[:, None, None] * jnp.stack([jnp.cos(a), jnp.sin(a)], -1)
    return 2 * jnp.pi * radius ** 2 * jnp.mean(s[:, None] * intensity(x))


radius, key = 1.0, jax.random.key(0)
print("power:    simulated %.3f   exact %.3f" % (power(radius, key), exact(radius)))
print("gradient: JAX       %.3f   exact %.3f" % (jax.grad(power)(radius, key), jax.grad(exact)(radius)))

# %% [markdown]
# The power is correct, but the gradient is zero. Here the boundary term is the entire derivative.
#
# Figure 9.1 illustrates the two ways to recover it. In the left panel, a slightly larger hole adds a ring of width $dr$, while points in the interior are unaffected. In the right panel, all points move outwards with the boundary, and none of them crosses it.

# %% figure Two ways to account for a larger aperture, drawn over the intensity of the beam (blue). The dashed circle is the new edge. Left: the hole gains a thin ring, whose contribution is the boundary term. Right: the points move with the edge, so every point that was inside the old edge is inside the new one.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
grid = jnp.linspace(-1.7, 1.7, 200)
beam = intensity(jnp.stack(jnp.meshgrid(grid, grid), -1))
angle = np.linspace(0, 2 * np.pi, 200)
growth = 1.3
for ax in axes:
    ax.imshow(beam, extent=(-1.7, 1.7, -1.7, 1.7), origin="lower", cmap="Blues", vmax=1.3)
    ax.plot(np.cos(angle), np.sin(angle), color=INK, lw=1.4)
    ax.plot(growth * np.cos(angle), growth * np.sin(angle), color=INK, lw=1.2, ls="--")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].fill(np.r_[growth * np.cos(angle), np.cos(angle[::-1])], np.r_[growth * np.sin(angle), np.sin(angle[::-1])], color=ORANGE, alpha=0.6, lw=0)
axes[0].set_title("boundary term")
turn = np.arange(16) * np.pi * (3 - 5 ** 0.5)                      # points that fill the disc evenly
points = np.sqrt((np.arange(16) + 0.5) / 16) * np.stack([np.cos(turn), np.sin(turn)])
axes[1].quiver(*points, *((growth - 1) * points), color=ORANGE, angles="xy", scale_units="xy", scale=1, width=0.009)
axes[1].plot(*points, "o", color=ORANGE, ms=4)
axes[1].set_title("change of variables")
plt.show()

# %% [markdown]
# ## Sampling the boundary
#
# The integral over the circle is its length times the mean intensity on it,
#
# $$
# \frac{dP}{dr} = 2\pi r\;\mathbb{E}\big[I(x)\big], \qquad x \text{ uniform on the circle } |x| = r.
# $$
#
# ::: exercise Exercise 1: The boundary term
# Complete the function so that it estimates $dP/dr$ for a given `radius`. The array `on_boundary` contains `n` random points on the circle, and `intensity(x)` returns the intensity at each point `x`.
# :::

# %% exercise
def boundary_gradient(radius, key, n=100_000):
    a = jax.random.uniform(key, (n,), maxval=2 * jnp.pi)
    on_boundary = radius * jnp.stack([jnp.cos(a), jnp.sin(a)], -1)
    # GAP
    #~ return ...
    # SOLUTION
    return 2 * jnp.pi * radius * jnp.mean(intensity(on_boundary))
    # END

# %% check
check("the gradient for radius 1", boundary_gradient(1.0, key), jax.grad(exact)(1.0), tol=0.02)
check("the gradient for radius 0.3", boundary_gradient(0.3, key), jax.grad(exact)(0.3), tol=0.02)

# %% hint
# Estimate the expectation by the mean over the points `on_boundary`, and multiply it by the length of the circle.

# %% [markdown]
# ## Changing variables
#
# For the second method we take the unit disc as the fixed region and the map $x = r z$. It scales both coordinates by $r$, so the Jacobian determinant is $r^2$. With points $z$ that are uniform in the unit disc, whose area is $\pi$,
#
# $$
# P(r) = \pi r^2\;\mathbb{E}\big[I(r z)\big].
# $$
#
# ::: exercise Exercise 2: The power after a change of variables
# Complete the function so that it estimates $P$ for a given `radius`. The array `z` contains `n` random points in the unit disc. The derivative of the function is then computed with `jax.grad`.
# :::

# %% exercise
def power_by_mapping(radius, key, n=100_000):
    key1, key2 = jax.random.split(key)
    a = jax.random.uniform(key1, (n,), maxval=2 * jnp.pi)
    s = jnp.sqrt(jax.random.uniform(key2, (n,)))
    z = s[:, None] * jnp.stack([jnp.cos(a), jnp.sin(a)], -1)  # uniform in the unit disc
    # GAP
    #~ x = ...
    #~ return ...
    # SOLUTION
    x = radius * z
    return jnp.pi * radius ** 2 * jnp.mean(intensity(x))
    # END

# %% check
check("the power", power_by_mapping(1.0, key), exact(1.0), tol=0.02)
check("its gradient", jax.grad(power_by_mapping)(1.0, key), jax.grad(exact)(1.0), tol=0.02)

# %% hint
# Compute the points $x$ first. The result is the mean intensity at these points, multiplied by the area of the hole.

# %% [markdown]
# The gradient is now correct without any treatment of the boundary, since the test whether a point lies inside no longer occurs in the code.
#
# ## Comparison of the estimators
#
# We compare both methods with a relaxation as in chapter 7, which replaces the boundary by a sigmoid of width 0.1. Each estimate uses 1,000 points, and we compute the mean and the standard deviation over 200 repetitions.

# %%
def statistics(gradient, repeats=200, n=1000):
    keys = jax.random.split(jax.random.key(1), repeats)
    g = jax.vmap(lambda k: gradient(radius, k, n))(keys)
    return g.mean(), g.std()


def relaxed_power(radius, key, n):
    """Relaxation of the boundary, as in chapter 7."""
    x = jax.random.uniform(key, (n, 2), minval=-2, maxval=2)
    distance = jnp.sqrt(jnp.sum(x ** 2, -1))
    return 16 * jnp.mean(jax.nn.sigmoid((radius - distance) / 0.1) * intensity(x))


print("exact                %.3f" % jax.grad(exact)(radius))
for name, method in (("boundary term", boundary_gradient), ("change of variables", jax.grad(power_by_mapping)), ("relaxation", jax.grad(relaxed_power))):
    print(f"{name:20} %.3f   standard deviation %.3f" % statistics(method))

# %% [markdown]
# Boundary sampling and the change of variables agree with the exact derivative and have similar standard deviations, 0.053 and 0.059, because every point contributes to the estimate. The relaxation has a standard deviation of 0.162, since only points close to the boundary contribute, and its mean of 2.188 differs from the exact 2.279 by its bias.
#
# Which method is convenient depends on the geometry. Sampling the boundary leaves the simulation as it is, but we must be able to generate points on the boundary and to compute $v_n$. The change of variables requires a differentiable map that follows the boundary, and automatic differentiation does the rest. If neither is available, the relaxation can still be used, with a width chosen as described in chapter 7.
#
# ## Further topics

# %% deeper Boundaries of arbitrary shape
# A region can be described by a *level-set function* $\phi(x, \theta)$ that is positive inside, zero on the boundary and negative outside. A point that stays on the boundary while $\theta$ changes satisfies $\phi(x(\theta), \theta) = 0$. Differentiating this equation, and using that the outward normal is $-\nabla_x\phi / |\nabla_x\phi|$, we find
#
# $$
# v_n = \frac{\partial \phi / \partial \theta}{|\nabla_x \phi|}.
# $$
#
# JAX can compute both derivatives. For the circular hole, $\phi = r - |x|$ gives $v_n = 1$.

# %% deeper Differentiable rendering
# When one object hides another, the image has a jump along the outline of the object in front, its *silhouette*. The silhouette depends on the position of the observer and of all objects, and finding it is the difficult part of *differentiable rendering*. The solutions correspond to the two methods of this chapter. Li et al. (2018) sample points on the edges, and Loubet et al. (2019) use a change of variables that follows them approximately. Bangaru et al. (2021) treat parametric discontinuities in general programs.

# %% deeper Grazing incidence and infinite variance
# When a path touches a boundary at a grazing angle, a small change of the parameter can move the point of contact by a large distance, and the contribution of this path to the gradient is very large. If such paths are frequent enough, the variance of the estimator is *infinite*. The estimate still converges to its expectation, but more slowly than $1/\sqrt{N}$, and the usual standard error is not a valid measure of its precision. A sign of this is that a few samples dominate the sum, and that the computed standard error does not decrease steadily with $N$. In that case a different estimator is needed.

# %% [markdown]
# ## References
#
# - H. Flanders (1973). *Differentiation Under the Integral Sign*. American Mathematical Monthly 80(6). [doi:10.2307/2319163](https://doi.org/10.2307/2319163)
# - T.-M. Li, M. Aittala, F. Durand, J. Lehtinen (2018). *Differentiable Monte Carlo Ray Tracing through Edge Sampling*. ACM Transactions on Graphics 37(6). [doi:10.1145/3272127.3275109](https://doi.org/10.1145/3272127.3275109)
# - G. Loubet, N. Holzschuch, W. Jakob (2019). *Reparameterizing Discontinuous Integrands for Differentiable Rendering*. ACM Transactions on Graphics 38(6). [doi:10.1145/3355089.3356510](https://doi.org/10.1145/3355089.3356510)
# - S. P. Bangaru et al. (2021). *Systematically Differentiating Parametric Discontinuities*. ACM Transactions on Graphics 40(4). [doi:10.1145/3450626.3459775](https://doi.org/10.1145/3450626.3459775)
