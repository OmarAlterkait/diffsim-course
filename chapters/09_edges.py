# title: Moving edges
# number: 9
# summary: Count what the edge sweeps over
# time: 45 minutes
# needs: chapters 5 to 7
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# Sometimes the parameter **moves a border**: the size of a lens, the position of a wall, the shape of a wing. Then things near the border change from outside to inside.
#
# Automatic differentiation doesn't see this. It looks at what happens to each point, and no point changes a little; a few of them suddenly change sides. In this chapter you will see what is missing, and two ways to get it back.

# %% setup

# %% [markdown]
# ## The method
#
# Many results are an integral, a sum over a region: all light in an opening, all force on a wing, all particles in a box. If the parameter $\theta$ changes, two things can happen: the **values** inside change, and the **edge** of the region moves. The full derivative has a part for each:
#
# $$
# \frac{d}{d\theta} \int_{\text{inside}} f \;=\; \underbrace{\int_{\text{inside}} \frac{\partial f}{\partial \theta}}_{\text{the values change}} \;+\; \underbrace{\int_{\text{edge}} f \times v}_{\text{the edge moves}}
# $$
#
# Here $v$ is the speed of the edge, counted outwards: how far it moves if $\theta$ changes by one unit. In one dimension this is the *Leibniz rule*, in general the *Reynolds transport theorem*.
#
# Autodiff looks at fixed points and asks how their values change. So it finds the first part and **misses the second**. There are two general ways to get it back:
#
# 1. **Add the edge.** Put points on the edge and compute the second integral directly.
# 2. **Move the points.** Describe the region by a fixed one, and a map that stretches it: $x = g(\theta, z)$. Then the edge of the $z$-region doesn't move, and everything is in the values:
#
# $$
# \int_{\text{inside}} f(x)\,dx = \int_{\text{fixed}} f\big(g(\theta, z)\big)\,\left|\frac{\partial g}{\partial z}\right| dz.
# $$
#
# The last factor says how much the map stretches the area. Without it, the result is wrong.
#
# The second part is zero if nothing moves, or if $f$ is zero at the edge.
#
# ## Example: light through a round opening
#
# Light falls on a wall with a round hole of radius $r$. The light is brightest a little to the right of the centre. How much gets through, and how does that change if we open the hole wider?
#
# We throw random points on the wall and add up the brightness of those that land in the hole.

# %%
def brightness(x):
    return jnp.exp(-jnp.sum((x - jnp.array([0.5, 0.0])) ** 2, -1))


def light(radius, key, n=100_000):
    x = jax.random.uniform(key, (n, 2), minval=-2, maxval=2)     # a wall of area 16
    inside = jnp.sum(x ** 2, -1) < radius ** 2
    return 16 * jnp.mean(jnp.where(inside, brightness(x), 0.0))


def exact(radius):
    """The same on a fine, regular grid of circles."""
    a = jnp.linspace(0, 2 * jnp.pi, 400, endpoint=False)
    s = (jnp.arange(400) + 0.5) / 400
    x = radius * s[:, None, None] * jnp.stack([jnp.cos(a), jnp.sin(a)], -1)
    return 2 * jnp.pi * radius ** 2 * jnp.mean(s[:, None] * brightness(x))


radius, key = 1.0, jax.random.key(0)
print("light:    simulated %.3f   exact %.3f" % (light(radius, key), exact(radius)))
print("gradient: JAX       %.3f   exact %.3f" % (jax.grad(light)(radius, key), jax.grad(exact)(radius)))

# %% [markdown]
# The question "is the point inside?" is a hard decision, so the gradient is zero. We could blur the edge as in chapter 7. But here we can do better, because we know exactly **where** the change happens.
#
# ## What the edge sweeps over
#
# Open the hole by a tiny amount $dr$. The points in the middle don't care. What is new is a thin ring along the edge:

# %% figure
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
grid = jnp.linspace(-1.7, 1.7, 200)
wall = brightness(jnp.stack(jnp.meshgrid(grid, grid), -1))
angle = np.linspace(0, 2 * np.pi, 200)
for ax in axes:
    ax.imshow(wall, extent=(-1.7, 1.7, -1.7, 1.7), origin="lower", cmap="Blues", vmax=1.3)
    ax.plot(np.cos(angle), np.sin(angle), color=INK, lw=1.4)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].fill(np.r_[1.18 * np.cos(angle), np.cos(angle[::-1])], np.r_[1.18 * np.sin(angle), np.sin(angle[::-1])], color=ORANGE, alpha=0.6, lw=0)
axes[0].set_title("a wider hole adds a ring")
points = jax.random.uniform(jax.random.key(2), (14, 2), minval=-0.7, maxval=0.7)
axes[1].quiver(*points.T, *points.T, color=ORANGE, angles="xy", scale_units="xy", scale=2.2, width=0.008)
axes[1].plot(*points.T, "o", color=ORANGE, ms=4)
axes[1].set_title("or: all points move outwards")
plt.show()

# %% [markdown]
# The light in the ring is its length times its width times the brightness **at the edge**. Divide by $dr$, and we have the gradient:
#
# $$
# \frac{dL}{dr} = \underbrace{2\pi r}_{\text{length of the edge}} \times \; \text{average brightness on the edge}
# $$
#
# ::: exercise Exercise 1: the edge
# Put random points **on the circle** and compute this formula.
# :::

# %% exercise
def edge_gradient(radius, key, n=100_000):
    a = jax.random.uniform(key, (n,), maxval=2 * jnp.pi)
    on_edge = radius * jnp.stack([jnp.cos(a), jnp.sin(a)], -1)
    # GAP
    #~ return ...
    # SOLUTION
    return 2 * jnp.pi * radius * jnp.mean(brightness(on_edge))
    # END

# %% check
check("the gradient", edge_gradient(1.0, key), jax.grad(exact)(1.0), tol=0.02)
check("for another radius", edge_gradient(0.3, key), jax.grad(exact)(0.3), tol=0.02)

# %% hint
# `brightness(on_edge)` gives the brightness at each of the points. Take the mean, and multiply by the length of the circle.

# %% [markdown]
# ## The dangerous case
#
# In our example, the brightness doesn't depend on the radius. So the first part of the general formula is zero, the second is everything, and the mistake is easy to see.
#
# It is worse if there are **both** parts. Then autodiff gives a number that isn't zero and looks fine, but a part of it is missing.
#
# ## Move the points with the edge
#
# The second way avoids the edge altogether. If all points move outwards together with it, no point ever changes sides.
#
# Take points $z$ in a hole of radius 1, and stretch them: $x = r z$. They always stay inside. The map stretches every area by $r^2$:
#
# $$
# L = \pi r^2 \times \text{average brightness of the points } r z
# $$
#
# ::: exercise Exercise 2: stretch the points
# Compute the light in this way.
# :::

# %% exercise
def light_by_stretching(radius, key, n=100_000):
    key1, key2 = jax.random.split(key)
    a = jax.random.uniform(key1, (n,), maxval=2 * jnp.pi)
    s = jnp.sqrt(jax.random.uniform(key2, (n,)))
    z = s[:, None] * jnp.stack([jnp.cos(a), jnp.sin(a)], -1)     # inside radius 1
    # GAP
    #~ x = ...
    #~ return ...
    # SOLUTION
    x = radius * z
    return jnp.pi * radius ** 2 * jnp.mean(brightness(x))
    # END

# %% check
check("the light", light_by_stretching(1.0, key), exact(1.0), tol=0.02)
check("its gradient", jax.grad(light_by_stretching)(1.0, key), jax.grad(exact)(1.0), tol=0.02)

# %% hint
# First stretch `z` by the radius. Then it is the area times the average brightness.

# %% [markdown]
# Now plain `jax.grad` is right. The question "inside or outside?" has disappeared from the code.
#
# ## Compare the noise

# %%
def spread(gradient, repeats=200, n=1000):
    keys = jax.random.split(jax.random.key(1), repeats)
    g = jax.vmap(lambda k: gradient(radius, k, n))(keys)
    return g.mean(), g.std()


def blurred(radius, key, n):
    """Chapter 7: a soft edge."""
    x = jax.random.uniform(key, (n, 2), minval=-2, maxval=2)
    distance = jnp.sqrt(jnp.sum(x ** 2, -1))
    return 16 * jnp.mean(jax.nn.sigmoid((radius - distance) / 0.1) * brightness(x))


print("exact       %.3f" % jax.grad(exact)(radius))
for name, method in (("edge", edge_gradient), ("stretching", jax.grad(light_by_stretching)), ("blurring", jax.grad(blurred))):
    print(f"{name:11} %.3f   spread %.3f" % spread(method))

# %% [markdown]
# The first two find the answer, with little noise, since they use every point. Blurring is the easiest to add to existing code. But it is slightly off, which is its bias, and it has the most noise, because only the few points close to the edge contribute.
#
# ## Which one should I use?
#
# | | Good | Difficult |
# |---|---|---|
# | **Points on the edge** | little noise; the simulation stays as it is | you must be able to find the edge and its speed |
# | **Move the points** | plain autodiff works | you need a map that follows the edge |
# | **Blur the edge** | always possible | bias and noise; choose a temperature |
#
# ## Go deeper

# %% deeper Any shape
# For a general shape, describe the inside by a function $g(x, \theta)$ that is positive inside, zero on the edge and negative outside. A good choice is the distance to the edge. Then the edge moves outwards with the speed
#
# $$
# \text{speed} = \frac{\partial g / \partial \theta}{|\nabla_x g|},
# $$
#
# and JAX can compute both derivatives. For the circle, $g = r - |x|$ and the speed is 1.

# %% deeper Edges that you can't see
# When one object hides another, its outline is an edge too, and the outline depends on where you look from. This is the central problem of *differentiable rendering*. The solutions are the ones of this chapter: sample points on the outline, or move the rays so that they follow it. Finding the outline is the hard part.

# %% deeper Grazing
# When a path just touches an edge, a tiny change of the parameter can move the point of contact by a lot. The gradient of such a run is huge. If this happens often enough, the average has an **infinite variance**: more runs don't make it more precise. You notice it when a few runs dominate the sum, and when the error bar doesn't shrink as it should. Then change the method, not the number of runs.
