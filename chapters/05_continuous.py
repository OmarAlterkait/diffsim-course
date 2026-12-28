# title: Continuous randomness
# number: 5
# summary: Move the sample
# time: 30 minutes
# needs: chapters 3 and 4
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# Noise in a sensor, the path of a molecule, tomorrow's temperature: many simulations draw random numbers. Often the parameter we care about is part of the random draw, for example the **width** of the noise.
#
# How can we differentiate through something random? The trick is to separate two things that are usually mixed: the randomness itself, and what the parameter does with it.

# %% setup

# %% [markdown]
# ## The method
#
# We want the average of some result $f(x)$, where $x$ is random, and its distribution depends on a parameter $\theta$:
#
# $$
# A(\theta) = \text{average of } f(x), \qquad x \sim p_\theta.
# $$
#
# The parameter hides inside the random draw, where a derivative can't reach it. So we rewrite the draw. We take a random number $z$ from a **fixed** distribution, and turn it into $x$ with an ordinary function $g$:
#
# $$
# x = g(\theta, z), \qquad z \sim \text{fixed}.
# $$
#
# This is called **reparameterisation**. Now the parameter is part of a formula, and the average is taken over something that doesn't depend on it. So the derivative can move inside, and the chain rule does the rest:
#
# $$
# \frac{dA}{d\theta} = \text{average of } \frac{df}{dx}\,\frac{\partial g}{\partial \theta}.
# $$
#
# In words: *each sample moves a little when the parameter changes; see what that does to the result, and average.*
#
# **How to find $g$.** Two ways cover most cases:
#
# - **Shift and stretch.** If $\theta$ is a mean $m$ and a width $s$: $x = m + s\,z$.
# - **Invert the cumulative distribution.** If $F_\theta(x)$ is the chance to get less than $x$, then $x = F_\theta^{-1}(u)$ with a uniform number $u$.
#
# In code, you write $g$, and `jax.grad` takes care of the derivatives.
#
# ## Example: a drop of ink
#
# A drop of ink spreads in water. Each ink particle takes many small random steps, drawn from a normal distribution with width $s$. How fast does the drop grow if the steps get wider?
#
# We measure the size of the drop by the average of $x^2$. After $n$ steps it is $n s^2$, so we know the gradient too: $2 n s$.
#
# A common way to draw from any distribution is a **table**: draw a uniform random number and look up where it falls in the cumulative distribution.

# %%
STEPS = 100


def draw_from_table(width, u):
    grid = jnp.linspace(-5, 5, 2001)
    cumulative = jax.scipy.stats.norm.cdf(grid / width)
    return grid[jnp.searchsorted(cumulative, u)]


def drop_size(width, key, draw, particles=20_000):
    u = jax.random.uniform(key, (STEPS, particles), minval=1e-6)
    return jnp.mean(draw(width, u).sum(0) ** 2)


width, key = 0.5, jax.random.key(0)
size, gradient = jax.value_and_grad(drop_size)(width, key, draw_from_table)
print("size:     %7.2f   exact %.2f" % (size, STEPS * width ** 2))
print("gradient: %7.2f   exact %.2f" % (gradient, 2 * STEPS * width))

# %% [markdown]
# The size is right, and the gradient is zero. The width only decides *which entry* of the table we pick, and that is a whole number. JAX sees a fixed list of positions with no connection to the width.
#
# ## Move the sample
#
# So we use the method from above, shift and stretch. Take a standard normal number $z$, which has nothing to do with the width, and stretch it:
#
# $$
# x = s\,z, \qquad z \sim \text{Normal}(0, 1)
# $$
#
# The distribution is the same as before; only the way we write it has changed.
#
# ::: exercise Exercise 1: stretch the noise
# Turn the uniform number `u` into a normal sample with the given width. The function `jax.scipy.stats.norm.ppf` turns a uniform number into a standard normal one.
# :::

# %% exercise
def draw_by_moving(width, u):
    z = jax.scipy.stats.norm.ppf(u)
    # GAP
    #~ return ...
    # SOLUTION
    return width * z
    # END

# %% check
check("the middle stays", draw_by_moving(0.5, 0.5), 0.0)
check("one width above", draw_by_moving(0.5, 0.8413447), 0.5)
check("twice as wide, twice as far", draw_by_moving(1.0, 0.9), 2 * draw_by_moving(0.5, 0.9))

# %% hint
# `z` has a width of 1. What do you do to a set of numbers to make it 0.5 wide?

# %%
size, gradient = jax.value_and_grad(drop_size)(width, key, draw_by_moving)
print("size:     %7.2f   exact %.2f" % (size, STEPS * width ** 2))
print("gradient: %7.2f   exact %.2f" % (gradient, 2 * STEPS * width))

# %% [markdown]
# In practice you would write `width * jax.random.normal(key, shape)` directly. We used `u` to compare both versions with the same random numbers.
#
# ## What it looks like
#
# With the randomness held fixed, each path is a smooth function of the width. Turn up the width, and the **same** path is stretched:

# %% figure
u = jax.random.uniform(jax.random.key(4), (STEPS, 3))
fig, axes = plt.subplots(1, 3, sharey=True)
for ax, w in zip(axes, (0.3, 0.5, 0.8)):
    paths = jnp.cumsum(draw_by_moving(w, u), 0)
    for path, color in zip(paths.T, (BLUE, ORANGE, AQUA)):
        ax.plot(path, color=color, lw=1.4)
    ax.set(title=f"width {w}", xlabel="step")
axes[0].set_ylabel("position")
plt.show()

# %% [markdown]
# The gradient asks how fast these curves move as the width changes, and averages that over all paths. This is why it is also called the **pathwise** gradient. It usually has little noise, so if you can use it, do.
#
# ## Any distribution
#
# Stretching and shifting works for the normal distribution. For others, we invert the cumulative distribution: set $F(x) = u$, and solve for $x$.
#
# As an example, suppose the time between two kicks isn't fixed but random, with $F(t) = 1 - e^{-r t}$. Here $r$ is the rate: how many kicks happen per second. This is the exponential distribution, and it describes all kinds of waiting: for a decay, a customer, a bus.
#
# ::: exercise Exercise 2: waiting times
# Solve $u = 1 - e^{-r t}$ for $t$, and write it as code.
# :::

# %% exercise
def waiting_time(rate, u):
    # GAP
    #~ return ...
    # SOLUTION
    return -jnp.log(1 - u) / rate
    # END

# %% check
u = jax.random.uniform(jax.random.key(1), (100_000,))
check("the average is 1 / rate", waiting_time(2.0, u).mean(), 0.5, tol=0.01)
mean_time = lambda rate: waiting_time(rate, u).mean()
check("and its gradient -1 / rate²", jax.grad(mean_time)(2.0), -0.25, tol=0.01)

# %% hint
# First bring the exponential to one side: $e^{-rt} = 1 - u$. Then take the logarithm.

# %% [markdown]
# ## When does it work?
#
# Two conditions have to be met:
#
# 1. **The sample can move.** It must be a continuous number. The *number* of kicks in one second is 0, 1, 2, ... and cannot move a little. That is chapter 6.
# 2. **What follows is smooth.** If the simulation then asks "is $x$ above 3?", the sample moves but the answer jumps, and the gradient is zero again. Chapters 6 and 7 are about that.
#
# | If your code does this | Write this instead |
# |---|---|
# | normal with mean $m$ and width $s$ | `m + s * normal(key)` |
# | uniform between $a$ and $b$ | `a + (b - a) * uniform(key)` |
# | exponential with rate $r$ | `exponential(key) / r` |
# | several correlated normals | `m + L @ normal(key, (n,))`, where `L @ L.T` is the covariance |
#
# ## Go deeper

# %% deeper Distributions without a simple inverse
# For some distributions, such as the gamma distribution, $F(x) = u$ has no solution as a formula. But we don't need one for the gradient. If we keep $F(x; \theta) = u$ fixed while $\theta$ changes, then
#
# $$
# \frac{dx}{d\theta} = -\frac{\partial F / \partial \theta}{\partial F / \partial x}.
# $$
#
# So any method may produce the sample, and this formula provides its slope. JAX does this for you in `jax.random.gamma`:
#
# ```python
# samples = lambda a: jax.random.gamma(key, a, (100_000,))
# jax.grad(lambda a: samples(a).mean())(2.0)      # close to 1
# ```

# %% deeper Rejection sampling
# Some programs draw a candidate, test it, and draw again if it fails. The test is a hard decision that depends on the parameter, so the gradient of the accepted sample alone is not the whole story. If you can, use one of the formulas above. If not, you also need the score function of chapter 6.

# %% deeper A small slope of the noise itself
# Compare the noise of the pathwise gradient with that of a finite difference from chapter 4, which uses the same `u` on both sides. They should be nearly the same. Can you explain why?
