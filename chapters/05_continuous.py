# title: Reparameterisation
# number: 5
# summary: Pathwise gradients for continuous random variables
# time: 30 minutes
# needs: chapters 3 and 4
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# Many simulations contain noise, and often the parameter of interest controls the noise itself, for example its width. Chapter 2 showed that automatic differentiation of a sample mean then misses a term, because it does not account for the change of the density from which the samples were drawn.
#
# For continuous random variables there is a direct solution. We write each sample as a differentiable function of the parameter and of a random number whose distribution is fixed. A change of the density then appears as a displacement of the samples, which the chain rule can follow through the simulation.

# %% setup

# %% [markdown]
# ## The pathwise gradient
#
# We want the derivative of an expectation in which the density depends on the parameter,
#
# $$
# A(\theta) = \mathbb{E}_{x \sim p_\theta}[f(x)].
# $$
#
# Suppose that we can generate $x$ in two stages. We first draw a random number $z$ from a fixed distribution $q$, and then transform it with a function $g$ that is differentiable in $\theta$:
#
# $$
# x = g(\theta, z), \qquad z \sim q.
# $$
#
# After this **reparameterisation**, $\theta$ appears only in the deterministic function $g$, and the expectation is taken over a distribution that does not depend on it. We may therefore move the derivative inside the expectation, and the chain rule gives
#
# $$
# \frac{dA}{d\theta} = \frac{d}{d\theta}\,\mathbb{E}_{z \sim q}\big[f(g(\theta, z))\big] = \mathbb{E}_{z \sim q}\!\left[\frac{df}{dx}\,\frac{\partial g}{\partial \theta}\right].
# $$
#
# Each sample is displaced by $\partial g/\partial\theta$ per unit of $\theta$, the factor $df/dx$ converts this displacement into a change of the result, and the expectation averages over the samples. Because every sample follows its own path as $\theta$ varies, the estimator is called the **pathwise gradient**. In code we only have to write $g$, and `jax.grad` applies the chain rule.
#
# Moving the derivative inside is allowed if $f(g(\theta, z))$ is continuous in $\theta$ and its derivative has a finite expectation. Kinks in $f$ are harmless, but jumps are not, since the derivative along each path misses the paths that cross the jump.
#
# The variance of the estimator depends on how much the slope $df/dx$ and the displacement vary between samples. It is often small, and adding a constant to $f$ does not change it.
#
# ## Constructing the transformation
#
# If the parameters are the mean $\mu$ and the standard deviation $\sigma$ of a normal distribution, we shift and scale a standard normal number: $x = \mu + \sigma z$. The same works for every family of distributions whose members differ only in location and scale.
#
# A more general construction is **inverse transform sampling**. Let $F_\theta(x)$ be the cumulative distribution function, the probability of a value below $x$. If $u$ is uniform between 0 and 1, then $x = F_\theta^{-1}(u)$ has the required distribution, because
#
# $$
# P\big(F_\theta^{-1}(u) \le x\big) = P\big(u \le F_\theta(x)\big) = F_\theta(x).
# $$
#
# The random input is now $z = u$ and the transformation is $g(\theta, u) = F_\theta^{-1}(u)$.
#
# ## Example: a diffusing drop of ink
#
# A drop of ink spreads in water because collisions with the water molecules displace the ink particles at random. We follow one coordinate of a particle that starts at the origin and makes $T = 100$ independent random steps, each drawn from a normal distribution with mean 0 and standard deviation $\sigma$. The size of the drop is measured by the mean squared displacement. Since the variances of independent steps add,
#
# $$
# \mathbb{E}[x_T^2] = T\sigma^2, \qquad \frac{d}{d\sigma}\,\mathbb{E}[x_T^2] = 2T\sigma.
# $$
#
# A common way to draw from an arbitrary distribution is to tabulate its cumulative distribution function and to look up a uniform random number in the table. The following code simulates 20,000 particles in this way and differentiates the result with respect to $\sigma$, called `width` in the code.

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
# The mean squared displacement of 25.12 agrees with the exact value within its statistical error of about 1%, but the gradient is exactly zero. The width affects only the index of the table entry, and an integer index has no derivative.
#
# ## Sampling by scaling
#
# We now draw each step as $x = \sigma z$ with $z$ from the standard normal distribution. The distribution of the steps is the same as before, but the dependence on $\sigma$ is explicit.
#
# ::: exercise Exercise 1: Scaling a standard normal number
# Write a function that turns a uniform random number `u` into a sample of a normal distribution with mean 0 and standard deviation `width`. The first line already computes $z$. The function `jax.scipy.stats.norm.ppf` is the inverse of the cumulative distribution function of the standard normal distribution.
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
check("the median is 0", draw_by_moving(0.5, 0.5), 0.0)
check("one standard deviation above", draw_by_moving(0.5, 0.8413447), 0.5)
check("twice the width, twice the displacement", draw_by_moving(1.0, 0.9), 2 * draw_by_moving(0.5, 0.9))

# %% hint
# The variable `z` has standard deviation 1. By which factor do we have to multiply it to obtain the standard deviation `width`?

# %% [markdown]
# We repeat the simulation with the same uniform numbers and the new sampling function.

# %%
size, gradient = jax.value_and_grad(drop_size)(width, key, draw_by_moving)
print("size:     %7.2f   exact %.2f" % (size, STEPS * width ** 2))
print("gradient: %7.2f   exact %.2f" % (gradient, 2 * STEPS * width))

# %% [markdown]
# The estimate of the size has hardly changed, and the gradient of 100.15 now agrees with the exact value of 100. In practice one writes `width * jax.random.normal(key, shape)`. We used `u` so that both versions share the same random numbers.
#
# Figure 5.1 shows why the method works. With the random numbers held fixed, each path is a smooth function of $\sigma$, and a larger $\sigma$ stretches it. The pathwise gradient measures how fast the points of these curves move and averages the effect on the result over all paths.

# %% figure Three random walks for three values of the step width $\sigma$. Each colour uses the same random numbers in all panels, so the path keeps its shape and is only stretched.
u = jax.random.uniform(jax.random.key(4), (STEPS, 3))
fig, axes = plt.subplots(1, 3, sharey=True)
for ax, w in zip(axes, (0.3, 0.5, 0.8)):
    paths = jnp.cumsum(draw_by_moving(w, u), 0)
    for path, color in zip(paths.T, (BLUE, ORANGE, AQUA)):
        ax.plot(path, color=color, lw=1.4)
    ax.set(title=rf"$\sigma = {w}$", xlabel="step")
axes[0].set_ylabel("position")
plt.show()

# %% [markdown]
# ## Sampling by inversion
#
# Other parameters can be treated with the inverse of the cumulative distribution function. Suppose that the particle does not move at regular intervals, but waits for a random time $t$ before each step, and that steps occur at a constant rate $r$. The waiting time then follows the exponential distribution, with
#
# $$
# F(t) = 1 - e^{-r t}, \qquad \mathbb{E}[t] = \frac{1}{r}.
# $$
#
# ::: exercise Exercise 2: Waiting times
# Write a function that turns a uniform random number `u` into a waiting time for the given `rate`. To find it, solve $u = 1 - e^{-r t}$ for $t$.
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
check("the mean is 1 / rate", waiting_time(2.0, u).mean(), 0.5, tol=0.01)
mean_time = lambda rate: waiting_time(rate, u).mean()
check("its gradient is -1 / rate²", jax.grad(mean_time)(2.0), -0.25, tol=0.01)

# %% hint
# Isolate the exponential first: $e^{-rt} = 1 - u$. Then take the logarithm.

# %% [markdown]
# ## Scope of the method
#
# The method needs a random variable that can be displaced continuously. The number of steps that a particle makes in one second is an integer, and a small change of $r$ cannot change it a little. Such discrete variables are the subject of chapter 6. The method also needs a result that depends continuously on the sample. If the program tests whether $x > 3$, the gradient is zero once more, and we need the methods of chapters 6 and 7.
#
# The table lists transformations for the most common distributions.
#
# | Distribution of $x$ | Reparameterised sample |
# |---|---|
# | Normal, mean `mu` and standard deviation `sigma` | `mu + sigma * normal(key)` |
# | Uniform between `a` and `b` | `a + (b - a) * uniform(key)` |
# | Exponential, rate `r` | `exponential(key) / r` |
# | Multivariate normal, mean `mu` and covariance `C` | `mu + L @ normal(key, (n,))`, where `L = cholesky(C)` |
#
# The pathwise gradient is treated in detail by Glasserman (2003), and compared with other estimators by Mohamed et al. (2020). In machine learning it became widely known through the variational autoencoder of Kingma and Welling (2014).
#
# ## Further topics

# %% deeper Distributions whose inverse has no formula
# For some distributions, such as the gamma distribution, the equation $F_\theta(x) = u$ has no solution in closed form. The gradient does not need one. If $u$ stays fixed while $\theta$ changes, the total derivative of $F_\theta(x)$ must vanish, and therefore
#
# $$
# \frac{dx}{d\theta} = -\frac{\partial F_\theta / \partial \theta}{\partial F_\theta / \partial x} = -\frac{1}{p_\theta(x)}\,\frac{\partial F_\theta(x)}{\partial \theta}.
# $$
#
# Any algorithm may be used to generate the sample, and this formula supplies its derivative (Figurnov et al., 2018). It is an example of implicit differentiation, which chapter 10 treats in general. For the gamma distribution, JAX uses it automatically:
#
# ```python
# samples = lambda a: jax.random.gamma(key, a, (100_000,))
# jax.grad(lambda a: samples(a).mean())(2.0)      # the exact value is 1
# ```

# %% deeper Rejection sampling
# Some sampling algorithms draw a candidate, accept or reject it with a random test, and repeat until a candidate is accepted. If the test depends on the parameter, the set of accepted candidates changes with it, and the derivative of the accepted sample alone is incomplete. One can use a transformation instead, or add a correction based on the score function of chapter 6, which Naesseth et al. (2017) derive.

# %% deeper Comparison with a finite difference
# Estimate the derivative in Exercise 1 with a central finite difference that uses the same `u` on both sides, as in chapter 4, and compute the standard error of both estimates over the 20,000 particles. For this example the two agree up to round-off for any step size $h$. Can you show why? What changes if the result is $x^4$ in place of $x^2$?

# %% [markdown]
# ## References
#
# - S. Mohamed, M. Rosca, M. Figurnov, A. Mnih (2020). *Monte Carlo Gradient Estimation in Machine Learning*. Journal of Machine Learning Research 21(132). [jmlr.org](https://www.jmlr.org/papers/v21/19-346.html). A review of the estimators of chapters 5 and 6.
# - P. Glasserman (2003). *Monte Carlo Methods in Financial Engineering*. Springer. [doi:10.1007/978-0-387-21617-1](https://doi.org/10.1007/978-0-387-21617-1). Sampling methods, and the conditions under which pathwise derivatives are valid.
# - D. P. Kingma, M. Welling (2014). *Auto-Encoding Variational Bayes*. ICLR. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
# - M. Figurnov, S. Mohamed, A. Mnih (2018). *Implicit Reparameterization Gradients*. NeurIPS. [arXiv:1805.08498](https://arxiv.org/abs/1805.08498)
# - C. Naesseth, F. Ruiz, S. Linderman, D. Blei (2017). *Reparameterization Gradients through Acceptance-Rejection Sampling Algorithms*. AISTATS. [PMLR 54](https://proceedings.mlr.press/v54/naesseth17a.html)
