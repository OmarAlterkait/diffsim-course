# title: Testing a gradient
# number: 4
# summary: Finite differences, common random numbers and statistical errors
# time: 50 minutes
# needs: chapters 2 and 3
# hardware: CPU
# part: Foundations

# %% [markdown]
# A wrong gradient rarely causes an error message. As we saw in chapter 2, a program can return zero, or a plausible number in which a term is missing, and a fit that uses this number ends in the wrong place. Every new gradient should therefore be tested before it is used.
#
# The basic test is to change a parameter slightly, run the simulation again, and compare the change of the result with the gradient. In practice this comparison is limited by the finite precision of the computer and, for a random simulation, by statistical fluctuations. In this chapter we develop a test that takes both into account. We also introduce the statistical terms used in the rest of the course.

# %% setup

# %% [markdown]
# ## Finite differences
#
# The **central finite difference** approximates the derivative of a function $f$ at $x$ by
#
# $$
# f'(x) \approx \frac{f(x + h) - f(x - h)}{2h},
# $$
#
# with a small step $h$. Its error has two sources, which depend on $h$ in opposite ways.
#
# The first is the **truncation error**. In the Taylor expansions of $f(x+h)$ and $f(x-h)$, the terms with $f$ and $f''$ are the same and cancel in the difference. The first term that remains is $\tfrac{h^2}{6} f'''(x)$, so the truncation error decreases as $h^2$ when $h$ becomes smaller. For a quadratic function it vanishes.
#
# The second is the **round-off error**. A 32-bit number is stored with a relative error of up to $\varepsilon \approx 6 \times 10^{-8}$. The two values of $f$ are nearly equal, so their leading digits cancel, and the round-off errors remain. After division by $2h$ they contribute an error of about $\varepsilon\,|f|/h$, which increases when $h$ becomes smaller.
#
# The total error is smallest somewhere in between. In 32-bit arithmetic this is at a step of about 0.005 if $f$, its derivatives and the parameter are of order one. If the parameter is much larger or smaller, the step should be scaled with it, and 1% of its size is a practical starting point. We then repeat the calculation with a step three times as large. If the two results differ by more than we can tolerate, the step is not yet in the right range.
#
# ## Random simulations
#
# The result of a random simulation is an expectation $A = \mathbb{E}[X]$, where $X$ is the result of a single run. We cannot compute $A$ exactly, but we can estimate it by the **sample mean** of $N$ independent runs,
#
# $$
# \bar X = \frac{1}{N} \sum_{i=1}^{N} X_i.
# $$
#
# A quantity such as $\bar X$, which is computed from random samples in order to approximate an unknown value, is called an **estimator**. The difference between its expectation and the true value is its *bias*, and an estimator without bias is *unbiased*. The sample mean is unbiased, since $\mathbb{E}[\bar X] = A$. A bias does not disappear when we average over more repetitions of the same estimate. An estimator that always returns 0, for example, does not fluctuate at all but has a large bias.
#
# The fluctuations of an estimator around its expectation are described by its *variance*. The variances of independent terms add, so $\mathrm{Var}[\bar X] = \mathrm{Var}[X]/N$. The square root of this quantity is the **standard error**,
#
# $$
# \text{standard error} = \frac{\text{standard deviation of the samples}}{\sqrt{N}}.
# $$
#
# To halve the standard error we need four times as many runs. All statistical errors in this course are standard errors, printed after the sign `+-`.
#
# The finite difference and the gradient are now both estimates, and we cannot expect them to be equal. We have to ask whether they differ by more than their standard errors allow.
#
# ## Example: a particle in a fluid
#
# A small particle moves through a fluid. Friction slows it down, and collisions with the molecules of the fluid change its velocity at random. In one dimension, its velocity $v$ follows the *Langevin equation*, which we simulate in time steps
#
# $$
# v_{t+1} = v_t - \gamma\,v_t\,\Delta t + \sigma \sqrt{\Delta t}\;z_t .
# $$
#
# Here $\gamma$ is the friction coefficient, $\sigma$ the strength of the collisions, and $z_t$ are independent standard normal numbers. The factor $\sqrt{\Delta t}$ has the same origin as for the gusts of wind in chapter 3. We ask for the expectation of $v^2$, which is proportional to the kinetic energy, after $T = 100$ steps, and for its derivative with respect to $\gamma$.
#
# For this model the answer can be calculated. Since $z_t$ is independent of $v_t$ and has expectation zero, squaring the equation and taking the expectation gives
#
# $$
# \mathbb{E}[v_{t+1}^2] = a\,\mathbb{E}[v_t^2] + \sigma^2 \Delta t, \qquad a = (1 - \gamma\,\Delta t)^2.
# $$
#
# Repeated $T$ times, this becomes a geometric series, with the sum $\mathbb{E}[v_T^2] = a^T v_0^2 + \sigma^2 \Delta t\,(1 - a^T)/(1 - a)$. The next cell defines the simulation and this exact result, and evaluates the latter at $\gamma = 1$.

# %%
STEPS, DT, KICK, START = 100, 0.02, 0.5, 2.0  # T, time step, sigma, initial velocity


def final_velocity(friction, key):
    def step(velocity, kick):
        return velocity - DT * friction * velocity + kick, None

    kicks = KICK * DT ** 0.5 * jax.random.normal(key, (STEPS,))
    velocity, _ = jax.lax.scan(step, START, kicks)
    return velocity


def energy(friction, key):
    """The squared velocity at the end of one run."""
    return final_velocity(friction, key) ** 2


def exact(friction):
    """The expectation of `energy`."""
    a = (1 - DT * friction) ** 2
    return START ** 2 * a ** STEPS + KICK ** 2 * DT * (1 - a ** STEPS) / (1 - a)


truth = jax.grad(exact)(1.0)
print("exact energy   %.4f" % exact(1.0))
print("exact gradient %.4f" % truth)

# %% [markdown]
# In most applications there is no exact result, and the finite difference has to serve as the reference. Here we know the exact result and can see how good this reference is.
#
# ## The choice of the step
#
# We begin without randomness, and apply the finite difference to the function `exact`.
#
# ::: exercise Exercise 1: Central finite difference
# Write a function that returns the central finite difference of `f` at the point `x` with step `h`.
# :::

# %% exercise
def finite_difference(f, x, h):
    # GAP
    #~ return ...
    # SOLUTION
    return (f(x + h) - f(x - h)) / (2 * h)
    # END

# %% check
check("derivative of x² at 3", finite_difference(lambda x: x ** 2, 3.0, 0.1), 6.0)
check("derivative of a constant", finite_difference(lambda x: 1.0, 3.0, 0.1), 0.0)

# %% hint
# The function `f` is called twice. The denominator is the distance between the two points.

# %% [markdown]
# Figure 4.1 shows how the error of this approximation depends on the step.

# %% figure Error of the central finite difference for the derivative of the exact energy, in 32-bit arithmetic, as a function of the step $h$. Round-off dominates on the left and truncation on the right.
hs = np.geomspace(1e-7, 0.9, 60)
error = [abs(finite_difference(exact, jnp.float32(1.0), jnp.float32(h)) - truth) for h in hs]
fig, ax = plt.subplots()
ax.loglog(hs, np.maximum(error, 1e-6), color=BLUE)
ax.set(xlabel="step h", ylabel="absolute error")
ax.text(1.5e-7, 2e-3, "round-off", color=INK)
ax.text(0.12, 2e-3, "truncation", color=INK)
plt.show()

# %% [markdown]
# On the right the error grows as $h^2$, as expected from the Taylor expansion. On the left it grows irregularly as $h$ decreases, until both values of $f$ are rounded to the same number. The error is smallest for steps between about 0.002 and 0.01, in agreement with our estimate. We use $h = 0.01$ from now on.
#
# ## Common random numbers
#
# We now turn to the random simulation. The next cell estimates the energy at $\gamma + h$ and at $\gamma - h$ by the sample mean of 1,000 runs each, with different random numbers for the two sides. It repeats the finite difference for three different keys.

# %%
def average(friction, key, runs=1000):
    return jnp.mean(jax.vmap(energy, (None, 0))(friction, jax.random.split(key, runs)))


h = 0.01
for seed in range(3):
    key1, key2 = jax.random.split(jax.random.key(seed))
    difference = (average(1 + h, key1) - average(1 - h, key2)) / (2 * h)
    print("finite difference: %7.3f" % difference)
print("exact:             %7.3f" % truth)

# %% [markdown]
# The three estimates differ from each other by more than the value that they are meant to determine. Each sample mean has a standard error of only about 0.0075, but the division by $2h = 0.02$ multiplies it by 50.
#
# The remedy is to use the same random numbers on both sides. Let $X_+$ and $X_-$ be the results of a run at $\gamma + h$ and at $\gamma - h$. The variance of their difference is
#
# $$
# \mathrm{Var}[X_+ - X_-] = \mathrm{Var}[X_+] + \mathrm{Var}[X_-] - 2\,\mathrm{Cov}[X_+, X_-].
# $$
#
# With independent random numbers the covariance is zero. If both runs use the same random numbers, their results are almost identical, and the covariance nearly cancels the other two terms. This technique is known as **common random numbers**.
#
# ::: exercise Exercise 2: Common random numbers
# Write a function that returns the central finite difference of `energy` for a single run, with the same `key` at `friction + h` and `friction - h`.
# :::

# %% exercise
def paired_difference(friction, key, h=0.01):
    # GAP
    #~ return ...
    # SOLUTION
    return (energy(friction + h, key) - energy(friction - h, key)) / (2 * h)
    # END

# %% check
one = jax.random.key(5)
check("the derivative of one run", paired_difference(1.0, one), jax.grad(energy)(1.0, one), tol=0.02)

# %% hint
# The call `energy(friction, key)` performs one run. Since a key always produces the same random numbers, it is sufficient to pass the same key to both calls.

# %% [markdown]
# The next cell applies this function to 10,000 runs, and computes the sample mean and the standard error of the results. It does the same for the gradient of every run from `jax.grad`.

# %%
def estimate(derivative, runs=10_000, seed=0):
    """Sample mean and standard error of a derivative that is computed run by run."""
    keys = jax.random.split(jax.random.key(seed), runs)
    samples = jax.jit(jax.vmap(derivative, (None, 0)))(1.0, keys)
    return samples.mean(), samples.std() / runs ** 0.5


print("common random numbers: %.4f +- %.4f" % estimate(paired_difference))
print("jax.grad:              %.4f +- %.4f" % estimate(jax.grad(energy)))
print("exact:                 %.4f" % truth)

# %% [markdown]
# The standard error is now 0.005, and both estimates agree with the exact value within 1.4 standard errors. They agree with each other to all printed digits, because both were computed from the same 10,000 keys and have the same fluctuations.
#
# ## Comparing two estimates
#
# To make the comparison quantitative, we express the difference of two estimates $\hat a$ and $\hat b$ in units of its own standard error:
#
# $$
# z = \frac{\hat a - \hat b}{\sqrt{s_a^2 + s_b^2}},
# $$
#
# where $s_a$ and $s_b$ are the standard errors of the two estimates. The denominator is correct if the estimates are independent, so they have to be computed from different keys. If their expectations are equal and the number of runs is large, $z$ follows approximately a standard normal distribution. It then lies between −2 and 2 in about 95% of all cases, and a value beyond 4 is so improbable that we should look for an error.
#
# ::: exercise Exercise 3: The difference in standard errors
# Write a function that computes $z$. The arguments `a` and `b` are pairs that contain the value of an estimate and its standard error.
# :::

# %% exercise
def z_score(a, b):
    # GAP
    #~ return ...
    # SOLUTION
    return (a[0] - b[0]) / (a[1] ** 2 + b[1] ** 2) ** 0.5
    # END

# %% check
check("two standard errors apart", z_score((1.0, 0.3), (0.0, 0.4)), 2.0)
check("equal", z_score((1.0, 0.3), (1.0, 0.4)), 0.0)

# %% hint
# The value of an estimate is `a[0]`, and its standard error is `a[1]`. Raising a number to the power 0.5 takes the square root.

# %% [markdown]
# ## Many parameters
#
# Instead of testing every parameter separately, we can change all of them together along a random direction $u$, and compare
#
# $$
# \frac{L(\theta + h u) - L(\theta - h u)}{2h} \approx \nabla L \cdot u.
# $$
#
# An error in a single component also appears in this comparison, but it can be small. We therefore repeat the test for several directions.
#
# ## Sensitivity of the test
#
# A test is informative only if it can detect an error of the size that matters to us. To find out how many runs this requires, we introduce a known error. In the following version of the simulation, the derivative with respect to the friction is blocked during the last 5 of the 100 steps. The function `jax.lax.stop_gradient` returns its argument unchanged but gives it the derivative zero, so the simulated energy stays the same while the gradient becomes wrong by about 9%.

# %%
def broken_energy(friction, key):
    def step(velocity, inputs):
        kick, i = inputs
        blocked = jax.lax.stop_gradient(friction)
        used = jnp.where(i < STEPS - 5, friction, blocked)
        return velocity - DT * used * velocity + kick, None

    kicks = KICK * DT ** 0.5 * jax.random.normal(key, (STEPS,))
    velocity, _ = jax.lax.scan(step, START, (kicks, jnp.arange(STEPS)))
    return velocity ** 2


print("   runs    z, correct gradient    z, wrong gradient")
for runs in (100, 10_000, 200_000):
    reference = estimate(paired_difference, runs, seed=1)
    correct = estimate(jax.grad(energy), runs, seed=2)
    wrong = estimate(jax.grad(broken_energy), runs, seed=2)
    print(f"{runs:7,} {z_score(correct, reference):17.1f} {z_score(wrong, reference):22.1f}")

# %% [markdown]
# With 100 runs the wrong gradient passes the test. With 10,000 runs it is almost 6 standard errors away from the reference, and with 200,000 runs more than 20, whereas the correct gradient remains within one. Agreement in such a test therefore only excludes errors that are large compared with the standard error, and a test should always be reported together with its standard error.
#
# ## Simulations with jumps
#
# Common random numbers work well here because the energy of a run is a smooth function of the friction. If the simulation contains a decision, the same test can give a misleading result. As an example, we ask for the probability that the final velocity exceeds 0.5. A single run returns 1 or 0, depending on whether it does. The expectation of this result is the desired probability, which follows from the fact that $v_T$ is normally distributed.

# %%
def exceeds(friction, key):
    """1 if the final velocity is above 0.5, and 0 if not."""
    return jnp.where(final_velocity(friction, key) > 0.5, 1.0, 0.0)


def exact_probability(friction):
    b = 1 - DT * friction
    variance = KICK ** 2 * DT * (1 - b ** (2 * STEPS)) / (1 - b ** 2)
    return jax.scipy.stats.norm.cdf((START * b ** STEPS - 0.5) / variance ** 0.5)


paired = lambda friction, key: (exceeds(friction + h, key) - exceeds(friction - h, key)) / (2 * h)
for runs in (10, 100, 10_000, 100_000):
    print(f"{runs:7,} runs: finite difference %6.3f +- %.3f   jax.grad %.3f +- %.3f"
          % (*estimate(paired, runs, seed=1), *estimate(jax.grad(exceeds), runs, seed=1)))
print("exact: %.3f" % jax.grad(exact_probability)(1.0))

# %% [markdown]
# The result of `jax.grad` is exactly zero and wrong, as we expect from chapter 2. With 10 runs, however, the finite difference is also exactly zero, with a standard error of zero, and appears to confirm it. With 100 runs the finite difference is one standard error away from zero, which is still no evidence of an error. Only the larger samples reveal the discrepancy.
#
# The reason is that a small change of the friction leaves the decision unchanged in almost every run, and the difference is then zero. The outcome changes in a fraction of only about $2h \times 0.59 \approx 1\%$ of the runs, and each of these contributes $\pm 1/(2h) = \pm 50$. The finite difference is still correct on average, but its variance grows as $1/h$, and a small sample may contain no contributing run at all. For 10 runs this happens in about 9 out of 10 cases.
#
# ::: warning
# For a simulation with decisions, thresholds or integers, a finite difference with common random numbers can confirm a wrong gradient of zero. Never test such a simulation with a few runs. Use a larger step, and increase the number of runs until many of the individual differences are different from zero.
# :::
#
# ## Summary of the procedure
#
# The following steps form the test that the remaining chapters use.
#
# 1. Compute the finite difference with common random numbers, along a random direction if there are many parameters.
# 2. Repeat it with a second step $h$ to make sure that truncation and round-off are small.
# 3. Compute the standard errors of the finite difference and of the gradient from independent keys, and the difference $z$.
# 4. Make sure that the standard error is small compared with the errors that you need to detect. If the simulation has jumps, also make sure that enough runs contribute to the finite difference.
# 5. If the two disagree, examine both of them, since the finite difference may also be at fault.
#
# ## Further topics

# %% deeper Common symptoms of a wrong gradient
# The following table lists typical observations, their most frequent causes, and the chapters in which they are treated.
#
# | Observation | Frequent cause | Chapters |
# |---|---|---|
# | exactly zero | a jump, an integer, a random choice, or a lookup in a table | 5 to 9 |
# | a systematic deviation that remains for any number of runs | a missing term, a relaxation, or a nonlinear function of a sample mean | 7 to 9 |
# | very large fluctuations between runs | the score of a rare event, a sum over many random choices, or chaos | 6, 10 |
# | `nan` | a square root or a division at 0, even in a branch that is not selected | 15 |
# | correct in small tests only | more entries than an array of fixed size can hold | 15 |

# %% deeper Testing with fewer runs
# If the finite difference and the gradient are computed from the same keys, we can subtract them run by run. Their common fluctuations cancel, and a small error becomes visible after far fewer runs. For `broken_energy`, 100 runs give a mean difference of $0.034 \pm 0.005$. For the correct gradient the difference is only about $10^{-4}$.
#
# This remaining difference is the truncation error. It does not decrease with the number of runs, so $z$ would become large even for a correct gradient, and the mean difference has to be compared with the truncation error instead. The method is not suitable for simulations with jumps.

# %% deeper Functions without randomness
# For a smooth function without randomness, JAX provides a ready-made test. After `from jax.test_util import check_grads`, the call `check_grads(f, (x,), order=1)` compares forward mode, reverse mode and finite differences. Double precision should be enabled for this test (chapter 3).

# %% [markdown]
# ## References
#
# - J. Hückelheim et al. (2023). *Understanding Automatic Differentiation Pitfalls*. [arXiv:2305.07546](https://arxiv.org/abs/2305.07546). Cases in which automatic differentiation gives an unexpected result.
# - N. J. Higham (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027). The standard reference on round-off errors.
# - P. Glasserman (2003). *Monte Carlo Methods in Financial Engineering*. Springer. [doi:10.1007/978-0-387-21617-1](https://doi.org/10.1007/978-0-387-21617-1). Treats finite differences with common random numbers together with the estimators of chapters 5 and 6.
