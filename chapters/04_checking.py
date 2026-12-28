# title: Is my gradient right?
# number: 4
# summary: Check it before you trust it
# time: 45 minutes
# needs: chapters 2 and 3
# hardware: CPU
# part: Foundations

# %% [markdown]
# A wrong gradient rarely crashes. It gives you a number that looks fine, and a fit that ends in the wrong place. So we check every new gradient before we use it.
#
# The check is always the same: change the parameter a little, run the simulation again, and compare. This sounds trivial, but there are two traps: **rounding** and **noise**. In this chapter you build a check that avoids both, and the rest of the course will rely on it.

# %% setup

# %% [markdown]
# ## The method
#
# The derivative is defined by a small change, so we can always check it with one:
#
# $$
# f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}.
# $$
#
# This is a **central finite difference**. It has three sources of error, and it helps to know how each depends on the step $h$:
#
# | Error | Size | Gets worse if $h$ is |
# |---|---|---|
# | **Curvature:** the function isn't a straight line | $\sim h^2$ | large |
# | **Rounding:** the computer keeps about 7 digits | $\sim 10^{-7}\,\lvert f\rvert / h$ | small |
# | **Noise:** both runs have random errors $\sigma$ | $\sim \sigma / h$ | small |
#
# The first two balance at about $h \sim 0.01$ for 32-bit numbers. The third is usually the largest by far, and must be dealt with separately: by using the same random numbers in both runs.
#
# **Many parameters.** We don't need to check them one by one. Choose a random direction $v$ and change all parameters together along it:
#
# $$
# \frac{L(\theta + h v) - L(\theta - h v)}{2h} \approx \nabla L \cdot v.
# $$
#
# If one entry of the gradient is wrong, this number is almost surely wrong too. So two runs of the simulation test all of them.
#
# **With noise,** both sides are estimates. Then the question isn't "are they equal?" but "do they differ by more than their errors?"
#
# ## Example: a noisy simulation
#
# A small object in a fluid loses speed by friction, and is kicked around by the molecules. We are interested in its average energy after some time, and in how it depends on the friction.

# %%
STEPS, DT, KICK, START = 100, 0.02, 0.5, 2.0


def energy(friction, key):
    """Energy at the end of one run."""
    def step(speed, kick):
        return speed - DT * friction * speed + kick, None

    kicks = KICK * DT ** 0.5 * jax.random.normal(key, (STEPS,))
    speed, _ = jax.lax.scan(step, START, kicks)
    return speed ** 2


def exact(friction):
    """The average over all possible runs, known for this simple case."""
    a = (1 - DT * friction) ** 2
    return START ** 2 * a ** STEPS + KICK ** 2 * DT * (1 - a ** STEPS) / (1 - a)


truth = jax.grad(exact)(1.0)
print("exact energy   %.4f" % exact(1.0))
print("exact gradient %.4f" % truth)

# %% [markdown]
# For this example we know the answer. In real life we don't, and have to find the reference ourselves.
#
# ## Trap 1: rounding
#
# Let's first look at a function without noise.
#
# ::: exercise Exercise 1: finite differences
# Write the central finite difference as a function.
# :::

# %% exercise
def finite_difference(f, x, h):
    # GAP
    #~ return ...
    # SOLUTION
    return (f(x + h) - f(x - h)) / (2 * h)
    # END

# %% check
check("slope of x² at 3", finite_difference(lambda x: x ** 2, 3.0, 0.1), 6.0)
check("slope of a constant", finite_difference(lambda x: 1.0, 3.0, 0.1), 0.0)

# %% hint
# Mind the brackets around `2 * h`.

# %% [markdown]
# How small should $h$ be? You might think: as small as possible.

# %% figure
hs = np.geomspace(1e-7, 1, 60)
off = [abs(finite_difference(exact, jnp.float32(1.0), jnp.float32(h)) - truth) for h in hs]
fig, ax = plt.subplots()
ax.loglog(hs, np.maximum(off, 1e-6), color=BLUE)
ax.set(xlabel="step h", ylabel="error")
ax.text(1.5e-7, 2e-3, "rounding", color=INK)
ax.text(0.12, 2e-3, "too far\naway", color=INK)
plt.show()

# %% [markdown]
# If $h$ is too large, we measure the slope over too long a stretch. If it is too small, the two values are almost equal, and their difference is lost in **rounding**. With JAX's usual 32-bit numbers, that happens early. A good start is $h \approx 0.01$ times the size of the parameter. Then try another $h$: the answer should stay the same.
#
# ## Trap 2: noise
#
# Now the real simulation. We average over many runs, and compare the two sides.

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
# Useless! The two sides use different random kicks. The noise of the averages is small, but we divide it by $2h$, which makes it 50 times larger.
#
# The cure is one of the most useful tricks in this course: use **the same random numbers on both sides**. Then most of the noise cancels.
#
# ::: exercise Exercise 2: the same random numbers
# Write the finite difference for a single run, with the same key on both sides.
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
check("one run", paired_difference(1.0, one), jax.grad(energy)(1.0, one), tol=0.02)

# %% hint
# `energy(friction, key)` is one run. A key always gives the same numbers, so you only have to pass the same one twice.

# %% [markdown]
# ## Give it an error bar
#
# With 10,000 runs we get 10,000 differences. Their mean is our estimate, and their spread tells us how far to trust it:
#
# $$
# \text{error} = \frac{\text{standard deviation}}{\sqrt{\text{number of runs}}}
# $$

# %%
def estimate(derivative, runs=10_000, seed=0):
    """Mean and error of a derivative that is computed run by run."""
    keys = jax.random.split(jax.random.key(seed), runs)
    samples = jax.jit(jax.vmap(derivative, (None, 0)))(1.0, keys)
    return samples.mean(), samples.std() / runs ** 0.5


print("same random numbers: %.4f +- %.4f" % estimate(paired_difference))
print("JAX:                 %.4f +- %.4f" % estimate(jax.grad(energy)))
print("exact:               %.4f" % truth)

# %% [markdown]
# Now we can say something precise. Two results agree if their distance is not much larger than their errors. We measure the distance in units of the combined error, a number usually called $z$:
#
# $$
# z = \frac{a - b}{\sqrt{\text{error}_a^2 + \text{error}_b^2}}
# $$
#
# If all is well, $z$ is mostly between −2 and 2. Beyond 4, something is wrong.
#
# ::: exercise Exercise 3: the check
# Compute $z$ for two estimates, each given as (mean, error).
# :::

# %% exercise
def z_score(a, b):
    # GAP
    #~ return ...
    # SOLUTION
    return (a[0] - b[0]) / (a[1] ** 2 + b[1] ** 2) ** 0.5
    # END

# %% check
check("two errors apart", z_score((1.0, 0.3), (0.0, 0.4)), 2.0)
check("equal", z_score((1.0, 0.3), (1.0, 0.4)), 0.0)

# %% hint
# `a[0]` is the mean and `a[1]` is the error. Errors add up as squares.

# %% [markdown]
# ## Can your check fail?
#
# A check that never complains is worthless. So we plant a mistake and see whether it is found. In this version, somebody accidentally blocked the gradient of the friction during the last 5 steps:

# %%
def broken_energy(friction, key):
    def step(speed, inputs):
        kick, i = inputs
        blocked = jax.lax.stop_gradient(friction)
        used = jnp.where(i < STEPS - 5, friction, blocked)
        return speed - DT * used * speed + kick, None

    kicks = KICK * DT ** 0.5 * jax.random.normal(key, (STEPS,))
    speed, _ = jax.lax.scan(step, START, (kicks, jnp.arange(STEPS)))
    return speed ** 2


print("   runs    z of the right one    z of the broken one")
for runs in (100, 10_000, 200_000):
    reference = estimate(paired_difference, runs, seed=1)
    right = estimate(jax.grad(energy), runs, seed=2)
    wrong = estimate(jax.grad(broken_energy), runs, seed=2)
    print(f"{runs:7,} {z_score(right, reference):15.1f} {z_score(wrong, reference):22.1f}")

# %% [markdown]
# With 100 runs, the broken gradient passes. The check only finds it once there are enough runs. So "it agrees" always means "it agrees **within the errors**". Look at the size of the errors, and ask what mistake you would still miss.
#
# ## The recipe
#
# 1. Compute the finite difference with **the same random numbers** on both sides.
# 2. Try **two values of h**. They should agree.
# 3. Give both numbers an **error bar**, and compute $z$.
# 4. Make sure the errors are small enough to find a mistake you care about.
# 5. If it fails, check the reference too. It may be the finite difference that is wrong.
#
# ## Go deeper

# %% deeper What a wrong gradient looks like
# | What you see | Common reason | Chapter |
# |---|---|---|
# | exactly 0 | a hard decision, an integer, rounding | 6 |
# | a bit off, for any number of runs | a missing term, a relaxation, a biased loss | 6, 8, 9 |
# | wildly different each time | a probability close to 0, a long chain, chaos | 7, 10 |
# | `nan` | a square root or division at 0, also in a branch that isn't used | 15 |
# | right on small tests only | an overflow, too few slots | 15 |

# %% deeper Can we use fewer runs?
# Use the same keys for the finite difference and for JAX, and compute $z$ from the differences run by run. Then the noise of the runs cancels too, and even a tiny mistake shows up after a few runs. This works as long as nothing in the simulation jumps. Try it with `broken_energy`.

# %% deeper When everything is smooth
# For functions without noise and jumps, JAX has a ready-made test: `jax.test_util.check_grads(f, (x,), order=1)`. It compares forward mode, reverse mode and finite differences. Turn on 64 bits for it.
