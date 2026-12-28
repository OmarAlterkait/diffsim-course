# title: Likelihoods
# number: 12
# summary: Let the noise choose the loss
# time: 45 minutes
# needs: chapter 11
# hardware: CPU
# part: Using gradients

# %% [markdown]
# In the last chapter we minimised squared differences. Why squared? And should a day with 5 cases count as much as a day with 500?
#
# There is a principle that answers such questions: choose the parameters that make the data **most likely**. You only have to say how noisy your data are. The loss follows from that.

# %% setup

# %% [markdown]
# ## The method
#
# A simulation with parameters $\theta$ gives an expected value $\mu_i(\theta)$ for each data point $n_i$. Real data scatter around it. If we know how, we can write down the chance to see exactly our data:
#
# $$
# \mathcal{L}(\theta) = \prod_i p\big(n_i \mid \mu_i(\theta)\big).
# $$
#
# This is the **likelihood**. The data are fixed, and we look at it as a function of the parameters. The best parameters are those that make our data most likely: the **maximum likelihood** estimate.
#
# For the computer, we take the logarithm, which turns the product into a sum, and change the sign, which turns "largest" into "smallest". The minimum stays in the same place:
#
# $$
# L(\theta) = -\sum_i \log p\big(n_i \mid \mu_i(\theta)\big).
# $$
#
# This **negative log-likelihood** is the loss. So the recipe is:
#
# 1. Decide which distribution $p$ describes the noise of one data point.
# 2. Take $-\log p$, and drop everything that doesn't depend on $\theta$.
# 3. Sum over the data, and minimise with gradients as before.
#
# **Knowledge from elsewhere** fits into the same scheme. If we have a distribution $p(\theta)$ for the parameters before we see the data, a **prior**, Bayes' rule says that the two multiply. So its negative logarithm is simply one more term in the loss:
#
# $$
# L(\theta) = -\sum_i \log p(n_i \mid \mu_i) - \log p(\theta).
# $$
#
# ## Example: the epidemic again
#
# This is the simulation from chapter 11, with its three parameters: `spread`, `recovery` and `start`. It gives the *expected* number of new cases per day. The reported number is random and scatters around it.

# %%
PEOPLE, DAYS = 10_000, 80


def new_cases(parameters, days=DAYS):
    """Expected number of new cases on each day."""
    spread, recovery, start = parameters

    def day(state, _):
        healthy, infected = state
        new = spread * infected * healthy / PEOPLE
        return (healthy - new, infected + new - recovery * infected), new

    return jax.lax.scan(day, (PEOPLE - start, start), None, length=days)[1]


truth = jnp.array([0.4, 0.2, 10.0])
expected = new_cases(truth)
data = jax.random.poisson(jax.random.key(0), expected).astype(float)

# %% figure
fig, ax = plt.subplots()
many = jax.random.poisson(jax.random.key(1), expected, (500, DAYS))
ax.fill_between(range(DAYS), *np.percentile(many, [2.5, 97.5], axis=0), color=BLUE, alpha=0.25, lw=0, label="95% of all possible data")
ax.plot(expected, color=BLUE, label="expected")
ax.plot(data, "o", color=INK, ms=3, label="our data")
ax.set(xlabel="day", ylabel="new cases")
ax.legend()
plt.show()

# %% [markdown]
# The band is wide where there are many cases, and narrow where there are few. A difference of 10 cases means nothing at the peak, but a lot at the beginning. The squared loss treats both the same.
#
# ## How likely are the data?
#
# If events happen independently of each other, their number follows the **Poisson distribution**. With an expected number $\mu$, the chance to see exactly $n$ is
#
# $$
# P(n) = \frac{\mu^n e^{-\mu}}{n!}.
# $$
#
# We follow the recipe: take $-\log P$, drop what doesn't depend on $\mu$ (here $\log n!$), and sum over the days:
#
# $$
# L = \sum_{\text{days}} \big(\mu - n \log \mu\big).
# $$
#
# ::: exercise Exercise 1: the Poisson loss
# Write this sum as code.
# :::

# %% exercise
def poisson_loss(mu, n):
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.sum(mu - n * jnp.log(mu))
    # END

# %% check
check("two days", poisson_loss(jnp.array([1.0, 2.0]), jnp.array([3.0, 2.0])), 1.613706)
check("best where mu equals n", jax.grad(poisson_loss)(jnp.array([7.0]), jnp.array([7.0])), [0.0])

# %% hint
# `jnp.log` is the natural logarithm. Sum over the days with `jnp.sum`.

# %% [markdown]
# ## Where do squares come from?
#
# For measurements with a normal distribution of width $\sigma$, the same steps lead to
#
# $$
# -\log L = \sum \frac{(\text{model} - \text{data})^2}{2\sigma^2} + \text{constant}.
# $$
#
# So the squared loss is not arbitrary: it is the right one if the noise is normal and **equally large everywhere**. If the width differs, each point is divided by its own $\sigma^2$.
#
# ## Does it make a difference?
#
# To find out, we play the experiment 200 times. Each time we simulate new data and fit them with both losses. The better method is the one whose answers scatter less around the truth.
#
# ::: exercise Exercise 2: fit with the likelihood
# As in chapter 11, we fit logarithms. Complete the loss for the fit.
# :::

# %% exercise
def likelihood_loss(logs, n):
    # GAP
    #~ return ...
    # SOLUTION
    return poisson_loss(new_cases(jnp.exp(logs)), n)
    # END


def squared_loss(logs, n):
    return jnp.mean((new_cases(jnp.exp(logs)) - n) ** 2) / 100

# %% check
check("the truth", likelihood_loss(jnp.log(truth), data), poisson_loss(expected, data), tol=1e-2)

# %% hint
# First turn the logarithms into parameters, then simulate, then compare with `n`.

# %%
def adam(loss, x, rate=0.03, steps=3000):
    """The fit from chapter 11, with a rate that falls to zero."""
    def step(state, i):
        x, m, v = state
        g = jax.grad(loss)(x)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g ** 2
        m_now, v_now = m / (1 - 0.9 ** (i + 1)), v / (1 - 0.999 ** (i + 1))
        x = x - rate * (1 - i / steps) * m_now / (jnp.sqrt(v_now) + 1e-8)
        return (x, m, v), None

    start = (x, jnp.zeros_like(x), jnp.zeros_like(x))
    return jax.lax.scan(step, start, jnp.arange(steps))[0][0]


def fit(loss, n):
    guess = jnp.log(jnp.array([0.38, 0.18, 12.0]))
    return jnp.exp(adam(lambda logs: loss(logs, n), guess))


repeats = jax.random.poisson(jax.random.key(2), expected, (200, DAYS)).astype(float)
squared = jax.jit(jax.vmap(lambda n: fit(squared_loss, n)))(repeats)
likely = jax.jit(jax.vmap(lambda n: fit(likelihood_loss, n)))(repeats)
print("                 spread  recovery    start")
for name, fits in (("squared", squared), ("likelihood", likely)):
    print(f"{name:11} mean  %.4f    %.4f   %6.2f" % tuple(fits.mean(0)))
    print(f"{'':11} +-    %.4f    %.4f   %6.2f" % tuple(fits.std(0)))
print("truth             %.4f    %.4f   %6.2f" % tuple(truth))

# %% figure
fig, axes = plt.subplots(1, 3)
for ax, i, name in zip(axes, range(3), ("spread", "recovery", "start")):
    bins = np.linspace(*np.percentile(squared[:, i], [0.5, 99.5]), 14)
    ax.hist(squared[:, i], bins, color=GREY, alpha=0.5, label="squared")
    ax.hist(likely[:, i], bins, histtype="step", color=BLUE, lw=2, label="likelihood")
    ax.axvline(truth[i], color=INK, ls="--", lw=1.2)
    ax.set(title=name, yticks=[])
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
plt.show()

# %% [markdown]
# Both are right on average, but the likelihood gets more out of **the same data**. That is no accident. If the noise is described correctly and there are enough data, no other unbiased method does better.
#
# ## What if you know something already?
#
# Suppose earlier studies found a recovery rate of 0.20 ± 0.01. As a prior, we take a normal distribution with this width. Its negative logarithm is one more term in the loss:
#
# $$
# \frac{(\text{recovery} - 0.20)^2}{2 \times 0.01^2}
# $$
#
# ::: exercise Exercise 3: add prior knowledge
# Add this term to the likelihood.
# :::

# %% exercise
def loss_with_prior(logs, n):
    recovery = jnp.exp(logs[1])
    # GAP
    #~ prior = ...
    # SOLUTION
    prior = (recovery - 0.20) ** 2 / (2 * 0.01 ** 2)
    # END
    return likelihood_loss(logs, n) + prior

# %% check
off = jnp.log(jnp.array([0.4, 0.22, 10.0]))
check("two sigma away costs 2", loss_with_prior(off, data) - likelihood_loss(off, data), 2.0, tol=0.02)

# %% hint
# Mind the brackets: divide by all of `(2 * 0.01 ** 2)`.

# %% [markdown]
# With 80 days of data, this prior changes little, because the data already say more. With only 20 days it matters a lot, as you will see in chapter 14.
#
# ## Which noise do I have?
#
# | Data | Noise | Loss per point |
# |---|---|---|
# | a measured value with error $\sigma$ | normal | $(\text{model} - \text{data})^2 / 2\sigma^2$ |
# | a number of events | Poisson | $\mu - n \log \mu$ |
# | yes or no | Bernoulli | $-\log p$ if yes, $-\log(1 - p)$ if no |
# | a measured value, sometimes far off | with long tails | for example $\log(1 + (\text{model} - \text{data})^2 / \sigma^2)$ |
#
# After a fit, look at the differences between data and model, divided by the expected noise. They should look random and be mostly between −2 and 2. If not, then either the model or the noise is wrong.
#
# ## Go deeper

# %% deeper If the simulation itself is random
# Sometimes $\mu$ is not a formula but the average of random runs, with some error $\epsilon$. Then the loss contains the logarithm of a noisy number, and that is wrong on average:
#
# $$
# \text{average of } \log(\mu + \epsilon) \approx \log \mu - \frac{\text{variance of } \epsilon}{2\mu^2}.
# $$
#
# The fit shifts, and it does so without a warning. More runs reduce the shift, so double their number and see whether the answer changes. It is worst for bins with a small $\mu$, and if a bin is empty, the loss is infinite.

# %% deeper If you can't write down the likelihood
# A complicated simulation gives you samples, but no formula for how likely they are. Then you can compare **summaries** of the data, such as means and widths, with a normal distribution for their noise. Or you train a neural network on simulated data to learn the likelihood. This field is called *simulation-based inference*.

# %% deeper More noise than Poisson
# Real counts often scatter more than the Poisson distribution allows, because events aren't independent: one infected person brings the family along. The *negative binomial* distribution has an extra parameter for that. You can fit this parameter together with the others.
