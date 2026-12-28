# title: The score function
# number: 6
# summary: Likelihood-ratio gradients for discrete and continuous random variables
# time: 60 minutes
# needs: chapters 2 and 5
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# In chapter 5, a change of the parameter moved each sample a little, and we followed that change through the simulation. This requires samples that are continuous, and a result that depends on them without jumps. Often neither is the case. In a given time step a nucleus decays or it does not, and a slightly larger decay rate cannot make it decay slightly more.
#
# What does change smoothly with the rate is the *probability* of a decay. The method of this chapter leaves every simulated run as it is, and asks how much more or less probable that run becomes when the parameter changes. It gives an unbiased estimate for discrete and continuous randomness alike, provided that the probabilities are differentiable in the parameter. Its weakness is a large variance, and much of the chapter is about how to reduce it.

# %% setup

# %% [markdown]
# ## Two ways to describe a change
#
# As in chapter 5 we want the derivative of an expectation,
#
# $$
# A(\theta) = \mathbb{E}_{x \sim p_\theta}[f(x)] = \int p_\theta(x)\,f(x)\,dx,
# $$
#
# where the integral becomes a sum if $x$ is discrete. When $\theta$ changes, the distribution changes, and a set of samples can follow that change in two ways. Figure 6.1 shows both for a normal distribution whose mean increases.

# %% figure Two ways to represent a shift of a normal distribution from the grey to the blue curve. Left: the samples move from the grey to the orange dots and keep their weights. Right: the samples stay and their weights change, as shown by the size of the orange dots.
x = jnp.linspace(-3.5, 4.5, 400)
density = lambda x, m: jax.scipy.stats.norm.pdf(x, m)
points = jax.scipy.stats.norm.ppf((jnp.arange(7) + 0.5) / 7)
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, title in zip(axes, ("displace the samples (chapter 5)", "reweight the samples (this chapter)")):
    ax.plot(x, density(x, 0), color=GREY, lw=1.4)
    ax.plot(x, density(x, 0.6), color=BLUE)
    ax.set(title=title, xlabel="x", yticks=[], ylim=(-0.17, 0.45))
    ax.grid(False)
    ax.plot(points, 0 * points - 0.04, "o", color=GREY, ms=5)
for before, after, size in ((points, points + 0.6, 0 * points + 1), (points, points, density(points, 0.6) / density(points, 0))):
    ax = axes[int(before is after)]
    for a, b in zip(before, after):
        ax.annotate("", (b, -0.12), (a, -0.04), arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1, shrinkA=3, shrinkB=0))
    ax.scatter(after, 0 * after - 0.12, s=25 * size, color=ORANGE)
plt.show()

# %% [markdown]
# In the left panel the samples move with the distribution and all keep the same weight, as in chapter 5. In the right panel they stay where they are. Samples in the upper tail become more probable and count more, and those in the lower tail count less. Both sets of samples represent the same new distribution.
#
# In the second description neither $x$ nor $f(x)$ changes, so it makes no difference whether $f$ is smooth.
#
# ## The score function estimator
#
# Since only $p_\theta$ depends on $\theta$, the derivative acts on it alone:
#
# $$
# \frac{dA}{d\theta} = \int \frac{\partial p_\theta(x)}{\partial \theta}\,f(x)\,dx.
# $$
#
# We cannot estimate this integral from our runs as it stands, because it is no longer an expectation: the factor $p_\theta(x)$, with which the runs are drawn, is missing. The identity
#
# $$
# \frac{\partial p_\theta}{\partial \theta} = p_\theta\,\frac{\partial \log p_\theta}{\partial \theta}
# $$
#
# puts it back, and gives
#
# $$
# \frac{dA}{d\theta} = \int p_\theta(x)\,f(x)\,\frac{\partial \log p_\theta(x)}{\partial \theta}\,dx
# = \mathbb{E}\big[f(x)\,s(x)\big],
# \qquad
# s(x) = \frac{\partial \log p_\theta(x)}{\partial \theta}.
# $$
#
# The function $s(x)$ is called the **score**. It is the relative change of the probability of $x$ per unit change of $\theta$. To estimate the derivative, we therefore run the simulation as usual, multiply the result of each run by its score, and average the products.
#
# The estimator is also known as the **likelihood ratio** method (Glynn, 1990), and in reinforcement learning as REINFORCE (Williams, 1992).
#
# ## Scores of common distributions
#
# The table lists the scores of some distributions that occur in many simulations.
#
# | Distribution | Parameter | Score |
# |---|---|---|
# | Bernoulli (one event, yes or no), probability $q$ | $q$ | $1/q$ if the event happens, $-1/(1-q)$ if not |
# | Categorical (one of several options), $p_i \propto e^{a_i}$ | $a_i$ | $1 - p_i$ if option $i$ was chosen, $-p_i$ if not |
# | Poisson (number of events), mean $\lambda$ | $\lambda$ | $k/\lambda - 1$ |
# | Exponential (waiting time), rate $r$ | $r$ | $1/r - t$ |
# | Normal, mean $\mu$ and standard deviation $\sigma$ | $\mu$ | $(x - \mu)/\sigma^2$ |
# | Normal, mean $\mu$ and standard deviation $\sigma$ | $\sigma$ | $\big((x-\mu)^2 - \sigma^2\big)/\sigma^3$ |
#
# In practice we write down $\log p_\theta(x)$ and let `jax.grad` differentiate it.
#
# Every score in the table can be positive or negative. There is a reason for this. The probabilities add up to 1 for every value of $\theta$, so the expectation of the score vanishes:
#
# $$
# \mathbb{E}[s] = \int \frac{\partial p_\theta}{\partial \theta}\,dx = \frac{\partial}{\partial\theta} \int p_\theta\,dx = \frac{\partial}{\partial\theta}\,1 = 0.
# $$
#
# This holds if the set of possible outcomes does not depend on $\theta$, because only then may we exchange the derivative and the integral.
#
# ## The score of a whole run
#
# A run usually contains many random choices $x_1, \dots, x_T$, and the probabilities of each may depend on what happened before. The probability of the run is the product of the probabilities of its choices, so its logarithm is a sum, and so is its score:
#
# $$
# \log p_\theta(x_1, \dots, x_T) = \sum_{t=1}^{T} \log p_\theta(x_t \mid x_1, \dots, x_{t-1}), \qquad
# s = \sum_{t=1}^{T} s_t.
# $$
#
# In code, we add up $\log p$ as the simulation proceeds. A choice can be left out if its conditional probability, given the history of the run, does not contain $\theta$ explicitly, since its score is then zero.
#
# The parameter may also enter the result directly, so that $f$ becomes $f_\theta$. The product rule then adds the ordinary derivative, which automatic differentiation provides:
#
# $$
# \frac{dA}{d\theta} = \mathbb{E}\!\left[\, f_\theta(x)\,s(x) + \frac{\partial f_\theta(x)}{\partial \theta} \right].
# $$
#
# These are two of the three terms of the general formula in chapter 2. The third, which describes a moving boundary, is the subject of chapter 9.
#
# ## Reducing the variance
#
# The product $f s$ can vary strongly from run to run, so that a precise estimate needs many runs. The simplest remedy relies on $\mathbb{E}[s] = 0$. We subtract a constant $b$, called a **baseline**, from the result. Since $\mathbb{E}[b\,s] = b\,\mathbb{E}[s] = 0$, the expectation stays the same:
#
# $$
# \frac{dA}{d\theta} = \mathbb{E}\big[\big(f(x) - b\big)\,s(x)\big].
# $$
#
# The variance does change, because the score now multiplies the deviation of $f$ from $b$ and not its full value. In statistics, the subtracted term $b\,s$ is called a *control variate*. The variance is $\mathbb{E}[(f - b)^2 s^2]$ minus the square of the derivative, which does not depend on $b$. Setting its derivative with respect to $b$ to zero gives the best constant, $b = \mathbb{E}[f s^2] / \mathbb{E}[s^2]$. The mean of $f$ is easier to obtain and is usually nearly as good.
#
# ## Conditions
#
# The method places no condition on how $f$ depends on $x$, but it does require three things of the probabilities.
#
# 1. We can evaluate $\log p_\theta$, at least for those choices whose probabilities depend on $\theta$.
# 2. The parameter changes how probable the outcomes are, but not which outcomes are possible. The uniform distribution between 0 and $\theta$ violates this, since for a larger $\theta$ values become possible that no change of weights can represent.
# 3. The score has a moderate variance. It is large, for example, if $\theta$ is itself the probability of a rare event.
#
# ## Example: production and decay of molecules
#
# A cell produces molecules of some kind at a constant rate $r$, and each molecule breaks down after a random time. We measure time in units of the mean lifetime of a molecule and divide it into $T = 60$ steps of length $\Delta t = 0.05$. In each step, a molecule is produced with probability $r\,\Delta t$, and one of the $n$ existing molecules breaks down with probability $n\,\Delta t$. For small $\Delta t$ this approximates a *birth-death process*, which the algorithm of Gillespie (1977) simulates without a time step.
#
# How does the expected number of molecules at the end depend on the production rate? One step changes the expectation to $\mathbb{E}[n_{t+1}] = (1 - \Delta t)\,\mathbb{E}[n_t] + r\,\Delta t$. Starting from $n_0 = 0$, we find
#
# $$
# \mathbb{E}[n_T] = r\,\big(1 - (1 - \Delta t)^T\big),
# $$
#
# with which the code compares the simulation and its gradient.

# %%
DT, STEPS = 0.05, 60


def count_molecules(rate, key):
    """Number of molecules at the end of one run."""
    def step(n, u):
        born = jnp.where(u[0] < rate * DT, 1.0, 0.0)
        decayed = jnp.where(u[1] < n * DT, 1.0, 0.0)
        return n + born - decayed, None

    n, _ = jax.lax.scan(step, 0.0, jax.random.uniform(key, (STEPS, 2)))
    return n


def exact(rate):
    """The exact expectation of the number of molecules."""
    return rate * (1 - (1 - DT) ** STEPS)


def average(run, rate, runs=20_000, seed=0):
    keys = jax.random.split(jax.random.key(seed), runs)
    return jnp.mean(jax.vmap(run, (None, 0))(rate, keys))


rate = 5.0
number, gradient = jax.value_and_grad(lambda r: average(count_molecules, r))(rate)
print("molecules: %.3f   exact %.3f" % (number, exact(rate)))
print("gradient:  %.3f   exact %.3f" % (gradient, jax.grad(exact)(rate)))

# %% [markdown]
# The sample mean agrees with the exact expectation, but the gradient is zero, because the rate acts only through a random choice (chapter 2).
#
# ## The probability of a run
#
# To apply the score function we need $\log p$ for the choices whose probabilities depend on $r$. The number of molecules $n$ depends on $r$ through the earlier production steps. Given the current value of $n$, however, the probability $n\,\Delta t$ of a breakdown does not contain $r$, so breakdowns have score zero and only the production remains. Each time step contributes
#
# $$
# \log p_t = \begin{cases} \log(r\,\Delta t) & \text{if a molecule was produced,} \\ \log(1 - r\,\Delta t) & \text{if not.} \end{cases}
# $$
#
# ::: exercise Exercise 1: The log probability of a step
# Write a function that returns this logarithm. The argument `rate` is $r$, the constant `DT` is $\Delta t$, and `born` is 1 if a molecule was produced and 0 if not.
# :::

# %% exercise
def log_prob(rate, born):
    # GAP
    #~ return jnp.where(born == 1, ..., ...)
    # SOLUTION
    return jnp.where(born == 1, jnp.log(rate * DT), jnp.log(1 - rate * DT))
    # END

# %% check
check("a molecule was produced", log_prob(5.0, 1.0), -1.3863)
check("no molecule was produced", log_prob(5.0, 0.0), -0.2877)

# %% hint
# `jnp.where(condition, a, b)` returns `a` where the condition holds and `b` elsewhere. Here `a` and `b` are the two cases of the formula.

# %% [markdown]
# ## Implementation in JAX
#
# Instead of computing the score explicitly, we can give each run a weight, as in the right panel of Figure 6.1. Let $r_0$ be the rate at which the simulation was run. If we want an expectation at a different rate $r$, we have to weight each run by the likelihood ratio
#
# $$
# w(r) = \frac{p_r(\text{run})}{p_{r_0}(\text{run})} = e^{\,\log p_r(\text{run}) - \log p_{r_0}(\text{run})}.
# $$
#
# At $r = r_0$ the weight equals 1, and multiplying the result by it changes nothing. Its derivative at $r_0$, however, is the score. If we multiply the result of each run by $w$ and apply `jax.grad`, the product rule yields both $f s$ and the ordinary derivative of $f$. In code we need only one rate, and mark the term that belongs to $r_0$ as a constant with `jax.lax.stop_gradient`. This function returns its argument unchanged, but its derivative is zero. Foerster et al. (2018) describe the construction in general.
#
# ::: exercise Exercise 2: The weight
# Write a function of `log_p` whose value is 1 and whose derivative with respect to `log_p` is also 1. By the chain rule, its derivative with respect to the rate is then the score.
# :::

# %% exercise
def weight(log_p):
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.exp(log_p - jax.lax.stop_gradient(log_p))
    # END

# %% check
check("the value is 1", weight(-3.0), 1.0)
check("the derivative is not 0", jax.grad(weight)(-3.0), 1.0)

# %% hint
# In the formula for $w$, both logarithms have the same value `log_p`, but the second must be treated as a constant.

# %% [markdown]
# The next cell adds $\log p$ to the state of the simulation and estimates the gradient from 20,000 runs, with its standard error.

# %%
def run_with_log_prob(rate, key):
    """One run: the number of molecules, and the log probability of its production steps."""
    def step(state, u):
        n, log_p = state
        born = jnp.where(u[0] < rate * DT, 1.0, 0.0)
        decayed = jnp.where(u[1] < n * DT, 1.0, 0.0)
        return (n + born - decayed, log_p + log_prob(rate, born)), None

    uniforms = jax.random.uniform(key, (STEPS, 2))
    (n, log_p), _ = jax.lax.scan(step, (0.0, 0.0), uniforms)
    return n, log_p


def weighted(rate, key):
    n, log_p = run_with_log_prob(rate, key)
    return n * weight(log_p)


def report(name, run, rate=rate, runs=20_000):
    keys = jax.random.split(jax.random.key(0), runs)
    g = jax.vmap(jax.grad(run), (None, 0))(rate, keys)
    print(f"{name:14} {g.mean():.3f} +- {g.std() / runs ** 0.5:.3f}")


report("score function", weighted)
print("exact          %.3f" % jax.grad(exact)(rate))

# %% [markdown]
# The estimate of 0.994 ± 0.034 agrees with the exact derivative of 0.954 within about one standard error, although every step of the simulation is a discrete choice.
#
# ## Adding a baseline
#
# The standard error of 0.034 is large for 20,000 runs. If every run ended with 1,000 additional molecules, the derivative would be the same, but each score would be multiplied by a number above 1,000, and the standard error would be far larger still. The actual mean of about 4.8 molecules has the same effect on a smaller scale, and we can remove it with a baseline.
#
# ::: exercise Exercise 3: A baseline
# Modify the weighted result so that the weight multiplies only the difference between `n` and `baseline`. The value of the function should still be `n`. The default baseline, 4.77, is the expected number of molecules for the rate 5. In practice we would use the mean of a few earlier runs.
# :::

# %% exercise
def with_baseline(rate, key, baseline=4.77):
    n, log_p = run_with_log_prob(rate, key)
    # GAP
    #~ return ...
    # SOLUTION
    return (n - baseline) * weight(log_p) + baseline
    # END

# %% check
one = jax.random.key(3)
check("the value is still n", with_baseline(rate, one), count_molecules(rate, one))
gradient_for = lambda b: jax.grad(with_baseline)(rate, one, b)
check("zero gradient if the baseline equals n", gradient_for(count_molecules(rate, one)), 0.0)

# %% hint
# Subtract the baseline, multiply by the weight, and add the baseline again.

# %%
report("no baseline", weighted)
report("with baseline", with_baseline)
print("exact          %.3f" % jax.grad(exact)(rate))

# %% [markdown]
# The standard error falls from 0.034 to 0.014. Since it decreases only as the square root of the number of runs, we would have needed about six times as many runs to achieve the same without a baseline.
#
# ::: warning
# The baseline must not depend on the run that it is applied to. The second check of Exercise 3 shows why: if the baseline is the result of the same run, every estimate is exactly zero. If it is the mean over the same $N$ runs, the estimate is too small by a factor $1 - 1/N$, which is usually acceptable.
# :::
#
# ## Variance in long simulations
#
# The score of a run is a sum over its steps. The terms are uncorrelated, so their variances add, and the standard deviation of the score grows as $\sqrt{T}$ with the number of steps $T$. Figure 6.2 shows how this affects the gradient.

# %% figure Standard deviation of the gradient estimate from a single run, as a function of the number of steps at fixed $\Delta t$. For long runs, both curves grow approximately as $\sqrt{T}$.
def deviation(run, steps, runs=4000):
    global STEPS
    STEPS = steps
    base = float(exact(rate))
    keys = jax.random.split(jax.random.key(1), runs)
    g = jax.vmap(jax.grad(lambda r, k: run(r, k, base)), (None, 0))(rate, keys)
    return float(g.std())


lengths = [15, 30, 60, 120, 240, 480]
fig, ax = plt.subplots()
for run, color, name in ((lambda r, k, b: weighted(r, k), BLUE, "no baseline"), (with_baseline, ORANGE, "with baseline")):
    ax.loglog(lengths, [deviation(run, s) for s in lengths], "o-", color=color, label=name)
STEPS = 60
ax.set(xlabel="number of steps $T$", ylabel="standard deviation of the gradient")
ax.set_xticks(lengths, lengths)
ax.minorticks_off()
ax.legend()
plt.show()

# %% [markdown]
# The baseline lowers the curve but does not stop its growth. In this example much of the growth is avoidable. A molecule survives for about 20 steps on average, so in a long run most of the early molecules have disappeared by the end. Their scores add to the variance although they carry no information about the result. The method therefore works best if only a moderate number of random choices depend on the parameter.
#
# ## Comparison with the pathwise method
#
# We now have two estimators for a parameter that acts through a random draw. They differ in what they require of the simulation and in their variance.
#
# | | Pathwise (chapter 5) | Score function (chapter 6) |
# |---|---|---|
# | **Random variable $x$** | continuous | continuous or discrete |
# | **Result $f$ as a function of $x$** | continuous (kinks are allowed) | arbitrary |
# | **We need to know** | a map $x = g(\theta, z)$ | $\log p_\theta(x)$ |
# | **We differentiate** | the simulation | the probabilities, and $f$ only where $\theta$ enters directly |
# | **Bias** | none | none |
# | **Variance** | set by the slope of $f$ | set by the size of $f - b$, and grows with the number of choices |
#
# Where both apply, the pathwise estimator is preferable if $f$ varies slowly over the width of $p_\theta$, which is the common case. If $f$ varies rapidly, or if the simulation is chaotic, its slope is large and the score function can have the lower variance (Mohamed et al., 2020). The score function has one further advantage. It needs the value of $f$ but not the derivative of $f$ with respect to $x$, so part of the simulation may be an external program that JAX cannot differentiate.
#
# ## Further topics

# %% deeper Several results along a run
# If a run records several results along the way, a random choice cannot influence a result that was recorded before it. Given everything that happened up to that point, the later score still has expectation zero, so its product with the earlier result does not change the expectation but usually adds variance. It is therefore better to multiply each result only by the scores of the choices that precede it.

# %% deeper Comparing the variance of the two estimators
# Let $x$ be normally distributed with mean $\theta$ and standard deviation 1, and let $f(x) = x^2$. Then $\mathbb{E}[f] = \theta^2 + 1$, and the derivative is $2\theta$. Both methods apply:
#
# ```python
# theta = 1.0
# x = theta + jax.random.normal(jax.random.key(0), (100_000,))
# moved = 2 * x                               # df/dx times dx/dtheta
# scored = x ** 2 * (x - theta)               # f times the score
# baseline = (x ** 2 - 2) * (x - theta)
# for g in (moved, scored, baseline):
#     print(g.mean(), g.std())
# ```
#
# All three have mean 2. Their standard deviations are 2.0, 5.5 and 4.2, in the order of the code.
#
# The order can be reversed. Repeat the comparison with $f(x) = \sin(20x)$, whose slope is large and changes sign rapidly, and explain the result.

# %% deeper The score and the Fisher information
# The expectation of the squared score, $\mathbb{E}[s^2]$, is called the **Fisher information**. It measures how strongly the distribution of the data responds to a parameter, and therefore how precisely the data can determine it. Chapter 14 uses it to compute error bars. A large Fisher information makes the gradient estimates of this chapter noisy, but it makes the parameter easy to measure.

# %% deeper Simulating the alternative outcome
# Consider a single event that happens with probability $p(\theta)$. Let $f_1$ be the average result with the event and $f_0$ the average result without it. Then $A = p f_1 + (1 - p) f_0$, and if $\theta$ enters only through $p$,
#
# $$
# \frac{dA}{d\theta} = \frac{dp}{d\theta}\,(f_1 - f_0).
# $$
#
# We can estimate the difference by simulating both outcomes. If the two runs share all other random numbers, they often remain similar, and the variance is much smaller than that of the score function estimate. *Stochastic automatic differentiation* applies this idea to whole programs (Arya et al., 2022).

# %% deeper Branching processes
# In a nuclear chain reaction, a particle shower or an epidemic, each individual can produce new ones. The method applies without change, with a score that is the sum of the scores of all branchings. In JAX, the population has to be stored in an array of fixed size, with a mask that marks the entries in use. The array must be large enough that no individual is lost.
#
# The variance is a more serious problem than in the example above, because an early branching affects everything that descends from it. A separate baseline for each generation reduces it.

# %% [markdown]
# ## References
#
# - S. Mohamed, M. Rosca, M. Figurnov, A. Mnih (2020). *Monte Carlo Gradient Estimation in Machine Learning*. Journal of Machine Learning Research 21(132). [jmlr.org](https://www.jmlr.org/papers/v21/19-346.html). Compares the estimators of chapters 5 and 6 and their variances.
# - P. W. Glynn (1990). *Likelihood Ratio Gradient Estimation for Stochastic Systems*. Communications of the ACM 33(10). [doi:10.1145/84537.84552](https://doi.org/10.1145/84537.84552)
# - R. J. Williams (1992). *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. Machine Learning 8. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696). Introduces REINFORCE and the baseline.
# - J. Foerster et al. (2018). *DiCE: The Infinitely Differentiable Monte Carlo Estimator*. ICML. [PMLR 80](https://proceedings.mlr.press/v80/foerster18a.html). The weight of Exercise 2, and higher derivatives.
# - G. Arya, M. Schauer, F. Schäfer, C. Rackauckas (2022). *Automatic Differentiation of Programs with Discrete Randomness*. NeurIPS. [arXiv:2210.08572](https://arxiv.org/abs/2210.08572)
# - D. T. Gillespie (1977). *Exact Stochastic Simulation of Coupled Chemical Reactions*. Journal of Physical Chemistry 81. [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008)
