# title: The score function
# number: 6
# summary: Keep the runs, change their weights
# time: 60 minutes
# needs: chapters 2 and 5
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# In chapter 5 we moved the samples. That needs a sample that *can* move, and a simulation that reacts smoothly. Many simulations have neither. A molecule is created or it isn't. A nucleus decays or it doesn't. A detector fires or stays silent.
#
# This chapter shows a method that needs no smoothness at all. We leave every run exactly as it is, and ask **how much more likely it becomes** when the parameter changes. It has no bias, and works for discrete and continuous randomness. Its weakness is noise, so we also look at how to reduce that.

# %% setup

# %% [markdown]
# ## Move the samples, or change their weights
#
# We want the derivative of an average, where the parameter $\theta$ sets the distribution of $x$:
#
# $$
# A(\theta) = \int p_\theta(x)\,f(x)\,dx.
# $$
#
# For discrete $x$, the integral is a sum. There are two ways to describe what happens when $\theta$ changes. Here the distribution is a bell curve that shifts to the right:

# %% figure
x = jnp.linspace(-3.5, 4.5, 400)
bell = lambda x, m: jax.scipy.stats.norm.pdf(x, m)
points = jax.scipy.stats.norm.ppf((jnp.arange(7) + 0.5) / 7)
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, title in zip(axes, ("move the samples (chapter 5)", "change their weights (this chapter)")):
    ax.plot(x, bell(x, 0), color=GREY, lw=1.4)
    ax.plot(x, bell(x, 0.6), color=BLUE)
    ax.set(title=title, xlabel="x", yticks=[], ylim=(-0.11, 0.45))
    ax.grid(False)
for point in points:
    axes[0].annotate("", (point + 0.6, -0.05), (point, -0.05), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4, shrinkA=3, shrinkB=0))
axes[0].plot(points, 0 * points - 0.05, "o", color=GREY, ms=4)
axes[1].scatter(points, 0 * points - 0.05, s=30 * bell(points, 0.6) / bell(points, 0), color=ORANGE)
plt.show()

# %% [markdown]
# On the left, each sample keeps its weight and moves. On the right, each sample stays where it is. Those on the right side become more likely and get a larger weight, those on the left a smaller one. Both describe the same new distribution.
#
# On the right, nothing happens to $f(x)$, because $x$ doesn't change. That is why $f$ may jump as much as it likes.
#
# ## The method
#
# Only the chances depend on $\theta$, so
#
# $$
# \frac{dA}{d\theta} = \int \frac{\partial p_\theta(x)}{\partial \theta}\,f(x)\,dx.
# $$
#
# This isn't an average over $p_\theta$ any more, so we can't estimate it from our runs. One small step repairs that. Since $\frac{\partial}{\partial\theta} \log p = \frac{1}{p}\frac{\partial p}{\partial\theta}$, we may write $\frac{\partial p}{\partial \theta} = p\,\frac{\partial \log p}{\partial \theta}$:
#
# $$
# \frac{dA}{d\theta} = \int p_\theta(x)\,f(x)\,\frac{\partial \log p_\theta(x)}{\partial \theta}\,dx
# = \text{average of } f(x)\,s(x).
# $$
#
# The new factor is called the **score**:
#
# $$
# s(x) = \frac{\partial \log p_\theta(x)}{\partial \theta}.
# $$
#
# It says by what fraction the chance of $x$ grows per unit of $\theta$. It is positive for outcomes that become more likely, and negative for the others.
#
# In words: *run the simulation as usual, multiply each result by its score, and average.*
#
# ## Scores of common distributions
#
# | Distribution | Parameter | Score |
# |---|---|---|
# | Yes or no, with chance $q$ of a yes | $q$ | $1/q$ for a yes, $-1/(1-q)$ for a no |
# | Choice between options, $p_i \propto e^{a_i}$ | $a_i$ | $1 - p_i$ if $i$ was chosen, else $-p_i$ |
# | Number of events (Poisson), mean $\lambda$ | $\lambda$ | $k/\lambda - 1$ |
# | Waiting time (exponential), rate $r$ | $r$ | $1/r - t$ |
# | Normal | mean $m$ | $(x - m)/\sigma^2$ |
# | Normal | width $\sigma$ | $\big((x-m)^2 - \sigma^2\big)/\sigma^3$ |
#
# You don't need to remember them: write down $\log p$, and `jax.grad` finds the score. But look at what they have in common. Each is positive on one side and negative on the other, and **the average of the score is always zero**. The reason is that all chances together are 1, whatever $\theta$ is:
#
# $$
# \text{average of } s = \int \frac{\partial p_\theta}{\partial \theta}\,dx = \frac{\partial}{\partial\theta} \int p_\theta\,dx = \frac{\partial}{\partial\theta}\,1 = 0.
# $$
#
# ## A whole simulation
#
# A run is a chain of random choices $x_1, x_2, \dots, x_T$, where each may depend on what happened before. The chance of the whole run is a product, so its logarithm is a **sum**, and so is the score:
#
# $$
# \log p_\theta(\text{run}) = \sum_t \log p_\theta(x_t \mid \text{before}), \qquad
# s(\text{run}) = \sum_t s_t.
# $$
#
# We simply add up $\log p$ along the way. Choices whose chances don't depend on $\theta$ can be left out.
#
# If $\theta$ also appears directly in the result, the product rule adds the ordinary derivative, which autodiff finds:
#
# $$
# \frac{dA}{d\theta} = \text{average of}\left[\, f_\theta(x)\,s(x) + \frac{\partial f_\theta(x)}{\partial \theta} \right].
# $$
#
# These are the first two parts of the formula at the end of chapter 2.
#
# ## Noise, and what to do about it
#
# The price of the method is noise: $f \times s$ can vary a lot from run to run. There are two general remedies, and both use that the score is zero on average.
#
# **1. A baseline.** Subtracting a constant $b$ from the result changes nothing on average, because $b \times \text{average}(s) = 0$. But it makes the numbers smaller:
#
# $$
# \frac{dA}{d\theta} = \text{average of } \big(f(x) - b\big)\,s(x).
# $$
#
# The best constant is $b = \text{average}(f s^2) / \text{average}(s^2)$. The plain average of $f$ is usually nearly as good.
#
# **2. Leave out what can't matter.** A choice can't influence a result that was recorded *before* it. The product of the two is zero on average, and only adds noise. So multiply each result only by the scores of the choices before it.
#
# What remains is still a sum over many choices. For a long simulation, the noise grows with the number of choices that depend on $\theta$.
#
# ## When does it work?
#
# 1. **You know the chances**, at least $\log p$ of those choices that depend on $\theta$.
# 2. **The parameter doesn't change what is possible**, only how likely it is. If $x$ is uniform between 0 and $\theta$, a larger $\theta$ allows new values that no run has ever seen, and no weight can bring them in. That is a moving edge (chapter 9).
# 3. **No chance is close to 0.** The score of a rare event is about $1/q$, so it is noisy for very small $q$.
#
# Nothing has to be smooth in $x$, neither the choices nor $f$.
#
# ## Example: molecules that come and go
#
# A cell produces molecules at a certain rate, and each molecule breaks down after some time. In every small time step, one molecule may appear and one may disappear. How many are there at the end, and how does that depend on the production rate?

# %%
DT, STEPS = 0.05, 60


def count_molecules(rate, key):
    """Number of molecules at the end of one run."""
    def step(n, u):
        born = jnp.where(u[0] < rate * DT, 1.0, 0.0)
        gone = jnp.where(u[1] < n * DT, 1.0, 0.0)
        return n + born - gone, None

    n, _ = jax.lax.scan(step, 0.0, jax.random.uniform(key, (STEPS, 2)))
    return n


def exact(rate):
    """The average number, known for this simple case."""
    return rate * (1 - (1 - DT) ** STEPS)


def average(run, rate, runs=20_000, seed=0):
    keys = jax.random.split(jax.random.key(seed), runs)
    return jnp.mean(jax.vmap(run, (None, 0))(rate, keys))


rate = 5.0
number, gradient = jax.value_and_grad(lambda r: average(count_molecules, r))(rate)
print("molecules: %.3f   exact %.3f" % (number, exact(rate)))
print("gradient:  %.3f   exact %.3f" % (gradient, jax.grad(exact)(rate)))

# %% [markdown]
# The gradient is zero, as in chapter 2: the rate acts only through a random choice.
#
# ## The chance of a run
#
# We need $\log p$ of the choices that depend on the rate. These are the births, and each step adds
#
# $$
# \log p = \begin{cases} \log(\text{rate}\cdot\Delta t) & \text{if a molecule was born} \\ \log(1 - \text{rate}\cdot\Delta t) & \text{if not} \end{cases}
# $$
#
# The breakdowns don't depend on the rate directly, so we can leave them out.
#
# ::: exercise Exercise 1: the chance of a step
# Return the logarithm of the chance of what happened. `born` is 1 or 0.
# :::

# %% exercise
def log_chance(rate, born):
    # GAP
    #~ return jnp.where(born == 1, ..., ...)
    # SOLUTION
    return jnp.where(born == 1, jnp.log(rate * DT), jnp.log(1 - rate * DT))
    # END

# %% check
check("a birth", log_chance(5.0, 1.0), -1.3863)
check("no birth", log_chance(5.0, 0.0), -0.2877)

# %% hint
# `jnp.where(condition, a, b)` gives `a` where the condition holds, and `b` elsewhere. The two cases are in the formula.

# %% [markdown]
# ## The score in JAX
#
# We could compute the score and multiply by hand. It is easier to give each run a **weight**, as on the right side of the first figure:
#
# $$
# w = \frac{\text{chance at the new rate}}{\text{chance at the rate we used}} = e^{\,\log p(\text{new}) - \log p(\text{used})}.
# $$
#
# At the rate we used, this weight is exactly 1, so nothing changes in the result. But its **derivative** is the score. So `jax.grad` of *result × weight* gives both parts of the formula at once. In code, "the rate we used" is a `stop_gradient`.
#
# ::: exercise Exercise 2: the weight
# Write a weight whose value is 1, but whose derivative is that of `log_p`.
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
# Follow the formula. `jax.lax.stop_gradient(log_p)` has the same value as `log_p`, but counts as a constant.

# %%
def run_with_chance(rate, key):
    """One run: the number of molecules, and the log chance of its births."""
    def step(state, u):
        n, log_p = state
        born = jnp.where(u[0] < rate * DT, 1.0, 0.0)
        gone = jnp.where(u[1] < n * DT, 1.0, 0.0)
        return (n + born - gone, log_p + log_chance(rate, born)), None

    uniforms = jax.random.uniform(key, (STEPS, 2))
    (n, log_p), _ = jax.lax.scan(step, (0.0, 0.0), uniforms)
    return n, log_p


def weighted(rate, key):
    n, log_p = run_with_chance(rate, key)
    return n * weight(log_p)


def report(name, run, rate=rate, runs=20_000):
    keys = jax.random.split(jax.random.key(0), runs)
    g = jax.vmap(jax.grad(run), (None, 0))(rate, keys)
    print(f"{name:14} {g.mean():.3f} +- {g.std() / runs ** 0.5:.3f}")


report("score function", weighted)
print("exact          %.3f" % jax.grad(exact)(rate))

# %% [markdown]
# It works, and without bias, although every run consists of hard choices. In machine learning, this method is known as REINFORCE.
#
# ## Less noise: a baseline
#
# Now the first remedy. If every run had 1,000 more molecules, the gradient would be the same, but the products would be huge, and so would their scatter. So we subtract a baseline, the average number of molecules, before we multiply.
#
# ::: exercise Exercise 3: a baseline
# Change the weighted result so that its value is still `n`, but the weight only acts on the distance from `baseline`.
# :::

# %% exercise
def with_baseline(rate, key, baseline=4.77):
    n, log_p = run_with_chance(rate, key)
    # GAP
    #~ return ...
    # SOLUTION
    return (n - baseline) * weight(log_p) + baseline
    # END

# %% check
one = jax.random.key(3)
check("the value is still n", with_baseline(rate, one), count_molecules(rate, one))
size = lambda b: jax.grad(with_baseline)(rate, one, b)
check("no weight on the baseline", size(count_molecules(rate, one)), 0.0)

# %% hint
# Take the baseline off, multiply by the weight, and put it back.

# %%
report("no baseline", weighted)
report("with baseline", with_baseline)
print("exact          %.3f" % jax.grad(exact)(rate))

# %% [markdown]
# The error is less than half as large. We would have needed about six times more runs to get the same without a baseline.
#
# ::: warning
# The baseline must not depend on what happened in the same run. If it does, it can remove part of the answer. The result then looks wonderfully precise, and is wrong.
# :::
#
# ## The more events, the more noise
#
# The score adds up over all steps, and so does its noise. Let's make the simulation longer:

# %% figure
def spread_of(run, steps, runs=4000):
    global STEPS
    STEPS = steps
    base = float(exact(rate))
    keys = jax.random.split(jax.random.key(1), runs)
    g = jax.vmap(jax.grad(lambda r, k: run(r, k, base)), (None, 0))(rate, keys)
    return float(g.std())


lengths = [15, 30, 60, 120, 240, 480]
fig, ax = plt.subplots()
for run, color, name in ((lambda r, k, b: weighted(r, k), BLUE, "no baseline"), (with_baseline, ORANGE, "with baseline")):
    ax.loglog(lengths, [spread_of(run, s) for s in lengths], "o-", color=color, label=name)
STEPS = 60
ax.set(xlabel="steps in the simulation", ylabel="spread of one run's gradient")
ax.set_xticks(lengths, lengths)
ax.minorticks_off()
ax.legend()
plt.show()

# %% [markdown]
# A baseline helps, but the noise still grows with the length of the run. Early births have long been forgotten at the end, but their scores still add noise.
#
# This is the general limit of the method: it is best for simulations with few choices that depend on the parameter.
#
# ## Move or weigh?
#
# | | Move the sample (5) | Score function (6) |
# |---|---|---|
# | **The sample is** | continuous | anything |
# | **The result $f$ must be** | continuous | anything |
# | **You need to know** | how to write $x = g(\theta, z)$ | $\log p_\theta(x)$ |
# | **You need the derivative of** | the simulation | only the chances |
# | **Bias** | none | none |
# | **Noise** | usually low | high, and grows with the number of choices |
#
# If both are possible, move the sample. But note the fourth line: the score function never differentiates the simulation itself. So it also works if a part of it is a program that JAX can't look into.
#
# ## Go deeper

# %% deeper Compare the noise of both methods
# For $x$ normal with mean $\theta$ and width 1, and $f = x^2$, the gradient of the average is $2\theta$. Both methods apply:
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
# All three have the average 2. The spreads are 2, 5.5 and 4.2. Now try $f = \sin(20x)$, which changes quickly: moving the sample becomes the noisier method, because it multiplies by the large slope of $f$.

# %% deeper The score appears again
# The average of the *squared* score is called the **Fisher information**. It says how strongly the data react to a parameter, and it gives the error bars in chapter 14. The same quantity that makes a gradient noisy here makes a parameter easy to measure there.

# %% deeper Running the other branch
# If a parameter changes the chance of an event by a small amount $dp$, then in a few runs the event happens where it didn't before. So the gradient is
#
# $$
# \frac{dp}{d\theta} \times (\text{result with the event} - \text{result without it}).
# $$
#
# We can run both and take the difference. This often has much less noise, because the two runs are the same except for one event. *Stochastic automatic differentiation* does this automatically: it picks one event at random and follows the alternative.

# %% deeper When things multiply
# In a branching process, each particle can produce new ones: a nuclear chain reaction, a shower of particles, an epidemic. The same method works: add up the scores of all branchings. In JAX you need an array with a fixed number of places and a mask that says which are in use. Make sure that it never runs full, because lost particles are a bias that no gradient method can repair.
#
# The noise is a bigger problem here, since one early branching affects everything after it. Baselines for each generation help.
