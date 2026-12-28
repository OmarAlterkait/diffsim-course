# title: Uncertainty
# number: 14
# summary: How well do the data know the answer?
# time: 45 minutes
# needs: chapter 13
# hardware: CPU
# part: Using gradients

# %% [markdown]
# A fit gives you the best parameters. But if you repeated the experiment, you would get slightly different ones. How different? A result without an error bar says very little.
#
# The good news: with a differentiable simulation, we already have what we need. The same matrix that gave us good steps in chapter 13 also gives us the **error bars**.

# %% setup

# %% [markdown]
# ## The method
#
# Near the best fit $\hat\theta$, the loss is a parabola (chapter 13). If the loss is a negative log-likelihood, it tells us how probable other values are:
#
# $$
# \mathcal{L}(\theta) \propto e^{-L(\theta)} \approx e^{-\frac{1}{2}(\theta - \hat\theta)^T H\,(\theta - \hat\theta)}.
# $$
#
# This is a normal distribution, and we can read off its width. Its **covariance matrix** is the inverse of the curvature:
#
# $$
# C = H^{-1}, \qquad \text{error of parameter } i = \sqrt{C_{ii}}.
# $$
#
# A narrow valley means a large $H$ and a small error. The entries off the diagonal say how the errors of two parameters are related.
#
# **The curvature from the simulation.** For data with an expected value $\mu_i(\theta)$ and noise $\sigma_i$, the average curvature is
#
# $$
# H = J^T W J, \qquad J_{ij} = \frac{\partial \mu_i}{\partial \theta_j}, \qquad W_{ii} = \frac{1}{\sigma_i^2}.
# $$
#
# This is the **Fisher information**. It has a clear meaning: data tell us much about a parameter if the result reacts strongly to it (large $J$) and the noise is small (large $W$). It doesn't contain the data themselves. So we can compute it **before** the experiment.
#
# **Passing errors on.** If we compute something else from the parameters, $q(\theta)$, a small error moves it along its gradient:
#
# $$
# \text{error of } q = \sqrt{\nabla q^T\,C\,\nabla q}.
# $$
#
# Everything here needs only first derivatives of the simulation, and these we have.
#
# ## Example: the epidemic, for the last time
#
# This is the simulation and the Gauss–Newton fit from chapter 13.

# %%
PEOPLE = 10_000
NAMES = ("spread", "recovery", "start")


def new_cases(logs, days=80):
    """Expected number of new cases on each day."""
    spread, recovery, start = jnp.exp(logs)

    def day(state, _):
        healthy, infected = state
        new = spread * infected * healthy / PEOPLE
        return (healthy - new, infected + new - recovery * infected), new

    return jax.lax.scan(day, (PEOPLE - start, start), None, length=days)[1]


def curvature(logs, days=80):
    J = jax.jacfwd(new_cases)(logs, days)
    return J.T @ (J / new_cases(logs, days)[:, None])


def fit(data, start, steps=8):
    def step(x, _):
        mu = new_cases(x)
        gradient = jax.jacfwd(new_cases)(x).T @ (1 - data / mu)
        return x - jnp.linalg.solve(curvature(x), gradient), None

    return jax.lax.scan(step, start, None, length=steps)[0]


truth = jnp.log(jnp.array([0.4, 0.2, 10.0]))
data = jax.random.poisson(jax.random.key(0), new_cases(truth)).astype(float)
best = fit(data, truth + 0.05)
print("best fit:", jnp.exp(best))

# %% [markdown]
# ## Error bars
#
# The function `curvature` returns the Fisher information $H = J^T W J$. For counts, the noise is $\sigma^2 = \mu$, so $W = 1/\mu$.
#
# ::: exercise Exercise 1: error bars
# Invert the matrix with `jnp.linalg.inv`, and take the square root of the diagonal.
# :::

# %% exercise
def errors(H):
    C = jnp.linalg.inv(H)
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.sqrt(jnp.diag(C))
    # END

# %% check
check("independent parameters", errors(jnp.diag(jnp.array([4.0, 100.0]))), [0.5, 0.1])
check("parameters that act together", errors(jnp.array([[2.0, 1.0], [1.0, 2.0]])), [0.8165, 0.8165])

# %% hint
# `jnp.diag(C)` gives the numbers on the diagonal of a matrix.

# %%
error = errors(curvature(best))
for name, x, e in zip(NAMES, best, error):
    print(f"{name:9} {jnp.exp(x):7.4f} +- {jnp.exp(x) * e:.4f}")

# %% [markdown]
# We fitted logarithms, so the errors are *relative*. We multiply by the value to get the usual error.
#
# ## Is it true?
#
# An error bar makes a promise: in about 68% of all experiments, the truth lies within one error. We can test that. We simulate 1,000 experiments, fit each one, and count.

# %%
experiments = jax.random.poisson(jax.random.key(1), new_cases(truth), (1000, 80)).astype(float)
fits = jax.jit(jax.vmap(lambda n: fit(n, truth)))(experiments)
own_errors = jax.vmap(lambda x: errors(curvature(x)))(fits)
within = jnp.abs(fits - truth) < own_errors
print("            real scatter   from curvature   truth within one error")
for i, name in enumerate(NAMES):
    print(f"{name:9} {fits[:, i].std():12.4f} {error[i]:16.4f} {100 * within[:, i].mean():18.0f} %")

# %% [markdown]
# The promise is kept. The curvature of **one** fit predicts how 1,000 repetitions would scatter. This test is worth doing for each new analysis.
#
# ## Error bars for a prediction
#
# Often we care less about the parameters than about something we compute from them. For example: how many people will catch the disease in total?
#
# Again we need only a derivative, and the formula for passing errors on.
#
# ::: exercise Exercise 2: pass the uncertainty on
# Compute the error for any function `predict` that returns one number. `J` is its gradient.
# :::

# %% exercise
def prediction_error(predict, x, C):
    J = jax.grad(predict)(x)
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.sqrt(J @ C @ J)
    # END

# %% check
C2 = jnp.array([[1.0, -0.9], [-0.9, 1.0]])
check("a sum, with errors that cancel", prediction_error(lambda x: x[0] + x[1], jnp.zeros(2), C2), 0.4472)
check("a difference, with errors that add", prediction_error(lambda x: x[0] - x[1], jnp.zeros(2), C2), 1.9494)

# %% hint
# `J` is a vector here, so `J @ C @ J` is a single number.

# %%
total = lambda logs: new_cases(logs, 300).sum()
C = jnp.linalg.inv(curvature(best))
print(f"total cases: {total(best):.0f} +- {prediction_error(total, best, C):.0f}")
print(f"truth:       {total(truth):.0f}")

# %% [markdown]
# Use the **whole** matrix, not only the diagonal. Parameters that are fitted together have related errors, and these can cancel in a prediction, or add up.
#
# ## What the data can't tell
#
# Now imagine it is day 20, and the epidemic is just beginning. What do we know?

# %%
early = curvature(truth, days=20)
print("relative errors after 20 days:", errors(early))
print("relative errors after 80 days:", errors(curvature(truth)))
growth = lambda logs: jnp.exp(logs[0]) - jnp.exp(logs[1])
e = prediction_error(growth, truth, jnp.linalg.inv(early))
print(f"spread - recovery after 20 days: {growth(truth):.3f} +- {e:.3f}")

# %% [markdown]
# The data say almost nothing about `spread` and `recovery` separately. But they know their **difference** quite well. Early on, the number of cases just grows exponentially, at a rate of *spread − recovery*. An aggressive disease with a fast recovery looks the same as a mild one with a slow recovery.

# %% figure
fig, ax = plt.subplots(figsize=(4.6, 3.8))
angle = np.linspace(0, 2 * np.pi, 200)
circle = np.stack([np.cos(angle), np.sin(angle)])
for days, color in ((32, ORANGE), (40, AQUA), (80, BLUE)):
    C_days = np.linalg.inv(np.asarray(curvature(truth, days), dtype=float))[:2, :2]
    ring = np.linalg.cholesky(C_days) @ circle
    ax.plot(0.4 * (1 + ring[0]), 0.2 * (1 + ring[1]), color=color, label=f"{days} days")
ax.plot(0.4, 0.2, "+", color=INK, ms=8)
ax.set(xlabel="spread", ylabel="recovery", title="values that fit the data about equally well")
ax.legend()
plt.show()

# %% [markdown]
# The region is long and narrow: along it, the difference of the two stays the same. With more days it shrinks. For 20 days, it would reach far beyond this picture.
#
# This happens in almost every real problem: some **combinations** of parameters are well known, others aren't. You recognise it by a very large error, or a matrix that can't be inverted. The directions are the eigenvectors of $H$: a small eigenvalue belongs to a combination that the data don't know.
#
# What to do:
#
# - **Report the combination** that is known, here the growth rate.
# - **Add knowledge** with a prior, as in chapter 12.
# - **Take other data.** Which data would help? You can compute that **before** you take them, because $H$ needs only the simulation, not the data.
#
# ::: exercise Exercise 3: how long do we have to wait?
# How many days of data do we need until the relative error of `spread` falls below 5%?
# :::

# %% exercise
def days_needed(target=0.05):
    for days in range(10, 80):
        # GAP
        #~ error = ...
        # SOLUTION
        error = errors(curvature(truth, days))[0]
        # END
        if error < target:
            return days

# %% check
days = days_needed()
check("precise enough", errors(curvature(truth, days))[0] < 0.05, True)
check("but not a day earlier", errors(curvature(truth, days - 1))[0] >= 0.05, True)

# %% hint
# `curvature(truth, days)` is the information after some days, and `errors` turns it into error bars. `spread` is the first parameter.

# %%
print("days needed:", days_needed(), "  day of the peak:", int(new_cases(truth).argmax()))

# %% [markdown]
# We just **planned an experiment** with derivatives. In the same way, you can choose where to put a sensor or how long to measure.
#
# ## Can I trust these error bars?
#
# They are based on two assumptions:
#
# - **The valley is a parabola** as far as the error reaches. With large errors, this is often not true. Then use a profile or sampling (below).
# - **The model and its noise are right.** The curvature can't know about a mistake in your simulation. A wrong model with many data gives you a tiny error bar around a wrong answer.
#
# And they need an exact gradient. A gradient from a relaxation (chapter 7) can lead to the right fit, and still give wrong error bars.
#
# ## Go deeper

# %% deeper Profile likelihood
# If the valley isn't a parabola, walk along it. Fix one parameter at a value, fit all the others, and note the loss. Repeat for a range of values. The error reaches as far as the loss stays within 0.5 of its minimum. This also gives errors that differ to the left and to the right.

# %% deeper Sampling: Hamiltonian Monte Carlo
# Instead of an error bar, you can ask for a whole collection of parameter sets, each as probable as the data and the prior allow. With this collection you can answer any question, whatever the shape of the valley.
#
# **Hamiltonian Monte Carlo** uses the gradient to do that efficiently: it lets a ball roll through the valley of the loss, gives it a random kick from time to time, and notes where it is. The libraries *BlackJAX* and *NumPyro* work directly with a JAX loss. They need many gradients, thousands or more, and an exact loss without noise.

# %% deeper When the errors are too small
# If the scatter around your fit is larger than the noise you assumed, the error bars are too small. Compute $\chi^2 = \sum (\text{data} - \mu)^2 / \mu$. It should be close to the number of data points minus the number of parameters. If it is much larger, improve the model or the noise. For a rough correction, multiply the errors by $\sqrt{\chi^2 / (\text{points} - \text{parameters})}$.
