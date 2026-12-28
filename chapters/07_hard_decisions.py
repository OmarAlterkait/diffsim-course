# title: Discontinuities
# number: 7
# summary: Relaxation and straight-through gradients for thresholds and other decisions
# time: 60 minutes
# needs: chapters 5 and 6
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# A detector registers a signal only above a threshold, a particle reflects when it reaches a wall, and a histogram assigns each value to one bin. Such decisions make the result of a simulation discontinuous, and automatic differentiation returns a derivative of zero for a parameter that acts only through them.
#
# If the decision depends on random numbers with known probabilities, the score function of chapter 6 gives an unbiased gradient. It is of no use, however, when the parameter does not enter the probabilities, when these are unknown, or when so many decisions occur that the variance becomes too large. This chapter treats the decision itself. We first derive the derivative of an expected decision, and then two approximations to it, called relaxation and straight-through.

# %% setup

# %% [markdown]
# ## The derivative of an expected decision
#
# Every decision between two outcomes can be expressed by a **margin** $m$, the signed distance from the threshold. The outcome is $H(m)$, where the step function $H$ is 1 for $m > 0$ and 0 otherwise. We consider a margin that depends on a parameter $\theta$ and on random numbers.
#
# For a single run, $H(m)$ is constant except where $m$ passes through zero. Its expectation is nevertheless a smooth function of $\theta$ if the margin has a continuous probability density $\rho(m)$. To write down the derivative we use the delta function, the derivative of $H$, which is defined by $\int \delta(m)\,h(m)\,dm = h(0)$. This gives
#
# $$
# \frac{d}{d\theta}\,\mathbb{E}[H(m)] = \mathbb{E}\!\left[\delta(m)\,\frac{\partial m}{\partial \theta}\right] = \rho(0)\;\mathbb{E}\!\left[\frac{\partial m}{\partial \theta}\,\Big|\,m = 0\right].
# $$
#
# The derivative is the density of samples at the threshold multiplied by the mean rate at which they cross it. This is the contribution of a jump to the general formula of chapter 2. A finite set of samples has, with probability one, no member exactly at $m = 0$, and therefore automatic differentiation of the sample mean returns zero.
#
# ## Relaxation
#
# To estimate the density at the threshold from a finite number of samples, we have to include samples that are merely close to it. **Relaxation** does this by replacing the step function by a smooth function of finite width. A common choice is the sigmoid
#
# $$
# S\!\left(\frac{m}{\tau}\right), \qquad S(z) = \frac{1}{1 + e^{-z}}.
# $$
#
# The width $\tau$ is called the **temperature**, and for $\tau \to 0$ we recover the step. The derivative of the relaxed decision with respect to $m$ is a peak of width $\tau$, height $1/(4\tau)$ and area 1, which takes the place of $\delta(m)$. A large $\tau$ includes samples far from the threshold and causes a bias. For a small $\tau$ only few samples contribute, each with a large value, and the variance is large.
#
# The relaxed gradient is the exact gradient of the relaxed simulation. This simulation differs from the original one, because it permits intermediate outcomes between 0 and 1.
#
# ## Straight-through gradients
#
# The **straight-through** estimator (Bengio et al., 2013) keeps the original simulation and uses the relaxed decision only for the derivative. With `stop_gradient` from chapter 6 it can be written as
#
# $$
# H_\text{st}(m) = S\!\left(\frac{m}{\tau}\right) + \text{stop\_gradient}\!\left[H(m) - S\!\left(\frac{m}{\tau}\right)\right].
# $$
#
# The value of this expression is $H(m)$. The bracket is treated as a constant, so the derivative is that of the first term. The value and the derivative now belong to different functions, and in general there is no loss function of which the result is the gradient. We return to the consequences when we fit a parameter.
#
# ## Example: a detector with a threshold
#
# A detector receives a signal of strength $a$ and adds electronic noise $z$, which follows a normal distribution. We measure both in units of the standard deviation of the noise. The detector triggers if the sum exceeds a threshold of 1, so the margin is $m = a + z - 1$. The trigger rate, by which we mean the probability of a trigger, and its derivative are known exactly:
#
# $$
# \mathbb{E}[H(m)] = \Phi(a - 1), \qquad \frac{d}{da}\,\mathbb{E}[H(m)] = \rho(0) = \frac{1}{\sqrt{2\pi}}\,e^{-(a-1)^2/2},
# $$
#
# where $\Phi$ is the cumulative distribution function of the standard normal distribution. The second equation follows from the general result with $\partial m/\partial a = 1$. For $a = 0.5$ the derivative is 0.3521. The code estimates both quantities from 100,000 samples.

# %%
def hard_step(margin):
    return jnp.where(margin > 0, 1.0, 0.0)


def trigger_rate(signal, key, step=hard_step, n=100_000):
    """Fraction of n samples in which the detector triggers."""
    noise = jax.random.normal(key, (n,))
    return jnp.mean(step(signal + noise - 1))


def exact(signal):
    return jax.scipy.stats.norm.cdf(signal - 1)


signal, key = 0.5, jax.random.key(0)
print("rate:     simulated %.4f   exact %.4f" % (trigger_rate(signal, key), exact(signal)))
print("gradient: JAX       %.4f   exact %.4f" % (jax.grad(trigger_rate)(signal, key), jax.grad(exact)(signal)))

# %% [markdown]
# The trigger rate is correct, but the gradient is zero. Figure 7.1 shows the function that was differentiated. With the random numbers held fixed, the estimated rate is a staircase in $a$, and its slope is zero at every point except the jumps. More samples make the steps smaller but do not change the slope.

# %% figure Estimated trigger rate as a function of the signal strength for 1, 10 and 1,000 samples with fixed random numbers (blue), and its expectation (dashed). The estimates are piecewise constant, although their expectation is smooth.
signals = jnp.linspace(-2, 4, 600)
fig, axes = plt.subplots(1, 3, sharey=True)
for ax, n in zip(axes, (1, 10, 1000)):
    rates = jax.vmap(lambda s: trigger_rate(s, jax.random.key(3), n=n))(signals)
    ax.plot(signals, exact(signals), color=GREY, ls="--", lw=1.4)
    ax.plot(signals, rates, color=BLUE)
    ax.set(title=f"{n:,} sample{'s' if n > 1 else ''}", xlabel="signal")
axes[0].set_ylabel("trigger rate")
axes[0].text(-1.9, 0.55, "expectation", color=INK, fontsize=9)
plt.show()

# %% [markdown]
# ## The score function as a reference
#
# In this example the probabilities are known, so we can apply chapter 6. The sum $x = a + z$ is normally distributed with mean $a$ and standard deviation 1, and its score is $x - a$.

# %%
x = signal + jax.random.normal(key, (100_000,))
estimates = hard_step(x - 1) * (x - signal)
print("score function: %.4f +- %.4f" % (estimates.mean(), estimates.std() / 100_000 ** 0.5))
print("exact:          %.4f" % jax.grad(exact)(signal))

# %% [markdown]
# The estimate is unbiased and has a relative standard error of about 0.5%. Where the probabilities are known and the decisions are few, this estimator is preferable to the approximations that follow. We keep the example because it allows us to compare them with an exact result.
#
# ## The relaxed detector
#
# ::: exercise Exercise 1: The relaxed decision
# Write a function that returns the relaxed decision for a given `margin` and temperature `tau`. The function `jax.nn.sigmoid` computes $S$.
# :::

# %% exercise
def soft_step(margin, tau):
    """Smooth version of `margin > 0`, between 0 and 1."""
    # GAP
    #~ return ...
    # SOLUTION
    return jax.nn.sigmoid(margin / tau)
    # END

# %% check
near = jnp.array([-0.1, 0.0, 0.1])
check("1/2 at the threshold", soft_step(0.0, 0.1), 0.5)
check("larger above the threshold", soft_step(0.1, 0.1), 0.7311)
check("the step function for small tau", soft_step(near, 0.001), [0, 0.5, 1])

# %% hint
# The temperature sets the scale on which the margin is measured.

# %% [markdown]
# We now differentiate the relaxed trigger rate for three temperatures.

# %%
for tau in (1.0, 0.3, 0.1):
    soft = lambda margin: soft_step(margin, tau)
    print(f"tau = {tau}: gradient %.4f" % jax.grad(trigger_rate)(signal, key, soft))
print("exact:   gradient %.4f" % jax.grad(exact)(signal))

# %% [markdown]
# The gradient is no longer zero, and it approaches the exact value as the temperature decreases. The variance, however, increases at the same time. Figure 7.2 shows both effects for estimates from 1,000 samples.

# %% figure Effect of the temperature $\tau$, which the slider changes. Left: hard decision (dashed) and relaxed decision (blue). Right: expected gradient as a function of $\tau$ (thin line), with the standard deviation of an estimate from 1,000 samples as a bar. The dashed line is the exact value.
import plotly.graph_objects as go
from plotly.subplots import make_subplots

one_run = jax.vmap(jax.grad(lambda s, noise, tau: soft_step(s + noise - 1, tau)), (None, 0, None))
many = jax.scipy.stats.norm.ppf((jnp.arange(200_000) + 0.5) / 200_000)      # evenly spaced quantiles of the noise
temperatures = np.geomspace(0.01, 3, 19)
mean, deviation = [], []
for tau in temperatures:
    g = one_run(signal, many, tau)
    mean.append(float(g.mean()))
    deviation.append(float(g.std() / 1000 ** 0.5))

x = np.linspace(-2, 2, 301)
target = float(jax.grad(exact)(signal))
start = 9


def moving(i):
    tau = temperatures[i]
    return [go.Scatter(x=x, y=np.asarray(soft_step(x, tau))),
            go.Scatter(x=[tau], y=[mean[i]], error_y=dict(type="data", array=[deviation[i]], color=BLUE, thickness=2.5, width=7))]


fig = make_subplots(1, 2, horizontal_spacing=0.13, subplot_titles=("decision", "gradient"))
fig.add_scatter(row=1, col=1, x=[-2, 0, 0, 2], y=[0, 0, 1, 1], mode="lines", line=dict(color=GREY, dash="dash", width=1.5), name="hard")
fig.add_scatter(row=1, col=1, x=x, y=moving(start)[0].y, mode="lines", line=dict(color=BLUE, width=2.5), name="relaxed")
fig.add_scatter(row=1, col=2, x=temperatures[[0, -1]], y=[target, target], mode="lines", line=dict(color=GREY, dash="dash", width=1.5), name="exact")
fig.add_scatter(row=1, col=2, x=temperatures, y=mean, mode="lines", line=dict(color=BLUE, width=1.5), opacity=0.7, name="average", hoverinfo="skip")
fig.add_scatter(row=1, col=2, x=[temperatures[start]], y=[mean[start]], mode="markers", marker=dict(color=BLUE, size=11),
                error_y=moving(start)[1].error_y, name="estimate")
fig.frames = [go.Frame(name=str(i), data=moving(i), traces=[1, 4]) for i in range(len(temperatures))]
fig.update_xaxes(title="margin", row=1, col=1)
fig.update_xaxes(title="temperature τ", type="log", tickvals=[0.01, 0.1, 1], ticktext=["0.01", "0.1", "1"], range=[-2.35, 0.6], row=1, col=2)
fig.update_yaxes(range=[0, 0.5], row=1, col=2)
fig.add_annotation(row=1, col=2, x=np.log10(1.6), y=target, text="exact", showarrow=False, yshift=11, font=dict(color=INK))
fig.update_layout(
    template="plotly_white", height=390, margin=dict(l=40, r=15, t=40, b=45), showlegend=False,
    font=dict(color=INK, size=13),
    sliders=[dict(active=start, currentvalue=dict(prefix="τ = "), pad=dict(t=45), steps=[
        dict(label=f"{tau:.2g}", method="animate", args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
        for i, tau in enumerate(temperatures)])])
fig.show()

# %% [markdown]
# At a large temperature the estimates agree closely with each other but not with the exact value, and more samples do not reduce this bias. At a small temperature they are centred on the exact value but scatter widely. The best temperature balances the two errors and therefore depends on the number of samples.
#
# ::: exercise Exercise 2: Bias and standard deviation
# The code after this exercise repeats the experiment 200 times and passes the 200 estimates of the gradient to the function `errors`, together with the exact value. Complete the function so that it returns the bias and the standard deviation of the estimates. Then examine Figure 7.3. How does the best temperature change with the number of samples?
# :::

# %% exercise
def errors(estimates, exact):
    """Bias and standard deviation of many estimates of the same number."""
    # GAP
    #~ bias = ...
    #~ deviation = ...
    # SOLUTION
    bias = jnp.mean(estimates) - exact
    deviation = jnp.std(estimates)
    # END
    return bias, deviation

# %% check
three = jnp.array([1.0, 2.0, 3.0])
check("bias", errors(three, 1.5)[0], 0.5)
check("standard deviation", errors(three, 1.5)[1], 0.8165)

# %% hint
# The bias is the difference between the mean of the estimates and the exact value. The standard deviation measures how much the estimates differ from each other and does not involve the exact value.

# %% figure Absolute bias, standard deviation and total error (the root of the sum of their squares) of the relaxed gradient, estimated from 200 repetitions. The dot marks the temperature with the smallest total error.
def repeat(key, tau, n):
    soft = lambda margin: soft_step(margin, tau)
    gradient = lambda k: jax.grad(trigger_rate)(signal, k, soft, n)
    return jax.vmap(gradient)(jax.random.split(key, 200))


repeat = jax.jit(repeat, static_argnums=2)
taus = np.geomspace(0.01, 3, 16)
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, n in zip(axes, (100, 10_000)):
    keys = jax.random.split(jax.random.key(n), len(taus))
    bias, deviation = np.array([errors(repeat(k, tau, n), target) for k, tau in zip(keys, taus)]).T
    total = np.sqrt(bias ** 2 + deviation ** 2)
    ax.loglog(taus, np.abs(bias), color=BLUE, lw=1.4, label="bias")
    ax.loglog(taus, deviation, color=ORANGE, lw=1.4, label="standard deviation")
    ax.loglog(taus, total, color=INK, label="total")
    ax.plot(taus[total.argmin()], total.min(), "o", color=INK, ms=7)
    ax.set(title=f"{n:,} samples", xlabel=r"temperature $\tau$")
axes[0].set(ylabel="error of the gradient", ylim=(1e-4, 2))
axes[1].legend(loc="upper center")
plt.show()

# %% answer How does the best temperature change?
# It decreases when the number of samples increases. More samples reduce the standard deviation but not the bias, so a smaller temperature becomes affordable. At the left end of the blue curves the bias is too small to be measured with 200 repetitions, and the points show statistical fluctuations.

# %% [markdown]
# The temperature has the units of the margin and must be compared with the standard deviation of the margin, which is 1 here. Values between a tenth and a third of it are a reasonable start. One then varies $\tau$ by factors of 3 and looks for a range in which the gradient no longer changes systematically but is not yet dominated by statistical errors.
#
# ## The straight-through detector
#
# The relaxation changes not only the gradient but also the simulated trigger rate:

# %%
print("hard decision:  rate %.4f" % trigger_rate(signal, key))
for tau in (0.3, 1.0):
    print(f"tau = {tau}:      rate %.4f" % trigger_rate(signal, key, lambda m: soft_step(m, tau)))

# %% [markdown]
# At $\tau = 1$ the relaxed rate is 0.398, whereas the correct rate is 0.309. The straight-through estimator avoids this error.
#
# ::: exercise Exercise 3: The straight-through decision
# Complete the function, whose value must be exactly 0 or 1 and whose derivative must be that of `soft_step`. The variables `hard` and `soft` contain the two versions of the decision.
# :::

# %% exercise
def straight_through(margin, tau):
    hard = hard_step(margin)
    soft = soft_step(margin, tau)
    # GAP
    #~ return ...
    # SOLUTION
    return soft + jax.lax.stop_gradient(hard - soft)
    # END

# %% check
soft_slope = jax.grad(soft_step)(0.1, 0.3)
check("value 0 below the threshold", straight_through(-0.1, 0.3), 0)
check("value 1 above the threshold", straight_through(0.1, 0.3), 1)
check("derivative of the relaxed decision", jax.grad(straight_through)(0.1, 0.3), soft_slope)

# %% hint
# The formula was given in the section on straight-through gradients. `jax.lax.stop_gradient` must enclose the part that JAX should treat as a constant.

# %% [markdown]
# ## Fitting the signal strength
#
# Suppose that the detector is observed to trigger in 90% of all cases, and that we want to infer the signal strength. The exact answer is $a = 1 + \Phi^{-1}(0.9) = 2.28$. We minimise the squared difference between the simulated and the observed rate by gradient descent, with 4,000 new samples in every step, and compare the two methods at the same temperature $\tau = 0.5$.

# %%
def fit(step, start=0.5, steps=300, learning_rate=2.0):
    def loss(signal, key):
        return (trigger_rate(signal, key, step, n=4000) - 0.9) ** 2

    def update(signal, key):
        signal = signal - learning_rate * jax.grad(loss)(signal, key)
        return signal, signal

    keys = jax.random.split(jax.random.key(1), steps)
    _, path = jax.lax.scan(update, start, keys)
    return path

# %% figure Signal strength during a fit to a trigger rate of 90%, with $\tau = 0.5$ for both methods. The relaxed fit converges to a shifted value.
truth = 1 + jax.scipy.stats.norm.ppf(0.9)
fig, ax = plt.subplots()
for step, color, name in ((lambda m: soft_step(m, 0.5), BLUE, "relaxed"),
                          (lambda m: straight_through(m, 0.5), ORANGE, "straight-through")):
    path = fit(step)
    ax.plot(path, color=color, label=name)
    print(f"{name:17} ends at {path[-100:].mean():.2f}")
ax.axhline(truth, color=INK, ls="--", lw=1.2, label="exact value")
ax.set(xlabel="optimisation step", ylabel="signal strength")
ax.legend(loc="lower right")
plt.show()

# %% [markdown]
# Figure 7.4 shows that the relaxed fit converges to 2.71, the value at which the *relaxed* simulation triggers in 90% of all cases. The straight-through fit converges to 2.28, although its gradient has the same kind of bias. The reason is the factor $r - 0.9$ in the gradient of the loss, where $r$ is the simulated rate. With straight-through $r$ is the rate of the original simulation, so the gradient vanishes where this simulation agrees with the data. The bias in the other factor changes the speed of convergence but not the position of this point.
#
# The argument also holds for several parameters, provided that some choice of them reproduces the data exactly. If none does, some differences between model and data remain at the best fit, and a biased gradient shifts the result.
#
# ## Other decisions and choice of method
#
# The same two methods apply to other discontinuous operations, once we have a smooth replacement:
#
# | Operation | Relaxation |
# |---|---|
# | `x > a` | `sigmoid((x - a) / tau)` |
# | `one_hot(argmax(scores))` | `softmax(scores / tau)` |
# | `round(x)`, `floor(x)` | `x`, used straight-through |
# | assignment to a histogram bin | division of the value between neighbouring bins |
# | `a and b` | `soft_a * soft_b` |
#
# The function `softmax` turns a list of numbers $s_i$ into the fractions $e^{s_i}/\sum_j e^{s_j}$, which are positive and add up to 1. `one_hot(i)` is a list with a 1 at position $i$ and zeros elsewhere.
#
# The three estimators of this chapter differ in what they require and in the error that they introduce:
#
# | | Score function | Relaxation | Straight-through |
# |---|---|---|---|
# | **Requires** | probabilities | margin | margin |
# | **Simulation** | unchanged | modified | unchanged |
# | **Gradient** | unbiased; large variance for many decisions | biased | biased |
# | **Result of a fit** | correct | shifted | correct if the data can be matched |
#
# Relaxation remains useful when a smooth loss makes a difficult optimisation easier. Neither approximation is suitable if the gradient itself is the result, for example for error bars. They also fail if an intermediate outcome has no meaning in the simulation, such as a mixture of two chemical reactions. If the probability of the decision is known as a formula, it is better to avoid the random decision altogether, as chapter 8 explains.
#
# ## Further topics

# %% deeper Random choices between several options: Gumbel-softmax
# To choose one of several options with probabilities $p_i$, we can add independent random numbers from the Gumbel distribution to the values $\log p_i$ and take the largest sum. This reproduces the probabilities exactly. The choice is now an `argmax` and can be relaxed with a `softmax`, with or without straight-through (Jang et al., 2017; Maddison et al., 2017):
#
# ```python
# noise = jax.random.gumbel(key, log_p.shape)
# soft_choice = jax.nn.softmax((log_p + noise) / tau)
# ```
#
# The variance is usually smaller than that of the score function, but the gradient is biased, and the simulation must accept a mixture of options as input.

# %% deeper Many decisions in sequence
# In our example each run made one decision. A simulation may make thousands, each of which influences the following ones, as in a neuron that fires and is reset. The derivative then contains products of many slopes of the relaxed step, which are of order $1/\tau$ close to the threshold. At a small temperature these products can grow until the gradient is useless or overflows. For long sequences a rather large temperature in combination with straight-through is a better start. In computational neuroscience, where networks of spiking neurons are trained in this way, the method is known as a *surrogate gradient* (Neftci et al., 2019).

# %% deeper Scaling of the best temperature
# For small $\tau$ the relaxation replaces $\rho(0)$ by an average of $\rho$ over a range of width $\tau$. The contributions linear in $m$ cancel because the peak is symmetric, and the bias is proportional to $\tau^2$. The fraction of samples that contribute is proportional to $\tau$, and each contributes a value of order $1/\tau$. The variance of one sample is therefore of order $\tau \cdot 1/\tau^2 = 1/\tau$, and that of the mean over $N$ samples is of order $1/(N\tau)$.
#
# The mean squared error has the form $\alpha\,\tau^4 + \beta/(N\tau)$ with constants $\alpha$ and $\beta$, and is smallest at
#
# $$
# \tau \propto N^{-1/5}.
# $$
#
# With 100 times as many samples, the best temperature decreases only by a factor of $100^{1/5} \approx 2.5$. Compare this with Figure 7.3.

# %% deeper Decreasing the temperature during a fit
# A relaxed fit can start with a large temperature, at which the loss is smooth, and decrease it step by step. The first steps approach the solution, and the later ones reduce the bias. Change `fit` so that $\tau$ decreases from 1 to 0.05 during the relaxed fit. How close does it come to the exact value?

# %% [markdown]
# ## References
#
# - Y. Bengio, N. Léonard, A. Courville (2013). *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation*. [arXiv:1308.3432](https://arxiv.org/abs/1308.3432). The straight-through estimator.
# - E. Jang, S. Gu, B. Poole (2017). *Categorical Reparameterization with Gumbel-Softmax*. ICLR. [arXiv:1611.01144](https://arxiv.org/abs/1611.01144)
# - C. J. Maddison, A. Mnih, Y. W. Teh (2017). *The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables*. ICLR. [arXiv:1611.00712](https://arxiv.org/abs/1611.00712)
# - E. O. Neftci, H. Mostafa, F. Zenke (2019). *Surrogate Gradient Learning in Spiking Neural Networks*. IEEE Signal Processing Magazine 36(6). [doi:10.1109/MSP.2019.2931595](https://doi.org/10.1109/MSP.2019.2931595)
