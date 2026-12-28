# title: Hard decisions
# number: 7
# summary: Relaxation and straight-through gradients
# time: 50 minutes
# needs: chapters 5 and 6
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# Simulations are full of decisions. Is the signal above threshold? Did the particle hit the wall? Which bin does this value fall into?
#
# JAX gives all of them a gradient of **zero**. If the decision depends on randomness whose chances you know, the score function of chapter 6 already solves the problem. But often it doesn't help: the parameter isn't in the random part, the chances are unknown, or there are so many decisions that the noise is too large.
#
# Then we have to work on the decision itself. There are two common ways:
#
# - **Relaxation:** replace the hard decision with a smooth one.
# - **Straight-through:** keep the hard decision, and use the smooth one only for the gradient.

# %% setup

# %% [markdown]
# ## The method
#
# Every yes-or-no decision can be written with a **margin** $m$, a number that says how far we are from the border. The answer is yes if it is positive:
#
# $$
# \text{decision} = H(m), \qquad H(m) = \begin{cases} 1 & m > 0 \\ 0 & m \le 0 \end{cases}
# $$
#
# The step function $H$ is flat on both sides, so its slope is zero, and it jumps at the border. The average over many random cases is smooth, though. Its true derivative comes only from the cases **right at the border**:
#
# $$
# \frac{d}{d\theta}\,\text{average}[H(m)] = \text{average}\left[\delta(m)\,\frac{\partial m}{\partial \theta}\right].
# $$
#
# Here $\delta$ is an infinitely narrow and infinitely high peak at zero, with area 1. No sample ever lands exactly on it, and that is why autodiff returns zero.
#
# So we replace the peak by one with a **finite width** $T$. That is all relaxation does. It takes a smooth step, such as the sigmoid $\sigma(m/T)$, whose slope is such a peak:
#
# $$
# \delta(m) \;\longrightarrow\; \frac{1}{T}\,\sigma'\!\left(\frac{m}{T}\right).
# $$
#
# - A **wide** peak catches many cases, but also some that are far from the border: a systematic error, the **bias**.
# - A **narrow** peak catches only a few cases: a large random error, the **spread**.
#
# There are two ways to use it. **Relaxation** replaces the step itself, so the simulation changes too. **Straight-through** uses the smooth step only in the derivative.
#
# ## Example: a sensor with a threshold
#
# A sensor receives a signal plus some random noise. If the sum is above 1, it triggers. How often does it trigger, and how does that change with the strength of the signal?
#
# Here, the margin is *signal + noise − 1*.

# %%
def hard_step(margin):
    return jnp.where(margin > 0, 1.0, 0.0)


def trigger_rate(signal, key, step=hard_step, n=100_000):
    """How often the sensor triggers in n tries."""
    noise = jax.random.normal(key, (n,))
    return jnp.mean(step(signal + noise - 1))


def exact(signal):
    return jax.scipy.stats.norm.cdf(signal - 1)


signal, key = 0.5, jax.random.key(0)
print("rate:     simulated %.4f   exact %.4f" % (trigger_rate(signal, key), exact(signal)))
print("gradient: JAX       %.4f   exact %.4f" % (jax.grad(trigger_rate)(signal, key), jax.grad(exact)(signal)))

# %% [markdown]
# The rate is right. But according to JAX, the signal doesn't matter at all, and there is no warning.
#
# ## Why the gradient is zero
#
# Take a single try and keep its noise fixed while you turn up the signal. The sensor stays silent, and at some point it triggers: a **step**. Averaging over a few tries gives a staircase. Only the average over all possible tries is smooth.

# %% figure
signals = jnp.linspace(-2, 4, 600)
fig, axes = plt.subplots(1, 3, sharey=True)
for ax, n in zip(axes, (1, 10, 1000)):
    rates = jax.vmap(lambda s: trigger_rate(s, jax.random.key(3), n=n))(signals)
    ax.plot(signals, exact(signals), color=GREY, ls="--", lw=1.4)
    ax.plot(signals, rates, color=BLUE)
    ax.set(title=f"{n:,} tr{'ies' if n > 1 else 'y'}", xlabel="signal")
axes[0].set_ylabel("trigger rate")
axes[0].text(-1.9, 0.55, "all possible\ntries", color=INK, fontsize=9)
plt.show()

# %% [markdown]
# `jax.grad` measures the slope of the blue curve at one point. That slope is zero everywhere except at the jumps, and a derivative doesn't see jumps. More tries only make the stairs smaller.
#
# So JAX is right about the code we wrote. But we wanted the slope of the dashed curve.
#
# ## First, the score function
#
# In this simple case we know the chances. The sum $x$ of signal and noise is normal, with the signal as its mean. So the score is $x - \text{signal}$, and we can use chapter 6:

# %%
x = signal + jax.random.normal(key, (100_000,))
estimates = hard_step(x - 1) * (x - signal)
print("score function: %.4f +- %.4f" % (estimates.mean(), estimates.std() / 100_000 ** 0.5))
print("exact:          %.4f" % jax.grad(exact)(signal))

# %% [markdown]
# No bias, and little noise for a single decision. If you can do this, do it. The rest of the chapter is for the cases where you can't. We keep the same example, because here we can compare with the exact answer.
#
# ## Relaxation
#
# Now we replace the step with a smooth one, the sigmoid:
#
# $$
# \text{soft} = \sigma\!\left(\frac{\text{margin}}{T}\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
# $$
#
# The **temperature** $T$ sets how soft the decision is. A margin of zero counts as half a trigger. With a small $T$, we are nearly back at the step.
#
# ::: exercise Exercise 1: relax the decision
# Fill in the soft step. `jax.nn.sigmoid` is the function σ.
# :::

# %% exercise
def soft_step(margin, T):
    """Smooth version of `margin > 0`, between 0 and 1."""
    # GAP
    #~ return ...
    # SOLUTION
    return jax.nn.sigmoid(margin / T)
    # END

# %% check
near = jnp.array([-0.1, 0.0, 0.1])
check("half at zero", soft_step(0.0, 0.1), 0.5)
check("more above it", soft_step(0.1, 0.1), 0.7311)
check("hard for a small T", soft_step(near, 0.001), [0, 0.5, 1])

# %% hint
# The larger $T$ is, the less a given margin should matter. So the margin has to be compared with $T$.

# %%
for T in (1.0, 0.3, 0.1):
    soft = lambda margin: soft_step(margin, T)
    print(f"T = {T}: gradient %.4f" % jax.grad(trigger_rate)(signal, key, soft))
print("exact:   gradient %.4f" % jax.grad(exact)(signal))

# %% [markdown]
# The gradient is no longer zero, and it improves as $T$ gets smaller. So why not take a tiny $T$?
#
# ## Choosing the temperature
#
# Move the slider. On the left is the decision, on the right the gradient from 1,000 tries. The bar shows how much it scatters if you repeat everything with new noise.

# %% figure
import plotly.graph_objects as go
from plotly.subplots import make_subplots

one_run = jax.vmap(jax.grad(lambda s, noise, T: soft_step(s + noise - 1, T)), (None, 0, None))
many = jax.scipy.stats.norm.ppf((jnp.arange(200_000) + 0.5) / 200_000)      # evenly spread noise
temperatures = np.geomspace(0.01, 3, 19)
mean, spread = [], []
for T in temperatures:
    g = one_run(signal, many, T)
    mean.append(float(g.mean()))
    spread.append(float(g.std() / 1000 ** 0.5))

x = np.linspace(-2, 2, 301)
target = float(jax.grad(exact)(signal))
start = 9


def moving(i):
    T = temperatures[i]
    return [go.Scatter(x=x, y=np.asarray(soft_step(x, T))),
            go.Scatter(x=[T], y=[mean[i]], error_y=dict(type="data", array=[spread[i]], color=BLUE, thickness=2.5, width=7))]


fig = make_subplots(1, 2, horizontal_spacing=0.13, subplot_titles=("decision", "gradient"))
fig.add_scatter(row=1, col=1, x=[-2, 0, 0, 2], y=[0, 0, 1, 1], mode="lines", line=dict(color=GREY, dash="dash", width=1.5), name="hard")
fig.add_scatter(row=1, col=1, x=x, y=moving(start)[0].y, mode="lines", line=dict(color=BLUE, width=2.5), name="relaxed")
fig.add_scatter(row=1, col=2, x=temperatures[[0, -1]], y=[target, target], mode="lines", line=dict(color=GREY, dash="dash", width=1.5), name="exact")
fig.add_scatter(row=1, col=2, x=temperatures, y=mean, mode="lines", line=dict(color=BLUE, width=1), opacity=0.4, name="average", hoverinfo="skip")
fig.add_scatter(row=1, col=2, x=[temperatures[start]], y=[mean[start]], mode="markers", marker=dict(color=BLUE, size=11),
                error_y=moving(start)[1].error_y, name="estimate")
fig.frames = [go.Frame(name=str(i), data=moving(i), traces=[1, 4]) for i in range(len(temperatures))]
fig.update_xaxes(title="margin", row=1, col=1)
fig.update_xaxes(title="temperature T", type="log", tickvals=[0.01, 0.1, 1], ticktext=["0.01", "0.1", "1"], range=[-2.15, 0.6], row=1, col=2)
fig.update_yaxes(range=[0, 0.5], row=1, col=2)
fig.add_annotation(row=1, col=2, x=np.log10(1.6), y=target, text="exact", showarrow=False, yshift=11, font=dict(color=INK))
fig.update_layout(
    template="plotly_white", height=390, margin=dict(l=40, r=15, t=40, b=45), showlegend=False,
    font=dict(color=INK, size=13),
    sliders=[dict(active=start, currentvalue=dict(prefix="T = "), pad=dict(t=45), steps=[
        dict(label=f"{T:.2g}", method="animate", args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
        for i, T in enumerate(temperatures)])])
fig.show()

# %% [markdown]
# There are two kinds of error, and they pull in opposite directions:
#
# - **Bias:** with a large $T$ the answer is steady but wrong. More tries do not help.
# - **Spread:** with a small $T$ only the few tries with a margin close to zero contribute, each with a large value. The answer is right on average, but noisy.
#
# ::: exercise Exercise 2: find the best temperature
# We repeat the experiment 200 times and get 200 estimates of the gradient. Compute their bias and their spread. Then look at the plot: how does the best temperature change with the number of tries?
# :::

# %% exercise
def errors(estimates, exact):
    """Bias and spread of many estimates of the same number."""
    # GAP
    #~ bias = ...
    #~ spread = ...
    # SOLUTION
    bias = jnp.mean(estimates) - exact
    spread = jnp.std(estimates)
    # END
    return bias, spread

# %% check
three = jnp.array([1.0, 2.0, 3.0])
check("bias", errors(three, 1.5)[0], 0.5)
check("spread", errors(three, 1.5)[1], 0.8165)

# %% hint
# The bias asks how far off the estimates are *on average*. The spread asks how much they differ *from each other*, which is a standard deviation. It doesn't involve the exact value.

# %% figure
def repeat(key, T, n):
    soft = lambda margin: soft_step(margin, T)
    gradient = lambda k: jax.grad(trigger_rate)(signal, k, soft, n)
    return jax.vmap(gradient)(jax.random.split(key, 200))


repeat = jax.jit(repeat, static_argnums=2)
Ts = np.geomspace(0.01, 3, 16)
fig, axes = plt.subplots(1, 2, sharey=True)
for ax, n in zip(axes, (100, 10_000)):
    keys = jax.random.split(jax.random.key(n), len(Ts))
    bias, spread = np.array([errors(repeat(k, T, n), target) for k, T in zip(keys, Ts)]).T
    total = np.sqrt(bias ** 2 + spread ** 2)
    ax.loglog(Ts, np.abs(bias), color=BLUE, lw=1.4, label="bias")
    ax.loglog(Ts, spread, color=ORANGE, lw=1.4, label="spread")
    ax.loglog(Ts, total, color=INK, label="total")
    ax.plot(Ts[total.argmin()], total.min(), "o", color=INK, ms=7)
    ax.set(title=f"{n:,} tries", xlabel="temperature T")
axes[0].set(ylabel="error of the gradient", ylim=(1e-4, 2))
axes[1].legend(loc="upper center")
plt.show()

# %% answer What do you see?
# With more tries, the best temperature (the dot) gets smaller. More tries reduce the spread but not the bias, so you can afford less blur.
#
# The left end of the blue curves is mostly noise: there the bias is too small to be measured with 200 repeats.

# %% [markdown]
# There is no temperature that is right for every problem. $T$ is measured in the units of the margin, so compare it with **how much the margin varies**, which is about 1 here. A good start is between a tenth and a third of that. Then try values a factor of 3 apart, and see where the gradient stops changing before it becomes noisy.
#
# ## Straight-through
#
# Relaxation has a second problem. It changes not only the gradient but also **the simulation itself**, because it allows half a trigger:

# %%
print("hard:      rate %.4f" % trigger_rate(signal, key))
for T in (0.3, 1.0):
    print(f"T = {T}:   rate %.4f" % trigger_rate(signal, key, lambda m: soft_step(m, T)))

# %% [markdown]
# The straight-through trick avoids this. The simulation uses the hard decision, and the gradient comes from the soft one:
#
# $$
# \text{result} = \text{soft} + \text{stop\_gradient}(\text{hard} - \text{soft})
# $$
#
# `jax.lax.stop_gradient` returns its input unchanged but tells JAX to treat it as a constant.
#
# ::: exercise Exercise 3: straight-through
# Write a step whose value is exactly 0 or 1, and whose gradient is that of `soft_step`.
# :::

# %% exercise
def straight_through(margin, T):
    hard = hard_step(margin)
    soft = soft_step(margin, T)
    # GAP
    #~ return ...
    # SOLUTION
    return soft + jax.lax.stop_gradient(hard - soft)
    # END

# %% check
soft_slope = jax.grad(soft_step)(0.1, 0.3)
check("hard value, no", straight_through(-0.1, 0.3), 0)
check("hard value, yes", straight_through(0.1, 0.3), 1)
check("soft gradient", jax.grad(straight_through)(0.1, 0.3), soft_slope)

# %% hint
# Add up the two terms as plain numbers: `soft + (hard - soft)` is `hard`. Which part must JAX not differentiate?

# %% [markdown]
# ## Does it matter? Fit something
#
# Now turn the question around. In an experiment, the sensor triggers 90% of the time. How strong is the signal? The right answer is 2.28.
#
# We follow the gradient of the squared difference, with new noise in every step.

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


# %% figure
truth = 1 + jax.scipy.stats.norm.ppf(0.9)
fig, ax = plt.subplots()
for step, color, name in ((lambda m: soft_step(m, 0.5), BLUE, "relaxed"),
                          (lambda m: straight_through(m, 0.5), ORANGE, "straight-through")):
    path = fit(step)
    ax.plot(path, color=color, label=name)
    print(f"{name:17} ends at {path[-100:].mean():.2f}")
ax.axhline(truth, color=INK, ls="--", lw=1.2, label="true value")
ax.set(xlabel="step", ylabel="signal", title="fits with T = 0.5")
ax.legend(loc="lower right")
plt.show()

# %% [markdown]
# With the same temperature, the relaxed fit ends at the **wrong value**: it matches the data with a simulation that allows half a trigger. The straight-through fit ends at the right one, although its gradient is just as biased.
#
# How can a wrong gradient lead to the right answer? The fit stops when the simulation agrees with the data, and with straight-through that is the *hard* simulation. The gradient only has to point the right way. It sets how fast we get there, not where we end up.
#
# This isn't a guarantee. It works here because there is one parameter and the data can be matched exactly. With several parameters, or data that no setting can match, a biased gradient can stop in the wrong place.
#
# ## Other decisions
#
# The same two ideas work for other lines of code. You only need a smooth stand-in for each:
#
# | Decision | Smooth stand-in |
# |---|---|
# | `x > a` | `sigmoid((x - a) / T)` |
# | `argmax(scores)` | `softmax(scores / T)` |
# | `round(x)`, `floor(x)` | `x` itself, used straight-through |
# | which bin | share the value between neighbouring bins |
# | `a and b` | `soft_a * soft_b` |
#
# ## Which one should I use?
#
# | | Score function (6) | Relaxed | Straight-through |
# |---|---|---|---|
# | **You need** | the chances | a margin | a margin |
# | **The simulation is** | exact | changed | exact |
# | **The gradient is** | right, but noisy for many decisions | biased, or noisy | biased, or noisy |
# | **A fit ends** | at the answer | at a shifted value | often at the answer |
# | **Good for** | few decisions with known chances | smoothing a difficult loss | fitting to real data |
#
# Look for another method if:
#
# - **You know the probability.** Here there is a formula, whose gradient is exact and free of noise. That is the idea of chapter 8.
# - **Half an answer makes no sense**, such as a choice between two chemical reactions. Use the score function.
# - **You need the gradient itself**, for an error bar for example, and not only a direction to follow.
#
# ## Go deeper

# %% deeper Relaxing a random choice: Gumbel-softmax
# To choose one of several options with probabilities $p_i$, add independent Gumbel noise to each $\log p_i$ and take the largest. That gives exactly the right probabilities. The choice is now an `argmax`, so this chapter applies: replace it with a `softmax` at temperature $T$, with or without straight-through.
#
# ```python
# noise = jax.random.gumbel(key, log_p.shape)
# soft_choice = jax.nn.softmax((log_p + noise) / T)
# ```
#
# This has less noise than the score function, but a bias, and it needs a simulation that can handle a mixture of options.

# %% deeper Many decisions in a row
# Here, each try made one decision. A simulation may make thousands, and each one can change what happens next, as in a neuron that fires and resets, or a ball that bounces.
#
# Then a small temperature is worse than noisy. The slope of a sharp sigmoid is large, and along the chain such slopes get multiplied. The gradient can grow until it is useless, or `nan`. So for long chains, a rather large temperature with straight-through is a better start. Neuroscientists, who train networks of firing neurons this way, call it a *surrogate gradient*.

# %% deeper Why the best temperature shrinks so slowly
# For small $T$, the sigmoid blurs the decision over a width of about $T$. To first order the blur cancels on both sides, so the **bias grows like $T^2$**.
#
# The share of tries with a margin close enough to zero to contribute is proportional to $T$, and each contributes a value of about $1/T$. So the variance of one try is about $T \cdot 1/T^2 = 1/T$, and that of $N$ tries is $1/(NT)$.
#
# The squared total error is therefore $a\,T^4 + b/(NT)$, which is smallest at
#
# $$
# T \propto N^{-1/5}.
# $$
#
# With 100 times more tries, the best temperature drops by a factor of only $100^{1/5} \approx 2.5$. Compare this with your plot from exercise 2.

# %% deeper Lowering the temperature during a fit
# A common recipe is to start a relaxed fit with a large $T$, where the loss is smooth, and to lower it step by step. The early steps get you near the answer and the later ones remove the bias. Change `fit` so that $T$ goes from 1 to 0.05. Does the relaxed fit now end at the true value?
