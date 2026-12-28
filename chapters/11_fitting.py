# title: Fitting
# number: 11
# summary: Follow the gradient to the parameters
# time: 45 minutes
# needs: chapters 1 to 4
# hardware: CPU
# part: Using gradients

# %% [markdown]
# Now we put gradients to work. We have a simulation with unknown parameters, and data from the real world. Which parameters make the simulation agree with the data?
#
# In chapter 1 we already did this for a throw. Real problems have two complications: the parameters have very **different sizes**, and the data are **noisy**. This chapter gives you a fitting loop that copes with both. The next three chapters improve on it and add error bars.

# %% setup

# %% [markdown]
# ## The method
#
# Fitting means finding the parameters with the smallest loss. Every method based on gradients has the same form:
#
# $$
# \theta \leftarrow \theta - \eta\,P\,\nabla L(\theta).
# $$
#
# $\eta$ is the learning rate, and $P$ rescales the steps. The methods differ in how they choose $P$:
#
# | Method | $P$ |
# |---|---|
# | gradient descent | nothing: the same for all parameters |
# | Adam | one factor per parameter, from the gradients seen so far |
# | Newton, Gauss–Newton (chapter 13) | a full matrix, from the curvature |
#
# **Why do we need it?** Suppose that the loss is a valley with the curvature $H$ along some parameter. A step then multiplies the distance to the minimum by $1 - \eta H$. So
#
# - with $\eta > 2/H$, the distance grows, and the fit **explodes**
# - with $\eta$ much smaller than $1/H$, it hardly changes, and the fit **crawls**.
#
# Different parameters have different curvatures, but there is only one $\eta$. It must be small enough for the steepest direction, and then the flattest one takes about $H_\text{max} / H_\text{min}$ steps. This ratio is called the **condition number**. It decides how hard a fit is.
#
# There are two ways to improve it: **choose better variables**, so that all curvatures are similar, or choose a method with a better $P$. We will do both.
#
# ## Example: an epidemic
#
# A disease spreads in a town of 10,000 people. Each day, healthy people catch it from infected ones, and infected people recover. There are three unknown parameters:
#
# - `spread`: how many people an infected person infects per day
# - `recovery`: the chance to recover per day
# - `start`: how many people were infected on day 0
#
# We will use this example in all of Part 3. It is small, but it behaves like many other simulations: the parameters act together, and the result depends on them in a curved way.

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
data = jax.random.poisson(jax.random.key(0), new_cases(truth)).astype(float)
guess = jnp.array([0.3, 0.1, 30.0])

# %% figure
def draw(fits):
    fig, ax = plt.subplots()
    ax.plot(data, "o", color=GREY, ms=3, label="data")
    for (name, parameters), color in zip(fits.items(), (BLUE, ORANGE)):
        ax.plot(new_cases(parameters), color=color, label=name)
    ax.set(xlabel="day", ylabel="new cases")
    ax.legend()
    plt.show()


draw({"first guess": guess})

# %% [markdown]
# ## The loss
#
# We take the average squared difference between the simulation and the data.
#
# ::: exercise Exercise 1: the loss
# Compute the mean of the squared differences, and divide it by 100 to keep the numbers small.
# :::

# %% exercise
def loss(parameters):
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.mean((new_cases(parameters) - data) ** 2) / 100
    # END

# %% check
check("the first guess", loss(guess), np.mean((np.asarray(new_cases(guess)) - np.asarray(data)) ** 2) / 100)
check("the truth is better", loss(truth) < loss(guess), True)

# %% hint
# `new_cases(parameters)` and `data` both have one number per day.

# %%
print("parameters:", guess)
print("gradient:  ", jax.grad(loss)(guess))

# %% [markdown]
# Look at the sizes. The gradient for `spread` is thousands of times larger than the one for `start`. But `start` has the longest way to go!
#
# With one learning rate for all, we are stuck. A rate that is small enough for `spread` hardly moves `start`:

# %%
def descend(parameters, rate, steps):
    step = lambda p, _: (p - rate * jax.grad(loss)(p), None)
    return jax.lax.scan(step, parameters, None, length=steps)[0]


for rate in (1e-6, 1e-5, 1e-4):
    print(f"rate {rate:.0e}:", descend(guess, rate, 1000))
print("truth:     ", truth)

# %% [markdown]
# ## Give all parameters the same size
#
# First, better variables: we fit something else than the parameters themselves. All of ours are positive, so we fit their **logarithms**. A step of 0.01 then means "change by 1%" for each of them, and they can never become negative.
#
# This is one of the most useful habits in fitting: choose variables for which **a step of the same size means about the same for each**.
#
# ::: exercise Exercise 2: fit the logarithms
# The fit works with `logs`. Turn them back into parameters before you call `loss`.
# :::

# %% exercise
def log_loss(logs):
    # GAP
    #~ return ...
    # SOLUTION
    return loss(jnp.exp(logs))
    # END

# %% check
check("same loss as before", log_loss(jnp.log(guess)), loss(guess), tol=1e-2)

# %% hint
# The inverse of the logarithm is `jnp.exp`.

# %%
print("gradient for the logarithms:", jax.grad(log_loss)(jnp.log(guess)))

# %% [markdown]
# Much better balanced. But how large should the steps be?
#
# ## Adam: steps that adapt
#
# Second, a better method. **Adam** adapts the steps to the gradients. It keeps two running averages for each parameter:
#
# - $m$, the average of the gradient. This smooths out noise.
# - $v$, the average of its square. This tells us how large the gradient usually is.
#
# The step is then
#
# $$
# \text{step} = \text{rate} \times \frac{m}{\sqrt{v} + \epsilon}.
# $$
#
# The size of the gradient cancels. Each step is about as large as `rate`, whatever the units of the loss. The tiny $\epsilon$ prevents a division by zero.
#
# ::: exercise Exercise 3: Adam
# The averages are done for you. Write the step.
# :::

# %% exercise
def adam(loss, x, rate=0.03, steps=500):
    def step(state, i):
        x, m, v = state
        value, g = jax.value_and_grad(loss)(x)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        m_now = m / (1 - 0.9 ** (i + 1))         # both averages start at 0;
        v_now = v / (1 - 0.999 ** (i + 1))       # this corrects for it
        # GAP
        #~ x = ...
        # SOLUTION
        x = x - rate * m_now / (jnp.sqrt(v_now) + 1e-8)
        # END
        return (x, m, v), value

    start = (x, jnp.zeros_like(x), jnp.zeros_like(x))
    (x, _, _), history = jax.lax.scan(step, start, jnp.arange(steps))
    return x, history

# %% check
bowl = lambda x: jnp.sum((x - 1) ** 2)
check("the first step has the size of the rate", adam(bowl, jnp.zeros(2), steps=1)[0], [0.03, 0.03])
check("finds the minimum", adam(bowl, jnp.zeros(2))[0], [1.0, 1.0], tol=0.01)

# %% hint
# Subtract the step from `x`. Use `m_now` and `v_now` in the formula, and `1e-8` for $\epsilon$.

# %%
logs, history = adam(log_loss, jnp.log(guess))
fitted = jnp.exp(logs)
print("fitted:", fitted)
print("truth: ", truth)

# %% figure
draw({"first guess": guess, "fitted": fitted})

# %% [markdown]
# The curve goes through the data. The parameters are close to the truth, but not exactly there. That isn't a mistake: the data are noisy, so another set of data would give a slightly different answer. *How* different is the topic of chapter 14.
#
# In practice, you don't have to write Adam yourself. The library *Optax* has it, along with many others: `optax.adam(0.03)`.
#
# ## Is the fit done?
#
# Always look at the loss during the fit:

# %% figure
fig, ax = plt.subplots()
for rate, color in ((0.003, GREY), (0.03, BLUE), (0.3, ORANGE)):
    ax.semilogy(adam(log_loss, jnp.log(guess), rate)[1], color=color, label=f"rate {rate}")
ax.set(xlabel="step", ylabel="loss")
ax.legend()
plt.show()

# %% [markdown]
# - **Too small:** the loss still falls at the end. The fit isn't done.
# - **About right:** it falls quickly and becomes flat.
# - **Too large:** it jumps around, and may never settle.
#
# With logarithms, a rate between 0.01 and 0.1 is a good start.
#
# ## A checklist
#
# 1. **Check the gradient** (chapter 4).
# 2. **Test with simulated data.** Choose parameters, simulate data, and see if the fit finds them again. If this fails, don't touch the real data.
# 3. **Scale the parameters,** so that equal steps mean about the same.
# 4. **Watch the loss,** and try a rate that is 3 times larger and one 3 times smaller.
# 5. **Start from several points.** They should lead to the same answer.
#
# ## Go deeper

# %% deeper Several valleys
# Gradient descent only goes downhill, so it ends in the nearest valley. Oscillations are the classic trap: if the frequency is a bit off, the curves run out of step, and the loss has a valley for each shift by one period.
#
# What helps: start from many points and keep the best, using `jax.vmap(lambda s: adam(log_loss, s))(starts)`. Or fit a short stretch of the data first and extend it. Or choose a loss that changes smoothly, for example one that compares averages or spectra instead of single points.

# %% deeper When the gradient is noisy
# If the simulation is random, use a **new key in every step**. With the same key, you fit the noise of that key. The fit then doesn't settle at one point but keeps moving around the minimum. Two remedies: lower the rate towards the end, or average the parameters over the last steps.
#
# For a squared loss, remember the trap of chapter 8: use different runs for the average and for its gradient.

# %% deeper Parameters with limits
# Fit a variable without limits, and transform it:
#
# | Limits | Transformation |
# |---|---|
# | above 0 | `exp(z)` or `softplus(z)` |
# | between a and b | `a + (b - a) * sigmoid(z)` |
# | several shares that add up to 1 | `softmax(z)` |
#
# If the best value lies exactly on the limit, `z` runs off to infinity. That is a sign to think about the model again.
