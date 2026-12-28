# title: Gradient-based fitting
# number: 11
# summary: Estimating parameters by minimising a loss
# time: 45 minutes
# needs: chapters 1 to 4
# hardware: CPU
# part: Using gradients

# %% [markdown]
# Part 2 was about obtaining a correct gradient. In this part we use it to estimate the unknown parameters of a simulation from measurements, and to find out how well the measurements determine them.
#
# Chapter 1 solved a small problem of this kind by gradient descent. Realistic problems add two difficulties. The parameters often differ by orders of magnitude, both in size and in their effect on the result, so that no single learning rate suits them all. The data are also noisy, so that even the best parameters do not reproduce them exactly. This chapter deals with the first difficulty, and chapters 12 and 14 with the second.

# %% setup

# %% [markdown]
# ## Gradient descent and the condition number
#
# We measure the disagreement between simulation and data by a loss $L(\theta)$ and look for its minimum with steps $\theta \leftarrow \theta - \eta\,\nabla L(\theta)$. The difficult part is the choice of the learning rate $\eta$.
#
# Consider first a single parameter. Close to the minimum $\hat\theta$, a smooth loss is approximately a parabola, $L(\theta) \approx L(\hat\theta) + \tfrac{1}{2} H (\theta - \hat\theta)^2$, where $H$ is the second derivative, or curvature. Its gradient is $H(\theta - \hat\theta)$, so one step gives
#
# $$
# \theta - \hat\theta \;\leftarrow\; (1 - \eta H)\,(\theta - \hat\theta).
# $$
#
# If $\eta > 2/H$, the factor is below $-1$, and the distance to the minimum grows with every step until the fit diverges. If $\eta$ is much smaller than $1/H$, the factor is close to 1 and the fit makes almost no progress.
#
# With several parameters, the curvature depends on the direction. The learning rate must stay below $2/H_\text{max}$, where $H_\text{max}$ is the largest curvature. In the direction with the smallest curvature $H_\text{min}$, the distance then shrinks by a factor of only about $1 - H_\text{min}/H_\text{max}$ per step, so the fit needs a number of steps of the order of
#
# $$
# \kappa = \frac{H_\text{max}}{H_\text{min}}.
# $$
#
# This ratio is called the **condition number**. If it is large, gradient descent is slow for every choice of the learning rate.
#
# There are two remedies. We can change the variables so that the curvatures become more similar, or we can rescale the steps. The second possibility has the general form
#
# $$
# \theta \leftarrow \theta - \eta\,P\,\nabla L(\theta),
# $$
#
# where the matrix $P$ is called a *preconditioner*. For gradient descent, $P = I$. The Adam method, introduced below, uses one factor per parameter, estimated from previous gradients. The methods of chapter 13 use a full matrix computed from the curvature.
#
# ## Example: an epidemic
#
# The example for all of Part 3 is the *SIR model* of an epidemic, which goes back to Kermack and McKendrick (1927). It divides a population of $N_\text{pop}$ people into the *susceptible*, who can still catch the disease, the *infected*, who can pass it on, and the *recovered*, who are immune. Their numbers on day $t$ are $S_t$, $I_t$ and $R_t$.
#
# Per day, an infected person has on average $\beta$ contacts that would transmit the disease. Only a fraction $S_t/N_\text{pop}$ of them are with people who are still susceptible, so the number of new cases on day $t$ is
#
# $$
# c_t = \beta\,I_t\,\frac{S_t}{N_\text{pop}}.
# $$
#
# On the same day, a fraction $\gamma$ of the infected recover:
#
# $$
# S_{t+1} = S_t - c_t, \qquad I_{t+1} = I_t + c_t - \gamma I_t, \qquad R_{t+1} = R_t + \gamma I_t.
# $$
#
# The sum of the three is constant, so the program needs to keep only $S$ and $I$. There are three unknown parameters:
#
# - the **transmission rate** $\beta$, in units of 1/day,
# - the **recovery rate** $\gamma$, also in 1/day, so that a person is infectious for $1/\gamma$ days on average,
# - the initial number of infected people $I_0$, with everybody else susceptible.
#
# An infected person therefore infects about $\beta/\gamma$ others at the beginning. This ratio, written $R_0$, is the *basic reproduction number*, and the epidemic grows if it exceeds 1. We use $\beta = 0.4$, $\gamma = 0.2$ and $I_0 = 10$ in a town of 10,000 people, so that $R_0 = 2$.
#
# The model is deterministic, and describes the limit of a large population. The only randomness that we include is in the data, where we assume that the number of cases reported each day fluctuates around $c_t$ according to a Poisson distribution (chapter 12). The next cell simulates 80 days, generates one set of data, and defines a first guess with $R_0 = 3$.

# %%
POPULATION, DAYS = 10_000, 80


def new_cases(parameters, days=DAYS):
    """Number of new cases c_t on each day, from the SIR model."""
    beta, gamma, I0 = parameters

    def day(state, _):
        S, I = state
        new = beta * I * S / POPULATION
        return (S - new, I + new - gamma * I), new

    return jax.lax.scan(day, (POPULATION - I0, I0), None, length=days)[1]


truth = jnp.array([0.4, 0.2, 10.0])                          # beta, gamma, I0
data = jax.random.poisson(jax.random.key(0), new_cases(truth)).astype(float)
guess = jnp.array([0.3, 0.1, 30.0])

# %% figure The simulated data and the SIR model at the first guess, $\beta = 0.3$, $\gamma = 0.1$, $I_0 = 30$.
def draw(curves):
    fig, ax = plt.subplots()
    ax.plot(data, "o", color=GREY, ms=3, label="data")
    for (name, parameters), color in zip(curves.items(), (BLUE, ORANGE)):
        ax.plot(new_cases(parameters), color=color, label=name)
    ax.set(xlabel="day", ylabel="new cases per day")
    ax.legend()
    plt.show()


draw({"first guess": guess})

# %% [markdown]
# The number of cases first grows exponentially, and then declines when susceptible people become scarce. The first guess has the right shape, but its peak is too high and comes about four days too early.
#
# ## The loss
#
# As a loss we take the mean squared difference between the simulated curve and the data. We divide it by 100, which only keeps the printed values small.
#
# ::: exercise Exercise 1: The mean squared difference
# Write a function that takes the three parameters, runs the simulation, and returns the mean over the days of the squared difference from `data`, divided by 100.
# :::

# %% exercise
def loss(parameters):
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.mean((new_cases(parameters) - data) ** 2) / 100
    # END

# %% check
check("loss at the first guess", loss(guess), np.mean((np.asarray(new_cases(guess)) - np.asarray(data)) ** 2) / 100)
check("lower loss at the true parameters", loss(truth) < loss(guess), True)

# %% hint
# `new_cases(parameters)` and `data` are arrays with one entry per day, so you can subtract them directly.

# %% [markdown]
# We compute the gradient at the first guess.

# %%
print("parameters:", guess)
print("gradient:  ", jax.grad(loss)(guess))

# %% [markdown]
# The component for $\beta$ is almost a thousand times larger than the one for $I_0$, although $\beta$ has to change by only 0.1 and $I_0$ by about 20. In gradient descent both are multiplied by the same learning rate. The next cell takes 1,000 steps with three different rates.

# %%
def descend(parameters, rate, steps):
    step = lambda p, _: (p - rate * jax.grad(loss)(p), None)
    return jax.lax.scan(step, parameters, None, length=steps)[0]


for rate in (1e-6, 1e-5, 1e-4):
    print(f"rate {rate:.0e}:", descend(guess, rate, 1000))
print("truth:     ", truth)

# %% [markdown]
# None of the rates works. The two smaller ones leave $I_0$ practically at its starting value. The largest one exceeds the limit $2/H_\text{max}$, and has led to values with $\gamma > \beta$, for which the epidemic does not grow at all.
#
# ## Choosing the variables
#
# The first remedy is to fit variables for which a step of the same size has a similar effect. All three parameters here are positive and have a natural scale of their own, so their *logarithms* are a good choice. A step of 0.01 in $\log\theta$ changes the parameter by about 1%, whatever its size, and the parameter can never become negative.
#
# By the chain rule, $\partial L/\partial \log\theta = \theta\,\partial L/\partial\theta$. The large derivative with respect to $\beta$ is multiplied by 0.3, and the small one with respect to $I_0$ by 30.
#
# ::: exercise Exercise 2: The loss as a function of the logarithms
# Write a function that takes the array `logs` with the logarithms of the three parameters and returns the loss of the corresponding parameters.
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
# `loss` expects the parameters themselves, so the logarithm has to be undone first.

# %% [markdown]
# We compare the gradients, and also the condition numbers at the true parameters. The function `jax.hessian` returns the matrix of second derivatives, whose largest and smallest eigenvalues are $H_\text{max}$ and $H_\text{min}$.

# %%
print("gradient for the logarithms:", jax.grad(log_loss)(jnp.log(guess)))
print("condition number, parameters: %.1e" % jnp.linalg.cond(jax.hessian(loss)(truth)))
print("condition number, logarithms: %.1e" % jnp.linalg.cond(jax.hessian(log_loss)(jnp.log(truth))))

# %% [markdown]
# The components now have similar sizes, and the condition number has decreased from about 2.5 million to 4,000. This is a large improvement, but gradient descent would still need thousands of steps.
#
# ## Adam
#
# The second remedy is to rescale the steps. **Adam** (Kingma and Ba, 2015) does this separately for each parameter, using the gradients $g$ from the previous steps. It maintains two running averages:
#
# $$
# m \leftarrow 0.9\,m + 0.1\,g, \qquad v \leftarrow 0.999\,v + 0.001\,g^2.
# $$
#
# The first averages the gradient over about the last 10 steps, which suppresses noise and oscillations. The second averages its square over about the last 1,000 steps, so $\sqrt{v}$ is a typical magnitude of the gradient. Both start at zero, and after $i$ steps their weights add up to only $1 - 0.9^i$ and $1 - 0.999^i$. Dividing by these sums gives the corrected averages $\hat m$ and $\hat v$, and the step is
#
# $$
# \theta \leftarrow \theta - \eta\,\frac{\hat m}{\sqrt{\hat v} + \epsilon},
# $$
#
# where the small number $\epsilon = 10^{-8}$ prevents a division by zero.
#
# The magnitude of the gradient cancels in this ratio. Each parameter moves by about $\eta$ per step as long as its gradient keeps the same sign, and by less if the sign alternates. The learning rate therefore has the units of the parameter, which is why Adam does not replace a good choice of variables. A step of 0.03 is large for $\gamma = 0.1$ and negligible for $I_0 = 30$, whereas in the logarithm it means 3% for both.
#
# ::: exercise Exercise 3: The Adam step
# The function below already computes $\hat m$ and $\hat v$ as `m_hat` and `v_hat`. Add the line that updates the parameters `x`. The argument `rate` is $\eta$.
# :::

# %% exercise
def adam(loss, x, rate=0.03, steps=1000):
    """Minimise the loss, starting from x. Returns the final x and the loss at each step."""
    def step(state, i):
        x, m, v = state
        value, g = jax.value_and_grad(loss)(x)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        m_hat = m / (1 - 0.9 ** (i + 1))
        v_hat = v / (1 - 0.999 ** (i + 1))
        # GAP
        #~ x = ...
        # SOLUTION
        x = x - rate * m_hat / (jnp.sqrt(v_hat) + 1e-8)
        # END
        return (x, m, v), value

    start = (x, jnp.zeros_like(x), jnp.zeros_like(x))
    (x, _, _), history = jax.lax.scan(step, start, jnp.arange(steps))
    return x, history

# %% check
quadratic = lambda x: jnp.sum((x - 1) ** 2)
check("the first step has the size of the rate", adam(quadratic, jnp.zeros(2), steps=1)[0], [0.03, 0.03])
check("the minimum of a quadratic", adam(quadratic, jnp.zeros(2))[0], [1.0, 1.0], tol=0.01)

# %% hint
# Translate the last formula, with `m_hat` for $\hat m$, `v_hat` for $\hat v$ and `1e-8` for $\epsilon$.

# %% [markdown]
# We now fit the logarithms with Adam, starting from the first guess.

# %%
logs, history = adam(log_loss, jnp.log(guess))
fitted = jnp.exp(logs)
print("fitted:", fitted)
print("truth: ", truth)

# %% figure The data, the model at the first guess, and the model fitted with Adam.
draw({"first guess": guess, "fitted": fitted})

# %% [markdown]
# Figure 11.2 shows that the fitted curve describes the data well. The parameters nevertheless differ from the true values, $\beta$ by about 4%, $\gamma$ by 7% and $I_0$ by 11%, because the noise in the data shifts the minimum of the loss. Chapter 12 repeats the experiment many times to see how large such deviations are, and chapter 14 predicts them from a single fit.
#
# In practice, you can use the implementation in the library *Optax*, `optax.adam`.
#
# ## Monitoring convergence
#
# The history of the loss shows whether a fit has converged and whether the learning rate was suitable. Figure 11.3 compares three rates.

# %% figure The loss during the fit with Adam for three learning rates. The vertical axis is logarithmic.
fig, ax = plt.subplots()
for rate, color in ((0.003, GREY), (0.03, BLUE), (0.3, ORANGE)):
    ax.semilogy(adam(log_loss, jnp.log(guess), rate)[1], color=color, label=f"rate {rate}")
ax.set(xlabel="step", ylabel="loss")
ax.legend()
plt.show()

# %% [markdown]
# With the smallest rate the loss is still decreasing after 1,000 steps, so the fit has not converged. With the intermediate rate it levels off at the minimum. The largest rate comes close to the minimum early, but the loss repeatedly jumps up again, and the result depends on the step at which we stop. For logarithms, rates between 0.01 and 0.1 are a reasonable first choice.
#
# Even if the loss has stopped decreasing, the result can be wrong. For a new problem we recommend the following procedure.
#
# 1. Test the gradient as in chapter 4.
# 2. Fit simulated data first, generated from known parameters, and see whether the fit recovers them within the expected errors.
# 3. Scale the parameters, so that steps of equal size have similar effects.
# 4. Follow the loss, and repeat the fit with a learning rate three times larger and three times smaller.
# 5. Start from several points, to see whether they lead to the same minimum.
#
# ## Further topics

# %% deeper Local minima
# Gradient descent finds a **local minimum**, a point with a lower loss than its surroundings, and there may be a lower one elsewhere. Oscillating data are the standard example. If the frequency in the model is slightly wrong, the simulated oscillation drifts out of phase with the data, and the loss has a local minimum for every shift by a full period. Geophysicists call this *cycle skipping* (chapter 17).
#
# We can start from many points at once with `jax.vmap(lambda s: adam(log_loss, s))(starts)` and keep the best result, or fit a short interval of the data first and then extend it. A loss that varies more smoothly also helps, for example one that compares averages or spectra instead of individual points.

# %% deeper Simulations with random numbers
#
# If the simulation uses random numbers, we can draw new ones in every step. The gradient is then an unbiased estimate, provided that the methods of Part 2 were used where necessary, and the parameters fluctuate around the minimum. They settle only if the learning rate decreases during the fit. This is *stochastic gradient descent* (Bottou et al., 2018).
#
# With the same key in every step, the loss is an ordinary function, and the fit converges to a definite point. This is the minimum for one particular set of random numbers, and differs from that of the expected loss by an amount that decreases as $1/\sqrt{N}$ with the number of samples $N$. The approach is known as *sample average approximation*. To see whether $N$ is large enough, repeat the fit with a different key.
#
# If the loss contains the square of an average over random runs, use independent runs for the average and for its derivative (chapter 8).

# %% deeper Parameters with limits
# Parameters that are restricted to a range can be written as a function of a variable $z$ without limits, which is then fitted:
#
# | Range | Transformation |
# |---|---|
# | above 0 | `exp(z)` or `softplus(z)` |
# | between a and b | `a + (b - a) * sigmoid(z)` |
# | several fractions that add up to 1 | `softmax(z)` |
#
# If the minimum lies on the limit itself, $z$ grows without bound during the fit. The data then prefer a value at or beyond the edge of the allowed range, and the model may not be adequate.

# %% [markdown]
# ## References
#
# - D. P. Kingma, J. Ba (2015). *Adam: A Method for Stochastic Optimization*. ICLR. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
# - J. Nocedal, S. J. Wright (2006). *Numerical Optimization*, 2nd ed. Springer. [doi:10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5). The standard textbook for this chapter and chapter 13.
# - L. Bottou, F. E. Curtis, J. Nocedal (2018). *Optimization Methods for Large-Scale Machine Learning*. SIAM Review 60(2), 223–311. [doi:10.1137/16M1080173](https://doi.org/10.1137/16M1080173). Fits with noisy gradients.
# - W. O. Kermack, A. G. McKendrick (1927). *A Contribution to the Mathematical Theory of Epidemics*. Proc. R. Soc. A 115, 700–721. [doi:10.1098/rspa.1927.0118](https://doi.org/10.1098/rspa.1927.0118). The origin of the SIR model.
