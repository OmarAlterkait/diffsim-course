# title: Likelihoods
# number: 12
# summary: Deriving the loss from the statistical noise in the data
# time: 45 minutes
# needs: chapter 11
# hardware: CPU
# part: Using gradients

# %% [markdown]
# In chapter 11 we minimised the squared difference between the simulation and the data, without giving a reason for this choice. It is not obvious that a day with 5 cases should be treated in the same way as a day with 300.
#
# If we know how the data fluctuate around the prediction, we can compute how probable the observed data are for any values of the parameters, and choose the values for which this probability is largest. The loss then follows from the distribution of the noise. The same formulation tells us how to include what we already know about a parameter, and it is the basis for the uncertainties in chapter 14.

# %% setup

# %% [markdown]
# ## Maximum likelihood
#
# Let $n_1, n_2, \dots$ be the measured values. For parameters $\theta$, the simulation predicts the expected value $\mu_i(\theta)$ of each measurement, and the measured value fluctuates around it with a known distribution $p(n_i \mid \mu_i)$. As before, $p$ denotes a probability for discrete data and a probability density for continuous data. If the measurements are *independent*, the probability of all of them together is the product
#
# $$
# \mathcal{L}(\theta) = \prod_i p\big(n_i \mid \mu_i(\theta)\big).
# $$
#
# Regarded as a function of $\theta$ for the data that were actually observed, $\mathcal{L}$ is called the **likelihood**. It is a probability of the data, and does not give the probability that $\theta$ has a certain value. The parameters that maximise it are the **maximum likelihood estimate** $\hat\theta$.
#
# For the computation we take the logarithm, which turns the product into a sum, and change the sign, so that the best parameters minimise the result. Neither operation moves the position of the optimum. The loss is the **negative log-likelihood**
#
# $$
# L(\theta) = -\log \mathcal{L}(\theta) = -\sum_i \log p\big(n_i \mid \mu_i(\theta)\big).
# $$
#
# Terms that do not depend on $\theta$ only shift the loss by a constant and can be omitted.
#
# ## Normal noise and least squares
#
# Suppose that each measurement has a normal distribution with mean $\mu_i(\theta)$ and standard deviation $\sigma_i$. Its density is
#
# $$
# p(n_i \mid \mu_i) = \frac{1}{\sqrt{2\pi}\,\sigma_i}\,e^{-(n_i - \mu_i)^2 / 2\sigma_i^2},
# $$
#
# and the negative logarithm gives
#
# $$
# L(\theta) = \sum_i \frac{\big(n_i - \mu_i(\theta)\big)^2}{2\sigma_i^2} + \text{constant},
# $$
#
# provided that the $\sigma_i$ do not depend on $\theta$. (If they do, the terms $\log \sigma_i(\theta)$ must be kept.) The sum of squares from chapter 11 is therefore the correct loss for independent normal noise with the *same* standard deviation at every point. If the standard deviations differ, each point is divided by its own variance.
#
# ## Poisson noise
#
# Many measurements are counts, such as detected photons, radioactive decays or reported cases. If there are many independent opportunities for an event and each has a small probability, the number of events $n$ follows the *Poisson distribution*. With the expected number $\mu$,
#
# $$
# p(n \mid \mu) = \frac{\mu^n e^{-\mu}}{n!}.
# $$
#
# Its variance equals its mean, so a count fluctuates by about $\sqrt{\mu}$. Taking the negative logarithm, and omitting $\log n!$ because it does not depend on the parameters, we obtain the loss
#
# $$
# L(\theta) = \sum_i \big(\mu_i(\theta) - n_i \log \mu_i(\theta)\big).
# $$
#
# Its relation to least squares becomes clear if we differentiate both losses:
#
# $$
# \frac{\partial L}{\partial \theta} = \sum_i \frac{\mu_i - n_i}{\sigma_i^2}\,\frac{\partial \mu_i}{\partial \theta} \quad\text{(normal)}, \qquad
# \frac{\partial L}{\partial \theta} = \sum_i \frac{\mu_i - n_i}{\mu_i}\,\frac{\partial \mu_i}{\partial \theta} \quad\text{(Poisson)}.
# $$
#
# In each case, the difference between model and data is divided by the variance of the measurement, which is $\mu_i$ for a Poisson count.
#
# ## Prior knowledge
#
# Knowledge about a parameter from other sources can be expressed as a probability distribution $p(\theta)$, called the **prior**. Bayes' theorem combines it with the likelihood into the **posterior**, the probability distribution of the parameters given the data $n$:
#
# $$
# p(\theta \mid n) = \frac{\mathcal{L}(\theta)\,p(\theta)}{p(n)}.
# $$
#
# The posterior is a probability distribution for $\theta$, which the likelihood alone is not. The denominator does not depend on $\theta$, so the prior contributes one additional term to the loss:
#
# $$
# L(\theta) = -\log\mathcal{L}(\theta) - \log p(\theta).
# $$
#
# The minimum of this loss is the maximum of the posterior and is known as the **maximum a posteriori** (MAP) estimate. For a constant prior it coincides with the maximum likelihood estimate.
#
# ## Example: the epidemic with Poisson noise
#
# We return to the SIR model of chapter 11, with the transmission rate $\beta$, the recovery rate $\gamma$ and the initial number of infected people $I_0$. The simulated number of new cases on day $i$ is $\mu_i(\theta)$, and we assume that the reported numbers are independent Poisson counts with these expected values.

# %%
POPULATION, DAYS = 10_000, 80


def new_cases(parameters, days=DAYS):
    """Number of new cases on each day, from the SIR model of chapter 11."""
    beta, gamma, I0 = parameters

    def day(state, _):
        S, I = state
        new = beta * I * S / POPULATION
        return (S - new, I + new - gamma * I), new

    return jax.lax.scan(day, (POPULATION - I0, I0), None, length=days)[1]


truth = jnp.array([0.4, 0.2, 10.0])                          # beta, gamma, I0
expected = new_cases(truth)
data = jax.random.poisson(jax.random.key(0), expected).astype(float)

# %% figure The expected number of new cases, one set of simulated data, and the range that contains the central 95% of the Poisson counts on each day.
fig, ax = plt.subplots()
many = jax.random.poisson(jax.random.key(1), expected, (500, DAYS))
ax.fill_between(range(DAYS), *np.percentile(many, [2.5, 97.5], axis=0), color=BLUE, alpha=0.25, lw=0, label="95% range")
ax.plot(expected, color=BLUE, label="expected")
ax.plot(data, "o", color=INK, ms=3, label="data")
ax.set(xlabel="day", ylabel="new cases per day")
ax.legend()
plt.show()

# %% [markdown]
# At the peak, where about 360 cases are expected, the standard deviation is $\sqrt{360} \approx 19$, and a deviation of 10 cases carries little information. In the first days only a few cases are expected, and the same deviation would be very improbable. The unweighted sum of squares gives both the same importance.
#
# ::: exercise Exercise 1: The Poisson loss
# Write a function that returns $\sum_i (\mu_i - n_i \log \mu_i)$. The arguments `mu` and `n` are arrays with the expected and the observed number of cases on each day.
# :::

# %% exercise
def poisson_loss(mu, n):
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.sum(mu - n * jnp.log(mu))
    # END

# %% check
check("a sum over two days", poisson_loss(jnp.array([1.0, 2.0]), jnp.array([3.0, 2.0])), 1.613706)
check("zero gradient where mu equals n", jax.grad(poisson_loss)(jnp.array([7.0]), jnp.array([7.0])), [0.0])

# %% hint
# `jnp.log` is the natural logarithm and acts on each entry. `jnp.sum` adds up the days.

# %% [markdown]
# ## Comparison of the two losses
#
# To see how much the choice of the loss matters, we generate 200 sets of data from the same true parameters, and fit each once with the sum of squares and once with the Poisson likelihood. The better loss is the one whose estimates fluctuate less around the true values.
#
# ::: exercise Exercise 2: The loss of the fit
# As in chapter 11, we fit the logarithms of the parameters. Write the function `likelihood_loss`, which takes the logarithms `logs` and the data `n`, runs the simulation, and returns the Poisson loss.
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
check("the loss at the true parameters", likelihood_loss(jnp.log(truth), data), poisson_loss(expected, data), tol=1e-2)

# %% hint
# The function `squared_loss` has the same structure. Only the comparison between `new_cases(...)` and `n` differs.

# %% [markdown]
# The fit uses Adam from chapter 11, with a learning rate that decreases to zero so that the parameters settle at the minimum. We print the mean and the standard deviation of the 200 estimates.

# %%
def adam(loss, x, rate=0.03, steps=3000):
    """Adam from chapter 11, with a learning rate that decreases linearly to zero."""
    def step(state, i):
        x, m, v = state
        g = jax.grad(loss)(x)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g ** 2
        m_hat, v_hat = m / (1 - 0.9 ** (i + 1)), v / (1 - 0.999 ** (i + 1))
        x = x - rate * (1 - i / steps) * m_hat / (jnp.sqrt(v_hat) + 1e-8)
        return (x, m, v), None

    start = (x, jnp.zeros_like(x), jnp.zeros_like(x))
    return jax.lax.scan(step, start, jnp.arange(steps))[0][0]


def fit(loss, n):
    guess = jnp.log(jnp.array([0.38, 0.18, 12.0]))
    return jnp.exp(adam(lambda logs: loss(logs, n), guess))


repeats = jax.random.poisson(jax.random.key(2), expected, (200, DAYS)).astype(float)
squared = jax.jit(jax.vmap(lambda n: fit(squared_loss, n)))(repeats)
poisson = jax.jit(jax.vmap(lambda n: fit(likelihood_loss, n)))(repeats)
print("                       beta     gamma       I0")
for name, fits in (("squares", squared), ("Poisson", poisson)):
    print(f"{name:9} mean      %.4f    %.4f   %6.2f" % tuple(fits.mean(0)))
    print(f"{'':9} std. dev. %.4f    %.4f   %6.2f" % tuple(fits.std(0)))
print("truth               %.4f    %.4f   %6.2f" % tuple(truth))

# %% figure The estimates of the three parameters from 200 simulated experiments, fitted with the sum of squares (grey) and with the Poisson likelihood (blue). The dashed lines mark the true values.
fig, axes = plt.subplots(1, 3)
for ax, i, name in zip(axes, range(3), (r"$\beta$", r"$\gamma$", "$I_0$")):
    bins = np.linspace(*np.percentile(squared[:, i], [0.5, 99.5]), 14)
    ax.hist(squared[:, i], bins, color=GREY, alpha=0.5, label="sum of squares")
    ax.hist(poisson[:, i], bins, histtype="step", color=BLUE, lw=2, label="Poisson likelihood")
    ax.axvline(truth[i], color=INK, ls="--", lw=1.2)
    ax.set(xlabel=name, yticks=[])
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
plt.show()

# %% [markdown]
# For both losses, the mean of the estimates agrees with the true values within about 1.5 standard errors, so neither shows a bias. The standard deviations are 1.3 to 1.5 times larger for the sum of squares. Since they are inversely proportional to the square root of the amount of data, we would need about twice as many data to compensate for the less suitable loss.
#
# This is expected. The **Cramér-Rao bound** of statistics gives the smallest variance that any unbiased estimator can have, and if the noise is described correctly, the maximum likelihood estimate reaches it in the limit of many data (Wasserman, 2004). Chapter 14 computes this bound.
#
# ## Including a prior
#
# Suppose that earlier studies found a recovery rate of $\gamma = 0.20 \pm 0.01$ per day. As a prior we use a normal distribution for $\gamma$ with this mean and standard deviation, and a constant for the other two parameters. Its negative logarithm is, up to a constant,
#
# $$
# -\log p(\theta) = \frac{(\gamma - 0.20)^2}{2 \times 0.01^2}.
# $$
#
# ::: exercise Exercise 3: A prior on the recovery rate
# Compute this term as `prior`. The function adds it to the Poisson loss, so that its minimum is the MAP estimate.
# :::

# %% exercise
def loss_with_prior(logs, n):
    gamma = jnp.exp(logs[1])
    # GAP
    #~ prior = ...
    # SOLUTION
    prior = (gamma - 0.20) ** 2 / (2 * 0.01 ** 2)
    # END
    return likelihood_loss(logs, n) + prior

# %% check
shifted = jnp.log(jnp.array([0.4, 0.22, 10.0]))
check("a deviation of two sigma adds 2 to the loss", loss_with_prior(shifted, data) - likelihood_loss(shifted, data), 2.0, tol=0.02)

# %% hint
# The whole product `2 * 0.01 ** 2` belongs in the denominator, so it needs brackets in Python.

# %% [markdown]
# The prior acts like one additional measurement. For normal distributions, the inverse variances add. According to the table above, 80 days of data determine $\gamma$ with a standard deviation of about 0.006, which the prior reduces to $(1/0.006^2 + 1/0.01^2)^{-1/2} \approx 0.005$. The gain is small, because the data already contain more information than the prior. After only 20 days the prior makes a large difference, as chapter 14 shows.
#
# ## Choosing a noise model
#
# The table lists the loss per data point, up to constants, for common types of data. The model value is $\mu$ and the measured value is $n$.
#
# | Data | Distribution | Loss per point |
# |---|---|---|
# | measured value with known standard deviation $\sigma$ | normal | $(n - \mu)^2 / 2\sigma^2$ |
# | number of independent events | Poisson | $\mu - n \log \mu$ |
# | one event that happens or not, with probability $q$ | Bernoulli | $-\log q$ if it happens, $-\log(1 - q)$ if not |
# | measured value with occasional large outliers of typical width $\sigma$ | Cauchy, or another with heavy tails | $\log\big(1 + (n - \mu)^2 / \sigma^2\big)$ |
#
# The table assumes independent measurements. If normally distributed measurements are correlated, with a covariance matrix $\Sigma$, the loss becomes $\tfrac{1}{2}\,r^\top \Sigma^{-1} r$, where $r$ is the vector of differences $n - \mu$.
#
# After a fit, the assumption about the noise should be tested. We divide the differences by the expected standard deviation, which for Poisson data gives $(n - \mu)/\sqrt{\mu}$. These *normalised residuals* (not related to the residuals of reverse mode in chapter 2) should show no pattern, and unless the counts are very small, about 95% of them should lie between $-2$ and 2. If not, either the simulation or the noise model is inadequate.
#
# ## Further topics

# %% deeper Large counts
# For large counts, the Poisson loss approaches a weighted sum of squares. Let $\mu = n + \delta$ with $\delta$ much smaller than $n$, and expand the logarithm to second order:
#
# $$
# \mu - n\log\mu \approx n - n \log n + \frac{\delta^2}{2n} = \text{constant} + \frac{(\mu - n)^2}{2n}.
# $$
#
# This is the loss for normal noise with $\sigma^2 = n$, and it is often used directly. For small counts, however, it is a poor approximation. Days on which the count happens to be low receive too much weight, and a day with $n = 0$ leads to a division by zero. Baker and Cousins (1984) discuss the Poisson loss as the better alternative for histograms.

# %% deeper Simulations with statistical errors
# If the prediction is itself an average over random runs, we have $\mu + \varepsilon$ in place of $\mu$, where $\varepsilon$ is the statistical error of the simulation. The expectation of a logarithm differs from the logarithm of the expectation. To second order in $\varepsilon$,
#
# $$
# \mathbb{E}[\log(\mu + \varepsilon)] \approx \log \mu - \frac{\mathrm{Var}[\varepsilon]}{2\mu^2}.
# $$
#
# The loss is therefore biased, and its minimum shifts. The bias is inversely proportional to the number of runs, so you can detect it by doubling this number and repeating the fit. It is largest for small $\mu$. If no simulated run contributes to a point at which events were observed, the loss is infinite.

# %% deeper Simulations without a tractable likelihood
# A complicated stochastic simulation can generate artificial data, but often provides no formula for their probability. One possibility is to reduce the data to a few summary statistics, such as means and widths, and to describe their fluctuations by a normal distribution. Another is to train a neural network on simulated data so that it approximates the likelihood or the posterior. Cranmer et al. (2020) review this field, which is called *simulation-based inference*.

# %% deeper Counts that vary more than Poisson counts
# The variance of real counts is often larger than their mean, because the events are not independent. In an epidemic, one infected person may bring the disease to a whole family. The *negative binomial* distribution describes this *overdispersion* with one additional parameter $k$, such that the variance is $\mu + \mu^2/k$. It can be fitted together with the others, provided that all terms containing $k$ are kept in the loss.

# %% [markdown]
# ## References
#
# - L. Wasserman (2004). *All of Statistics*. Springer. [doi:10.1007/978-0-387-21736-9](https://doi.org/10.1007/978-0-387-21736-9). A concise introduction to likelihoods and Bayesian inference for readers without a background in statistics.
# - S. Baker, R. D. Cousins (1984). *Clarification of the Use of Chi-Square and Likelihood Functions in Fits to Histograms*. Nucl. Instrum. Methods 221, 437–442. [doi:10.1016/0167-5087(84)90016-4](https://doi.org/10.1016/0167-5087%2884%2990016-4)
# - K. Cranmer, J. Brehmer, G. Louppe (2020). *The Frontier of Simulation-Based Inference*. PNAS 117(48), 30055–30062. [doi:10.1073/pnas.1912789117](https://doi.org/10.1073/pnas.1912789117)
