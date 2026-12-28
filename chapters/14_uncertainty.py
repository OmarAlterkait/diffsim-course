# title: Uncertainty estimation
# number: 14
# summary: The covariance of fitted parameters from the Fisher information
# time: 60 minutes
# needs: chapter 13
# hardware: CPU
# part: Using gradients

# %% [markdown]
# The fits in the previous chapters returned one value for each parameter. Chapter 12 showed that this value fluctuates if the experiment is repeated. A complete result also states how large these fluctuations are, although in a real experiment we usually have only one set of data.
#
# We can calculate them from the matrix $J^\top W J$ of chapter 13. To leading order, its inverse is the covariance matrix of the fitted parameters. We derive this relation, test it on simulated experiments, and use it to find the uncertainty of a prediction, the parameters that the data cannot determine, and the data that would help.

# %% setup

# %% [markdown]
# ## The Fisher information
#
# Let $\theta^*$ be the true parameters and $\hat\theta$ the maximum likelihood estimate, at which the gradient of the loss $L = -\log\mathcal{L}$ vanishes. If the two are close to each other, we can expand the gradient around $\theta^*$ to first order:
#
# $$
# 0 = \nabla L(\hat\theta) \approx \nabla L(\theta^*) + H\,(\hat\theta - \theta^*)
# \qquad\Rightarrow\qquad
# \hat\theta - \theta^* \approx -H^{-1}\,\nabla L(\theta^*).
# $$
#
# The gradient at the true parameters is not zero, because the data are noisy. For independent data $n_i$ with expected values $\mu_i(\theta)$ and variances $\sigma_i^2$, normal or Poisson, chapter 12 gave
#
# $$
# \nabla L = J^\top W (\mu - n), \qquad J_{ij} = \frac{\partial\mu_i}{\partial\theta_j}, \qquad W_{ii} = \frac{1}{\sigma_i^2}.
# $$
#
# To describe its fluctuations we need one rule. The *covariance matrix* $\mathrm{Cov}[v]$ of a random vector $v$ has the variances of the components on its diagonal and the covariances of pairs of components elsewhere. If $v$ is multiplied by a constant matrix $A$, it becomes $\mathrm{Cov}[A v] = A\,\mathrm{Cov}[v]\,A^\top$.
#
# The expectation of the gradient at $\theta^*$ is zero, because $\mathbb{E}[n] = \mu$. The covariance matrix of the data is $W^{-1}$, so with $A = J^\top W$ the covariance matrix of the gradient is
#
# $$
# \mathrm{Cov}[\nabla L] = J^\top W\,W^{-1}\,W J = J^\top W J .
# $$
#
# This matrix is called the **Fisher information**, and we denote it by $\mathcal{F}$. It is the expectation of the squared score mentioned in chapter 6, and according to chapter 13 also the expected value of the Hessian $H$. If we replace $H$ by this expected value above, the same rule with $A = \mathcal{F}^{-1}$ gives the covariance matrix of the estimate:
#
# $$
# C = \mathcal{F}^{-1}\,\mathcal{F}\,\mathcal{F}^{-1} = \mathcal{F}^{-1} = \big(J^\top W J\big)^{-1}.
# $$
#
# The square root of a diagonal element, $\sqrt{C_{jj}}$, is the standard deviation of the estimate $\hat\theta_j$ in repeated experiments. As in chapter 4 it is called the **standard error**. The other elements describe how the errors of different parameters are correlated. In Bayesian statistics, the same matrix describes the width of the posterior if the prior is constant and the data are numerous (see "Further topics").
#
# The data determine a parameter well if the predictions respond strongly to it, so that $J$ is large, and if the noise is small, so that $W$ is large. The measured values themselves do not appear, so we can compute $\mathcal{F}$ before an experiment, for assumed parameters. After a fit we evaluate it at $\hat\theta$.
#
# ## Linear error propagation
#
# Often we are interested in a quantity $q(\theta)$ that is computed from the parameters. A small error $\delta = \hat\theta - \theta^*$ changes it by $\nabla q^\top \delta$ to first order. Since $\mathbb{E}[\delta\,\delta^\top] = C$, the variance of this change is $\mathbb{E}[(\nabla q^\top\delta)^2] = \nabla q^\top C\,\nabla q$, and the standard error of $q$ is
#
# $$
# \sigma_q = \sqrt{\nabla q^\top\,C\,\nabla q}.
# $$
#
# This is **linear error propagation**, called the *delta method* in statistics. Like $C$, it needs only first derivatives.
#
# ## Example: uncertainties for the epidemic
#
# We use the SIR model of chapter 11 for the last time, with Poisson data and the Gauss-Newton fit of chapter 13. The parameters are again the logarithms of $\beta$, $\gamma$ and $I_0$. The function `fisher` is the function `curvature` of chapter 13, with the number of days as an additional argument.

# %%
POPULATION = 10_000
NAMES = ("beta", "gamma", "I0")


def new_cases(logs, days=80):
    """Number of new cases on each day, from the SIR model of chapter 11."""
    beta, gamma, I0 = jnp.exp(logs)

    def day(state, _):
        S, I = state
        new = beta * I * S / POPULATION
        return (S - new, I + new - gamma * I), new

    return jax.lax.scan(day, (POPULATION - I0, I0), None, length=days)[1]


def fisher(logs, days=80):
    """The Fisher information J^T W J for Poisson data, where W = 1/mu."""
    J = jax.jacfwd(new_cases)(logs, days)
    return J.T @ (J / new_cases(logs, days)[:, None])


def fit(data, start, steps=8):
    """Maximum likelihood fit with Gauss-Newton steps."""
    def step(x, _):
        gradient = jax.jacfwd(new_cases)(x).T @ (1 - data / new_cases(x))
        return x - jnp.linalg.solve(fisher(x), gradient), None

    return jax.lax.scan(step, start, None, length=steps)[0]


truth = jnp.log(jnp.array([0.4, 0.2, 10.0]))                 # beta, gamma, I0
data = jax.random.poisson(jax.random.key(0), new_cases(truth)).astype(float)
best = fit(data, truth + 0.05)
print("best fit:", jnp.exp(best))

# %% [markdown]
# ::: exercise Exercise 1: Standard errors
# Write a function that takes the Fisher information `F` as a matrix and returns the standard errors of all parameters. The covariance matrix `C` is already computed.
# :::

# %% exercise
def standard_errors(F):
    C = jnp.linalg.inv(F)
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.sqrt(jnp.diag(C))
    # END

# %% check
check("uncorrelated parameters", standard_errors(jnp.diag(jnp.array([4.0, 100.0]))), [0.5, 0.1])
check("correlated parameters", standard_errors(jnp.array([[2.0, 1.0], [1.0, 2.0]])), [0.8165, 0.8165])

# %% hint
# `jnp.diag(C)` returns the diagonal of a matrix, which contains the variances.

# %% [markdown]
# We fitted logarithms, and a small change of $\log\theta$ is a *relative* change of $\theta$. To obtain the standard error of the parameter itself, we multiply by its value.

# %%
error = standard_errors(fisher(best))
for name, x, e in zip(NAMES, best, error):
    print(f"{name:6} {jnp.exp(x):7.4f} +- {jnp.exp(x) * e:.4f}")

# %% [markdown]
# These standard errors, from a single set of data, agree well with the standard deviations 0.0068, 0.0061 and 0.62 of the 200 fits in chapter 12.
#
# ## Testing the coverage
#
# The derivation was approximate, so we test the result. If the errors are normally distributed, the interval of one standard error around the estimate contains the true value in 68% of all experiments. This fraction is called the *coverage*. We simulate 1,000 experiments, fit each of them with its own standard errors, and count.

# %%
experiments = jax.random.poisson(jax.random.key(1), new_cases(truth), (1000, 80)).astype(float)
fits = jax.jit(jax.vmap(lambda n: fit(n, truth)))(experiments)
own_errors = jax.vmap(lambda x: standard_errors(fisher(x)))(fits)
covered = jnp.abs(fits - truth) < own_errors
print("        std. dev. of fits   Fisher, one fit   coverage")
for i, name in enumerate(NAMES):
    print(f"{name:6} {fits[:, i].std():14.4f} {error[i]:18.4f} {100 * covered[:, i].mean():12.0f} %")

# %% [markdown]
# The standard errors from one fit agree with the standard deviation of 1,000 fits to within a few percent, and the coverage agrees with 68% within its statistical uncertainty of 1.5%. We recommend this test for every new analysis.
#
# ## The uncertainty of a prediction
#
# As an example, we predict the total number of people who will have caught the disease by the end of the epidemic.
#
# ::: exercise Exercise 2: Error propagation
# Complete the function so that it returns the standard error of a prediction. The argument `predict` is a function $q$ that returns a single number, `x` is the array of fitted parameters, and `C` is their covariance matrix.
# :::

# %% exercise
def prediction_error(predict, x, C):
    gradient = jax.grad(predict)(x)
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.sqrt(gradient @ C @ gradient)
    # END

# %% check
C2 = jnp.array([[1.0, -0.9], [-0.9, 1.0]])
check("a sum, in which the errors cancel", prediction_error(lambda x: x[0] + x[1], jnp.zeros(2), C2), 0.4472)
check("a difference, in which they add up", prediction_error(lambda x: x[0] - x[1], jnp.zeros(2), C2), 1.9494)

# %% hint
# For a one-dimensional array, `gradient @ C @ gradient` is a single number, and no transpose is needed.

# %% [markdown]
# We sum the new cases over 300 days, by which time the epidemic has ended. For comparison we repeat the calculation without the correlations.

# %%
total = lambda logs: new_cases(logs, 300).sum()
C = jnp.linalg.inv(fisher(best))
uncorrelated = jnp.diag(jnp.diag(C))
print(f"total cases: {total(best):.0f} +- {prediction_error(total, best, C):.0f}")
print(f"true value:  {total(truth):.0f}")
print(f"standard error without the correlations: {prediction_error(total, best, uncorrelated):.0f}")

# %% [markdown]
# The prediction agrees with the true value within its standard error. Without the off-diagonal elements of $C$, the standard error would be more than twice as large. The errors of $\beta$ and $\gamma$ are strongly correlated, and in the final size of the epidemic they largely cancel. In other quantities they add up, so a published result should include the full covariance matrix.
#
# ## Identifiability
#
# We now suppose that only the first 20 days have been observed, when the number of cases is still growing. The next cell compares the standard errors with those for 80 days, and also computes the standard error of $\beta - \gamma$. It then prints the eigenvalues of $\mathcal{F}$ and the eigenvector that belongs to the smallest one.

# %%
early = fisher(truth, days=20)
print("relative errors, 80 days:", standard_errors(fisher(truth)))
print("relative errors, 20 days:", standard_errors(early))
growth = lambda logs: jnp.exp(logs[0]) - jnp.exp(logs[1])
e = prediction_error(growth, truth, jnp.linalg.inv(early))
print(f"beta - gamma, 20 days:    {growth(truth):.3f} +- {e:.3f}")
values, vectors = jnp.linalg.eigh(early)
print("eigenvalues:", values)
print("eigenvector of the smallest:", vectors[:, 0])

# %% [markdown]
# After 20 days, the relative errors of all three parameters exceed 300%, which is far outside the range of the linear approximation and means that none of them is determined. The difference $\beta - \gamma$, on the other hand, is known to about 12%.
#
# The reason lies in the model. As long as almost everybody is susceptible, the number of infected people is multiplied by $1 + \beta - \gamma$ every day, and the number of new cases is
#
# $$
# c_t \approx \beta I_0\,(1 + \beta - \gamma)^t .
# $$
#
# Such data determine only the two quantities $\beta - \gamma$ and $\beta I_0$, and not three parameters. A disease with fast transmission and fast recovery produces the same curve as one in which both are slow, until the number of susceptible people decreases noticeably.
#
# Parameters are called not **identifiable** if different values lead to practically the same predictions. The eigenvectors of $\mathcal{F}$ show such combinations directly, because the inverse of an eigenvalue is the variance of the corresponding combination. Here the smallest eigenvalue is more than a million times smaller than the largest. Its eigenvector changes the logarithms in the proportion $0.41 : 0.81 : -0.43$. Since $\gamma$ is half as large as $\beta$, both rates change by the same amount, and $\beta - \gamma$ and $\beta I_0$ stay almost constant.

# %% figure The $1\sigma$ contours of $\beta$ and $\gamma$ in the linear approximation, for measurements of 32, 40 and 80 days. The projection of an ellipse onto an axis is the interval of one standard error for that parameter. The ellipse itself contains both parameters with a probability of 39%.
fig, ax = plt.subplots(figsize=(4.6, 3.8))
angle = np.linspace(0, 2 * np.pi, 200)
circle = np.stack([np.cos(angle), np.sin(angle)])
for days, color in ((32, ORANGE), (40, AQUA), (80, BLUE)):
    C_days = np.linalg.inv(np.asarray(fisher(truth, days), dtype=float))[:2, :2]
    ellipse = np.linalg.cholesky(C_days) @ circle
    ax.plot(0.4 * (1 + ellipse[0]), 0.2 * (1 + ellipse[1]), color=color, label=f"{days} days")
ax.plot(0.4, 0.2, "+", color=INK, ms=8)
ax.set(xlabel=r"transmission rate $\beta$ (1/day)", ylabel=r"recovery rate $\gamma$ (1/day)")
ax.legend()
plt.show()

# %% [markdown]
# The ellipses in Figure 14.1 extend along the direction in which $\beta - \gamma$ is constant, and shrink as the measurement continues. Poorly determined combinations of this kind are common. Gutenkunst et al. (2007) found them in every model from systems biology that they examined.
#
# One remedy is to report only the combination that is determined, here the growth rate. Another is to add a prior. The earlier measurement $\gamma = 0.20 \pm 0.01$ from chapter 12 has a relative error of 5%, and therefore adds $1/0.05^2 = 400$ to the diagonal element of $\log\gamma$:

# %%
prior = jnp.diag(jnp.array([0.0, 400.0, 0.0]))
print("relative errors, 20 days with prior:", standard_errors(early + prior))

# %% [markdown]
# Together with the measured growth rate, the prior on $\gamma$ also determines $\beta$, to about 4%. The third remedy is to take more data.
#
# ## Planning a measurement
#
# Since $\mathcal{F}$ does not depend on the measured values, we can compute the precision of an experiment that has not been carried out, and choose the one with the smallest expected error. This is called **optimal experimental design**.
#
# ::: exercise Exercise 3: The required duration
# For how many days must we collect data until the relative error of $\beta$ is below 5%? Compute `error`, the expected relative error of $\beta$ after the given number of `days`, at the parameters `truth`.
# :::

# %% exercise
def days_needed(target=0.05):
    for days in range(10, 80):
        # GAP
        #~ error = ...
        # SOLUTION
        error = standard_errors(fisher(truth, days))[0]
        # END
        if error < target:
            return days

# %% check
days = days_needed()
check("precise enough", standard_errors(fisher(truth, days))[0] < 0.05, True)
check("not precise enough one day earlier", standard_errors(fisher(truth, days - 1))[0] >= 0.05, True)

# %% hint
# `fisher(truth, days)` is the information after this number of days, and `standard_errors` converts it to relative errors. The first entry belongs to $\beta$.

# %%
print("days needed:", days_needed(), "  day of the peak:", int(new_cases(truth).argmax()))

# %% [markdown]
# The measurement has to continue until about a week after the peak, when the decreasing number of susceptible people separates $\beta$ from $\gamma$. In the same way we can compare positions of a sensor or settings of an instrument. The result holds for the assumed parameters, so the calculation should be repeated for several plausible values.
#
# ## Limits of the method
#
# The standard errors rest on three assumptions. The first is that the loss is well described by a parabola over one or two standard errors, which often fails when a parameter is poorly determined. The profile likelihood or sampling, both described below, are then the better choice.
#
# The second is that the simulation and the noise model are correct. With many data, a wrong model leads to a very small standard error around a wrong value. Our model, for example, neglects the randomness of the infections themselves, which would be important in a real epidemic that starts with 10 infected people.
#
# The third is that the Jacobian is that of the actual simulation. A relaxed simulation (chapter 7) may lead to a good fit and still give wrong standard errors.
#
# ## Further topics

# %% deeper The Bayesian interpretation
# Bayesian statistics asks for the probability distribution of the parameters given one set of data, the posterior of chapter 12. For a constant prior, a second-order expansion of the loss around its minimum gives
#
# $$
# p(\theta \mid n) \propto e^{-L(\theta)} \propto e^{-\frac{1}{2}(\theta - \hat\theta)^\top H\,(\theta - \hat\theta)}
# $$
#
# to leading order. This is a normal distribution with covariance matrix $H^{-1}$, the **Laplace approximation**. For many data $H \approx \mathcal{F}$, so both approaches give the same numbers, although they answer different questions. For any other prior, the second derivatives of $-\log p(\theta)$ are added to $H$.

# %% deeper Profile likelihood
# The **profile likelihood** does not assume that the loss is a parabola. We fix one parameter at a given value, minimise the loss with respect to all others, and record the minimum. Repeating this for a range of values gives a curve $L_\text{prof}(\theta_j)$ with the minimum $L_\text{min}$ at $\hat\theta_j$.
#
# The 68% interval consists of the values for which the curve lies less than $\tfrac12$ above $L_\text{min}$. For a parabola, $(\theta_j - \hat\theta_j)^2 / 2\sigma^2 = \tfrac12$ at a distance of exactly one $\sigma$. More generally, *Wilks' theorem* states that $2\,(L_\text{prof} - L_\text{min})$ at the true value has a $\chi^2$ distribution with one degree of freedom in the limit of many data (Cowan et al., 2011).
#
# The interval may be asymmetric. If the parameter is not identifiable, it is unbounded, which Raue et al. (2009) use as a test of identifiability.

# %% deeper Hamiltonian Monte Carlo
# Samples from the posterior describe the parameters or a prediction whatever the shape of the distribution. *Hamiltonian Monte Carlo* uses the gradient to generate them. It treats $L(\theta)$ as the potential energy of a particle at position $\theta$, gives the particle a random momentum, and follows its motion for some time. The final position is accepted or rejected according to the error of the numerical integration. Betancourt (2017) gives an introduction.
#
# The libraries *BlackJAX* and *NumPyro* accept a log posterior written in JAX. The method needs many thousands of gradients, and a loss without statistical noise.

# %% deeper Checking the assumed noise
# If the data fluctuate more strongly around the fit than the noise model predicts, the standard errors are too small. For Poisson data, a simple test uses
#
# $$
# \chi^2 = \sum_i \frac{(n_i - \mu_i)^2}{\mu_i},
# $$
#
# whose expected value is approximately the number of data points minus the number of fitted parameters, $\nu$. A much larger value means that the simulation or the noise model should be improved. If only the variance of the noise was underestimated, by the same factor everywhere, we can multiply the standard errors by $\sqrt{\chi^2/\nu}$.

# %% [markdown]
# ## References
#
# - L. Wasserman (2004). *All of Statistics*. Springer. [doi:10.1007/978-0-387-21736-9](https://doi.org/10.1007/978-0-387-21736-9). Fisher information, the delta method and confidence intervals.
# - G. Cowan, K. Cranmer, E. Gross, O. Vitells (2011). *Asymptotic Formulae for Likelihood-Based Tests of New Physics*. Eur. Phys. J. C 71, 1554. [doi:10.1140/epjc/s10052-011-1554-0](https://doi.org/10.1140/epjc/s10052-011-1554-0). The profile likelihood and Wilks' theorem.
# - A. Raue et al. (2009). *Structural and Practical Identifiability Analysis of Partially Observed Dynamical Models by Exploiting the Profile Likelihood*. Bioinformatics 25(15), 1923–1929. [doi:10.1093/bioinformatics/btp358](https://doi.org/10.1093/bioinformatics/btp358)
# - R. N. Gutenkunst et al. (2007). *Universally Sloppy Parameter Sensitivities in Systems Biology Models*. PLoS Comput. Biol. 3(10), e189. [doi:10.1371/journal.pcbi.0030189](https://doi.org/10.1371/journal.pcbi.0030189)
# - M. Betancourt (2017). *A Conceptual Introduction to Hamiltonian Monte Carlo*. [arXiv:1701.02434](https://arxiv.org/abs/1701.02434)
