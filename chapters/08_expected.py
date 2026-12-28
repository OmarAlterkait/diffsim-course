# title: Marginalisation
# number: 8
# summary: Replacing a random choice by its expected value
# time: 45 minutes
# needs: chapters 6 and 7
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# Chapters 6 and 7 differentiate a simulation that makes random choices. When the probabilities of a choice are known, there is often a better option: we replace the choice by its expected value and do not simulate it at all. The discontinuity disappears together with the variance that the choice would have caused, and `jax.grad` gives the correct gradient without a special estimator.
#
# Averaging over every random choice of a simulation is rarely feasible, but it is often possible to average over some of them exactly and to sample the others. This chapter explains what we gain by this, and then deals with a bias that appears when the loss is a nonlinear function of an estimated expectation.

# %% setup

# %% [markdown]
# ## Conditional expectations
#
# Suppose that a run contains a discrete random choice $c$ among other random variables $x$. Let $p_c(\theta, x)$ be the probability of outcome $c$ for given $x$, and $f(x, c)$ the result. We can draw $c$ at random and return $f(x, c)$. We can also draw only $x$, and return the expectation over $c$,
#
# $$
# h(x, \theta) = \mathbb{E}[f \mid x] = \sum_c p_c(\theta, x)\,f(x, c).
# $$
#
# Summing or integrating over a random variable in this way is called **marginalisation**. The expectation of $h$ over $x$ equals the expectation of $f$ over $x$ and $c$, so both programs estimate the same quantity. They differ in two respects.
#
# First, the parameter now appears in the weights $p_c(\theta, x)$ and no longer in a random decision. If the weights are differentiable, and the distribution of $x$ does not depend on $\theta$, automatic differentiation of $h$ gives an unbiased gradient. If $x$ does depend on $\theta$, we need one of the methods of chapters 5 to 7 for that part.
#
# Second, the variance is smaller. The *law of total variance* splits the variance of $f$ into two parts,
#
# $$
# \text{Var}[f] = \underbrace{\text{Var}\big[\mathbb{E}[f \mid x]\big]}_{\text{variance of } h} + \underbrace{\mathbb{E}\big[\text{Var}[f \mid x]\big]}_{\text{caused by the choice of } c},
# $$
#
# and only the first remains when we return $h$. Replacing an estimator by its conditional expectation is called **Rao-Blackwellisation**, after a related theorem in statistics (Casella and Robert, 1996).
#
# The sum over outcomes has to be affordable, and a sequence of $n$ choices with two outcomes each has $2^n$ possible histories. There is an important exception. If one of the outcomes ends the run with a known result, only the other branch has to be followed. The sum then reduces to a single run with a weight, which is multiplied in every step by the probability of continuing.
#
# ## Example: light passing through fog
#
# A photon enters a layer of fog that is 5 m thick. It moves in steps of 1 m along a line. After each step it is absorbed by a droplet with probability $a$, and otherwise a droplet may reverse its direction, with probability 0.3. We ask for the *transmission*, the probability that the photon leaves the layer on the far side, and for its derivative with respect to $a$. A photon that is not reversed leaves the layer with its fifth step, so it can be absorbed at most four times. The first version of the simulation samples both processes.

# %%
DEPTH, STEPS, TURN = 5, 100, 0.3


def photon(absorption, key):
    """Follow one photon. Returns 1 if it is transmitted and 0 if not."""
    def step(state, u):
        position, direction, alive, through = state
        position = position + direction * alive
        through = through + jnp.where(position >= DEPTH, alive, 0.0)
        alive = jnp.where((position >= DEPTH) | (position <= 0), 0.0, alive)
        alive = jnp.where(u[0] < absorption, 0.0, alive)          # absorbed?
        direction = jnp.where(u[1] < TURN, -direction, direction)
        return (position, direction, alive, through), None

    start = (0.0, 1.0, 1.0, 0.0)
    uniforms = jax.random.uniform(key, (STEPS, 2))
    return jax.lax.scan(step, start, uniforms)[0][3]


def transmission(method, absorption, runs=20_000, seed=0):
    keys = jax.random.split(jax.random.key(seed), runs)
    return jax.vmap(method, (None, 0))(absorption, keys)


absorption = 0.1
print("transmission:      %.4f" % transmission(photon, absorption).mean())
print("gradient from JAX: %.4f" % jax.grad(lambda a: transmission(photon, a).mean())(absorption))

# %% [markdown]
# About 21% of the photons are transmitted. The gradient is zero because $a$ enters only through the comparison with a random number in the line marked `absorbed?`.
#
# ## Implicit capture
#
# Absorption ends the run with the result 0, so it is the exception described above. In place of a photon we simulate a packet of light with a weight. In each step a fraction $a$ of the packet is absorbed, and the remaining fraction continues. In particle transport this technique is known as **implicit capture** or survival biasing, and it is described by Lux and Koblinger (1991). The direction of the packet is still sampled.
#
# ::: exercise Exercise 1: The weight of a packet
# The function below is the simulation from above, with the variable `alive` replaced by `weight`. Fill in the update of the weight that replaces the random absorption.
# :::

# %% exercise
def packet(absorption, key):
    """Follow one packet. Returns the transmitted weight."""
    def step(state, u):
        position, direction, weight, through = state
        position = position + direction * (weight > 0)
        through = through + jnp.where(position >= DEPTH, weight, 0.0)
        weight = jnp.where((position >= DEPTH) | (position <= 0), 0.0, weight)
        # GAP
        #~ weight = ...
        # SOLUTION
        weight = weight * (1 - absorption)
        # END
        direction = jnp.where(u[1] < TURN, -direction, direction)
        return (position, direction, weight, through), None

    start = (0.0, 1.0, 1.0, 0.0)
    uniforms = jax.random.uniform(key, (STEPS, 2))
    return jax.lax.scan(step, start, uniforms)[0][3]

# %% check
check("no absorption", transmission(packet, 0.0).mean(), transmission(photon, 0.0).mean())
check("without a turn, the packet is attenuated 4 times", transmission(packet, 0.1).max(), 0.9 ** 4)
check("same expectation", transmission(packet, 0.1).mean(), transmission(photon, 0.1).mean(), tol=0.02)

# %% hint
# The weight is the probability that a photon on this path has not been absorbed yet. What is the probability that it also survives this step?

# %% [markdown]
# For comparison we compute the exact transmission. The function `exact_transmission` follows the probability of finding the photon at each position, separately for the two directions. It averages over all histories, which is possible here because there are only a few positions. We then compare the two simulations at 20,000 samples each.

# %%
def exact_transmission(absorption):
    """Average over all histories: follow the probability of each position and direction."""
    def step(probability, _):
        right, left = probability  # moving right, moving left
        right, left = jnp.roll(right, 1), jnp.roll(left, -1)
        through = right[DEPTH]
        inside = (jnp.arange(DEPTH + 1) > 0) & (jnp.arange(DEPTH + 1) < DEPTH)
        right, left = right * inside * (1 - absorption), left * inside * (1 - absorption)
        return (right * (1 - TURN) + left * TURN, left * (1 - TURN) + right * TURN), through

    start = (jnp.zeros(DEPTH + 1).at[0].set(1.0), jnp.zeros(DEPTH + 1))
    return jax.lax.scan(step, start, None, length=STEPS)[1].sum()


def report(name, samples):
    print(f"{name:22} {samples.mean():7.4f} +- {samples.std() / len(samples) ** 0.5:.4f}")


keys = jax.random.split(jax.random.key(0), 20_000)
slopes = lambda method: jax.vmap(jax.grad(method), (None, 0))(absorption, keys)
report("transmission, photons", transmission(photon, absorption))
report("transmission, packets", transmission(packet, absorption))
print("transmission, exact    %7.4f\n" % exact_transmission(absorption))
report("gradient, photons", slopes(photon))
report("gradient, packets", slopes(packet))
print("gradient, exact        %7.4f" % jax.grad(exact_transmission)(absorption))

# %% [markdown]
# Both simulations agree with the exact transmission of 0.2153 within 1.6 standard errors. The packets also give a gradient of −1.158 ± 0.011, which agrees with the exact value of −1.170. No special estimator was needed, because the transmitted weight is a polynomial in $a$ for every path.
#
# The standard error of the transmission has decreased from 0.0029 to 0.0020. Figure 8.1 shows the reason. An absorbed photon contributes a zero, whereas every packet that crosses the layer contributes the fraction that survives along its path.

# %% figure Results of 20,000 single runs, on a logarithmic scale. Left: photons, whose result is 0 or 1. Right: packets, whose result is the transmitted weight. The bin at zero now contains the packets that leave the layer on the near side.
fig, axes = plt.subplots(1, 2, sharey=True)
bins = np.linspace(0, 1, 26)
axes[0].hist(transmission(photon, absorption), bins, color=BLUE)
axes[0].set(title="photons", xlabel="result of one run", ylabel="runs")
axes[1].hist(transmission(packet, absorption), bins, color=ORANGE)
axes[1].set(title="packets", xlabel="result of one run")
axes[0].set_yscale("log")
axes[0].set_ylim(1, 3e4)
plt.show()

# %% [markdown]
# ## Choosing what to marginalise
#
# We could also average over the direction, as `exact_transmission` does. In three dimensions, with a wavelength and a scattering angle, the number of states would be far too large. In practice one marginalises the variables for which the sum is cheap and samples the others. Good candidates are absorption and other losses, measurement noise with a known distribution, and choices with few outcomes that occur only once. The last random event before the result is recorded is often suitable too, for example whether a detector registers the photon.
#
# ## Bias in nonlinear functions of an expectation
#
# Suppose that a transmission of 0.25 has been measured, and that we want to fit $a$. With $A(a)$ for the expected transmission, the loss and its derivative are
#
# $$
# L = (A - 0.25)^2, \qquad \frac{dL}{da} = 2\,(A - 0.25)\,\frac{dA}{da}.
# $$
#
# In a simulation we replace both factors by sample means, $\hat A$ and $\hat A'$. Each of them is unbiased, but their product is not if they are computed from the same $n$ samples, because
#
# $$
# \mathbb{E}\big[\hat A\,\hat A'\big] = A\,\frac{dA}{da} + \text{Cov}\big[\hat A, \hat A'\big],
# $$
#
# and the covariance is proportional to $1/n$. Averaging many such gradients does not reduce this bias. It vanishes if the two factors are computed from independent samples.
#
# ::: exercise Exercise 2: Independent samples for the two factors
# Complete the function `halves`, which returns an unbiased estimate of $dL/da$. Compute `average`, the estimate of $A$, from the first half of the keys, and `gradient`, the estimate of $dA/da$, from the second half.
# :::

# %% exercise
def mean_transmission(absorption, keys):
    return jax.vmap(packet, (None, 0))(absorption, keys).mean()


def halves(absorption, keys):
    first, second = jnp.split(keys, 2)
    # GAP
    #~ average = ...
    #~ gradient = ...
    # SOLUTION
    average = mean_transmission(absorption, first)
    gradient = jax.grad(mean_transmission)(absorption, second)
    # END
    return 2 * (average - 0.25) * gradient

# %% check
few = keys[:8]
one_side = 2 * (mean_transmission(0.1, few[:4]) - 0.25) * jax.grad(mean_transmission)(0.1, few[4:])
check("each factor from its own half", halves(0.1, few), one_side)

# %% hint
# `mean_transmission(absorption, keys)` returns the sample mean for the given keys. Its derivative, `jax.grad(mean_transmission)`, takes the same arguments.

# %% [markdown]
# We compare this estimator with the direct gradient of the loss, which uses the same samples for both factors. The table shows the mean over $80\,000/n$ independent estimates for each $n$.

# %%
def naive(absorption, keys):
    return jax.grad(lambda a: (mean_transmission(a, keys) - 0.25) ** 2)(absorption)


truth = 2 * (exact_transmission(absorption) - 0.25) * jax.grad(exact_transmission)(absorption)
print("   n  same samples   two halves    exact")
for n in (4, 16, 64):
    many = jax.random.split(jax.random.key(n), (80_000 // n, n))
    same = jax.vmap(naive, (None, 0))(absorption, many).mean()
    two = jax.vmap(halves, (None, 0))(absorption, many).mean()
    print(f"{n:4} {same:12.4f} {two:12.4f} {truth:9.4f}")

# %% [markdown]
# With four samples per estimate, the direct gradient is −0.129 on average, whereas the exact value is 0.081. A fit would move in the wrong direction. The bias decreases as $1/n$ and is still visible at $n = 64$. The estimates from independent halves scatter around the exact value for every $n$.
#
# The same bias occurs for every nonlinear function of an estimated expectation, such as a ratio, a logarithm or a likelihood. Independent batches remove it for products of expectations, and therefore for all polynomials. For a ratio or a logarithm a bias of order $1/n$ remains, and one has to test whether $n$ is sufficient by doubling it.
#
# ## Further topics

# %% deeper Rare events and importance sampling
# If only one photon in a million is transmitted, almost every run returns zero. We can then draw the samples from a different distribution $q$, under which the event is more frequent, and correct for this with a weight:
#
# $$
# \mathbb{E}_{x \sim p_\theta}[f(x)] = \mathbb{E}_{x \sim q}\!\left[\frac{p_\theta(x)}{q(x)}\,f(x)\right].
# $$
#
# This is called **importance sampling** (Owen, 2013). If $q$ is kept fixed, the parameter appears only in the weight, and automatic differentiation gives an unbiased gradient. For $q = p_{\theta_0}$ the weight is the likelihood ratio of chapter 6.

# %% deeper Russian roulette
# After many steps the weight of a packet can be so small that following it is not worth the computing time. Discarding it would introduce a bias. *Russian roulette* avoids this. Below some weight, the packet survives with probability $q$, for example $q = 0.1$, and its weight is divided by $q$ if it does. The expected weight is unchanged (Kahn and Marshall, 1953).
#
# With a constant $q$, automatic differentiation also gives an unbiased gradient. If $q$ is computed from the weight, it depends on the parameter, and its derivative would enter through the division without the score term that has to accompany it. Apply `stop_gradient` to $q$ in that case.

# %% deeper Combining marginalisation and the score function
# The direction of the packets is still random. If the parameter were the probability of a turn, the packets would not help, and we would need the score function for the turns. Both methods can be used in one simulation, with implicit capture for the absorption and the score for the turns. Replace `TURN` by a parameter, implement the combination, and compare the result with `exact_transmission`.

# %% [markdown]
# ## References
#
# - G. Casella, C. P. Robert (1996). *Rao-Blackwellisation of Sampling Schemes*. Biometrika 83(1). [doi:10.1093/biomet/83.1.81](https://doi.org/10.1093/biomet/83.1.81)
# - I. Lux, L. Koblinger (1991, reissued 2018). *Monte Carlo Particle Transport Methods: Neutron and Photon Calculations*. CRC Press. [doi:10.1201/9781351074834](https://doi.org/10.1201/9781351074834). Implicit capture, roulette and related techniques.
# - H. Kahn, A. W. Marshall (1953). *Methods of Reducing Sample Size in Monte Carlo Computations*. Journal of the Operations Research Society of America 1(5). [doi:10.1287/opre.1.5.263](https://doi.org/10.1287/opre.1.5.263)
# - A. B. Owen (2013). *Monte Carlo Theory, Methods and Examples*. [Online book](https://artowen.su.domains/mc/). Conditional Monte Carlo and importance sampling at textbook level.
