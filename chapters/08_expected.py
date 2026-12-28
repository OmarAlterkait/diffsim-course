# title: Expected values
# number: 8
# summary: Average instead of sampling
# time: 45 minutes
# needs: chapters 6 and 7
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# In the last chapters we found gradients of random choices. Often there is a better idea: **don't make the random choice at all.** If you know the chances, you can compute the average result directly. It has no jump and no noise from that choice, and plain `jax.grad` gives the right gradient.
#
# Usually we can't average over everything. But we can average over *some* of the choices and sample the rest. That is often the best thing you can do for a simulation.

# %% setup

# %% [markdown]
# ## The method
#
# Suppose that a run contains a random choice $c$, with known chances $p_c(\theta)$, among other random things $x$. We have two options:
#
# - **Sample it:** pick one $c$ at random and return $f(x, c)$.
# - **Average it out:** return the average over all possible choices,
#
# $$
# \bar f(x, \theta) = \sum_c p_c(\theta)\,f(x, c).
# $$
#
# The final average is the same for both. But the second has two advantages.
#
# **It is smooth.** The parameter now appears in the formula, as the weights $p_c(\theta)$, and no longer in a hard decision. Autodiff works.
#
# **It has less noise.** The total scatter always splits into two parts:
#
# $$
# \text{Var}[f] = \underbrace{\text{Var}[\bar f\,]}_{\text{from the rest}} + \underbrace{\text{average of Var}[f \mid x]}_{\text{from the choice } c}.
# $$
#
# Averaging removes the second part completely. In statistics this is the **Rao–Blackwell** theorem.
#
# The price: we must be able to compute the sum. For a chain of $n$ choices with two outcomes there are $2^n$ combinations, so we can't average over everything. Fortunately, there is often a short cut. If one of the outcomes **ends** the run, there is nothing to follow in that branch, and the sum has only one term left: a **weight** that shrinks from step to step.
#
# ## Example: light in fog
#
# A photon enters a bank of fog. In every step, it moves one metre. Then two random things can happen: a droplet **absorbs** it, or a droplet turns it around. How much light comes out on the other side, and how does that depend on the absorption?

# %%
DEPTH, STEPS, TURN = 5, 100, 0.3


def photon(absorption, key):
    """Follow one photon. Returns 1 if it gets through the fog."""
    def step(state, u):
        place, direction, alive, through = state
        place = place + direction * alive
        through = through + jnp.where(place >= DEPTH, alive, 0.0)
        alive = jnp.where((place >= DEPTH) | (place <= 0), 0.0, alive)
        alive = jnp.where(u[0] < absorption, 0.0, alive)          # absorbed?
        direction = jnp.where(u[1] < TURN, -direction, direction)
        return (place, direction, alive, through), None

    start = (0.0, 1.0, 1.0, 0.0)
    uniforms = jax.random.uniform(key, (STEPS, 2))
    return jax.lax.scan(step, start, uniforms)[0][3]


def light(method, absorption, runs=20_000, seed=0):
    keys = jax.random.split(jax.random.key(seed), runs)
    return jax.vmap(method, (None, 0))(absorption, keys)


absorption = 0.1
print("light that gets through: %.4f" % light(photon, absorption).mean())
print("gradient from JAX:       %.4f" % jax.grad(lambda a: light(photon, a).mean())(absorption))

# %% [markdown]
# The gradient is zero, because absorption is a hard decision.
#
# ## Fade instead of vanish
#
# Now look at it differently. Instead of one photon, imagine a small **packet** of light. In each step, a fraction of it is absorbed and the rest goes on. The packet never vanishes; it just gets weaker.
#
# So we replace the random question "is it absorbed?" with a **weight** that shrinks by the average amount.
#
# ::: exercise Exercise 1: average over the absorption
# Replace the line marked `absorbed?` above. The packet has a `weight`. What is left of it after one step?
# :::

# %% exercise
def packet(absorption, key):
    """Follow one packet. Returns the weight that gets through the fog."""
    def step(state, u):
        place, direction, weight, through = state
        place = place + direction * (weight > 0)
        through = through + jnp.where(place >= DEPTH, weight, 0.0)
        weight = jnp.where((place >= DEPTH) | (place <= 0), 0.0, weight)
        # GAP
        #~ weight = ...
        # SOLUTION
        weight = weight * (1 - absorption)
        # END
        direction = jnp.where(u[1] < TURN, -direction, direction)
        return (place, direction, weight, through), None

    start = (0.0, 1.0, 1.0, 0.0)
    uniforms = jax.random.uniform(key, (STEPS, 2))
    return jax.lax.scan(step, start, uniforms)[0][3]

# %% check
check("no absorption", light(packet, 0.0).mean(), light(photon, 0.0).mean())
check("straight through has 4 chances to fade", light(packet, 0.1).max(), 0.9 ** 4)
check("same average", light(packet, 0.1).mean(), light(photon, 0.1).mean(), tol=0.02)

# %% hint
# If 10% is absorbed, 90% is left.

# %%
def exact_light(absorption):
    """Average over everything: follow the share of light at every place."""
    def step(share, _):
        right, left = share                                      # moving right, moving left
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
report("light, photons", light(photon, absorption))
report("light, packets", light(packet, absorption))
print("light, exact           %7.4f\n" % exact_light(absorption))
report("gradient, photons", slopes(photon))
report("gradient, packets", slopes(packet))
print("gradient, exact        %7.4f" % jax.grad(exact_light)(absorption))

# %% [markdown]
# The gradient is right, and we didn't need a special method: the simulation is now a smooth function of the absorption.
#
# The result itself also has less noise. The photons got absorbed on the way and told us nothing more. Each packet reports how much of it arrives.
#
# ## All or nothing
#
# The histogram shows where the noise went. Averaging over the absorption has removed the most extreme part of it.

# %% figure
fig, axes = plt.subplots(1, 2, sharey=True)
bins = np.linspace(0, 1, 26)
axes[0].hist(light(photon, absorption), bins, color=BLUE)
axes[0].set(title="photons: all or nothing", xlabel="result of one run", ylabel="runs")
axes[1].hist(light(packet, absorption), bins, color=ORANGE)
axes[1].set(title="packets: something in between", xlabel="result of one run")
axes[0].set_yscale("log")
axes[0].set_ylim(1, 3e4)
plt.show()

# %% [markdown]
# ## Why not average over everything?
#
# In principle we could also average over the direction, which is what `exact_light` does. It keeps track of the share of light at every place. That works here because there are only a few places. In three dimensions, with colours and angles, there would be far too many.
#
# So the art is to **average over what is easy, and sample the rest**. Good candidates:
#
# - the *last* step before the result, such as the chance that a detector sees the photon
# - absorption and loss, as here
# - noise at the end with a known shape
# - a choice with only two or three outcomes, if it happens only once
#
# ## A trap: functions of an average
#
# Suppose we measured that a share of 0.25 gets through, and want to fit the absorption. The loss is
#
# $$
# L = (\text{average} - 0.25)^2, \qquad \frac{dL}{da} = 2\,(\text{average} - 0.25) \times \frac{d\,\text{average}}{da}.
# $$
#
# With a finite number of runs, both factors are noisy. If they come from the **same** runs, their noise is related, and the product is wrong **on average**. More repetitions don't help.
#
# The cure: compute the two factors from **different** runs.
#
# ::: exercise Exercise 2: independent halves
# Use the first half of the keys for the average, and the second half for its gradient.
# :::

# %% exercise
def average_light(absorption, keys):
    return jax.vmap(packet, (None, 0))(absorption, keys).mean()


def halves(absorption, keys):
    first, second = jnp.split(keys, 2)
    # GAP
    #~ average = ...
    #~ gradient = ...
    # SOLUTION
    average = average_light(absorption, first)
    gradient = jax.grad(average_light)(absorption, second)
    # END
    return 2 * (average - 0.25) * gradient

# %% check
few = keys[:8]
one_side = 2 * (average_light(0.1, few[:4]) - 0.25) * jax.grad(average_light)(0.1, few[4:])
check("each factor from its own half", halves(0.1, few), one_side)

# %% hint
# `average_light(absorption, keys)` gives the average for the keys you pass. `jax.grad(average_light)` takes the same arguments.

# %%
def naive(absorption, keys):
    return jax.grad(lambda a: (average_light(a, keys) - 0.25) ** 2)(absorption)


truth = 2 * (exact_light(absorption) - 0.25) * jax.grad(exact_light)(absorption)
print("runs    same runs   two halves     exact")
for n in (4, 16, 64):
    many = jax.random.split(jax.random.key(n), (80_000 // n, n))
    same = jax.vmap(naive, (None, 0))(absorption, many).mean()
    two = jax.vmap(halves, (None, 0))(absorption, many).mean()
    print(f"{n:4} {same:12.4f} {two:12.4f} {truth:9.4f}")

# %% [markdown]
# With few runs per step, the usual way is clearly off, even after averaging over thousands of repetitions. With the two halves, it is right for any number of runs.
#
# With many runs per step the difference disappears, so this matters most when the simulation is expensive. The same trap exists for every curved function of an average: a ratio, a logarithm, a likelihood. Splitting the runs is a full cure only for the square. For the others, use enough runs, and check by doubling them.
#
# ## Go deeper

# %% deeper Rare events
# If only one photon in a million gets through, most runs tell you nothing. Then change the chances so that the event happens more often, and correct for it with a weight: *chance in reality / chance in the simulation*. This is called **importance sampling**. For the gradient, let the parameter appear in the first of the two chances only.

# %% deeper Very weak packets
# After many steps, a packet can be so weak that it isn't worth following. If you simply drop it, you introduce a bias. **Russian roulette** avoids this: below some weight, keep the packet with a chance of 10%, and multiply its weight by 10 if it survives. On average nothing changes.
#
# For the gradient, the decision to drop a packet must not depend on the parameter. Decide with `stop_gradient(weight)`. The division by the chance is then a constant.

# %% deeper Average and score together
# The direction of the photon is still random in our simulation. If the parameter were the chance to *turn around*, the packets wouldn't help, and you would need the score function of chapter 6 for the turns. Both methods can be used in one simulation: average over the absorption, and add the score for the turns. Try it: replace `TURN` by a parameter, and check your result with `exact_light`.
