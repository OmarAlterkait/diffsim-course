# title: Uneven workloads
# number: 16
# summary: Lane utilisation, and refilling lanes from a queue
# time: 45 minutes
# needs: chapter 3
# hardware: CPU
# part: Sparsity and scale

# %% [markdown]
# In chapter 3 we used `vmap` to run many simulations side by side. This is efficient if all of them need the same number of steps, but many simulations stop when something happens. A photon in a cloud may leave it after a few collisions or after many hundreds.
#
# When such simulations advance together, the whole group has to continue until its slowest member has finished. In this chapter we calculate how much work is wasted in this way, and recover most of it by **refilling**: a simulation that has finished is replaced immediately by the next one in a queue.

# %% setup

# %% [markdown]
# ## Lanes and utilisation
#
# We consider $N$ independent simulations, which we call *items*. Item $i$ needs $n_i$ steps. A parallel processor works on many items at once, each in its own **lane**, and with `vmap` all lanes carry out their steps together.
#
# If every item has its own lane from beginning to end, all $N$ lanes run until the longest item has finished, which takes $N \max_i n_i$ steps in total. Only $\sum_i n_i$ of them were needed. The ratio of the two is the **utilisation** of the lanes,
#
# $$
# U = \frac{\sum_i n_i}{N\,\max_i n_i} = \frac{\text{average length}}{\text{largest length}}.
# $$
#
# It equals 1 if all items have the same length. If the lengths vary strongly, it can be far below 1, and it usually decreases as $N$ grows, because a larger sample is more likely to contain an exceptionally long item.
#
# ## Strategies for uneven items
#
# There are three general ways to improve the utilisation. If the lengths are known in advance, we can *sort* the items and run those of similar length together. We can also stop the calculation from time to time, remove the finished items, and continue with a smaller array, which is called *compaction*. Refilling keeps the number of lanes constant and gives a new item to each lane that becomes free. We concentrate on it here, because it needs no knowledge about the lengths. Aila and Laine (2009) studied the method for tracing rays of light on GPUs.
#
# Refilling needs little bookkeeping. Each lane holds the state of its item together with the number of that item, and a single counter points to the front of the queue. The results are added to a sum, or written to the position that belongs to the item.
#
# The random numbers must be assigned to the items. The result of the whole calculation then does not depend on the number of lanes, apart from rounding.
#
# ## Example: photons in a cloud
#
# A photon starts in the middle of a cloud and moves in one dimension. In each step it moves by one unit of length to the left or to the right, with equal probability, and it leaves the cloud at a distance of 10 units from the centre. The number $n$ of steps that it needs is random.
#
# The cloud also absorbs light. As in chapter 8, each photon represents a packet of light, but here its intensity decreases by the factor $e^{-a}$ in each step, where $a$ is the absorption per step. After $n$ steps the fraction $e^{-an}$ is left. We want the expectation $B(a) = \mathbb{E}[e^{-an}]$, the fraction of the light that escapes.
#
# This model has the exact solution $B(a) = 1/\cosh(10\,\kappa)$ with $\cosh\kappa = e^{a}$, which we use for comparison.
#
# We first simulate the photons with `vmap`. The loop uses `jax.lax.while_loop(condition, step, start)`, which repeats `step` as long as `condition` is true. The function `jax.random.fold_in(key, n)` makes a new key from a key and an integer, so every step of every photon has its own.

# %%
EDGE = 10


def move(key, n):
    """The random step number n of a photon: -1 or +1."""
    return jnp.where(jax.random.bernoulli(jax.random.fold_in(key, n)), 1, -1)


def lifetime(key):
    """Number of steps until a photon leaves the cloud."""
    inside = lambda state: jnp.abs(state[0]) < EDGE
    step = lambda state: (state[0] + move(key, state[1]), state[1] + 1)
    return jax.lax.while_loop(inside, step, (0, 0))[1]


PHOTONS = 20_000
keys = jax.random.split(jax.random.key(0), PHOTONS)      # one key for each photon
steps = jax.jit(jax.vmap(lifetime))(keys)
print("average number of steps: %.0f" % steps.mean())
print("largest number of steps: %d" % steps.max())

# %% figure Number of steps that 20,000 photons need to leave the cloud. The orange lines mark the average and the largest value.
fig, ax = plt.subplots()
ax.hist(steps, 80, color=BLUE)
for value, name in ((steps.mean(), "average"), (steps.max(), "largest")):
    ax.axvline(value, color=ORANGE, lw=1.5)
    ax.annotate(f"{name}: {value:.0f}", (value, ax.get_ylim()[1] * 0.85), (-6 if name == "largest" else 6, 0), textcoords="offset points", ha="right" if name == "largest" else "left", color=INK)
ax.set(xlabel="steps until a photon leaves the cloud", ylabel="photons")
plt.show()

# %% [markdown]
# The average is close to $10^2 = 100$, the exact expectation for this random walk. The distribution in Figure 16.1 has a long tail, and the slowest photon needs more than eight times as many steps as the average one.
#
# ## Utilisation under `vmap`
#
# A `while_loop` under `vmap` continues until the condition is false for all photons. For those that have left the cloud, new values are still computed in every step and then discarded.
#
# ::: exercise Exercise 1: The utilisation
# The array `steps` contains the number of steps $n_i$ of each photon. Return the utilisation $U$ if every photon keeps its own lane until all have finished.
# :::

# %% exercise
def utilisation(steps):
    # GAP
    #~ return ...
    # SOLUTION
    return steps.sum() / (steps.max() * len(steps))
    # END

# %% check
check("two photons", utilisation(jnp.array([10, 30])), 40 / 60)
check("equal lengths", utilisation(jnp.array([7, 7, 7])), 1.0)

# %% hint
# Divide the number of steps that were needed by the number that all lanes carried out together. `len(steps)` is the number of lanes.

# %%
for n in (10, 100, 1000, 20_000):
    print(f"{n:6,} photons: utilisation {100 * utilisation(steps[:n]):3.0f} %")

# %% [markdown]
# With 20,000 photons, only 12% of the work is useful. The utilisation falls with the number of photons, as expected. The decrease becomes slow because the tail of this distribution is exponential, and the largest of $N$ values from such a distribution grows only as $\log N$.
#
# ## Refilling
#
# When a photon has left the cloud, we add its intensity to the total and give its lane the next photon from the queue. If several lanes finish in the same step, each of them must receive a different photon. A cumulative sum provides the numbering: if `done` is true for the lanes that have finished, `jnp.cumsum(done)` counts these lanes 1, 2, 3 and so on. Figure 16.2 shows the effect for the first 16 photons.

# %% figure The first 16 photons of the example. Each row is a lane, each blue bar is the useful work for one photon, and grey is wasted work. Left: every photon has its own lane until the longest one has finished. Right: four lanes that receive a new photon from the queue at the first refill (every 8 steps) after the old one has left. The refilled run takes more steps, but on so few lanes that its total area, the work, is much smaller.
lengths = np.asarray(steps[:16])
own = [[(0, n)] for n in lengths]                     # for each lane: start and length of its photons
shared, free = [[] for _ in range(4)], np.zeros(4, int)
for n in lengths:                                     # the queue: the lane that is free first takes the next photon
    lane = free.argmin()
    shared[lane].append((free[lane], n))
    free[lane] += 8 * np.ceil(n / 8)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True, sharey=True)
for ax, lanes, title in zip(axes, (own, shared), ("one lane per photon", "four lanes with refilling")):
    end = max(start + n for lane in lanes for start, n in lane)
    ax.barh(range(len(lanes)), end, color="#dcdcdc", height=0.8)
    for row, lane in enumerate(lanes):
        ax.barh([row] * len(lane), [n for _, n in lane], left=[start for start, _ in lane], color=BLUE, height=0.8, ec="white", lw=0.8)
    ax.set(title=f"{title}: utilisation {100 * lengths.sum() / (end * len(lanes)):.0f}%", xlabel="step", ylabel="lane", yticks=[])
    ax.grid(False)
axes[0].invert_yaxis()
plt.show()

# %% [markdown]
# ::: exercise Exercise 2: Assigning new photons
# The array `item` contains the number of the photon in each lane, and `next_item` is the number of the first photon in the queue. For the lanes where `done` is true, `order` is 1, 2, 3 and so on. Compute `new`, the number of the photon that each finished lane receives. (Its value in the other lanes does not matter.)
# :::

# %% exercise
def refill(item, done, next_item):
    """Give a new item to each finished lane. Returns the items and the new front of the queue."""
    order = jnp.cumsum(done)    # 1, 2, 3, ... for the finished lanes
    # GAP
    #~ new = ...
    # SOLUTION
    new = next_item + order - 1
    # END
    return jnp.where(done, new, item), next_item + done.sum()

# %% check
item, front = refill(jnp.array([4, 5, 6, 7]), jnp.array([False, True, False, True]), 8)
check("lanes 1 and 3 receive photons 8 and 9", item, [4, 8, 6, 9])
check("the front of the queue", front, 10)

# %% hint
# The first finished lane has `order` 1 and should receive the photon `next_item` itself.

# %% [markdown]
# Refilling takes time itself, and a step of this simulation is very cheap. We therefore let each lane take several steps before we look for finished photons. A photon that leaves the cloud in the meantime waits until the next refill. The calculation ends when the item numbers of all lanes lie beyond the end of the queue.

# %%
def light(absorption, keys, lanes, moves=8):
    """Average intensity of the photons that come out. Also returns the number of steps done by each lane."""
    photons = len(keys)

    def iteration(state):
        place, n, item, next_item, total, count = state
        lane_keys = keys[item % photons]  # the key belongs to the photon

        def one_move(state, _):
            place, n = state
            inside = jnp.abs(place) < EDGE
            return (place + inside * jax.vmap(move)(lane_keys, n), n + inside), None

        (place, n), _ = jax.lax.scan(one_move, (place, n), None, length=moves)
        # items beyond the end do not count
        done = (jnp.abs(place) >= EDGE) & (item < photons)
        total = total + jnp.sum(jnp.where(done, jnp.exp(-absorption * n), 0.0))
        item, next_item = refill(item, done, next_item)
        place, n = jnp.where(done, 0, place), jnp.where(done, 0, n)
        return place, n, item, next_item, total, count + moves

    working = lambda state: jnp.any(state[2] < photons)
    zeros = jnp.zeros(lanes, int)
    start = (zeros, zeros, jnp.arange(lanes), lanes, 0.0, 0)
    *_, total, count = jax.lax.while_loop(working, iteration, start)
    return total / photons, count


def light_vmap(absorption, keys):
    return jnp.mean(jnp.exp(-absorption * jax.vmap(lifetime)(keys)))


def exact(absorption):
    return 1 / jnp.cosh(EDGE * jnp.arccosh(jnp.exp(absorption)))


a, LANES = 0.01, 512
with_refilling = jax.jit(light, static_argnums=2)
with_vmap = jax.jit(light_vmap)
intensity, count = with_refilling(a, keys, LANES)
error = jnp.std(jnp.exp(-a * steps)) / PHOTONS ** 0.5
print("vmap:      %.5f +- %.5f" % (with_vmap(a, keys), error))
print("refilling: %.5f +- %.5f" % (intensity, error))
print("exact:     %.5f\n" % exact(a))
print("utilisation with refilling: %.0f %%" % (100 * steps.sum() / (count * LANES)))

# %% [markdown]
# Both programs give the same number, because each photon has its own key and therefore the same path in both. The difference from the exact value is about one standard error. The utilisation has increased from 12% to 90%. The rest is lost while photons wait for the next refill, and at the end, when the queue is empty and the last lanes are still running.
#
# We now compare the running times.

# %%
def milliseconds(f, *args):
    times = []
    for _ in range(4):
        start = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - start)
    return 1000 * min(times[1:])


t_vmap, t_refilling = milliseconds(with_vmap, a, keys), milliseconds(with_refilling, a, keys, LANES)
print(f"vmap:      {t_vmap:6.0f} ms")
print(f"refilling: {t_refilling:6.0f} ms   (a factor of {t_vmap / t_refilling:.1f})")

# %% [markdown]
# The gain in time is usually smaller than the utilisation suggests, because a step with refilling costs more than a step without.
#
# ## Utilisation and running time on a GPU
#
# The balance depends on the hardware. We measured the same functions on an NVIDIA A100 with JAX 0.11.2 in December 2026, with 524,288 lanes for the versions with refilling:
#
# | Method | 1,000,000 photons | 8,000,000 photons |
# |---|---|---|
# | `vmap` | 62 ms | 438 ms |
# | refilling after every step | 95 ms | 185 ms |
# | refilling after every 16 steps | 29 ms | 57 ms |
#
# With one million photons, refilling after every step is slower than plain `vmap`, although it wastes much less work, because each step is so cheap that the refilling dominates the cost. With 16 steps between refills, the calculation becomes about twice as fast as `vmap`, or almost eight times as fast with eight million photons.
#
# What counts in the end is the running time. A high utilisation is only a means to it. The best number of lanes and of steps between refills has to be found by trial. The values used here, a few hundred lanes on a CPU and several hundred thousand on a large GPU, can serve as a starting point, provided that the number of lanes remains well below the number of items.
#
# ## The gradient
#
# Reverse mode cannot be applied to a `while_loop`, because the number of steps, and with it the memory for the residuals, is not known in advance. Forward mode needs no residuals, and for a single parameter it is the better choice in any case (chapter 2).

# %%
value, gradient = jax.jvp(lambda a: light(a, keys, LANES)[0], (a,), (1.0,))
print("gradient: %.3f   exact %.3f" % (gradient, jax.grad(exact)(a)))

# %% [markdown]
# The gradient agrees with the exact derivative. Differentiating the program is justified here because the absorption changes the intensity of a photon but leaves its path unchanged. If a parameter affects the decision to stop, one of the methods of chapters 6 to 8 is needed.
#
# For many parameters we need reverse mode. One possibility is a `scan` with a fixed number of iterations that is large enough for all photons, which stores the residuals of every iteration. Another is a library that is made for such loops, which is the subject of chapter 19.
#
# ## Choosing a strategy
#
# The first step is to measure the utilisation. If it is above one half, a perfect distribution of the work would save less than a factor of 2, and plain `vmap` is usually good enough. If it is low, sorting is the simplest solution where the lengths can be predicted, and refilling is suited to long queues of items whose lengths cannot.
#
# If the longest items contribute little to the result, we can also end them early. Simply cutting them off would introduce a bias, whereas Russian roulette (chapter 8) leaves the expectation unchanged.
#
# ## Further topics

# %% deeper Compaction
# Compaction runs all items for some steps, moves those that are still active to the front of the array, and continues with a smaller array. Since the sizes must be fixed when the program is compiled, one uses a small set of them, for example half of the previous size each time. The method is a good choice for a fixed group of items without a queue.

# %% deeper Items that need different operations
# Items can also differ in the kind of work that they need. Under `vmap`, `jax.lax.cond` is converted to an operation that computes both branches for all items and then selects one of the results. If one branch is rare and expensive, it is better to collect the items that need it in an array with a fixed capacity, as in chapter 15, and to compute the branch for these items only.

# %% [markdown]
# ## References
#
# - T. Aila and S. Laine (2009). *Understanding the Efficiency of Ray Traversal on GPUs*. High Performance Graphics, 145–149. [doi:10.1145/1572769.1572792](https://doi.org/10.1145/1572769.1572792). A study of lane utilisation and of refilling for a different kind of uneven loop.
# - JAX documentation. [`jax.lax.while_loop`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html). Explains why the loop can be differentiated in forward mode only.
