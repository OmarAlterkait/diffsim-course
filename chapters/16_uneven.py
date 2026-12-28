# title: Uneven work
# number: 16
# summary: Don't wait for the slowest
# time: 45 minutes
# needs: chapter 3
# hardware: CPU
# part: Sparsity and scale

# %% [markdown]
# With `vmap` we run thousands of simulations side by side. This is perfect if all of them take the same number of steps. But often they don't: one photon gets out at once, another one bounces around for ages.
#
# Then everybody has to wait for the slowest one. In this chapter you will measure how much time that wastes, and get it back by **refilling**: as soon as one is done, the next one takes its place.

# %% setup

# %% [markdown]
# ## The method
#
# We have $N$ independent items, and item $i$ needs $n_i$ steps. A parallel computer works on many of them at once, in **lanes**. All lanes take their steps together. Compare the work that is needed with the work that is done:
#
# | Strategy | Work done |
# |---|---|
# | the minimum | $\sum_i n_i = N \times \text{average}$ |
# | wait for all (`vmap`) | $N \times \text{longest}$ |
# | refill free lanes | $\approx N \times \text{average}$, plus the cost of refilling |
#
# So waiting costs a factor of *longest / average*. If all items are alike, that is 1. If the lengths vary a lot, it can be 10 or 100, and it grows with $N$.
#
# There are three general ways to avoid it:
#
# - **Sort:** put items of similar length together, and run group after group. You must know the lengths in advance.
# - **Compact:** from time to time, remove the finished ones and go on with a smaller array.
# - **Refill:** keep the number of lanes fixed, and give each free lane a new item from a queue.
#
# Refilling needs very little. Each lane holds the state of its item, and the number of that item. One counter says which item is next. The results go into a sum, or into a list at the place of the item.
#
# One detail matters: the random numbers must belong to the **item**, not to the lane. Then the result doesn't depend on which lane happens to do the work.
#
# ## Example: photons with different lifetimes
#
# A photon starts in the middle of a cloud and takes random steps to the left or right, until it gets out. The cloud ends 10 steps away on each side. With every step, a little light is absorbed, so a photon that takes $n$ steps comes out with the brightness $e^{-a n}$.
#
# How long it takes is random. We use a `while_loop`, which runs until its condition is false.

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
keys = jax.random.split(jax.random.key(0), PHOTONS)      # one for each photon
steps = jax.jit(jax.vmap(lifetime))(keys)

# %% figure
fig, ax = plt.subplots()
ax.hist(steps, 80, color=BLUE)
for value, name in ((steps.mean(), "average"), (steps.max(), "longest")):
    ax.axvline(value, color=ORANGE, lw=1.5)
    ax.annotate(f"{name}: {value:.0f}", (value, ax.get_ylim()[1] * 0.85), (-6 if name == "longest" else 6, 0), textcoords="offset points", ha="right" if name == "longest" else "left", color=INK)
ax.set(xlabel="steps until a photon is out", ylabel="photons")
plt.show()

# %% [markdown]
# ## What `vmap` does to a loop
#
# Under `vmap`, the loop runs until the **last** photon is out. Photons that are finished still take part in every step; their results are just thrown away.
#
# ::: exercise Exercise 1: how much is wasted?
# Which share of the work is useful? Compare the steps that were needed with the steps that were done.
# :::

# %% exercise
def useful_share(steps):
    # GAP
    #~ return ...
    # SOLUTION
    return steps.sum() / (steps.max() * len(steps))
    # END

# %% check
check("two photons", useful_share(jnp.array([10, 30])), 40 / 60)
check("no waste if all are equal", useful_share(jnp.array([7, 7, 7])), 1.0)

# %% hint
# Needed: the sum of all steps. Done: the largest number of steps, times the number of photons.

# %%
print("useful work: %.0f %%" % (100 * useful_share(steps)))
for n in (10, 100, 1000, 20_000):
    print(f"with {n:6,} photons: {100 * useful_share(steps[:n]):3.0f} %")

# %% [markdown]
# It gets worse with more photons, because it becomes more likely that a very slow one is among them.
#
# ## Refill
#
# At a busy counter, the next customer steps up as soon as one is done. We do the same with our lanes. When a photon is out, we add its brightness to the total, and the lane takes the next one from the queue.
#
# If several lanes finish in the same step, each must get a different photon. The trick is a running count: `jnp.cumsum(done)` numbers the finished lanes 1, 2, 3, ...
#
# ::: exercise Exercise 2: next, please!
# `next_item` is the first photon still waiting in the queue. Compute the number of the photon that each finished lane takes.
# :::

# %% exercise
def refill(item, done, next_item):
    """Give each finished lane a new item. Returns the items and the new front of the queue."""
    order = jnp.cumsum(done)    # 1, 2, 3, ... for the finished lanes
    # GAP
    #~ new = ...
    # SOLUTION
    new = next_item + order - 1
    # END
    return jnp.where(done, new, item), next_item + done.sum()

# %% check
item, front = refill(jnp.array([4, 5, 6, 7]), jnp.array([False, True, False, True]), 8)
check("lanes 1 and 3 get the photons 8 and 9", item, [4, 8, 6, 9])
check("the queue moves on", front, 10)

# %% hint
# The first finished lane has `order` 1 and should get `next_item` itself.

# %% [markdown]
# Refilling takes some time itself. So we let each lane take a few steps before we look who is done. A photon that gets out in between just waits for the next refill.

# %%
def light(absorption, keys, lanes, moves=8):
    """Average brightness of the photons that come out. Also returns the number of steps done."""
    photons = len(keys)

    def turn(state):
        place, n, item, next_item, total, count = state
        lane_keys = keys[item % photons]

        def one_move(state, _):
            place, n = state
            inside = jnp.abs(place) < EDGE
            return (place + inside * jax.vmap(move)(lane_keys, n), n + inside), None

        (place, n), _ = jax.lax.scan(one_move, (place, n), None, length=moves)
        done = (jnp.abs(place) >= EDGE) & (item < photons)    # items beyond the end don't count
        total = total + jnp.sum(jnp.where(done, jnp.exp(-absorption * n), 0.0))
        item, next_item = refill(item, done, next_item)
        place, n = jnp.where(done, 0, place), jnp.where(done, 0, n)
        return place, n, item, next_item, total, count + moves

    working = lambda state: jnp.any(state[2] < photons)
    zeros = jnp.zeros(lanes, int)
    start = (zeros, zeros, jnp.arange(lanes), lanes, 0.0, 0)
    *_, total, count = jax.lax.while_loop(working, turn, start)
    return total / photons, count


def light_vmap(absorption, keys):
    return jnp.mean(jnp.exp(-absorption * jax.vmap(lifetime)(keys)))


def exact(absorption):
    return 1 / jnp.cosh(EDGE * jnp.arccosh(jnp.exp(absorption)))


a, LANES = 0.01, 512
refilled = jax.jit(light, static_argnums=2)
waiting = jax.jit(light_vmap)
brightness, count = refilled(a, keys, LANES)
print("vmap:   %.5f" % waiting(a, keys))
print("refill: %.5f" % brightness)
print("exact:  %.5f\n" % exact(a))
print("useful work with refill: %.0f %%" % (100 * steps.sum() / (count * LANES)))

# %% [markdown]
# Both give the same number, because each photon has its own key, whichever lane it runs in. And nearly all the work is useful now. A little is lost at the very end, when the queue is empty and the last lanes finish.

# %%
def milliseconds(f, *args):
    times = []
    for _ in range(4):
        start = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - start)
    return 1000 * min(times[1:])


t_wait, t_refill = milliseconds(waiting, a, keys), milliseconds(refilled, a, keys, LANES)
print(f"vmap:   {t_wait:6.0f} ms")
print(f"refill: {t_refill:6.0f} ms   ({t_wait / t_refill:.1f} times faster)")

# %% [markdown]
# The gain is smaller than the useful share suggests, because refilling costs time too.
#
# ## Measure on your hardware
#
# On a GPU, the balance is different again. We measured 1,000,000 and 8,000,000 photons on an NVIDIA A100:
#
# | | 1,000,000 | 8,000,000 |
# |---|---|---|
# | `vmap` | 62 ms | 438 ms |
# | refill after every step | 95 ms | 185 ms |
# | refill after 16 steps | 29 ms | 57 ms |
#
# (with 524,288 lanes). For 1,000,000 photons, refilling after every step is **slower than doing nothing**, although it wastes far less work. A step here is so cheap that the refilling dominates. With 16 steps in between, it wins clearly.
#
# So a high useful share is not the goal in itself. The goal is less time. Try a few values for the number of lanes and the number of steps between refills. Good starting points are some hundred lanes on a CPU and a hundred thousand or more on a GPU, but well below the number of items.
#
# ## And the gradient?
#
# Reverse mode doesn't work through a `while_loop`, as we saw in chapter 10. But **forward mode** does, and for a single parameter it is the better choice anyway:

# %%
value, slope = jax.jvp(lambda a: light(a, keys, LANES)[0], (a,), (1.0,))
print("gradient: %.3f   exact %.3f" % (slope, jax.grad(exact)(a)))

# %% [markdown]
# This is right because the absorption only changes the brightness, not the path. If a parameter changes **when** a photon stops, remember chapters 6 and 7.
#
# With many parameters, you need reverse mode. Then use a `scan` with a fixed number of turns, or a tool made for this: see the extended case on `tallymap`.
#
# ## When is it worth it?
#
# | | What to do |
# |---|---|
# | nearly equal lengths | plain `vmap` |
# | lengths known in advance | sort by length, and run similar ones together |
# | very different lengths | refill |
# | a few extremely long ones | also think about cutting them short, without bias (Russian roulette, chapter 8) |
#
# Always measure the useful share first. If it is above a half, refilling can't gain more than a factor of 2.
#
# ## Go deeper

# %% deeper Squeeze out the finished ones
# Another way: run all photons for some steps, then move those that are still alive to the front of the array and continue with a smaller one. This is called **compaction**. Sizes must be fixed, so use a few standard ones, for example always half of the previous. It works well if you don't have a queue, but a fixed group that slowly dies out.

# %% deeper Different kinds of work
# Items can also differ in **what** they do, not only in how long. Under `vmap`, `jax.lax.cond` becomes a `where`: both branches are computed for everyone. If one branch is rare and expensive, collect the items that need it, with a fixed number of places as in chapter 15, and compute the branch only for those.
