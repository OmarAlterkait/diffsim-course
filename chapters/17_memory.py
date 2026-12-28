# title: Fit in memory
# number: 17
# summary: Measure first, then recompute or split
# time: 45 minutes
# needs: chapters 2 and 3
# hardware: CPU
# part: Sparsity and scale

# %% [markdown]
# In chapter 2 you saw the price of reverse mode: it has to store the values of every step. For a long simulation of a large system, this is often what stops you. The simulation itself runs fine, but its gradient doesn't fit into memory.
#
# There are two simple cures. **Recompute** what you didn't store, or **split** the work into parts. Both cost some time and save a lot of memory. But first, we measure.

# %% setup

# %% [markdown]
# ## The method
#
# A simulation with $T$ steps computes the states $x_1, x_2, \dots, x_T$. The backward pass visits them in **reverse order**, and at each step it needs the state from the forward pass. If a state takes the memory $S$, storing all of them takes
#
# $$
# \text{memory} = T \times S.
# $$
#
# There are three general ways to reduce this.
#
# **Recompute.** Divide the $T$ steps into $K$ sections and store only the state at the start of each: a **checkpoint**. On the way back, run one section again and use its $T/K$ states:
#
# $$
# \text{memory} = \Big(K + \frac{T}{K}\Big) \times S, \qquad \text{smallest for } K = \sqrt{T}: \quad 2\sqrt{T} \times S.
# $$
#
# For $T = 10{,}000$, that is 200 states instead of 10,000. The price is one more forward run.
#
# **Split.** If the loss is a sum over independent parts, $L = \sum_i L_i$, then so is its gradient, $\nabla L = \sum_i \nabla L_i$. Compute one part at a time and keep only the total. This costs no additional work.
#
# **Go forwards.** Forward mode needs no stored states at all. But it needs one run per parameter, so it is only for problems with few of them.
#
# You can combine all three.
#
# ## Example: looking into the ground with waves
#
# How do we know what is below our feet? We make a small bang at the surface and listen to the waves. Their speed depends on the rock they pass through. From the recordings, we want to find the speed **everywhere** in the ground.
#
# That's a large problem for a gradient: one parameter for each point of the map, and a long simulation.

# %%
SIZE, STEPS = 100, 400


def record(speed, source, steps=STEPS):
    """Send out a wave and record it at the surface."""
    def step(state, i):
        now, before = state
        padded = jnp.pad(now, 1)
        bend = padded[2:, 1:-1] + padded[:-2, 1:-1] + padded[1:-1, 2:] + padded[1:-1, :-2] - 4 * now
        after = 2 * now - before + speed ** 2 * bend
        after = after.at[2, source].add(jnp.exp(-((i - 20) / 8) ** 2))      # the bang
        return (after, now), after[2]

    start = (jnp.zeros((SIZE, SIZE)), jnp.zeros((SIZE, SIZE)))
    return jax.lax.scan(step, start, jnp.arange(steps))[1]


depth, side = jnp.mgrid[:SIZE, :SIZE]
rock = 0.4 + 0.15 * ((depth - 50) ** 2 + (side - 55) ** 2 < 15 ** 2)        # a round, harder rock
guess = jnp.full((SIZE, SIZE), 0.4)


def loss(speed, source, steps=STEPS):
    return jnp.sum((record(speed, source, steps) - record(rock, source, steps)) ** 2)


gradient = jax.jit(jax.grad(loss))(guess, 50)

# %% figure
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
axes[0].imshow(rock, cmap="Blues")
axes[0].set(title="speed in the ground", xlabel="position", ylabel="depth")
axes[1].imshow(record(rock, 50) - record(guess, 50), aspect="auto", cmap="RdBu", vmin=-0.3, vmax=0.3)
axes[1].set(title="echo of the rock", xlabel="position", ylabel="time")
limit = float(jnp.percentile(jnp.abs(gradient[8:]), 99.5))
axes[2].imshow(gradient, cmap="RdBu", vmin=-limit, vmax=limit)
axes[2].set(title="gradient for each point", xlabel="position", ylabel="depth")
for ax in axes:
    ax.grid(False)
plt.show()

# %% [markdown]
# One backward pass gives the gradient for all 10,000 points at once. It already shows roughly where something is hidden.
#
# ## Measure first
#
# Before a program runs, JAX can tell us how much working memory it needs:

# %%
def megabytes(f, *args):
    """Working memory of a compiled function."""
    plan = jax.jit(f).lower(*args).compile().memory_analysis()
    return plan.temp_size_in_bytes / 1e6


print("simulation: %6.1f MB" % megabytes(lambda s: loss(s, 50), guess))
print("gradient:   %6.1f MB" % megabytes(jax.grad(lambda s: loss(s, 50)), guess))

# %% [markdown]
# The gradient needs far more memory than the simulation, because it stores the waves of every step. Twice as many steps need twice the memory.
#
# ::: exercise Exercise 1: how much should it be?
# Always estimate the memory yourself, to see if the measured number makes sense. How many MB does it take to store one map of `SIZE` × `SIZE` numbers for each step? A number takes 4 bytes.
# :::

# %% exercise
def expected_megabytes(size, steps):
    # GAP
    #~ return ...
    # SOLUTION
    return size * size * steps * 4 / 1e6
    # END

# %% check
check("a small one", expected_megabytes(1000, 10), 40.0)

# %% hint
# The number of values per map, times the number of steps, times 4 bytes. One MB is a million bytes.

# %%
print("one map per step: %.1f MB" % expected_megabytes(SIZE, STEPS))

# %% [markdown]
# So the gradient stores about one map per step. For a real survey with $1000^3$ points and 10,000 steps, that would be 40 **million** MB. No computer has that.
#
# ## Recompute instead of storing
#
# Now we use checkpoints. With 400 steps in 20 sections of 20, we store 20 checkpoints and the 20 steps of the current section, instead of 400.
#
# In JAX, `jax.checkpoint(f)` means: don't store what happens inside `f`; compute it again when needed.
#
# ::: exercise Exercise 2: checkpoints
# The time loop is already divided into sections. Mark the function `section` for recomputing.
# :::

# %% exercise
def scan_in_sections(step, start, inputs, sections):
    """Like jax.lax.scan, but the gradient stores only the start of each section."""
    split = inputs.reshape(sections, -1)

    def section(state, inputs):
        return jax.lax.scan(step, state, inputs)

    # GAP
    #~ section = ...
    # SOLUTION
    section = jax.checkpoint(section)
    # END
    state, records = jax.lax.scan(section, start, split)
    return state, records.reshape(len(inputs), *records.shape[2:])

# %% check
chain = lambda x, s: scan_in_sections(lambda x, i: (jnp.sin(x) + i, x), x, jnp.arange(100.0), s)[0]
plain = lambda x: jax.lax.scan(lambda x, i: (jnp.sin(x) + i, x), x, jnp.arange(100.0))[0]
check("the same result", chain(0.3, 10), plain(0.3))
big = jnp.ones(100_000)
less = megabytes(jax.grad(lambda x: chain(x, 10).sum()), big) < megabytes(jax.grad(lambda x: plain(x).sum()), big) / 2
check("less memory", less, True)

# %% hint
# `jax.checkpoint` takes a function and returns a function that does the same.

# %%
def record_checkpointed(speed, source, sections):
    def step(state, i):
        now, before = state
        padded = jnp.pad(now, 1)
        bend = padded[2:, 1:-1] + padded[:-2, 1:-1] + padded[1:-1, 2:] + padded[1:-1, :-2] - 4 * now
        after = 2 * now - before + speed ** 2 * bend
        after = after.at[2, source].add(jnp.exp(-((i - 20) / 8) ** 2))
        return (after, now), after[2]

    start = (jnp.zeros((SIZE, SIZE)), jnp.zeros((SIZE, SIZE)))
    return scan_in_sections(step, start, jnp.arange(STEPS), sections)[1]


measured = record(rock, 50)


def loss_checkpointed(speed, sections):
    return jnp.sum((record_checkpointed(speed, 50, sections) - measured) ** 2)


def milliseconds(f, *args):
    f = jax.jit(f)
    times = []
    for _ in range(4):
        start = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - start)
    return 1000 * min(times[1:])


# %% figure
counts = [2, 5, 10, 20, 40, 80, 200]
grads = {s: jax.grad(lambda speed, s=s: loss_checkpointed(speed, s)) for s in counts}
memory = [megabytes(g, guess) for g in grads.values()]
plain_loss = lambda s: jnp.sum((record(s, 50) - measured) ** 2)
fig, ax = plt.subplots()
ax.axhline(megabytes(jax.grad(plain_loss), guess), color=GREY, ls="--", label="store everything")
ax.semilogx(counts, memory, "o-", color=BLUE, label="checkpoints")
ax.set(xlabel="number of sections", ylabel="memory (MB)")
ax.set_xticks(counts, counts)
ax.minorticks_off()
ax.set_ylim(0)
ax.legend(loc="center")
plt.show()
print("same gradient:", bool(jnp.allclose(jax.grad(plain_loss)(guess), grads[20](guess), rtol=1e-3, atol=1e-4)))
print("time, store everything: %4.0f ms" % milliseconds(jax.grad(plain_loss), guess))
print("time, 20 sections:      %4.0f ms" % milliseconds(grads[20], guess))

# %% [markdown]
# The best choice is in the middle, near the **square root** of the number of steps. With few sections, each one is long and has to be stored. With many, there are too many checkpoints.
#
# ## Split the sum
#
# In a real survey, there are many bangs at different places, and the loss is the sum over all of them. With `vmap`, they run side by side, and each one needs its own memory.
#
# So we compute the gradients **one after the other**, and only keep the total.
#
# ::: exercise Exercise 3: one after the other
# `scan` goes through the sources. Add the gradient for this source to the total.
# :::

# %% exercise
def gradient_one_by_one(loss, speed, sources):
    def add(total, source):
        # GAP
        #~ total = ...
        # SOLUTION
        total = total + jax.grad(loss)(speed, source)
        # END
        return total, None

    return jax.lax.scan(add, jnp.zeros_like(speed), sources)[0]


def gradient_together(loss, speed, sources):
    return jax.grad(lambda s: jax.vmap(loss, (None, 0))(s, sources).sum())(speed)

# %% check
toy = lambda x, s: jnp.sum(x ** 2) * s
check("a sum of gradients", gradient_one_by_one(toy, jnp.ones(3), jnp.arange(4.0)), [12.0, 12.0, 12.0])

# %% hint
# `jax.grad(loss)` is a function of `(speed, source)`.

# %%
sources = jnp.arange(10, 90, 10)
short = lambda speed, source: loss(speed, source, 200)
for name, method in (("together", gradient_together), ("one by one", gradient_one_by_one)):
    print(f"{name:11} {megabytes(lambda s: method(short, s, sources), guess):6.1f} MB")

# %% [markdown]
# Important: take the gradient **inside** the loop. If you first add up the loss in a loop and then differentiate the whole thing, JAX stores the notes of all parts again.
#
# You can also go in between, with groups of a few at a time, to keep the hardware busy. `jax.lax.map(f, xs, batch_size=8)` does that.
#
# ## The recipe
#
# 1. **Measure** the memory of the gradient, and compare with your estimate.
# 2. If the loss is a **sum**, split it, and take the gradient of each part.
# 3. If the simulation is **long**, use checkpoints, with about $\sqrt{\text{steps}}$ sections.
# 4. If there are only a **few parameters**, use forward mode. It doesn't store anything.
#
# ## Go deeper

# %% deeper More levels
# Sections can have sections of their own. With three levels, 1,000,000 steps need about 300 stored states instead of 2,000, and each step is computed three times instead of twice. The library *Equinox* has a loop with this built in, and *Diffrax* uses such a scheme for differential equations.

# %% deeper What exactly is stored?
# `jax.ad_checkpoint.print_saved_residuals(f, x)` lists every array that the backward pass keeps, with the line of code it comes from. Often a single large array is the culprit, and you can compute it differently.
#
# With `jax.checkpoint(f, policy=...)` you decide in detail: for example, store the results of expensive operations and recompute the cheap ones.

# %% deeper Smaller numbers
# Half the precision means half the memory. You could store the checkpoints in 16 bits and compute in 32. But a sum over many small numbers needs *more* precision, not less. Check the gradient again after such a change (chapter 4), since rounding hurts the gradient before you see it in the result.
