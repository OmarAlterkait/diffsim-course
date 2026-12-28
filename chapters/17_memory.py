# title: Memory and checkpointing
# number: 17
# summary: Memory of reverse mode, checkpoints and gradient accumulation
# time: 45 minutes
# needs: chapters 2 and 3
# hardware: CPU
# part: Sparsity and scale

# %% [markdown]
# Reverse mode computes the gradient for any number of parameters at the cost of a few simulations, but it has to store the residuals, the intermediate values that the backward pass requires (chapter 2). Their number grows with the length of the simulation, so for a large system the simulation may fit into memory easily while its gradient does not.
#
# Two methods reduce the memory. We can store only some of the states and compute the others again when they are needed, or we can divide the loss into parts and differentiate them one after another. We derive how much memory each of them needs, and apply both to a problem from seismology in which the unknown is a map with 10,000 points.

# %% setup

# %% [markdown]
# ## Memory of the backward pass
#
# A simulation with $T$ time steps computes the states $x_1, x_2, \dots, x_T$. The backward pass goes through the steps in reverse order and needs the local derivatives at each state. If the residuals of one step occupy the memory $S$, storing them for all steps takes
#
# $$
# M = T\,S.
# $$
#
# The simulation alone needs a memory of the order of $S$, because each state can be discarded as soon as the next one is known.
#
# ## Checkpointing
#
# We divide the $T$ steps into $K$ sections and store in the forward pass only the state at the start of each section, which is called a **checkpoint**. The backward pass begins with the last section. It runs this section again from its checkpoint, stores the residuals of its $T/K$ steps, uses them, and discards them before it turns to the section before. If a checkpoint and the residuals of one step are of about the same size $S$, the memory is
#
# $$
# M(K) = \Big(K + \frac{T}{K}\Big)\,S.
# $$
#
# This is smallest for $K = \sqrt{T}$, where $M = 2\sqrt{T}\,S$. For $T = 10{,}000$ steps, we have to store 200 states instead of 10,000. In return, every step is computed twice in the forward direction (Griewank and Walther, 2000; Chen et al., 2016).
#
# ## Gradient accumulation
#
# If the loss is a sum of independent parts, for example over different measurements, the gradient is a sum as well:
#
# $$
# L = \sum_i L_i, \qquad \nabla L = \sum_i \nabla L_i.
# $$
#
# We can compute the gradient of one part, add it to a running total, and release the memory of its residuals before we begin with the next part. This is called **gradient accumulation**. It requires no additional operations, but the parts no longer run side by side.
#
# If there are only a few parameters, there is a third possibility. Forward mode needs one pass per parameter but stores no residuals.
#
# ## Example: seismic imaging
#
# Geophysicists study the ground with sound waves. A **seismic source** at the surface, such as a small explosion, sends out a wave, which is reflected where the properties of the rock change, and a row of receivers records the reflections. We want to find the wave speed $c$ at every point of the ground such that a simulation reproduces the recordings. This is known as **full-waveform inversion** (Virieux and Operto, 2009).
#
# We use a vertical cross-section of the ground. The amplitude $u$ of the wave obeys the wave equation
#
# $$
# \frac{\partial^2 u}{\partial t^2} = c^2\,\nabla^2 u + q,
# $$
#
# where $q$ is the source and $\nabla^2 u$ the Laplacian. On a grid with spacing $\Delta x$ and with time steps $\Delta t$, finite differences give
#
# $$
# u_{t+1} = 2u_t - u_{t-1} + s^2\,\Lambda u_t + q_t, \qquad s = \frac{c\,\Delta t}{\Delta x},
# $$
#
# where $\Lambda u_t$ is the sum of the four neighbouring values minus four times the central one. The number $s$, called the *Courant number*, is the distance that the wave travels in one time step, in units of the grid spacing. The scheme is stable only for $s < 1/\sqrt{2} \approx 0.71$. Because $\Delta t$ and $\Delta x$ are fixed, we use the map of $s$ as our parameter, and call it `speed` in the code.
#
# The true ground has $s = 0.4$, with a round body of harder rock in which $s = 0.55$. As a first guess we take $s = 0.4$ everywhere. Outside the grid the amplitude is set to zero, which reflects the wave at the edges, whereas a realistic program would absorb it there.

# %%
SIZE, STEPS = 100, 400


def wave_step(speed, source):
    """One time step of the wave equation, for use with scan. `source` is the horizontal position of the source."""
    def step(state, i):
        now, before = state
        padded = jnp.pad(now, 1)
        laplacian = padded[2:, 1:-1] + padded[:-2, 1:-1] + padded[1:-1, 2:] + padded[1:-1, :-2] - 4 * now
        after = 2 * now - before + speed ** 2 * laplacian
        # a short pulse near the surface
        after = after.at[2, source].add(jnp.exp(-((i - 20) / 8) ** 2))
        return (after, now), after[2]  # record the wave near the surface

    return step


START = (jnp.zeros((SIZE, SIZE)), jnp.zeros((SIZE, SIZE)))


def record(speed, source, steps=STEPS):
    """The recordings of all receivers, with shape (steps, SIZE)."""
    return jax.lax.scan(wave_step(speed, source), START, jnp.arange(steps))[1]


depth, side = jnp.mgrid[:SIZE, :SIZE]
true_speed = 0.4 + 0.15 * ((depth - 50) ** 2 + (side - 55) ** 2 < 15 ** 2)
guess = jnp.full((SIZE, SIZE), 0.4)
measured = record(true_speed, 50)


def loss(speed):
    """Squared difference between the simulated and the measured recordings of one source."""
    return jnp.sum((record(speed, 50) - measured) ** 2)


gradient = jax.jit(jax.grad(loss))(guess)
print("loss at the first guess:", loss(guess))
print("shape of the gradient:  ", gradient.shape)

# %% figure Left: the true wave speed, as a Courant number. Centre: the part of the recordings that is caused by the hard rock. Right: the gradient of the loss at the uniform first guess, which is negative (red) where an increase of the speed would reduce the loss.
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
axes[0].imshow(true_speed, cmap="Blues")
axes[0].set(title="true speed", xlabel="position", ylabel="depth")
axes[1].imshow(measured - record(guess, 50), aspect="auto", cmap="RdBu", vmin=-0.1, vmax=0.1)
axes[1].set(title="reflected wave", xlabel="position", ylabel="time step")
limit = float(jnp.percentile(jnp.abs(gradient[8:]), 99.5))
axes[2].imshow(gradient, cmap="RdBu", vmin=-limit, vmax=limit)
axes[2].set(title="gradient of the loss", xlabel="position", ylabel="depth")
for ax in axes:
    ax.grid(False)
plt.show()

# %% [markdown]
# One backward pass has produced the gradient with respect to all 10,000 points of the map. It is strongest at the upper edge of the hard rock, where the recorded reflection originates, so it already indicates where the map has to be changed. The layers of alternating sign are due to the oscillation of the wave.
#
# ## Measuring the memory
#
# JAX can report the working memory of a compiled function without running it. We compare the loss with its gradient.

# %%
def megabytes(f, *args):
    """Working memory of a compiled function."""
    plan = jax.jit(f).lower(*args).compile().memory_analysis()
    return plan.temp_size_in_bytes / 1e6


print("loss:     %6.1f MB" % megabytes(loss, guess))
print("gradient: %6.1f MB" % megabytes(jax.grad(loss), guess))

# %% [markdown]
# The gradient needs far more memory than the loss. To see whether the number is plausible, we ask which residuals are required. The update is linear in $u$, so its derivative with respect to $u$ does not depend on the wave. The derivative with respect to $s$, however, is $2s\,\Lambda u_t$, so the backward pass needs the Laplacian of the wave at every time step.
#
# ::: exercise Exercise 1: An estimate of the memory
# How many megabytes are needed to store one map of `size` × `size` numbers for each of `steps` time steps? Each number takes 4 bytes, and one megabyte is $10^6$ bytes.
# :::

# %% exercise
def expected_megabytes(size, steps):
    # GAP
    #~ return ...
    # SOLUTION
    return size * size * steps * 4 / 1e6
    # END

# %% check
check("1000 x 1000 points, 10 steps", expected_megabytes(1000, 10), 40.0)

# %% hint
# Count the numbers that are stored, multiply by the size of one number, and convert to megabytes.

# %%
print("one map per step: %.1f MB" % expected_megabytes(SIZE, STEPS))

# %% [markdown]
# The estimate accounts for nearly all of the measured memory, so the gradient stores one map per time step. For a survey in three dimensions with $1000^3$ points and 10,000 time steps, the same calculation gives 40 million megabytes, or 40 TB, which is several hundred times the memory of a single GPU.
#
# ## Checkpoints in JAX
#
# The function `jax.checkpoint(f)` returns a function that computes the same as `f`, but whose residuals are not stored. In the backward pass, JAX calls `f` again to obtain them. To apply the scheme from above, we write the time loop as an outer loop over the sections and an inner loop over the steps of a section, and apply `jax.checkpoint` to the inner one. Figure 17.2 shows what is stored at each moment.

# %% figure What is kept in memory during the gradient of a run of 16 steps, drawn from top to bottom in the order of the computation. Each row is one operation: a step forwards (blue) or a step backwards (orange). A grey square is a stored residual of that step, and a narrow bar is a checkpoint. Left: all residuals are stored, at most 16. Right: with four sections, at most four checkpoints and four residuals are stored at the same time, and each step is computed twice.
def schedule(sections, steps=16):
    """List of (step, kind of operation, stored residuals, checkpoints), one entry for each operation."""
    size, rows = steps // sections, []
    kept = [size * k for k in range(sections)] if sections > 1 else []
    for t in range(steps):
        rows.append((t, "forward", list(range(t + 1)) if sections == 1 else [], [c for c in kept if c <= t]))
    for k in reversed(range(sections)):
        part, alive = range(size * k, size * (k + 1)), [c for c in kept if c <= size * k]
        if sections > 1:
            rows += [(t, "forward", list(range(part[0], t + 1)), alive) for t in part]
        rows += [(t, "backward", list(range(part[0], t + 1)), alive) for t in reversed(part)]
    return rows


fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharex=True, sharey=True)
for ax, sections, title in zip(axes, (1, 4), ("all residuals stored", "four sections with checkpoints")):
    for row, (step, kind, residuals, checkpoints) in enumerate(schedule(sections)):
        ax.barh([row] * len(residuals), 1, left=residuals, height=1, color="#d3d3d3", ec="white", lw=0.4)
        ax.barh([row] * len(checkpoints), 0.45, left=checkpoints, height=1, color=INK, lw=0)
        ax.barh(row, 1, left=step, height=1, color=BLUE if kind == "forward" else ORANGE, ec="white", lw=0.4)
    ax.set(title=title, xlabel="time step of the simulation", xticks=[0, 4, 8, 12, 16], yticks=[], xlim=(0, 16))
    ax.grid(False)
axes[0].set_ylabel("order of the computation")
axes[0].invert_yaxis()
plt.show()

# %% [markdown]
# ::: exercise Exercise 2: A loop with checkpoints
# The function `section` below runs the steps of one section with `scan`. Replace it by a version whose residuals are computed again in the backward pass.
# :::

# %% exercise
def scan_in_sections(step, start, inputs, sections):
    """Like jax.lax.scan, but the gradient stores only the state at the start of each section."""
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
check("less than half the memory", less, True)

# %% hint
# `jax.checkpoint` takes a function and returns a function that is called in the same way.

# %% [markdown]
# We use this loop for the wave equation and vary the number of sections.

# %%
def loss_with_checkpoints(speed, sections):
    recorded = scan_in_sections(wave_step(speed, 50), START, jnp.arange(STEPS), sections)[1]
    return jnp.sum((recorded - measured) ** 2)


def milliseconds(f, *args):
    f = jax.jit(f)
    times = []
    for _ in range(4):
        start = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - start)
    return 1000 * min(times[1:])


gradient_with_checkpoints = jax.grad(lambda speed: loss_with_checkpoints(speed, 20))
same = jnp.allclose(gradient, gradient_with_checkpoints(guess), rtol=1e-3, atol=1e-4)
print("same gradient:", bool(same))
print("all residuals stored: %5.1f MB, %4.0f ms" % (megabytes(jax.grad(loss), guess), milliseconds(jax.grad(loss), guess)))
print("20 sections:          %5.1f MB, %4.0f ms" % (megabytes(gradient_with_checkpoints, guess), milliseconds(gradient_with_checkpoints, guess)))

# %% figure Working memory of the gradient for different numbers of sections, compared with the memory needed if all residuals are stored. The horizontal axis is logarithmic.
counts = [2, 5, 10, 20, 40, 80, 200]
memory = [megabytes(jax.grad(lambda speed: loss_with_checkpoints(speed, s)), guess) for s in counts]
fig, ax = plt.subplots()
ax.axhline(megabytes(jax.grad(loss), guess), color=GREY, ls="--", label="all residuals stored")
ax.semilogx(counts, memory, "o-", color=BLUE, label="with checkpoints")
ax.set(xlabel="number of sections", ylabel="memory (MB)")
ax.set_xticks(counts, counts)
ax.minorticks_off()
ax.set_ylim(0)
ax.legend(loc="center")
plt.show()

# %% [markdown]
# The gradient is the same, and with 20 sections it needs about 3 MB instead of 16.5 MB. The time increases, because each step is computed once more.
#
# Figure 17.3 shows the behaviour that we derived above. With few sections, the residuals of the long sections dominate the memory, and with many sections, the checkpoints dominate. The minimum lies between 10 and 20 sections, slightly below $\sqrt{400} = 20$, because a checkpoint of the wave equation contains two maps, $u_t$ and $u_{t-1}$, whereas the residuals of one step are a single map. In units of one map, the memory is therefore $2K + T/K$, which is smallest for $K = \sqrt{T/2} \approx 14$.
#
# ## Accumulating the gradient over sources
#
# In a real survey, the source is fired at many positions, and the loss is the sum over all of them. With `vmap` over the positions, the residuals of all simulations have to be stored at the same time. We compare this with a loop that treats one source after another and keeps only the sum of the gradients.
#
# ::: exercise Exercise 3: Gradient accumulation
# The function `loss(speed, source)` returns the loss for one source. The loop goes through the array `sources` and carries the sum `total`, which has the same shape as `speed`. Add the gradient of the loss with respect to `speed` for the present source.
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
# `jax.grad(loss)` is a function of `speed` and `source`. It differentiates with respect to the first argument.

# %%
def loss_of_source(speed, source, steps=200):
    return jnp.sum((record(speed, source, steps) - record(true_speed, source, steps)) ** 2)


sources = jnp.arange(10, 90, 10)
for name, method in (("side by side", gradient_together), ("one by one", gradient_one_by_one)):
    print(f"{name:13} {megabytes(lambda s: method(loss_of_source, s, sources), guess):6.1f} MB")

# %% [markdown]
# Side by side, the 8 sources need about 8 times the memory of a single one. The gradient must be taken inside the loop. If we first sum the loss in a `scan` and then differentiate the result, the residuals of all sources are stored again, because the backward pass begins only after the last source.
#
# A compromise is to treat small groups of sources together, so that a powerful processor is not partly idle. `jax.lax.map(f, xs, batch_size=8)` does this for groups of 8.
#
# ## Choosing a method
#
# We begin by comparing the measured memory with an estimate, since a large discrepancy often points to an array that is stored unnecessarily. If the loss is a sum over many parts, accumulation is the first choice, because it requires no additional operations. If a single part is still too large, we add checkpoints, with a number of sections of the order of $\sqrt{T}$.
#
# ## Further topics

# %% deeper Several levels of checkpoints
# Sections can be divided into sections of their own. With two levels of 100 sections each, a simulation of 1,000,000 steps needs about 300 stored states, compared with 2,000 for a single level. Each step is then computed three times in the forward direction instead of twice. Griewank and Walther (2000) give the schedule that needs the fewest recomputed steps for a given number of checkpoints. The library *Diffrax* uses a scheme of this kind by default for differential equations.

# %% deeper Finding out what is stored
# After `import jax.ad_checkpoint`, the function `jax.ad_checkpoint.print_saved_residuals(f, x)` lists the arrays that the backward pass keeps, together with the line of code that produces each of them. Often a single large array accounts for most of the memory, and the calculation can be rearranged so that it is not needed.
#
# The choice between storing and recomputing can also be made for individual operations. With `jax.checkpoint(f, policy=...)`, we can for example store the results of expensive operations and recompute those of cheap ones.

# %% deeper Reduced precision
# Numbers with half the precision take half the memory, so one could store the checkpoints with 16 bits and compute with 32. The additional round-off errors may affect the gradient before they are visible in the result of the simulation, so the gradient should be tested again after such a change (chapter 4).

# %% deeper Local minima in full-waveform inversion
# The gradient in Figure 17.1 is the first step of a fit, which does not always succeed. Waves oscillate, so if the simulated wave arrives more than half a period too early or too late, the loss decreases when it is shifted towards the wrong oscillation, and the fit ends in a local minimum. This is called *cycle skipping*. A common countermeasure is to fit the low frequencies first, whose periods are longer (Virieux and Operto, 2009).

# %% [markdown]
# ## References
#
# - A. Griewank and A. Walther (2000). *Algorithm 799: revolve: an implementation of checkpointing for the reverse or adjoint mode of computational differentiation*. ACM Transactions on Mathematical Software 26, 19–45. [doi:10.1145/347837.347846](https://doi.org/10.1145/347837.347846). Optimal checkpointing.
# - T. Chen, B. Xu, C. Zhang and C. Guestrin (2016). *Training Deep Nets with Sublinear Memory Cost*. [arXiv:1604.06174](https://arxiv.org/abs/1604.06174). The $\sqrt{T}$ rule for neural networks.
# - J. Virieux and S. Operto (2009). *An overview of full-waveform inversion in exploration geophysics*. Geophysics 74, WCC1–WCC26. [doi:10.1190/1.3238367](https://doi.org/10.1190/1.3238367)
# - R.-E. Plessix (2006). *A review of the adjoint-state method for computing the gradient of a functional with geophysical applications*. Geophysical Journal International 167, 495–503. [doi:10.1111/j.1365-246X.2006.02978.x](https://doi.org/10.1111/j.1365-246X.2006.02978.x). Derives by hand the gradient that reverse mode computes here.
