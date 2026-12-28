# title: Uneven loops with tallymap
# number: 19
# summary: Monte Carlo transport with one loop per item, in reverse mode
# time: 30 minutes
# needs: chapter 16
# hardware: CPU, better with an NVIDIA GPU
# part: Extended cases

# %% [markdown]
# In chapter 16 we simulated photons with very different numbers of steps, and wrote a loop that refills idle lanes from a queue. The bookkeeping took up most of the program, and because of the `while_loop` we could differentiate it only in forward mode.
#
# The library `tallymap` takes over this bookkeeping for problems in which many independent items each run their own loop and add their results to common sums. The user writes the program for a single item. On an NVIDIA GPU, the library translates it into one GPU program that assigns a new item to each thread that has finished. It also provides reverse mode.
#
# `tallymap` was written by the author of this course, so this chapter is not an independent recommendation. It is one option among several. The loop of chapter 16 needs no additional library, a kernel can be written by hand (chapter 20), and *Dr.Jit* is an established system for differentiable simulations of light with loops of this kind, although its programs are not JAX programs (Jakob et al., 2022).

# %% setup

# %%
try:
    import tallymap as tm
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "https://github.com/OmarAlterkait/tallymap/archive/refs/tags/v0.9.7.zip"], check=True)
    import tallymap as tm

import shutil, sys
# the compiled programs need Linux and a C++ compiler; elsewhere use ordinary JAX operations
compiled = sys.platform == "linux" and (shutil.which("g++") or shutil.which("c++"))
backend = {} if compiled else {"backend": "xla"}
if tuple(map(int, jax.__version__.split(".")[:2])) >= (0, 12):
    print(f"This is JAX {jax.__version__}. The gradient check of Exercise 2 will fail with a TypeError, even if your answer is right.")
    print("To avoid this, run  %pip install 'jax<0.12'  in a new cell and restart the session.")

# %% [markdown]
# ::: warning
# At the time of writing (version 0.9.7), reverse mode in `tallymap` requires a version of JAX below 0.12. With newer versions, the simulation itself runs but `jax.grad` fails with an error message. Its compiled programs need Linux and a C++ compiler. On other systems, this notebook uses `backend="xla"`, which consists of ordinary JAX operations and is slower.
# :::
#
# ## Monte Carlo transport
#
# Simulations of light, neutrons or charged particles in matter often have the same structure, known as **Monte Carlo transport**. Many particles are started, each follows its own random path, and the program counts what happens on the way, such as the energy deposited in each cell of a detector. The quantities that are counted are called **tallies**. A tally is a sum over all items, and a sum does not depend on the order of its terms. Any thread of the processor can therefore take any item at any time, and none has to wait for the others.
#
# ## Reverse mode for a sum over items
#
# The same structure makes reverse mode inexpensive in memory. Let $S_b = \sum_i s_{ib}(\theta)$ be the value of tally bin $b$, where $s_{ib}$ is the contribution of item $i$, and let the loss $L$ be a function of these sums. By the chain rule,
#
# $$
# \frac{dL}{d\theta} = \sum_i \left( \sum_b \bar S_b\,\frac{\partial s_{ib}}{\partial \theta} \right), \qquad \bar S_b = \frac{\partial L}{\partial S_b}.
# $$
#
# The cotangents $\bar S_b$ are known as soon as the sums are complete, and they are the same for all items. We can then run each item a second time with the same random numbers, compute its contribution to the gradient, and discard its residuals. This combines recomputation and accumulation, the two methods of chapter 17. The memory is determined by the number of items that are processed at the same time, and not by the total number.
#
# ## Example: absorption of light in a cloud
#
# We consider the cloud of chapter 16 again. A photon starts in the centre and moves by one unit to the left or right in each step, until it is 10 units away. In each step, its intensity decreases by the factor $e^{-a}$, where $a$ is the absorption coefficient.
#
# In addition to the light that escapes, we now ask where in the cloud the rest is absorbed. For this we need a histogram with one bin for each position from $-10$ to $10$. In a step at the position $x$, a photon of intensity $w$ loses the amount $w\,(1 - e^{-a})$, which is added to the bin of $x$.
#
# The program describes a single photon. It receives an object `t` that collects the tallies. The method `t.add(name, bin, value)` adds a value to a bin and, like all operations in JAX, returns a new object, which has to be carried through the loop. The function `tm.vmap` then turns this program into one for many photons. Its argument `outputs` declares the tallies and their shapes, and `max_steps` sets an upper limit for the number of steps of a photon.
#
# ::: exercise Exercise 1: A tally of the absorbed light
# In the loop, `place` is the position $x$, an integer between $-9$ and $9$, `light` is the intensity $w$ before the step, and `kept` is the factor $e^{-a}$. Add the light that is lost in this step to the tally `"absorbed"`. The bins are numbered from 0, so the position $x = -10$ belongs to bin 0, and the centre to bin `EDGE`.
# :::

# %% exercise
EDGE = 10


def photon(t, key, absorption):
    """One photon, without any reference to lanes, a queue or other photons."""
    kept = jnp.exp(-absorption)  # fraction of the light that remains after one step

    def inside(state):
        return jnp.abs(state[0]) < EDGE

    def step(state):
        place, n, light, t = state
        # GAP
        #~ t = t.add("absorbed", ..., ...)
        # SOLUTION
        t = t.add("absorbed", place + EDGE, light * (1 - kept))
        # END
        right = jax.random.bernoulli(jax.random.fold_in(key, n))
        return place + jnp.where(right, 1, -1), n + 1, light * kept, t

    place, n, light, t = jax.lax.while_loop(inside, step, (0, 0, 1.0, t))
    t = t.add("escaped", 0, light)
    return t, n


photons = tm.vmap(
    photon,
    outputs={"absorbed": tm.Sum((2 * EDGE + 1,)), "escaped": tm.Sum((1,))},
    in_axes=(0, None),  # one key for each photon, the same absorption for all
    max_steps=5000,                              # upper limit for the length of a path
    **backend,
)

# %% check
PHOTONS = 20_000
keys = jax.random.split(jax.random.key(0), PHOTONS)
result = photons(keys, 0.01)
total = result.outputs["absorbed"].sum() + result.outputs["escaped"].sum()
check("all light is accounted for", total / PHOTONS, 1.0, tol=1e-3)
check("no absorption at the boundaries", result.outputs["absorbed"][jnp.array([0, -1])], 0.0)
check("most absorption in the centre", result.outputs["absorbed"].argmax(), EDGE)

# %% hint
# The method `t.add` takes the name of the tally, the number of the bin, and the amount to add. The bin of position $x$ is $x + 10$.

# %% [markdown]
# The first check is based on conservation of energy: the absorbed and the escaping light must add up to the light at the start. Such a test is necessary but not sufficient. It holds for any path of the photon, so it would not detect an error in the random walk or in the numbering of the bins. We therefore also compare the light that escapes with the exact expectation.

# %%
def exact(absorption):
    """Expectation of the fraction of light that escapes, from chapter 16."""
    return 1 / jnp.cosh(EDGE * jnp.arccosh(jnp.exp(absorption)))


# per_item contains the second result of photon, the steps
intensities = jnp.exp(-0.01 * result.per_item)
print("escaped: %.4f +- %.4f   exact %.4f" % (result.outputs["escaped"][0] / PHOTONS, intensities.std() / PHOTONS ** 0.5, exact(0.01)))
print("steps:   average %.0f, largest %d" % (result.per_item.mean(), result.per_item.max()))
print("photons stopped by max_steps:", int(result.stats["n_truncated"]))

# %% [markdown]
# The result lies within one standard error of the exact value. It is also the same as in chapter 16, because we used the same keys and the same formula for the random steps.
#
# If a photon had reached the limit `max_steps`, all tallies would be set to `nan`, so an incomplete result cannot be mistaken for a correct one. This follows the same principle as the overflow flag of chapter 15.
#
# ## The gradient
#
# We can now apply `jax.grad` to a function of the tallies, although the program contains a `while_loop`.
#
# ::: exercise Exercise 2: The gradient of the escaping light
# Write a function that returns the average intensity of the escaping light per photon for a given absorption coefficient. Use the same `keys` as above.
# :::

# %% exercise
def escaped(absorption):
    # GAP
    #~ return ...
    # SOLUTION
    return photons(keys, absorption).outputs["escaped"][0] / len(keys)
    # END

# %% check
check("the value", escaped(0.01), exact(0.01), tol=0.02)
check("the gradient relative to the exact one", jax.grad(escaped)(0.01) / jax.grad(exact)(0.01), 1.0, tol=0.05)

# %% hint
# The tally `"escaped"` in `outputs` is an array with one element, which contains the sum over all photons.

# %% [markdown]
# For the histogram there are 21 results and only one parameter, so forward mode is the better choice. The function `jax.jacfwd` gives the derivative of every bin at once.

# %%
def profile(absorption):
    return photons(keys, absorption).outputs["absorbed"] / len(keys)


change = jax.jacfwd(profile)(0.01)

# %% figure Left: fraction of the light that is absorbed at each position in the cloud, for an absorption coefficient of 0.01. Right: derivative of this fraction with respect to the absorption coefficient.
fig, axes = plt.subplots(1, 2)
places = np.arange(-EDGE, EDGE + 1)
axes[0].bar(places, profile(0.01), color=BLUE)
axes[0].set(ylabel="absorbed fraction", xlabel="position in the cloud")
axes[1].bar(places, change, color=ORANGE)
axes[1].set(ylabel="derivative", xlabel="position in the cloud")
plt.show()

# %% [markdown]
# Figure 19.1 shows that most light is absorbed near the centre, where all photons start and which many of them visit repeatedly. The derivative is positive everywhere and is even more concentrated in the centre. If the absorption becomes stronger, less light reaches the outer parts of the cloud, so the absorbed amount increases there by a smaller percentage than in the centre.
#
# As in chapter 16, differentiating the program gives the correct result because the absorption changes only the intensity and not the path. If a parameter influences whether a photon is scattered or stopped, one of the methods of Part 2 is needed here as in any other program.
#
# ## Applicability and running time
#
# The library is suited to problems with many independent items whose loops have very different lengths, whose state consists of a few numbers, and whose results are sums. It is not suited to problems in which the items influence each other within the loop, in which the complete path of every item is needed, or in which each item works with large matrices.
#
# For the random walk of chapter 16 with 1,000,000 photons, we measured the following times on an NVIDIA A100 with JAX 0.11.2 and `tallymap` 0.5.0 in December 2026:
#
# | Method | Time |
# |---|---|
# | `vmap` | 62 ms |
# | refilling loop of chapter 16 | 29 ms |
# | `tallymap` | 2.8 ms |
# | `tallymap`, with the gradient | 4.6 ms |
#
# All of them use the random number generator of JAX, so they do the same work for each photon. One reason for the difference between the second and the third row is that the compiled program keeps the state of a photon in fast registers, whereas the loop of chapter 16 writes the state of all lanes to memory in every iteration. This example, with its short steps and uneven lengths, is favourable for the library. The documentation contains further measurements, including cases in which `tallymap` is slower than plain JAX.
#
# ## Further topics

# %% deeper Interactions between items
# Within one call of the library, the items cannot influence each other. In many simulations, however, the interaction can wait until the end of a time step. We then write an outer `scan` over the time steps, in which one call moves all items and ordinary JAX operations afterwards combine their results, for example to update a temperature field.

# %% deeper Items that create further items
# In a particle shower or a chain reaction, an item can produce others. The library stores them in a queue: `t.spawn(...)` adds a new item, and the argument `spawn=tm.Queue(capacity)` of `tm.vmap` sets the capacity of the queue. If the capacity is exceeded, the tallies become `nan`.

# %% [markdown]
# ## References
#
# - [The `tallymap` repository](https://github.com/OmarAlterkait/tallymap), with documentation, examples and measurements.
# - W. Jakob, S. Speierer, N. Roussel and D. Vicini (2022). *Dr.Jit: A Just-In-Time Compiler for Differentiable Rendering*. ACM Transactions on Graphics 41(4), 124. [doi:10.1145/3528223.3530099](https://doi.org/10.1145/3528223.3530099)
# - I. Lux and L. Koblinger (1991). *Monte Carlo Particle Transport Methods: Neutron and Photon Calculations*. CRC Press. [doi:10.1201/9781351074834](https://doi.org/10.1201/9781351074834). A textbook on Monte Carlo transport and its tallies.
# - T. Aila and S. Laine (2009). *Understanding the Efficiency of Ray Traversal on GPUs*. High Performance Graphics, 145–149. [doi:10.1145/1572769.1572792](https://doi.org/10.1145/1572769.1572792). The assignment of new items to idle threads.
