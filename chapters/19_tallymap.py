# title: Uneven loops with tallymap
# number: 19
# summary: Write one item, let a library do the rest
# time: 30 minutes
# needs: chapter 16
# hardware: CPU, better with an NVIDIA GPU
# part: Extended cases

# %% [markdown]
# In chapter 16 we ran photons with very different lifetimes. We wrote our own refilling loop, with lanes and a queue. That worked, but two things were missing: reverse mode, and the full speed of a GPU.
#
# The library `tallymap` provides both for one kind of problem: **many independent items, each with its own loop, whose results are added up.** You write the code for a single item. On an NVIDIA GPU, it becomes one kernel in which each thread takes the next item as soon as it is done. On a CPU, it runs as ordinary JAX, which is slower but gives the same answer.

# %% setup

# %%
try:
    import tallymap as tm
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/OmarAlterkait/tallymap"], check=True)
    import tallymap as tm

# %% [markdown]
# ## The method
#
# Many simulations follow the same scheme, which is called **Monte Carlo transport**: launch many independent items, let each one live its own random life, and count what they do on the way. It has three parts:
#
# 1. an **item**, with its own state and its own random numbers
# 2. a **loop** that runs until this item is finished
# 3. **tallies**: sums to which every item contributes
#
# Since the tallies are sums, the order of the items doesn't matter. This gives the library its freedom: any thread can do any item at any time, so none of them has to wait.
#
# It also makes reverse mode cheap. For a sum, the gradient of the loss with respect to each contribution is known as soon as the sums are complete. Then each item can be run a **second time**, on its own, to compute its share of the gradient. Only the states of the items in progress have to be stored, and not those of all items.
#
# So a program for `tallymap` looks like the *definition* of the simulation: you describe one item, and name the sums.
#
# ## Example: where does the light go?
#
# This is the cloud from chapter 16: a photon starts in the middle and takes random steps until it gets out, 10 steps to each side. In every step it loses the share `absorption` of its light.
#
# This time we also ask **where in the cloud** the light is absorbed. That's a histogram with one bin for each place.
#
# ## A tally
#
# In `tallymap`, a photon receives an object `t` and adds its contributions with `t.add(name, bin, value)`. Like everything in JAX, this returns a new `t`, which you carry through the loop.
#
# ::: exercise Exercise 1: add to the tallies
# In each step, a photon of brightness `light` loses `light * absorption` at the bin `place + EDGE`. Add this to the tally `"absorbed"`.
# :::

# %% exercise
EDGE = 10


def photon(t, key, absorption):
    """One photon. No lanes, no queue, no other photons."""
    def inside(state):
        return jnp.abs(state[0]) < EDGE

    def step(state):
        place, n, light, t = state
        # GAP
        #~ t = t.add("absorbed", ..., ...)
        # SOLUTION
        t = t.add("absorbed", place + EDGE, light * absorption)
        # END
        light = light * (1 - absorption)
        right = jax.random.bernoulli(jax.random.fold_in(key, n))
        return place + jnp.where(right, 1, -1), n + 1, light, t

    place, n, light, t = jax.lax.while_loop(inside, step, (0, 0, 1.0, t))
    t = t.add("escaped", 0, light)
    return t, n


photons = tm.vmap(
    photon,
    outputs={"absorbed": tm.Sum((2 * EDGE + 1,)), "escaped": tm.Sum((1,))},
    in_axes=(0, None),                           # one key each, the same absorption for all
    max_steps=5000,                              # a safety net
)

# %% check
keys = jax.random.split(jax.random.key(0), 5000)
result = photons(keys, 0.01)
total = result.outputs["absorbed"].sum() + result.outputs["escaped"].sum()
check("no light is lost", total / 5000, 1.0, tol=1e-3)
check("something is absorbed", result.outputs["absorbed"].sum() > 0, True)

# %% hint
# `t.add` takes three things: the name of the tally, the bin, and the amount.

# %% [markdown]
# The check uses a law of nature: all light must end up somewhere. Such **conservation laws** are the best tests for a simulation.

# %%
def exact(absorption):
    """Average brightness that gets out."""
    return 1 / jnp.cosh(EDGE * jnp.arccosh(1 / (1 - absorption)))


print("escaped: %.4f   exact %.4f" % (result.outputs["escaped"][0] / 5000, exact(0.01)))
print("steps:   average %.0f, longest %d" % (result.per_item.mean(), result.per_item.max()))
print("stopped by the safety net:", int(result.stats["n_truncated"]))

# %% [markdown]
# If a photon hits the safety net `max_steps`, all results become `nan`, instead of being a little wrong. That's the rule from chapter 15: never run out silently.
#
# ## Reverse mode through the loop
#
# In plain JAX, `jax.grad` doesn't work through a `while_loop`. Here it does. The library runs each photon again and recomputes what it needs, as in chapter 17.
#
# ::: exercise Exercise 2: the gradient of the light that escapes
# Write the average brightness of the escaping light as a function of the absorption, so that we can take its gradient.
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
check("the gradient", jax.grad(escaped)(0.01) / jax.grad(exact)(0.01), 1.0, tol=0.05)

# %% hint
# Call `photons(keys, absorption)` and take the tally `"escaped"` from its `outputs`. Divide by the number of photons.

# %%
def profile(absorption):
    return photons(keys, absorption).outputs["absorbed"] / len(keys)


change = jax.jacfwd(profile)(0.01)

# %% figure
fig, axes = plt.subplots(1, 2)
places = np.arange(-EDGE, EDGE + 1)
axes[0].bar(places, profile(0.01), color=BLUE)
axes[0].set(title="light absorbed at each place", xlabel="place in the cloud")
axes[1].bar(places, change, color=ORANGE)
axes[1].set(title="change with the absorption", xlabel="place in the cloud")
plt.show()

# %% [markdown]
# The gradient is right because the absorption changes only the brightness, not the path. `tallymap` gives you the exact derivative of **your program**. If the absorption decided whether a photon stops, you would need the methods of Part 2, here as anywhere else.
#
# ## Use it, or not?
#
# | Good fit | Bad fit |
# |---|---|
# | many independent items | items that react to each other within the loop |
# | very different numbers of steps | all of the same length |
# | results that are sums | the full path of each item |
# | little data per item | large matrices per item |
#
# On a CPU you gain the gradient and a simple program, but no speed. For the walk of chapter 16, with 1,000,000 photons on an NVIDIA A100, we measured:
#
# | | Time |
# |---|---|
# | `vmap` | 62 ms |
# | our own refilling loop | 29 ms |
# | `tallymap` | 2.8 ms |
# | `tallymap`, with the gradient | 4.6 ms |
#
# How much you gain depends on how uneven the work is. The project's documentation lists more measurements, including cases where it is slower.
#
# ## Go deeper

# %% deeper Items that interact
# Within one call, the photons can't see each other. But often the interaction can wait until the end of a time step. Then you write an outer `scan` over time. In each step, one call moves all items, and afterwards ordinary JAX combines the results: it updates a temperature, or makes a new list of neighbours.

# %% deeper Items that create new items
# In a shower or a chain reaction, items produce others. `tallymap` has a queue for this: `t.spawn(...)` puts a new item in, and `spawn=tm.Queue(capacity)` sets the number of places. If the queue is full, the results become `nan`. Compare that with the masks of chapter 15.
