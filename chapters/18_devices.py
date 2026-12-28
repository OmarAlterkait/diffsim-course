# title: More devices
# number: 18
# summary: Split the runs, then combine the results
# time: 45 minutes
# needs: chapters 5 and 17
# hardware: CPU (it pretends to have 8 devices)
# part: Sparsity and scale

# %% [markdown]
# If one GPU isn't enough, use several. For most differentiable simulations this is easier than it sounds, because the result is an **average over independent runs**: each device computes some of the runs, and at the end we average.
#
# In this chapter you will do that, and meet the most common mistake: devices that all compute the same random numbers.

# %% setup

# %% [markdown]
# ## The method
#
# Most of our results are averages over $N$ independent runs. An average can be split into parts. With $D$ devices, each one computes $N/D$ runs, and we average the averages:
#
# $$
# A = \frac{1}{N}\sum_{i=1}^{N} f(\theta, z_i)
# = \frac{1}{D}\sum_{d=1}^{D} \underbrace{\frac{D}{N}\sum_{i \text{ on } d} f(\theta, z_i)}_{\text{device } d}.
# $$
#
# The derivative of a sum is the sum of the derivatives. So the **gradient splits in the same way**:
#
# $$
# \nabla A = \text{average over the devices of } \nabla A_d.
# $$
#
# This is called **data parallelism**. Every device has a copy of the parameters $\theta$ and its own share of the runs. They only have to talk once, to add up the results. The operation is called *all-reduce*: everybody contributes a number, and everybody gets the sum.
#
# Three things must be right:
#
# 1. **Independent random numbers.** Each device needs its own $z_i$.
# 2. **The correct weights.** If the devices have different numbers of runs, add up sums and counts, and divide at the end.
# 3. **The parameters stay the same everywhere.** They do if every device takes the same step, with the common gradient.
#
# How much faster does it get? If the communication takes the time $c$ and all runs together take the time $W$ on one device, then $D$ devices need about $W/D + c$. So it pays off as long as each device has much more to compute than to communicate.
#
# ## Eight devices on your laptop
#
# You don't need a big computer to learn this. We ask JAX to treat the CPU as 8 separate devices. It isn't faster, since they share the same chip. But the code is exactly the one you would use for 8 GPUs.

# %%
jax.config.update("jax_num_cpu_devices", 8)      # must come before the first computation
devices = jax.devices("cpu")
jax.config.update("jax_default_device", devices[0])
print(len(devices), "devices")

# %% answer It says 1 device?
# This setting only works before JAX computes anything. Restart the notebook and run the cells from the top.

# %% [markdown]
# ## The simulation
#
# We take the drop of ink from chapter 5. Each particle makes 100 random steps with a given width, and we measure the average of $x^2$. We know the answer: $100 \times \text{width}^2$, and so the gradient is $200 \times \text{width}$.

# %%
STEPS = 100


def one_run(width, key):
    return jnp.sum(width * jax.random.normal(key, (STEPS,))) ** 2


def drop_size(width, keys):
    return jnp.mean(jax.vmap(one_run, (None, 0))(width, keys))


keys = jax.random.split(jax.random.key(0), 80_000)
print("size:     %.2f   exact 25" % drop_size(0.5, keys))
print("gradient: %.1f   exact 100" % jax.grad(drop_size)(0.5, keys))

# %% [markdown]
# ## The easy way: spread the data
#
# JAX can do nearly everything by itself. You only say how the **input** is spread over the devices. The compiler then places the computation where the data are, and adds the communication.
#
# Two things are needed: a *mesh*, which gives the row of devices a name, and a *sharding*, which says which axis of the array is split along it.
#
# ::: exercise Exercise 1: spread the keys
# `jax.device_put(array, sharding)` puts an array where the sharding says. Spread the keys.
# :::

# %% exercise
from jax.sharding import Mesh, NamedSharding, PartitionSpec

mesh = Mesh(np.array(devices), ("runs",))
split = NamedSharding(mesh, PartitionSpec("runs"))       # split the first axis
# GAP
#~ spread_keys = ...
# SOLUTION
spread_keys = jax.device_put(keys, split)
# END

# %% check
check("all devices take part", len(spread_keys.sharding.device_set), 8)
check("each has its share", spread_keys.addressable_shards[0].data.shape[0], 10_000)

# %% hint
# The array is `keys`, and the sharding is called `split`.

# %%
gradient = jax.jit(jax.grad(drop_size))
print("one device:    %.4f" % gradient(0.5, keys))
print("eight devices: %.4f" % gradient(0.5, spread_keys))
for shard in spread_keys.addressable_shards[:3]:
    print(shard.device, "holds the runs", shard.index[0].start, "to", shard.index[0].stop - 1)

# %% [markdown]
# The function didn't change at all, and the result is the same up to rounding. This is the best way to start.
#
# ## The explicit way: a program for each device
#
# Sometimes you want to decide yourself what each device does, for example if each one makes its own random numbers. `jax.shard_map` runs a function **once per device**. Inside, you only see your own part, and you talk to the others with a few operations:
#
# - `jax.lax.psum(x, "runs")` adds up over all devices.
# - `jax.lax.pmean(x, "runs")` averages over all devices.
# - `jax.lax.axis_index("runs")` tells you which device you are.

# %%
def on_all_devices(f):
    """Run f(width, key) on each device. Its result must be the same everywhere."""
    return jax.shard_map(f, mesh=mesh, in_specs=PartitionSpec(), out_specs=PartitionSpec())


def careless(width, key, runs=1000):
    keys = jax.random.split(key, runs)
    return jax.lax.pmean(drop_size(width, keys), "runs")


print("8 devices: %.4f" % on_all_devices(careless)(0.5, jax.random.key(1)))
print("1 device:  %.4f" % drop_size(0.5, jax.random.split(jax.random.key(1), 1000)))

# %% [markdown]
# Eight times the work, and **exactly the same number**. All devices got the same key, so all of them computed the same runs. The average of eight copies is no better than one.
#
# This mistake is easy to make and hard to notice, because the result is not wrong. It is just not more precise, and an error bar that counts 8,000 runs is too small.
#
# ::: exercise Exercise 2: a key for each device
# Make a different key on each device. `jax.random.fold_in(key, number)` mixes a number into a key.
# :::

# %% exercise
def careful(width, key, runs=1000):
    device = jax.lax.axis_index("runs")
    # GAP
    #~ key = ...
    # SOLUTION
    key = jax.random.fold_in(key, device)
    # END
    keys = jax.random.split(key, runs)
    return jax.lax.pmean(drop_size(width, keys), "runs")

# %% check
key = jax.random.key(1)
by_hand = [float(drop_size(0.5, jax.random.split(jax.random.fold_in(key, d), 1000))) for d in range(8)]
check("eight different parts", on_all_devices(careful)(0.5, key), np.mean(by_hand))

# %% hint
# `device` is the number of this device, from 0 to 7.

# %% [markdown]
# Let's see what the additional runs bring. We repeat each version 100 times and look at the scatter:

# %%
repeats = jax.random.split(jax.random.key(2), 100)
for name, f in (("careless", careless), ("careful", careful)):
    f = jax.jit(on_all_devices(f))
    results = np.array([float(f(0.5, k)) for k in repeats])      # float() waits for each result
    print(f"{name:9} {results.mean():.2f} +- {results.std():.2f}")

# %% [markdown]
# With 8 times more independent runs, the scatter should be $\sqrt{8} \approx 2.8$ times smaller. Only the careful version gets there.
#
# ## The gradient
#
# Take the gradient of the **whole** function, from the outside. JAX knows how to differentiate the communication:

# %%
g = jax.jit(jax.grad(on_all_devices(careful)))
print("gradient: %.1f   exact 100" % np.mean([float(g(0.5, k)) for k in repeats[:20]]))

# %% [markdown]
# ::: warning
# Averages of averages are only right if every device has the **same number** of runs. If not, add up the sums and the counts separately with `psum`, and divide at the end. The same is true if some runs don't count, for example because they failed.
# :::
#
# ## What does it cost?
#
# The communication here is tiny: one number per device, or one gradient. So the time for the runs is divided by the number of devices, almost perfectly. This is why you should **split the runs before you split anything else.**
#
# | What to split | Communication | When |
# |---|---|---|
# | the runs, or the data | one sum at the end | first choice, if one run fits on a device |
# | the parameters | with each use | very large models |
# | the space | the borders, in each step | if even one run doesn't fit |
#
# ## Go deeper

# %% deeper Split the space
# If a single simulation is too large, give each device a part of the box. For a wave (chapter 17), each step needs the neighbouring points, so before each step the devices exchange their borders with `jax.lax.ppermute`. These borders are called **halos**. The larger the part, the smaller its border in comparison.
#
# The backward pass does the same exchange in the other direction, and JAX derives it for you. If you use automatic sharding, the compiler can often find the exchange for `jnp.pad`, `jnp.roll` and convolutions on its own.

# %% deeper Several machines
# With several computers, each one runs the same program. At the beginning, call `jax.distributed.initialize()`. After that, `jax.devices()` shows all devices of all machines, and the code in this chapter stays the same. Only print and save on one of them: `if jax.process_index() == 0`.

# %% deeper Is it really faster?
# Measure with the same work on 1, 2, 4 and 8 real devices. If the time doesn't fall as expected, the usual reasons are: a part that isn't split, uneven work (chapter 16), data that still come from one place, or a problem that is too small.
