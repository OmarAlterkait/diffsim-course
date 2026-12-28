# title: Multiple devices
# number: 18
# summary: Data parallelism with sharding and all-reduce
# time: 45 minutes
# needs: chapters 5 and 17
# hardware: CPU (simulates 8 devices)
# part: Sparsity and scale

# %% [markdown]
# Many of the quantities in this course are averages over independent samples, and their statistical error decreases only as the square root of the number of samples. If a single processor cannot compute enough of them, several can share the work. This is comparatively simple, because processors that work on independent samples have to exchange nothing but their results.
#
# This chapter shows how to distribute samples and their gradients over several GPUs or other **devices**, as JAX calls the processors on which it runs. No such hardware is needed to follow it, because JAX can treat an ordinary CPU as eight separate devices.

# %% setup

# %% [markdown]
# ## Data parallelism
#
# Let $A$ be the mean of $N$ samples, each computed from the parameters $\theta$ and its own random numbers $z_i$. We distribute the samples evenly over $D$ devices, so that each computes $N/D$ of them:
#
# $$
# A = \frac{1}{N}\sum_{i=1}^{N} f(\theta, z_i)
# = \frac{1}{D}\sum_{d=1}^{D} A_d, \qquad
# A_d = \frac{D}{N}\sum_{i \text{ on device } d} f(\theta, z_i).
# $$
#
# The total mean is the mean of the partial means $A_d$. Differentiation is linear, so the gradient is distributed in the same way:
#
# $$
# \nabla A = \frac{1}{D}\sum_{d=1}^{D} \nabla A_d.
# $$
#
# This scheme is called **data parallelism**. Every device holds a copy of the parameters and its own part of the samples or data. At the end, the partial results are added, and every device receives the sum. This operation is known as an **all-reduce**. In a fit, all devices then take the same step, so their copies of the parameters remain equal.
#
# If the calculation takes the time $W$ on one device and the all-reduce takes the time $c$, then $D$ devices need about $W/D + c$. The gain is nearly a factor of $D$ as long as each device computes for much longer than it communicates.
#
# For a correct result, the samples on different devices must be independent, and the partial means must be combined with the correct weights. We will return to both conditions.
#
# ## Eight devices on one CPU
#
# The following setting makes JAX divide the CPU into 8 devices. Because they share the same processor, the calculation does not become faster, but the code is the same as for 8 GPUs.

# %%
jax.config.update("jax_num_cpu_devices", 8)  # must come before the first computation
devices = jax.devices("cpu")
jax.config.update("jax_default_device", devices[0])
print(len(devices), "devices")

# %% answer If the output shows only one device
# The setting has an effect only before the first computation. Restart the notebook and run the cells from the top.

# %% [markdown]
# ## Example: a spreading drop of ink
#
# We return to the drop of ink from chapter 5. Each particle starts at $x = 0$ and makes 100 random steps, which are normally distributed with mean 0 and standard deviation $\sigma$. We measure the size of the drop by the mean squared displacement $\mathbb{E}[x^2]$. The variances of independent steps add, so the exact result is $100\,\sigma^2$ and its derivative is $200\,\sigma$. For $\sigma = 0.5$ these are 25 and 100.

# %%
STEPS = 100


def one_sample(width, key):
    """Square of the final position of one particle. `width` is the standard deviation of a step."""
    return jnp.sum(width * jax.random.normal(key, (STEPS,))) ** 2


def drop_size(width, keys):
    return jnp.mean(jax.vmap(one_sample, (None, 0))(width, keys))


keys = jax.random.split(jax.random.key(0), 80_000)
print("size:     %.2f   exact 25" % drop_size(0.5, keys))
print("gradient: %.1f   exact 100" % jax.grad(drop_size)(0.5, keys))

# %% [markdown]
# ## Automatic parallelisation
#
# In many cases it is sufficient to tell JAX how the *input* is distributed. The compiler then places each part of the computation on the device that holds the data, and inserts the necessary communication.
#
# The distribution of an array over devices is called its **sharding**. To describe it, we need two objects. A *mesh* arranges the devices in a grid and names its axes; ours has a single axis, `"samples"`. A *partition specification* states along which axis of the mesh each axis of the array is divided.
#
# ::: exercise Exercise 1: Distributing the keys
# The function `jax.device_put(array, sharding)` returns a copy of an array that is distributed as described by `sharding`. Apply it to the array `keys`, whose first axis runs over the samples, with the sharding `split`.
# :::

# %% exercise
from jax.sharding import Mesh, NamedSharding, PartitionSpec

mesh = Mesh(np.array(devices), ("samples",))
# divide the first axis of the array
split = NamedSharding(mesh, PartitionSpec("samples"))
# GAP
#~ distributed_keys = ...
# SOLUTION
distributed_keys = jax.device_put(keys, split)
# END

# %% check
check("number of devices that hold a part", len(distributed_keys.sharding.device_set), 8)
check("samples on the first device", distributed_keys.addressable_shards[0].data.shape[0], 10_000)

# %% hint
# The first argument is the array, the second one the sharding.

# %%
gradient = jax.jit(jax.grad(drop_size))
print("one device:    %.4f" % gradient(0.5, keys))
print("eight devices: %.4f" % gradient(0.5, distributed_keys))
for shard in distributed_keys.addressable_shards[:3]:
    print(shard.device, "holds the samples", shard.index[0].start, "to", shard.index[0].stop - 1)

# %% [markdown]
# The function did not have to be changed, and the result is the same. On other machines the last digits may differ, because the additions are carried out in a different order. This *automatic* parallelisation is the natural starting point.
#
# ## Programming each device
#
# Sometimes we want to decide ourselves what each device does, for example when each of them generates its own random numbers. With `jax.shard_map`, a function is executed once on every device and has access only to the data on that device. The devices communicate through a few operations, which refer to the name of the mesh axis. An empty `PartitionSpec()` means that an array is not divided, and every device holds a complete copy.
#
# The most important operations are:
#
# - `jax.lax.psum(x, "samples")` returns the sum of `x` over all devices.
# - `jax.lax.pmean(x, "samples")` returns the mean of `x` over all devices.
# - `jax.lax.axis_index("samples")` returns the number of the device, here from 0 to 7.
#
# In the first attempt, every device computes 1,000 samples, and `pmean` combines the results. For comparison, we compute 1,000 samples with the same key on a single device.

# %%
def on_all_devices(f):
    """Run f(width, key) on each device. Its result must be the same on all of them."""
    return jax.shard_map(f, mesh=mesh, in_specs=PartitionSpec(), out_specs=PartitionSpec())


def same_key(width, key, samples=1000):
    keys = jax.random.split(key, samples)
    return jax.lax.pmean(drop_size(width, keys), "samples")


print("8 devices: %.4f" % on_all_devices(same_key)(0.5, jax.random.key(1)))
print("1 device:  %.4f" % drop_size(0.5, jax.random.split(jax.random.key(1), 1000)))

# %% [markdown]
# The eight devices did eight times as much work and obtained exactly the same number. All of them received the same key and simulated the same 1,000 particles, and the mean of eight identical values is no more precise than one of them.
#
# This mistake is difficult to notice, because the result is not biased. Its statistical error is larger than it should be, and a standard error computed for 8,000 samples would be too small by a factor of $\sqrt{8} \approx 2.8$.
#
# ::: exercise Exercise 2: Independent keys
# The function `jax.random.fold_in(key, number)` returns a new key that depends on `key` and on an integer. Use it to give each device its own `key`. The variable `device` contains the number of the device.
# :::

# %% exercise
def own_key(width, key, samples=1000):
    device = jax.lax.axis_index("samples")
    # GAP
    #~ key = ...
    # SOLUTION
    key = jax.random.fold_in(key, device)
    # END
    keys = jax.random.split(key, samples)
    return jax.lax.pmean(drop_size(width, keys), "samples")

# %% check
key = jax.random.key(1)
by_hand = [float(drop_size(0.5, jax.random.split(jax.random.fold_in(key, d), 1000))) for d in range(8)]
check("the mean of eight independent parts", on_all_devices(own_key)(0.5, key), np.mean(by_hand))

# %% hint
# Combine the common key with the number of the device.

# %% [markdown]
# To see the effect on the statistical error, we repeat both versions 100 times with different keys and compute the standard deviation of the results.

# %%
repeats = jax.random.split(jax.random.key(2), 100)
for name, f in (("same key", same_key), ("own keys", own_key)):
    f = jax.jit(on_all_devices(f))
    # float() waits for each result
    results = np.array([float(f(0.5, k)) for k in repeats])
    print(f"{name}: mean {results.mean():.2f}, standard deviation {results.std():.2f}")

# %% [markdown]
# Both versions have the correct mean within the errors. For a single sample, $x^2$ has the standard deviation $\sqrt{2} \times 25 \approx 35$, so we expect $35/\sqrt{1000} \approx 1.1$ for 1,000 independent samples and $35/\sqrt{8000} \approx 0.4$ for 8,000. The measured values show that the first version uses only 1,000 independent samples, while the second uses all 8,000.
#
# ## The gradient
#
# The functions `psum` and `pmean` are linear operations, which JAX can differentiate. We can therefore apply `jax.grad` from the outside, to the function that already combines the results of all devices.

# %%
g = jax.jit(jax.grad(on_all_devices(own_key)))
gradients = np.array([float(g(0.5, k)) for k in repeats[:20]])
print("gradient: %.1f +- %.1f   exact 100" % (gradients.mean(), gradients.std(ddof=1) / 20 ** 0.5))

# %% [markdown]
# ::: warning
# The unweighted mean of the device means equals the mean of all samples only if every device has the same number of samples. Otherwise it is less precise than it could be, and it is biased if the number of valid samples depends on their result, for example because failed simulations are discarded. In these cases, add up the sums and the numbers of samples separately with `psum`, and divide at the end.
# :::
#
# ## What to distribute
#
# With data parallelism, the devices exchange one number for the result and one array of the size of $\theta$ for the gradient, once per evaluation. Other ways of dividing the work need more communication:
#
# | What is divided | Communication | When it is used |
# |---|---|---|
# | the samples or the data | one sum per evaluation | whenever a single sample fits on one device |
# | the parameters | in every operation that uses them | models whose parameters do not fit on one device |
# | the simulated space | the boundary values, in every time step | simulations whose state does not fit on one device |
#
# The first is therefore the usual choice, and the others are used only where the memory of one device is too small.
#
# ## Further topics

# %% deeper Domain decomposition
# If a single simulation is too large for one device, the simulated space can be divided into parts. In the wave equation of chapter 17, each step needs the neighbouring points, so the devices have to exchange the values along their common boundaries before each step, for example with `jax.lax.ppermute`. These additional rows of points are called a *halo*. The communication is proportional to the surface of a part and the computation to its volume, so large parts are more efficient. Plimpton (1995) compares this *domain decomposition* with other methods for molecular dynamics.
#
# In the backward pass, the same exchange takes place in the opposite direction, and JAX derives it from the forward program.

# %% deeper Several computers
# If the devices are distributed over several computers, each computer runs a copy of the same program. It begins with a call to `jax.distributed.initialize()`, after which `jax.devices()` lists the devices of all computers. Each process can create and read only the parts of an array that lie on its own devices. Output should be written by only one of them, which can be selected with `if jax.process_index() == 0`.

# %% deeper Measuring the speed-up
# To test how well a program makes use of several real devices, measure the time for the same total work on 1, 2, 4 and 8 of them. If it decreases more slowly than expected, common causes are a part of the program that is not divided, uneven work (chapter 16), data that are all loaded through a single device, or a problem that is too small.

# %% [markdown]
# ## References
#
# - JAX documentation. [Distributed arrays and automatic parallelization](https://docs.jax.dev/en/latest/parallel.html). Describes automatic, explicit and manual parallelisation.
# - Y. Xu et al. (2021). *GSPMD: General and Scalable Parallelization for ML Computation Graphs*. [arXiv:2105.04663](https://arxiv.org/abs/2105.04663). How the compiler divides a program according to the sharding of its inputs.
# - S. Plimpton (1995). *Fast Parallel Algorithms for Short-Range Molecular Dynamics*. Journal of Computational Physics 117, 1–19. [doi:10.1006/jcph.1995.1039](https://doi.org/10.1006/jcph.1995.1039)
