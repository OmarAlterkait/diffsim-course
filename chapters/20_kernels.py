# title: Your own GPU kernel
# number: 20
# summary: Call a kernel from JAX, and give it a derivative
# time: 45 minutes
# needs: chapters 2 and 16
# hardware: CPU or NVIDIA GPU
# part: Extended cases

# %% [markdown]
# JAX turns your array program into code for the GPU. Almost always, this is good enough. But sometimes you know a better way to do it, and can't express it in JAX. Then you can write the inner part yourself, as a **kernel**: a small program that runs on thousands of GPU threads at once.
#
# In this chapter you write one in Python with the library *NVIDIA Warp*, call it from JAX, and teach JAX its derivative. The same code runs on a CPU, so you can follow without a GPU.

# %% setup

# %%
try:
    import warp as wp
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "warp-lang"], check=True)
    import warp as wp

wp.config.log_level = wp.LOG_ERROR              # no start-up messages
wp.init()
if not wp.is_cuda_available():
    jax.config.update("jax_platforms", "cpu")    # both libraries must use the same device

# %% [markdown]
# ::: warning
# If you have a GPU but the output below says `cpu`, your graphics driver is probably too old for this version of Warp. A version for older drivers, marked `cu12`, is on Warp's release page on GitHub.
# :::
#
# ## The method
#
# A GPU runs the same small program, the **kernel**, on thousands of threads. Each thread knows its number and works on its own item. A few things decide how fast it is:
#
# - **Memory is slow, computing is fast.** JAX writes many intermediate results to the main memory of the GPU, for example after each turn of a loop. In a kernel, a thread keeps its variables in its own fast registers.
# - **Threads run in groups.** Within a group, all follow the same instructions. If they take different branches, the group does both, one after the other.
# - **A thread that is finished** can stop, or take the next item.
#
# To use a kernel in a differentiable simulation, JAX must know two things about it:
#
# 1. **How to call it:** the shapes and types that go in and come out.
# 2. **Its derivative:** JAX can't look inside. So we have to give a rule.
#
# The rule has one of two forms. Take a kernel that computes $y = f(x)$:
#
# | | We provide | In JAX |
# |---|---|---|
# | **forward rule** | the change of $y$, given a change $dx$: $\; dy = \frac{\partial f}{\partial x}\,dx$ | `jax.custom_jvp` |
# | **backward rule** | the gradient for $x$, given the gradient $\bar y$: $\; \bar x = \left(\frac{\partial f}{\partial x}\right)^{\!T} \bar y$ | `jax.custom_vjp` |
#
# These are the forward and reverse mode of chapter 2, for a single large step. Everything around the kernel is still done by JAX.
#
# ## When is it worth it?
#
# Rarely. A kernel is more code, more to test, and you have to provide the derivative. Try these first:
#
# 1. Measure. Is this part really the slow one?
# 2. Skip what isn't needed (chapter 15), and avoid waiting (chapter 16).
# 3. Look for a library that already has it.
#
# Good reasons for a kernel are loops of very different length, many decisions per item, or thousands of tiny steps that would otherwise all go through the main memory.
#
# ## One thread, one photon
#
# We take the photons from chapter 16 again. We write the program for one thread, and `wp.tid()` tells it which one it is. An ordinary Python `while` is allowed, and each thread stops when it is done.
#
# Two differences to JAX: a kernel needs a type for each argument, and it doesn't return anything. It **writes** its results into arrays.
#
# ::: exercise Exercise 1: the end of the walk
# After the loop, write the brightness $e^{-a n}$ of the photon into the array `light`, at the place of this thread. In Warp, the exponential function is `wp.exp`, and `float(n)` turns a whole number into a real one.
# :::

# %% exercise
EDGE = 10


@wp.kernel
def photon(absorption: wp.array(dtype=float), seed: wp.array(dtype=int), light: wp.array(dtype=float), steps: wp.array(dtype=int)):
    i = wp.tid()
    random = wp.rand_init(seed[0], i)            # a different stream for each photon
    place = int(0)
    n = int(0)
    while wp.abs(place) < EDGE:
        if wp.randf(random) < 0.5:
            place = place - 1
        else:
            place = place + 1
        n = n + 1
    steps[i] = n
    # GAP
    #~ light[i] = 0.0
    # SOLUTION
    light[i] = wp.exp(-absorption[0] * float(n))
    # END

# %% check
def run_in_warp(absorption, photons):
    """Start the kernel directly, without JAX."""
    light, steps = wp.zeros(photons, dtype=float), wp.zeros(photons, dtype=int)
    inputs = [wp.array([absorption], dtype=float), wp.array([0], dtype=int)]
    wp.launch(photon, dim=photons, inputs=inputs, outputs=[light, steps])
    return light.numpy(), steps.numpy()


some_light, some_steps = run_in_warp(0.01, 1000)
check("the brightness fits the number of steps", some_light, np.exp(-0.01 * some_steps))
check("on average 100 steps", some_steps.mean(), 100, tol=0.15)

# %% hint
# `absorption` is an array with one number, so its value is `absorption[0]`. The number of steps is `n`.

# %% [markdown]
# ## Call it from JAX
#
# `wp.jax_kernel` makes a JAX function out of the kernel. The first arguments are the inputs, and the last ones are the outputs, which it returns. Both libraries use the same memory, so nothing is copied.

# %%
PHOTONS = 100_000
walk = wp.jax_kernel(photon, num_outputs=2, launch_dims=PHOTONS)


@jax.jit
def average_light(absorption, seed):
    light, steps = walk(absorption[None], seed[None])
    return light.mean()


def exact(absorption):
    return 1 / jnp.cosh(EDGE * jnp.arccosh(jnp.exp(absorption)))


a, seed = jnp.float32(0.01), jnp.int32(1)
print("kernel: %.4f" % average_light(a, seed))
print("exact:  %.4f" % exact(a))

# %% [markdown]
# It works inside `jit`, like any other function. But JAX can't look into the kernel, so it doesn't know the derivative:

# %%
try:
    jax.grad(average_light)(a, seed)
except Exception as error:
    print("JAX says:", str(error)[:150], "...")

# %% [markdown]
# ## Give it a derivative
#
# We know the formula: the brightness is $e^{-a n}$, and its derivative with respect to $a$ is $-n\,e^{-a n}$. The kernel already returns everything we need for this.
#
# We state it as a forward rule: given the change `da` of the input, what is the change of the output?
#
# ::: exercise Exercise 2: the rule
# Return the change of the brightness of each photon.
# :::

# %% exercise
@jax.custom_jvp
def photon_light(absorption, seed):
    return walk(absorption[None], seed[None])[0]


@photon_light.defjvp
def rule(values, changes):
    absorption, seed = values
    da, _ = changes                              # the seed can't change a little
    light, steps = walk(absorption[None], seed[None])
    # GAP
    #~ change = ...
    # SOLUTION
    change = -steps * light * da
    # END
    return light, change

# %% check
light_of = lambda a: photon_light(a, seed).mean()
h = 0.001
check("against a finite difference", jax.grad(light_of)(a), (light_of(a + h) - light_of(a - h)) / (2 * h), tol=0.02)

# %% hint
# The derivative from the text, times `da`.

# %%
print("gradient: %.3f   exact %.3f" % (jax.grad(light_of)(a), jax.grad(exact)(a)))

# %% [markdown]
# The rule describes forward mode, and JAX derives reverse mode from it, because the rule is linear in `da`. So the kernel now works with everything from this course: `grad`, a fit, error bars.
#
# **Always test your own rule** with a finite difference. JAX believes whatever you write. Here the check is easy, since the same seed gives the same photons (chapter 4).
#
# ## Is it fast?

# %%
def lifetime(key):
    inside = lambda state: jnp.abs(state[0]) < EDGE
    right = lambda n: jax.random.bernoulli(jax.random.fold_in(key, n))
    step = lambda state: (state[0] + jnp.where(right(state[1]), 1, -1), state[1] + 1)
    return jax.lax.while_loop(inside, step, (0, 0))[1]


@jax.jit
def with_vmap(absorption, keys):
    return jnp.exp(-absorption * jax.vmap(lifetime)(keys)).mean()


def milliseconds(f, *args):
    times = []
    for _ in range(4):
        start = time.perf_counter()
        f(*args).block_until_ready()
        times.append(time.perf_counter() - start)
    return 1000 * min(times[1:])


keys = jax.random.split(jax.random.key(0), PHOTONS)
print("on", jax.devices()[0].platform)
print("vmap:   %7.1f ms" % milliseconds(with_vmap, a, keys))
print("kernel: %7.1f ms" % milliseconds(average_light, a, seed))

# %% [markdown]
# On an NVIDIA A100, we measured 31 ms for `vmap` and 0.3 ms for the kernel. But not all of the difference comes from the loop. Warp uses a simpler and faster random number generator than JAX. In a fair comparison, both sides would do the same work, so be careful with statements like "20 times faster".
#
# ## The recipe
#
# 1. Write the simple version in JAX first, and keep it as a test.
# 2. Move only the slow part into a kernel. Leave the rest in JAX.
# 3. Return what the derivative needs, along with the result.
# 4. State the rule with `custom_jvp` or `custom_vjp`.
# 5. Test the values against the JAX version, and the rule against a finite difference.
#
# ## Go deeper

# %% deeper Let Warp find the derivative
# Warp can differentiate kernels as well: `wp.jax_kernel(..., enable_backward=True)`. This is convenient for kernels without loops, or with a fixed number of turns. A `while` loop that overwrites its own variables, as ours does, is difficult, because the backward pass would need the old values. Check the Warp documentation for the current limits, and test the result.

# %% deeper Other ways to write a kernel
# - **C++ or CUDA** through `jax.ffi`: full control, but you have to compile it and manage the types yourself.
# - **Any Python function** through `jax.pure_callback`: works everywhere, but on a GPU the data travel to the CPU and back. Good for a first test.
# - **Pallas**, which is part of JAX: made for regular work on blocks of arrays, rather than for loops of different length.

# %% deeper When the outcome is a sum
# Often all threads add to the same few bins. Use `wp.atomic_add(array, index, value)` for this, so that no contribution gets lost. The order of the additions then differs from run to run, and so does the rounding: the last digits of your result may change.
