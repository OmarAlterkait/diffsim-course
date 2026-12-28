# title: Custom GPU kernels
# number: 20
# summary: Calling a Warp kernel from JAX, with a custom derivative rule
# time: 45 minutes
# needs: chapters 2 and 16
# hardware: CPU or NVIDIA GPU
# part: Extended cases

# %% [markdown]
# JAX compiles a program written in terms of arrays, and for most simulations the result is fast enough. Some calculations, however, do not fit this form well, such as the photons of chapter 16, each of which needs its own number of steps. In such a case we can write the critical part ourselves as a **kernel**, a small program that a graphics processor executes in thousands of parallel threads.
#
# A kernel is written outside JAX, so automatic differentiation cannot follow what happens inside it. In this chapter we write a kernel for the photons with the library *NVIDIA Warp*, in which kernels are written in Python. We then call it from JAX and supply the derivative ourselves. Warp can also run kernels on a CPU, so you can work through the chapter without a GPU.

# %% setup

# %%
try:
    import warp as wp
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "warp-lang==1.20.1"], check=True)
    import warp as wp

wp.config.log_level = wp.LOG_ERROR              # no start-up messages
wp.init()
if not wp.is_cuda_available():
    jax.config.update("jax_platforms", "cpu")  # both libraries must use the same device

# %% [markdown]
# ::: warning
# If your computer has a GPU but the timing at the end of this chapter reports `cpu`, the graphics driver is probably too old for this version of Warp. A build for older drivers, marked `cu12`, is available on Warp's release page on GitHub.
# :::
#
# ## Execution of a kernel
#
# All threads of a kernel execute the same program, but each knows its own number and uses it to select the data that it works on. In our example, each thread will simulate one photon.
#
# On NVIDIA GPUs, the threads are executed in groups of 32, called *warps*. The threads of a warp carry out the same instruction at the same time, each with its own data, which is known as the **SIMT** model (single instruction, multiple threads; Nickolls et al., 2008). If the threads of a warp take different branches of an `if`, the branches are executed one after the other. This is called **divergence**. A warp likewise continues a loop until the last of its threads has finished, but it does not have to wait for other warps. Under `vmap`, by contrast, all photons wait for the slowest one.
#
# A second difference concerns memory. A thread keeps its variables in registers, which it can access immediately, whereas the much larger **device memory** of the GPU is far slower. When JAX executes a loop over arrays, it writes the state of all items to device memory in every iteration. For a loop with many short steps, a kernel avoids most of this traffic.
#
# ## Derivative rules
#
# To JAX, a kernel is a function $y = f(x)$ with unknown contents. To use it in a differentiable program, we have to supply its derivative in one of the two forms of chapter 2. With the Jacobian $J = \partial f/\partial x$, they are
#
# $$
# \dot y = J\,\dot x \qquad \text{or} \qquad \bar x = J^\top \bar y.
# $$
#
# The *forward rule* computes the tangent $\dot y$ of the result from the tangent $\dot x$ of the input, and is declared with `jax.custom_jvp`. The *reverse rule* computes the cotangent $\bar x$ of the input from the cotangent $\bar y$ of the result, and is declared with `jax.custom_vjp`. JAX applies the chain rule to everything outside the kernel and treats the kernel as a single operation with the given rule.
#
# If we supply the forward rule, JAX can derive the reverse rule from it, provided that it consists of operations that JAX can differentiate and is linear in $\dot x$. We therefore use the forward rule here.
#
# ## When a kernel is worthwhile
#
# A kernel means additional code to test and a derivative to derive by hand. It should be considered only after a measurement has shown which part of the program takes most of the time, and after the simpler methods of chapters 15 and 16 or an existing library have been tried. It is most likely to help in loops of very different length, in programs with many branches per item, and in long sequences of short steps whose intermediate results would otherwise pass through device memory.
#
# ## Example: a kernel for the photon walk
#
# We use the photons of chapter 16 again. A photon starts at the centre of a cloud, moves by one unit to the left or right in each step, and leaves the cloud at a distance of 10 units. If it needs $n$ steps, its intensity at the end is $e^{-an}$, where $a$ is the absorption coefficient.
#
# The kernel below is the program for one photon. The function `wp.tid()` returns the number of the thread. The `while` loop is an ordinary Python loop, which Warp compiles. In contrast to a JAX function, a kernel needs a declared type for each argument, and it returns no value but writes its results into arrays that it receives as arguments.
#
# ::: exercise Exercise 1: The intensity at the end of the walk
# After the loop, `n` contains the number of steps. The array `absorption` has a single element, the coefficient $a$. Write the intensity $e^{-an}$ into the array `light` at the position `i` of this thread. The exponential function of Warp is `wp.exp`, and `float(n)` converts the integer `n` to a floating-point number.
# :::

# %% exercise
EDGE = 10


@wp.kernel
def photon(absorption: wp.array(dtype=float), seed: wp.array(dtype=int), light: wp.array(dtype=float), steps: wp.array(dtype=int)):
    i = wp.tid()
    random = wp.rand_init(seed[0], i)  # a different random sequence for each photon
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
check("the intensity agrees with the number of steps", some_light, np.exp(-0.01 * some_steps))
check("the average number of steps is close to 100", some_steps.mean(), 100, tol=0.15)

# %% hint
# The value of the absorption coefficient is `absorption[0]`. Warp does not mix integers and floating-point numbers, so convert `n` with `float(n)`.

# %% [markdown]
# ## Calling the kernel from JAX
#
# The function `wp.jax_kernel` turns a kernel into a JAX function. The last arguments of the kernel are its outputs, here two, and the new function returns them. The argument `launch_dims` sets the number of threads. We simulate 100,000 photons and compare their average intensity with the exact expectation from chapter 16.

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
light, _ = walk(a[None], seed[None])
print("kernel: %.4f +- %.4f" % (average_light(a, seed), light.std() / PHOTONS ** 0.5))
print("exact:  %.4f" % exact(a))

# %% [markdown]
# The two values agree, and the kernel can be used inside `jit` like any other function. If we ask for the gradient, however, JAX raises an error, because it has no derivative rule for the kernel.

# %%
try:
    jax.grad(average_light)(a, seed)
except Exception as error:
    print("Error:", str(error)[:150], "...")

# %% [markdown]
# ## A forward rule for the kernel
#
# For a fixed sequence of random numbers, the path of a photon does not depend on $a$, and neither does $n$. The derivative of the intensity $w = e^{-an}$ is therefore
#
# $$
# \frac{\partial w}{\partial a} = -n\,e^{-an} = -n\,w, \qquad \text{and the forward rule is} \qquad \dot w = -n\,w\,\dot a.
# $$
#
# Both $n$ and $w$ are returned by the kernel, so the rule requires no further simulation. This is why we let the kernel return the number of steps in addition to the intensity.
#
# ::: exercise Exercise 2: The forward rule
# The function `rule` receives the inputs and their tangents. The variable `da` is the tangent $\dot a$, and the arrays `light` and `steps` contain $w$ and $n$ for each photon. Compute `change`, the tangent $\dot w$ for each photon.
# :::

# %% exercise
@jax.custom_jvp
def photon_light(absorption, seed):
    return walk(absorption[None], seed[None])[0]


@photon_light.defjvp
def rule(values, tangents):
    absorption, seed = values
    da, _ = tangents  # the seed is an integer and has no derivative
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
check("comparison with a finite difference", jax.grad(light_of)(a), (light_of(a + h) - light_of(a - h)) / (2 * h), tol=0.02)

# %% hint
# Translate the formula for $\dot w$ into code. Operations on arrays act on every photon separately.

# %%
print("gradient: %.3f   exact %.3f" % (jax.grad(light_of)(a), jax.grad(exact)(a)))

# %% [markdown]
# We supplied only the forward rule, and JAX obtained the reverse mode by transposing it.
#
# JAX does not test whether a custom rule is correct, and an error in it leads to a wrong gradient without any message. Always compare a custom rule with a finite difference, as in the check above. The comparison is precise here because both simulations use the same seed and therefore the same paths (chapter 4).
#
# ## Running time
#
# We compare the kernel with the `vmap` version of chapter 16, for the same number of photons.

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
print("device:", jax.devices()[0].platform)
print("vmap:   %7.1f ms" % milliseconds(with_vmap, a, keys))
print("kernel: %7.1f ms" % milliseconds(average_light, a, seed))

# %% [markdown]
# On an NVIDIA A100, we measured 31 ms for `vmap` and 0.3 ms for the kernel, with 100,000 photons, JAX 0.11.2 and the CUDA 12 build of Warp 1.20.1 (December, 2026). This factor of about 100 should not be attributed to the loop alone. The random number generator of Warp needs far fewer operations per number than the default generator of JAX, and random numbers account for most of the arithmetic in this simulation. For a fair comparison of the loops, both programs would have to use the same generator.
#
# ## Developing a kernel
#
# For other problems, we begin with a simple version in JAX and keep it as a reference. We then move only the slow part into a kernel, which also returns the quantities that its derivative needs, and state the rule with `custom_jvp` or `custom_vjp`. Finally, we test the values against the JAX version and the derivative against a finite difference.
#
# ## Further topics

# %% deeper Automatic differentiation in Warp
# Warp can differentiate kernels as well, and `wp.jax_kernel(..., enable_backward=True)` makes the result available to JAX. This is convenient for kernels without loops or with loops of a fixed length. A loop whose length is known only at run time, like the one above, needs care. According to the documentation of Warp, such loops are not repeated in the backward pass, so variables that are overwritten in the loop may have the wrong value there. The result should be tested against a finite difference.

# %% deeper Other ways to call a kernel
# Kernels in C++ or CUDA can be called through the *foreign function interface* of JAX, `jax.ffi`. This gives full control over the hardware, but the code has to be compiled separately, and types and shapes have to be handled explicitly.
#
# Any Python function can be called with `jax.pure_callback`. On a GPU, the data are then copied to the memory of the CPU and back, so this is mainly useful for tests and for calculations that are rarely needed.
#
# *Pallas* is an extension of JAX for kernels. It is designed for regular calculations on blocks of arrays, and less for loops whose length differs from thread to thread.

# %% deeper Kernels that compute sums
# Often many threads contribute to the same few bins of a histogram. If two threads read a value, add to it and write it back at the same time, one of the contributions is lost. The function `wp.atomic_add(array, index, value)` carries out these operations as an indivisible unit and avoids the problem. The order of the additions is then not fixed. Because floating-point addition is rounded, the last digits of the result can differ between two runs of the same program.

# %% [markdown]
# ## References
#
# - J. Nickolls, I. Buck, M. Garland and K. Skadron (2008). *Scalable Parallel Programming with CUDA*. ACM Queue 6(2), 40–53. [doi:10.1145/1365490.1365500](https://doi.org/10.1145/1365490.1365500). An introduction to threads, memory and the execution model.
# - NVIDIA Warp documentation. [`warp.jax_kernel`](https://nvidia.github.io/warp/stable/api_reference/_generated/warp.jax_kernel.html) and [Differentiability](https://nvidia.github.io/warp/stable/user_guide/differentiability.html).
# - JAX documentation. [Custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html) and [Foreign function interface](https://docs.jax.dev/en/latest/ffi.html).
