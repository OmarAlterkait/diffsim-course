# title: JAX for simulation
# number: 3
# summary: Time loops, compilation, vectorisation and random numbers in JAX
# time: 45 minutes
# needs: chapter 2
# hardware: CPU
# part: Foundations

# %% [markdown]
# JAX offers most of the functions of NumPy under the same names. In addition, it can *transform* a function that you have written: it can compile it, apply it to many inputs at once, and differentiate it. Chapter 2 explained the last of these. This chapter covers the others, and shows how to write a simulation so that all of them can be applied.
#
# The example is a pendulum. We begin with an ordinary Python loop, which takes a noticeable time for a single trajectory, and end with the derivatives of 1,000 trajectories in one compiled call.

# %% setup

# %% [markdown]
# ## Structure of a simulation
#
# Nearly every simulation that evolves in time can be divided into the same parts. The *state* contains everything that changes with time. A *step* function computes the next state from the present one, and a loop repeats this step. In most cases we also want to record some quantity along the way, such as a position or an energy.
#
# JAX requires that the step is a **pure function**. Its result may depend only on its arguments, and it must not change anything else. In particular, it must not modify a global variable or write into an existing array. A pure step function takes the old state as an argument and returns a new one.
#
# ## Tracing
#
# The reason for this requirement is the way in which JAX transforms a function. Without a transformation, JAX executes one operation after another, like NumPy. A transformation such as `jax.jit` instead calls the Python function once with placeholders in place of the arrays, and records every operation that is applied to them. This is called **tracing**. The recorded list of operations is then compiled, vectorised or differentiated, and the Python code itself is not needed again. Any other action of the function takes place during tracing only and is missing from all later calls.
#
# A placeholder has a shape and a data type, but no value. Two restrictions follow from this. The shapes of all arrays must be known when the function is traced, and under `jit` and `vmap` a Python `if` or `while` cannot depend on a value that is computed from the arguments. (With `jax.grad` alone this is possible, because JAX then also has the values.) When the function is called with a new combination of shapes and types, JAX traces and compiles it again.
#
# The transformations `jax.jit` (compile), `jax.vmap` (apply to many inputs) and `jax.grad` (differentiate) all take a function and return a new function. They can therefore be combined, as we will do at the end of the chapter.
#
# ## Example: a pendulum
#
# The state of a pendulum of length $\ell$ consists of its angle $\varphi$, measured from the vertical in radians, and its angular velocity $\omega$. They obey the equations
#
# $$
# \frac{d\omega}{dt} = -\frac{g}{\ell}\,\sin\varphi, \qquad \frac{d\varphi}{dt} = \omega,
# $$
#
# with $g = 9.8$ m/s². We advance them in time steps of $\Delta t = 0.01$ s. In each step we first compute the new angular velocity and then use this new value to advance the angle. This scheme is called the *semi-implicit* or *symplectic Euler* method. The order of the two updates matters: if we used the old angular velocity for the angle, the energy of the pendulum would grow steadily, whereas here it only oscillates slightly around its correct value.

# %%
def step(state, length, dt=0.01):
    angle, velocity = state
    velocity = velocity - dt * 9.8 / length * jnp.sin(angle)
    angle = angle + dt * velocity
    return angle, velocity


def swing_slow(angle, length, steps=1000):
    """Angle after 10 s for a pendulum that starts at rest."""
    state = (angle, 0.0)
    for _ in range(steps):
        state = step(state, length)
    return state[0]


start = time.perf_counter()
print("angle after 10 seconds: %.4f" % swing_slow(1.0, 2.0))
print("time: %.2f s" % (time.perf_counter() - start))

# %% [markdown]
# A few tenths of a second is a long time for 1,000 steps with a handful of operations each. Almost all of it is overhead, because Python passes every operation to JAX separately. The function `step` is already pure, so we can hand the whole loop over to JAX.
#
# ## The time loop with `scan`
#
# The function `jax.lax.scan(body, state, inputs, length)` runs a loop inside JAX. Its first argument is a function that performs one iteration. This function receives the current state and the input for this iteration, and returns two things: the new state, and the quantity to be recorded. After the last iteration, `scan` returns the final state together with an array of all recorded values.
#
# ::: exercise Exercise 1: The time loop
# Complete the function `body`, which performs one time step. It should return the new state and record the new angle. The pendulum needs no input in the individual steps, so the second argument is not used.
# :::

# %% exercise
def swing(angle, length, steps=1000):
    """Angle after each time step, for a pendulum that starts at rest."""
    def body(state, _):
        # GAP
        #~ state = ...
        #~ record = ...
        # SOLUTION
        state = step(state, length)
        record = state[0]
        # END
        return state, record

    _, angles = jax.lax.scan(body, (angle, 0.0), None, length=steps)
    return angles

# %% check
check("one angle per step", swing(1.0, 2.0).shape, (1000,))
check("the same result as the slow loop", swing(1.0, 2.0)[-1], swing_slow(1.0, 2.0))

# %% hint
# The function `step` from above computes the new state. The state is a pair, and the angle is its first element.

# %% [markdown]
# ## Compilation with `jit`
#
# The loop now runs inside JAX, but `swing` itself is still an ordinary Python function that is executed again at every call. The function `jax.jit` traces it once and compiles the result for the available hardware. The next cell measures the time of the first two calls. JAX returns control to Python before a computation has finished, and we call `block_until_ready` to wait for the result.

# %%
fast_swing = jax.jit(swing)
for call in ("first call ", "second call"):
    start = time.perf_counter()
    fast_swing(1.0, 2.0).block_until_ready()
    print(f"{call}: {1000 * (time.perf_counter() - start):8.3f} ms")

# %% [markdown]
# The first call includes tracing and compilation. The second one only runs the compiled program and is much faster, typically by a factor of about a hundred here.
#
# Since a traced value is unknown, a statement such as `if angle > 1:` raises an error in a compiled function when `angle` is one of its arguments. For a choice between two values, use `jnp.where(angle > 1, a, b)`, which evaluates both and selects one of them for each element.
#
# ## Vectorisation with `vmap`
#
# Suppose that we want to simulate 1,000 pendulums with different initial angles. We could rewrite `step` for arrays of angles, but this is unnecessary. The function `jax.vmap` takes a function for a single case and returns one for many cases, which are computed together as operations on arrays.
#
# ::: exercise Exercise 2: Many pendulums
# Use `jax.vmap` to apply `swing` to all elements of the array `angles`, with the same length for all pendulums. The option `in_axes=(0, None)` specifies how the two arguments are treated: `vmap` goes through the first along its axis 0 and keeps the second fixed.
# :::

# %% exercise
def swing_many(angles, length):
    # GAP
    #~ return ...
    # SOLUTION
    return jax.vmap(swing, in_axes=(0, None))(angles, length)
    # END

# %% check
few = jnp.array([0.5, 1.0])
check("one trajectory per pendulum", swing_many(few, 2.0).shape, (2, 1000))
check("the same as one by one", swing_many(few, 2.0)[1], swing(1.0, 2.0))

# %% hint
# `jax.vmap(swing, in_axes=...)` returns a new function, which still has to be called with the angles and the length.

# %% [markdown]
# We compile the vectorised function and measure its time for 1,000 initial angles between 0.1 and 3.

# %%
angles = jnp.linspace(0.1, 3.0, 1000)
many = jax.jit(swing_many)
many(angles, 2.0).block_until_ready()
start = time.perf_counter()
paths = many(angles, 2.0).block_until_ready()
print(f"1,000 pendulums: {1000 * (time.perf_counter() - start):.1f} ms")

# %% figure Angle of five of the 1,000 pendulums as a function of time. The number at the end of each curve is its initial angle in radians.
fig, ax = plt.subplots()
seconds = jnp.arange(1, 1001) * 0.01
colors = plt.cm.Blues(np.linspace(0.35, 1, 5))
for i, color in zip((30, 270, 510, 750, 990), colors):
    ax.plot(seconds, paths[i], color=color)
    ax.text(10.1, paths[i, -1], f"{angles[i]:.1f}", color=INK, va="center", fontsize=9)
ax.set(xlabel="time (s)", ylabel="angle (rad)")
plt.show()

# %% [markdown]
# A thousand pendulums take much less than a thousand times as long as one, because the processor works on several of them at the same time. Figure 3.1 shows that the period of the pendulum increases with the amplitude, so the five pendulums drift out of step.
#
# ## Random numbers
#
# Many simulations need random numbers. A generator in NumPy has an internal state that changes with every draw. In JAX this would violate the requirement of pure functions. Instead, every random function takes a **key** as an argument, and the numbers it returns depend only on this key.

# %%
key = jax.random.key(0)
print(jax.random.normal(key, (3,)))
print(jax.random.normal(key, (3,)))

# %% [markdown]
# The two calls use the same key and return the same numbers. A random simulation can therefore be repeated exactly, which we will need in chapter 4 to test gradients. It also means that quantities that should be independent need different keys. The function `jax.random.split` derives any number of new keys from a given one, and the original key should not be used again afterwards.
#
# As an example, we expose the pendulum to gusts of wind that change its angular velocity at random. In each time step we add $s\sqrt{\Delta t}\,z$, where $z$ is a standard normal number and $s$ is the strength of the gusts. The factor $\sqrt{\Delta t}$ is needed because the variances of independent contributions add. After a time $t$ there have been $t/\Delta t$ contributions with variance $s^2 \Delta t$ each, and their total variance $s^2 t$ does not depend on the time step.
#
# ::: exercise Exercise 3: A pendulum in the wind
# Complete the function by creating an array `keys` with one key per time step from the argument `key`. The function `scan` passes one of these keys to each call of `body`.
# :::

# %% exercise
def swing_windy(angle, length, key, gust=0.5, steps=1000, dt=0.01):
    """Angle after each time step; `gust` is the strength s of the gusts."""
    def body(state, key):
        angle, velocity = step(state, length, dt)
        velocity = velocity + gust * dt ** 0.5 * jax.random.normal(key)
        return (angle, velocity), angle

    # GAP
    #~ keys = ...
    # SOLUTION
    keys = jax.random.split(key, steps)
    # END
    _, angles = jax.lax.scan(body, (angle, 0.0), keys)
    return angles

# %% check
check("the pendulum without wind", swing_windy(1.0, 2.0, key, gust=0.0), swing(1.0, 2.0))
windy = swing_windy(1.0, 2.0, key)
check("the same key gives the same trajectory", swing_windy(1.0, 2.0, key), windy)
kicks = np.diff(np.diff(swing_windy(0.0, 1e9, key))) / 0.01
check("a different gust in every step", np.unique(np.round(kicks, 4)).size > 500, True)

# %% hint
# `jax.random.split(key, n)` returns an array of `n` new keys.

# %% [markdown]
# Figure 3.2 compares 30 trajectories, each with its own key, with the undisturbed pendulum.

# %% figure Thirty simulations of a pendulum in random gusts of wind (thin blue lines), and the same pendulum without wind (thick line). All start at rest from an angle of 1 rad.
fig, ax = plt.subplots()
disturbed = jax.vmap(swing_windy, (None, None, 0))(1.0, 2.0, jax.random.split(key, 30))
ax.plot(seconds, disturbed.T, color=BLUE, lw=0.7, alpha=0.4)
ax.plot(seconds, swing(1.0, 2.0), color=INK)
ax.set(xlabel="time (s)", ylabel="angle (rad)")
plt.show()

# %% [markdown]
# The trajectories spread out as the effect of the gusts accumulates.
#
# ## Combining the transformations
#
# Since each transformation returns an ordinary function, transformations can be applied to the results of others. The next cell computes the derivative of the final angle with respect to the length of the pendulum, for all 1,000 initial angles.

# %%
final_angle = lambda angle, length: swing(angle, length)[-1]
sensitivity = jax.jit(jax.vmap(jax.grad(final_angle, argnums=1), (0, None)))
print("shape:", sensitivity(angles, 2.0).shape)
print("first three:", sensitivity(angles, 2.0)[:3])

# %% [markdown]
# The second line is best read from the inside. The function `jax.grad` with `argnums=1` differentiates the final angle of one pendulum with respect to its second argument, `vmap` extends this to all initial angles, and `jit` compiles the result. This combination appears in many of the following chapters.
#
# ## Further topics

# %% deeper Repeated compilation
# A compiled function belongs to one combination of shapes and data types. New values do not require a new compilation, but a new shape does. A function that is called with 100 particles, then with 101 and then with 102 is compiled three times. To avoid this, keep the shapes fixed, or use a few standard sizes and fill the unused places with dummy entries. Chapter 15 uses this technique, which is called *padding*.

# %% deeper Loops with an unknown number of iterations
# The function `jax.lax.while_loop` repeats a step until a condition is met. It can be differentiated in forward mode but not in reverse mode. Reverse mode has to store the residuals of every iteration, and the memory for them cannot be reserved if the number of iterations is unknown at compilation. If you need reverse mode, use `scan` with a maximum number of iterations, or one of the methods of chapters 10 and 16.

# %% deeper Double precision
# JAX uses 32-bit floating-point numbers by default, which have a precision of about 7 decimal digits. This is sufficient for most of the course, and it is faster than 64 bits, especially on GPUs. Long simulations and small differences may need the higher precision. To enable it, place this line at the very beginning of the program:
#
# ```python
# jax.config.update("jax_enable_x64", True)
# ```

# %% [markdown]
# ## References
#
# - JAX documentation. [Key concepts](https://docs.jax.dev/en/latest/key-concepts.html) explains tracing and transformations, and [Common gotchas](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html) lists frequent sources of errors.
# - R. Frostig, M. J. Johnson and C. Leary (2018). *Compiling Machine Learning Programs via High-Level Tracing*. SysML Conference. [pdf](https://mlsys.org/Conferences/doc/2018/146.pdf). The original description of JAX.
# - J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw (2011). *Parallel Random Numbers: As Easy as 1, 2, 3*. SC '11. [doi:10.1145/2063384.2063405](https://doi.org/10.1145/2063384.2063405). The type of random number generator on which keys are based.
