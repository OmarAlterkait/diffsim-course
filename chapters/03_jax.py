# title: JAX for simulation
# number: 3
# summary: Four tools that turn a loop into a fast simulation
# time: 45 minutes
# needs: chapter 2
# hardware: CPU
# part: Foundations

# %% [markdown]
# JAX looks like NumPy, but it can **transform** your functions: compile them, run them on many inputs at once, and differentiate them. This chapter covers the parts we need for simulations:
#
# - `jit` compiles a function.
# - `scan` runs a time loop.
# - `vmap` runs many copies at once.
# - Random keys give random numbers you can repeat.

# %% setup

# %% [markdown]
# ## The method
#
# Nearly every simulation can be written with the same four parts:
#
# 1. the **state**: everything that changes with time
# 2. a **step** that turns the state into the next one
# 3. a **loop** that repeats the step
# 4. a **record** of what we want to see
#
# JAX needs the step to be a **pure function**: the result depends only on the inputs, and nothing else is changed. No global variables, no writing into an existing array.
#
# Why so strict? JAX does not run your Python code over and over. It runs it **once**, with placeholders instead of numbers, and writes down each operation. This is called **tracing**. The result is a small program of its own, and JAX can now *transform* it:
#
# | You write | JAX makes a program that |
# |---|---|
# | `jit(f)` | does the same, compiled for your hardware |
# | `vmap(f)` | does it for many inputs at once |
# | `grad(f)` | computes the derivative |
# | `scan(step, ...)` | repeats a step, compiled only once |
#
# Each of them takes a function and returns a function. So you can put them together in any order.
#
# Tracing also explains the rules that surprise newcomers. The placeholders have a shape and a type, but **no value**. So shapes must be fixed, and a Python `if` or `while` can't depend on a number that is only known later.
#
# ## Example: a pendulum
#
# The state of a pendulum is its angle and its speed. In each small time step, gravity changes the speed, and the speed changes the angle.

# %%
def step(state, length, dt=0.01):
    angle, speed = state
    speed = speed - dt * 9.8 / length * jnp.sin(angle)
    angle = angle + dt * speed
    return angle, speed


def swing_slow(angle, length, steps=1000):
    state = (angle, 0.0)
    for _ in range(steps):
        state = step(state, length)
    return state[0]


start = time.perf_counter()
print("angle after 10 seconds: %.4f" % swing_slow(1.0, 2.0))
print("time: %.2f s" % (time.perf_counter() - start))

# %% [markdown]
# That's slow for 1,000 tiny steps. Python hands each operation to JAX one by one.
#
# Notice how `step` is written: the state goes in, and the **new state comes out**. It is a pure function.
#
# ## `scan`: the time loop
#
# `jax.lax.scan` runs a loop inside JAX. You give it a function that takes the current state and returns two things: the new state, and whatever you want to record from this step.
#
# ::: exercise Exercise 1: the loop
# Write the body of the loop. It should return the new state, and record the angle.
# :::

# %% exercise
def swing(angle, length, steps=1000):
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
# Use the function `step` from above. The angle is the first of the two numbers in the state.

# %% [markdown]
# ## `jit`: compile it
#
# `jax.jit` compiles the function for your hardware. The first call takes longer, because it includes the compilation. After that, it is fast.

# %%
fast_swing = jax.jit(swing)
for call in ("first call ", "second call"):
    start = time.perf_counter()
    fast_swing(1.0, 2.0).block_until_ready()
    print(f"{call}: {1000 * (time.perf_counter() - start):8.3f} ms")

# %% [markdown]
# JAX doesn't wait for a result before it goes on, so `block_until_ready` is needed for a fair time measurement.
#
# While compiling, JAX doesn't know the *values* of the inputs, only their shape and type. So you can't write `if angle > 1:` in Python inside a compiled function. Use `jnp.where(angle > 1, a, b)` instead.
#
# ## `vmap`: many at once
#
# What if we want 1,000 pendulums with different starting angles? We don't rewrite anything. `jax.vmap` takes a function for one, and returns a function for many.
#
# ::: exercise Exercise 2: many pendulums
# Use `vmap` to run `swing` for all angles, with the same length. The argument `in_axes=(0, None)` says: go through the first argument, keep the second one fixed.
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
check("one path per pendulum", swing_many(few, 2.0).shape, (2, 1000))
check("the same as one by one", swing_many(few, 2.0)[1], swing(1.0, 2.0))

# %% hint
# `jax.vmap(swing, in_axes=...)` gives you a new function. You still have to call it with the angles and the length.

# %%
angles = jnp.linspace(0.1, 3.0, 1000)
many = jax.jit(swing_many)
many(angles, 2.0).block_until_ready()
start = time.perf_counter()
paths = many(angles, 2.0).block_until_ready()
print(f"1,000 pendulums: {1000 * (time.perf_counter() - start):.1f} ms")

# %% figure
fig, ax = plt.subplots()
seconds = jnp.arange(1000) * 0.01
colors = plt.cm.Blues(np.linspace(0.35, 1, 5))
for i, color in zip((30, 270, 510, 750, 990), colors):
    ax.plot(seconds, paths[i], color=color)
    ax.text(10.1, paths[i, -1], f"{angles[i]:.1f}", color=INK, va="center", fontsize=9)
ax.set(xlabel="time (s)", ylabel="angle", title="five of the 1,000 pendulums, labelled with their starting angle")
plt.show()

# %% [markdown]
# Large swings take longer than small ones, so the pendulums run out of step.
#
# ## Random numbers
#
# Many simulations need randomness. In NumPy, a hidden generator changes with every call. JAX has no hidden state: you pass a **key**, and the same key always gives the same numbers.

# %%
key = jax.random.key(0)
print(jax.random.normal(key, (3,)))
print(jax.random.normal(key, (3,)))

# %% [markdown]
# That is useful: you can repeat a random simulation exactly, which we will need for checking gradients. But it also means that you must never use the same key twice for things that should be independent. Use `jax.random.split` to make new keys from one.
#
# ::: exercise Exercise 3: a pendulum in the wind
# In each step, a random gust changes the speed a little. Make one key per step.
# :::

# %% exercise
def swing_windy(angle, length, key, gust=0.05, steps=1000):
    def body(state, key):
        angle, speed = step(state, length)
        speed = speed + gust * jax.random.normal(key)
        return (angle, speed), angle

    # GAP
    #~ keys = ...
    # SOLUTION
    keys = jax.random.split(key, steps)
    # END
    _, angles = jax.lax.scan(body, (angle, 0.0), keys)
    return angles

# %% check
check("without wind nothing changes", swing_windy(1.0, 2.0, key, gust=0.0), swing(1.0, 2.0))
windy = swing_windy(1.0, 2.0, key)
check("the same key gives the same path", swing_windy(1.0, 2.0, key), windy)
kicks = np.diff(np.diff(swing_windy(0.0, 1e9, key))) / 0.01
check("the gusts are independent", np.unique(np.round(kicks, 4)).size > 500, True)

# %% hint
# `jax.random.split(key, n)` returns `n` new keys. `scan` hands one of them to each step.

# %% figure
fig, ax = plt.subplots()
gusts = jax.vmap(swing_windy, (None, None, 0))(1.0, 2.0, jax.random.split(key, 30))
ax.plot(seconds, gusts.T, color=BLUE, lw=0.7, alpha=0.4)
ax.plot(seconds, swing(1.0, 2.0), color=INK)
ax.set(xlabel="time (s)", ylabel="angle", title="30 pendulums in the wind, and one without (black)")
plt.show()

# %% [markdown]
# ## All together
#
# These tools combine freely. Here is the derivative of the final angle with respect to the length, for 1,000 pendulums at once, compiled:

# %%
final_angle = lambda angle, length: swing(angle, length)[-1]
sensitivity = jax.jit(jax.vmap(jax.grad(final_angle, argnums=1), (0, None)))
print("shape:", sensitivity(angles, 2.0).shape)
print("first three:", sensitivity(angles, 2.0)[:3])

# %% [markdown]
# Read it from the inside: take the gradient of one, make it work for many, compile the result. You will see this line in some form in every chapter.
#
# ## Go deeper

# %% deeper When does JAX compile again?
# A compiled function belongs to one combination of shapes and types. New values are fine, but a new **shape** triggers a new compilation. If you call a function with 100 particles, then 101, then 102, it compiles each time. Fix your sizes, or use a few standard sizes and fill the rest with dummies. More on this in chapter 15.

# %% deeper Loops with an unknown number of steps
# `jax.lax.while_loop` runs until a condition is met. Forward mode works through it, but reverse mode doesn't: JAX can't know in advance how many steps it has to remember. If you need the gradient, use `scan` with a maximum number of steps, or see chapters 10 and 16.

# %% deeper Turn on 64 bits
# JAX uses 32-bit numbers unless you ask for more. That is enough for most of this course, and faster. For long simulations or small differences, put this at the very beginning of the program:
#
# ```python
# jax.config.update("jax_enable_x64", True)
# ```
