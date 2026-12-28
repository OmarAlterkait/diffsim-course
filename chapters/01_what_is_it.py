# title: What is differentiable simulation?
# number: 1
# summary: Functions, their derivatives, and what they are good for
# time: 45 minutes
# needs: nothing
# hardware: CPU
# part: Foundations

# %% [markdown]
# A simulation answers the question *what happens if...?* You choose the settings, it gives you the result.
#
# A **differentiable simulation** also tells you how the result changes when you change each setting a little. This chapter explains in general what that means, what it is good for, and for which kinds of functions it is easy or hard. Then you use it once, on a small example.

# %% setup

# %% [markdown]
# ## A simulation is a function
#
# However complicated it is, a simulation takes parameters $\theta$ and returns a result $y$:
#
# $$
# y = f(\theta), \qquad \theta = (\theta_1, \dots, \theta_n), \qquad y = (y_1, \dots, y_m).
# $$
#
# The parameters can be physical constants, a starting state, a shape, or the weights of a neural network. The result can be a single number, an image, or a whole history.
#
# Inside, $f$ is a **chain** of simpler functions, each working on the result of the one before:
#
# $$
# f = f_K \circ \dots \circ f_2 \circ f_1.
# $$
#
# A common case is a simulation in time. The state $x$ holds everything we need to know at one moment, and the same step is repeated: $x_{t+1} = \text{step}(x_t, \theta)$.
#
# ## What the derivative tells you
#
# Change the parameters by a small $\Delta\theta$. If $f$ is smooth, the result changes in proportion:
#
# $$
# f(\theta + \Delta\theta) \approx f(\theta) + J\,\Delta\theta, \qquad J_{ij} = \frac{\partial y_i}{\partial \theta_j}.
# $$
#
# The matrix $J$ is called the **Jacobian**. It has one row per result and one column per parameter. So the derivative replaces a complicated simulation by a simple, linear one, which is valid close to $\theta$.
#
# If the result is a **single number** $L$, only one row is left. This is the **gradient** $\nabla L$. It points in the direction in which $L$ grows fastest.
#
# A simulation is called **differentiable** if we can get these derivatives from the program itself.
#
# ## What it is good for
#
# | Question | What you do with the derivative | Chapters |
# |---|---|---|
# | **Sensitivity:** which parameters matter? | read it directly | 2 |
# | **Inverse problem:** which parameters explain my data? | follow it to the best fit | 11 to 13 |
# | **Uncertainty:** how well do I know them? | turn it into error bars | 14 |
# | **Design and control:** which settings give the best result? | follow it to the best design | 9, 11 |
# | **Learning:** can a neural network do one part? | train the network *through* the simulation | same method as in 11 |
#
# Three of these are **optimisation**, and they all have the same form. We write down a **loss** $L(\theta)$, one number that says how far we are from what we want, and make it small. The simplest way is **gradient descent**, with a small number $\eta$, the *learning rate*:
#
# $$
# \theta \leftarrow \theta - \eta\,\nabla L(\theta).
# $$
#
# ## Classes of functions
#
# Can every simulation be differentiated? That depends on what kind of function it is. Here are six kinds you will meet, each as a function of one parameter:

# %% figure
t = jnp.linspace(0, 1, 500)
noise = jax.random.normal(jax.random.key(0), (500,))
chaos = 0.5 * jnp.ones(500)
for _ in range(40):
    chaos = (3.7 + 0.1 * t) * chaos * (1 - chaos)
kinds = {
    "smooth": 0.5 + 0.4 * jnp.sin(6 * t),
    "a kink": jnp.maximum(0.15, 1.6 * t - 0.6),
    "a jump": jnp.where(t > 0.55, 0.85, 0.15),
    "whole numbers": jnp.floor(6 * t) / 6,
    "random": 0.2 + 0.6 * t ** 2 + 0.09 * noise,
    "chaotic": chaos,
}
fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6), sharex=True, sharey=True)
for ax, (name, y) in zip(axes.ravel(), kinds.items()):
    if name in ("a jump", "whole numbers"):
        y = jnp.where(jnp.abs(jnp.diff(y, append=y[-1])) > 0.05, jnp.nan, y)      # don't draw the jumps
    ax.plot(t, y, color=BLUE, lw=0.8 if name in ("random", "chaotic") else 2)
    if name == "random":
        ax.plot(t, 0.2 + 0.6 * t ** 2, color=ORANGE)
        ax.text(0.05, 0.72, "average", color=INK, fontsize=9)
    ax.set(title=name, ylim=(-0.05, 1.05), xticks=[], yticks=[])
for ax in axes[1]:
    ax.set_xlabel("parameter")
for ax in axes[:, 0]:
    ax.set_ylabel("result")
plt.show()

# %% [markdown]
# For each kind, the word *derivative* means something different:
#
# | Class | Where it appears | Its derivative |
# |---|---|---|
# | **Smooth** | motion, fields, most formulas | exists everywhere |
# | **Continuous, with kinks** | contact, friction, `max`, `abs` | exists except at single points; rarely a problem |
# | **With jumps** | thresholds, hits, `if` | zero between the jumps, and undefined at them |
# | **Whole numbers** | counts, choices, bins | zero, or not defined at all: there is nothing between 2 and 3 |
# | **Random** | noise, decays, collisions | meaningless for scattered results; we want that of the **average** |
# | **Chaotic** | weather, many bodies, turbulence | exists, but is so large that it is useless |
#
# Two more classes look smooth from outside, and are special because of how they are computed:
#
# | Class | Form | Difficulty |
# |---|---|---|
# | **Integrals** over a region | $y = \int_{\text{region}(\theta)} f\,dx$ | the region itself can move |
# | **Implicit functions** | $y$ solves $g(y, \theta) = 0$ | there is only a solver, no formula |
#
# ## Three rules for chains
#
# A real simulation is a chain of pieces from different classes. Three rules help you to judge the whole:
#
# 1. **Smooth pieces give a smooth chain.** This is the chain rule, and chapter 2 is about it.
# 2. **One bad piece is enough.** If a single step in the chain has slope zero, everything before it is cut off.
# 3. **Averaging can repair it.** The average over random inputs is often smooth, although each single run jumps. Whether a coin shows heads is a jump; the *chance* of heads is a smooth number.
#
# The third rule is the key to Part 2. A useful derivative often does exist, but not for a single run, and the computer doesn't find it by itself. So the first question is always: **which class is my function, and the derivative of what do I want?**
#
# ## Example: throw a ball
#
# Now a complete inverse problem, from the smooth class. You throw a ball to a friend. It should be at a certain point after 2 seconds. Gravity pulls it down, the air slows it, and a wind blows from the side. There is no simple formula for its path, so we simulate it in small time steps.
#
# Don't worry about the code yet. What matters is its shape: **settings go in, a result comes out.**

# %%
def throw(velocity, wind=-4.0, dt=0.01, steps=200):
    """Path of a ball thrown from (0, 0) with a velocity in m/s."""
    def step(state, _):
        position, velocity = state
        air = velocity - jnp.array([wind, 0.0])
        drag = -0.03 * jnp.sqrt(jnp.sum(air ** 2)) * air
        velocity = velocity + dt * (jnp.array([0.0, -9.8]) + drag)
        position = position + dt * velocity
        return (position, velocity), position

    return jax.lax.scan(step, (jnp.zeros(2), velocity), None, length=steps)[1]


target = jnp.array([15.0, 3.0])
first_try = jnp.array([8.0, 8.0])
print("after 2 seconds the ball is at", throw(first_try)[-1])
print("it should be at               ", target)

# %% [markdown]
# Not quite. How should we change the throw?
#
# ## How wrong are we?
#
# We need a loss. A good choice here is the squared distance to the target.
#
# ::: exercise Exercise 1: the loss
# Compute the squared distance between the end of the path and the target.
# :::

# %% exercise
def loss(velocity):
    end = throw(velocity)[-1]
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.sum((end - target) ** 2)
    # END

# %% check
check("loss of the first try", loss(first_try), jnp.sum((throw(first_try)[-1] - target) ** 2))

# %% hint
# `end` and `target` each have two numbers, x and y. Subtract, square, and add up with `jnp.sum`.

# %% [markdown]
# ## Try everything?
#
# We could try many throws and keep the best one. With two settings we can even draw the result as a map. Each point is one throw, and the colour shows how far off it is.

# %% figure
vx, vy = jnp.meshgrid(jnp.linspace(4, 24, 60), jnp.linspace(4, 24, 60))
grid = jnp.stack([vx.ravel(), vy.ravel()], 1)
losses = jax.vmap(loss)(grid)


def draw_map(ax):
    image = ax.contourf(vx, vy, jnp.sqrt(losses).reshape(vx.shape), 20, cmap="Blues")
    ax.set(xlabel="velocity to the side (m/s)", ylabel="velocity upwards (m/s)")
    ax.grid(False)
    return image


fig, ax = plt.subplots(figsize=(5, 3.6))
fig.colorbar(draw_map(ax), label="distance to the target (m)")
ax.plot(*first_try, "o", color=ORANGE)
ax.annotate("first try", first_try, (5, 7), textcoords="offset points", color=INK)
plt.show()

# %% [markdown]
# That took 3,600 throws, and it only works because there are two settings. With 60 values for each of 10 settings we would need $60^{10}$ runs, far more than any computer can do. Real problems can have thousands of settings.
#
# ## Ask for the direction
#
# Instead of trying everything, we ask the simulation: **if I change each setting a little, what happens to the loss?** In JAX, one line gives us this gradient:

# %%
gradient = jax.grad(loss)(first_try)
print("gradient", gradient)

# %% [markdown]
# Both numbers are negative: increasing either velocity makes the loss smaller. So the gradient points uphill, towards a larger loss, and we should go the other way.
#
# Now gradient descent: take a small step, ask again, and repeat.
#
# ::: exercise Exercise 2: follow the gradient
# Write one step. Move `velocity` against its gradient, by `rate` times the gradient.
# :::

# %% exercise
def improve(velocity, rate=0.1):
    gradient = jax.grad(loss)(velocity)
    # GAP
    #~ return ...
    # SOLUTION
    return velocity - rate * gradient
    # END

# %% check
check("one step makes the loss smaller", loss(improve(first_try)) < loss(first_try), True)
check("no step at rate 0", improve(first_try, 0.0), first_try)

# %% hint
# The gradient points to where the loss grows. "Against it" means a minus sign.

# %% figure
path = [first_try]
for _ in range(25):
    path.append(improve(path[-1]))
path = jnp.stack(path)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
draw_map(axes[0])
axes[0].plot(*path.T, "o-", color=ORANGE, ms=4, lw=1.2)
axes[0].set_title("the search")
for velocity, color, name in ((path[0], GREY, "first try"), (path[-1], ORANGE, "last try")):
    axes[1].plot(*throw(velocity).T, color=color, label=name)
axes[1].plot(*target, "x", color=INK, ms=9, mew=2, label="target")
axes[1].set(xlabel="x (m)", ylabel="y (m)", title="the throws")
axes[1].legend()
plt.show()
print("distance after 25 steps: %.4f m" % loss(path[-1]) ** 0.5)

# %% [markdown]
# With 25 steps we hit the target. And the cost hardly depends on the number of settings: JAX gives us the gradient for all of them together, for about the price of a few runs. That is why the method also works with thousands of settings.
#
# ## Where the course goes
#
# This example was friendly: the path of the ball is smooth in both settings. For the other classes, the gradient can be zero, wrong or too expensive, often without any warning.
#
# | Your function | Chapter |
# |---|---|
# | is **smooth** | [2](02_autodiff.ipynb) to 4: how the computer finds the gradient, and how to check it |
# | is **random** | 5, 6 and 8 |
# | has **jumps** or **whole numbers** | 6 and 7 |
# | is an **integral** with a moving region | 9 |
# | is **implicit** or **chaotic** | 10 |
#
# Part 3 then uses gradients for fits and error bars, and Part 4 makes everything fast enough for large problems.
#
# ## Go deeper

# %% deeper When is it not worth it?
# - **Few settings and a fast simulation:** trying many values is simple and hard to get wrong.
# - **The result jumps around** when you change a setting. A gradient only knows the immediate neighbourhood.
# - **Several good answers far apart:** gradient descent finds one that is close to where you start.
# - **You can't change the code.** Then a method that only runs the simulation is a better choice.

# %% deeper Try a different start or a different step
# Start from `jnp.array([24.0, 4.0])`. Does the search still find the target? Then change `rate` to 0.01 and to 0.5. A small rate is slow. A large one overshoots, and at some point the search runs away.
