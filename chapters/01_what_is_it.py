# title: What is differentiable simulation?
# number: 1
# summary: Simulations as functions, and when their derivatives exist
# time: 45 minutes
# needs: nothing
# hardware: CPU
# part: Foundations

# %% [markdown]
# A simulation takes a set of parameters and computes an outcome. From a launch velocity it computes a trajectory, from reaction rates a concentration, from the shape of a lens an image. A **differentiable simulation** also computes how that outcome changes under a small change of each parameter. With this information we can work backwards from an observed or desired outcome to the parameters that produce it.
#
# Whether such derivatives exist, and whether a computer can find them, depends on what kind of function the simulation evaluates. This chapter describes what the derivatives mean, what they are used for, and which properties of a simulation make them easy or hard to obtain. At the end we solve a small problem completely, and find the throw that brings a ball to a given point.

# %% setup

# %% [markdown]
# ## A simulation as a function
#
# However complicated it is inside, a simulation takes parameters $\theta$ and returns a result $y$:
#
# $$
# y = f(\theta), \qquad \theta = (\theta_1, \dots, \theta_n), \qquad y = (y_1, \dots, y_m).
# $$
#
# The parameters may be physical constants, an initial state, a shape, or the weights of a neural network. The result may be a single number, an image, or the full history of a system.
#
# The program evaluates $f$ as a composition of simpler functions, each acting on the result of the one before:
#
# $$
# f = f_K \circ \dots \circ f_2 \circ f_1.
# $$
#
# Evolution in time is the most common case. The *state* $x_t$ contains everything needed to continue the simulation from time $t$, and the same function advances it at every step, $x_{t+1} = \text{step}(x_t, \theta)$. This structure matters because the chain rule lets us differentiate a composition one factor at a time.
#
# ## The derivative
#
# Suppose that we change the parameters by a small amount $\Delta\theta$. If $f$ is smooth, the result changes to first order by
#
# $$
# f(\theta + \Delta\theta) - f(\theta) \approx J\,\Delta\theta, \qquad J_{ij} = \frac{\partial y_i}{\partial \theta_j}.
# $$
#
# The matrix $J$ is the **Jacobian** of the simulation, with one row per result and one column per parameter. Close to $\theta$, it replaces the simulation by a linear function, which is much easier to analyse, to invert and to optimise.
#
# If the result is a single number $L$, the Jacobian has only one row, and its entries form the **gradient** $\nabla L$. The gradient points in the direction in which $L$ increases fastest.
#
# We call a simulation differentiable if these derivatives can be computed from the program itself, without deriving them by hand.
#
# ## Uses of the derivative
#
# Some questions are answered by the Jacobian directly. In a *sensitivity analysis* we ask which parameters have a noticeable effect on the result, and its columns tell us (chapter 2). In *uncertainty estimation* we ask how precisely a measurement determines the parameters. That depends on how strongly the predicted data respond to them, which is again a statement about $J$ (chapter 14).
#
# Other questions lead to an optimisation. In an *inverse problem* we look for the parameters that explain a set of data (chapters 11 to 13). In *design* and *control* we look for the parameters that give the best performance (chapters 9 and 11). We may also replace a poorly known part of a simulation by a neural network and *train* it so that the whole simulation agrees with observations. In all of these we define a **loss** $L(\theta)$, a single number that measures how far the result is from what we want, and search for its minimum.
#
# These uses are older than the name. Derivatives of simulations have long been computed for aerodynamic design (Giles and Pierce, 2000) and for imaging the interior of the Earth (Plessix, 2006), and Newbury et al. (2024) review the simulators that now offer them. What has changed is that the derivatives no longer have to be programmed by hand, because they can be generated from the code of the simulation.
#
# The simplest algorithm for finding the minimum is **gradient descent**, which repeatedly takes a small step against the gradient:
#
# $$
# \theta \leftarrow \theta - \eta\,\nabla L(\theta).
# $$
#
# The step size $\eta$ is called the *learning rate*.
#
# ## Which simulations can be differentiated?
#
# The derivative above was defined for a smooth function, and many simulations are not smooth. Figure 1.1 shows six kinds of behaviour that occur in practice, each as a function of one parameter.

# %% figure Six kinds of behaviour, each shown as the result of a simulation against one parameter. In the panel for a random simulation, the thin line is one result per parameter value and the thick line is the expected result.
t = jnp.linspace(0, 1, 500)
noise = jax.random.normal(jax.random.key(0), (500,))
chaos = 0.5 * jnp.ones(500)
for _ in range(40):
    chaos = (3.7 + 0.1 * t) * chaos * (1 - chaos)
kinds = {
    "smooth": 0.5 + 0.4 * jnp.sin(6 * t),
    "with a kink": jnp.maximum(0.15, 1.6 * t - 0.6),
    "with a jump": jnp.where(t > 0.55, 0.85, 0.15),
    "integer": jnp.floor(6 * t) / 6,
    "random": 0.2 + 0.6 * t ** 2 + 0.09 * noise,
    "chaotic": chaos,
}
fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6), sharex=True, sharey=True)
for ax, (name, y) in zip(axes.ravel(), kinds.items()):
    if name in ("with a jump", "integer"):
        y = jnp.where(jnp.abs(jnp.diff(y, append=y[-1])) > 0.05, jnp.nan, y)      # leave gaps at the jumps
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
# The word *derivative* means something different in each case. For a random simulation it depends on what we hold fixed. If we keep the random numbers the same while the parameter changes, a single run may well have a derivative, and chapter 5 makes use of this.
#
# | Behaviour | Where it occurs | Derivative |
# |---|---|---|
# | **Smooth** | motion, fields, most formulas | exists everywhere |
# | **Kinks** | elastic contact, `max`, `abs` | exists except at isolated points, which rarely matter in practice |
# | **Jumps** | thresholds, rigid impacts, stick-slip friction, `if` | zero between the jumps, undefined at them |
# | **Integers** | counts, choices, bins | zero as long as the integer stays the same, undefined where it changes |
# | **Random** | noise, decays, scattering | undefined if every run draws new random numbers; the *average* result may have one |
# | **Chaotic** | weather, many-body dynamics, turbulence | exists, but is usually too large to be of use |
#
# Two further cases can look smooth in such a plot, but need attention because of the way they are computed. The first is an integral over a region that depends on the parameter,
#
# $$
# y(\theta) = \int_{\Omega(\theta)} q(x, \theta)\,dx,
# $$
#
# where moving the boundary of $\Omega$ changes the result even if $q$ stays the same at every point. The second is a quantity defined implicitly, as the solution $y$ of an equation $F(y, \theta) = 0$. There is then no formula to differentiate, only an algorithm that finds $y$.
#
# ## Combining the parts
#
# A real simulation combines parts of several kinds, and we have to judge the composition as a whole. If every part is smooth, so is the whole, and the chain rule gives its derivative as a product of the derivatives of the parts. Chapter 2 explains how a computer evaluates this product.
#
# The same product shows how a single unsuitable part can spoil the result. A threshold in the middle of the program has slope zero, so it contributes a factor of zero. Any parameter that acts only through that threshold then appears to have no effect at all, however smooth the rest of the program may be.
#
# The average over many runs can still have a useful derivative. The outcome of a coin toss is either heads or tails, but the *probability* of heads is a number that can vary smoothly with the way the coin is made. In the same way, the average of a simulation over its random inputs is often a smooth function of the parameters, although every individual run jumps.
#
# Most of Part 2 is built on this observation. A useful derivative often exists, but it belongs to the average and not to any single run, and differentiating the runs one by one does not find it. Before differentiating a simulation, we should therefore ask what kind of function it is, and which quantity we want the derivative of.
#
# ## Example: throwing a ball
#
# We end the chapter with a complete inverse problem from the smooth class. A ball is thrown from the origin with initial velocity $\mathbf{v}_0$, and we look for the velocity that brings it to a target point $\mathbf{x}^*$ after 2 seconds. The ball is subject to gravity $\mathbf{g}$ and to a drag force that grows with the square of its speed relative to the air. The air moves with a horizontal wind velocity $\mathbf{w}$, so
#
# $$
# \frac{d\mathbf{x}}{dt} = \mathbf{v}, \qquad
# \frac{d\mathbf{v}}{dt} = \mathbf{g} - k\,\lvert\mathbf{v} - \mathbf{w}\rvert\,(\mathbf{v} - \mathbf{w}),
# $$
#
# with $k = 0.03$ per metre and a head wind of 4 m/s. These equations have no simple closed solution, and we integrate them in 200 time steps of 0.01 s. The state consists of the position and the velocity.
#
# The details of the code can wait until chapter 3. For now it is enough to see that `throw` is a function in the sense of the first section. It takes the initial velocity and returns the trajectory.

# %%
def throw(velocity, wind=-4.0, dt=0.01, steps=200):
    """Trajectory of a ball thrown from (0, 0) with the given initial velocity (m/s)."""
    def step(state, _):
        position, velocity = state
        relative = velocity - jnp.array([wind, 0.0])
        drag = -0.03 * jnp.sqrt(jnp.sum(relative ** 2)) * relative
        velocity = velocity + dt * (jnp.array([0.0, -9.8]) + drag)
        position = position + dt * velocity
        return (position, velocity), position

    return jax.lax.scan(step, (jnp.zeros(2), velocity), None, length=steps)[1]


target = jnp.array([15.0, 3.0])
first_try = jnp.array([8.0, 8.0])
print("position after 2 seconds:", throw(first_try)[-1])
print("target:                  ", target)

# %% [markdown]
# With an initial velocity of 8 m/s in both directions, the ball ends 5.4 m short of the target and 7.6 m too low.
#
# ## The loss function
#
# To improve on this throw systematically, we need a loss that measures how far the ball is from the target. We use the squared distance,
#
# $$
# L(\mathbf{v}_0) = \lvert \mathbf{x}(2\,\text{s}) - \mathbf{x}^* \rvert^2 .
# $$
#
# The distance itself has its minimum at the same place, but it has a kink there, whereas its square is smooth everywhere.
#
# ::: exercise Exercise 1: The loss
# Complete the function that returns $L$ for a given initial velocity. The array `end` contains the coordinates of the ball after 2 seconds, and `target` contains those of $\mathbf{x}^*$.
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
# The squared distance is the sum of the squared differences of the two coordinates. `jnp.sum` adds the elements of an array.

# %% [markdown]
# ## Grid search and its cost
#
# With only two parameters we can evaluate the loss on a grid and look at the result as a map. The next cell computes 60 values of each velocity component, and therefore 3,600 trajectories. The function `jax.vmap` evaluates the loss for all of them in one call (chapter 3).

# %% figure Distance between the ball and the target after 2 seconds, as a function of the two components of the initial velocity. Each point of the map requires one simulation.
vx, vy = jnp.meshgrid(jnp.linspace(4, 24, 60), jnp.linspace(4, 24, 60))
grid = jnp.stack([vx.ravel(), vy.ravel()], 1)
losses = jax.vmap(loss)(grid)


def draw_map(ax):
    image = ax.contourf(vx, vy, jnp.sqrt(losses).reshape(vx.shape), 20, cmap="Blues")
    ax.set(xlabel="horizontal velocity (m/s)", ylabel="vertical velocity (m/s)")
    ax.grid(False)
    return image


fig, ax = plt.subplots(figsize=(5, 3.6))
fig.colorbar(draw_map(ax), label="distance to the target (m)")
ax.plot(*first_try, "o", color=ORANGE)
ax.annotate("first try", first_try, (5, 7), textcoords="offset points", color=INK)
plt.show()

# %% [markdown]
# Figure 1.2 shows a single minimum near 14 m/s in both directions. A search of this kind is simple and reliable, but its cost grows exponentially with the number of parameters. With 60 values for each of 10 parameters we would need $60^{10} \approx 6 \times 10^{17}$ simulations, which take about 19,000 years at one microsecond each. Many problems of practical interest have thousands of parameters.
#
# ## Gradient descent
#
# The gradient avoids this exhaustive search, because it tells us from the current point in which direction the loss decreases. In JAX, the function `jax.grad` takes a function that returns a single number, and returns a new function that computes its gradient.

# %%
gradient = jax.grad(loss)(first_try)
print("gradient", gradient)

# %% [markdown]
# Both components are negative, so the loss decreases if either velocity is increased. This agrees with our observation that the ball falls short and ends too low. The vertical component is almost twice as large as the horizontal one, and the first step will therefore mainly raise the throw.
#
# ::: exercise Exercise 2: One step of gradient descent
# Complete the function that performs one step $\mathbf{v}_0 \leftarrow \mathbf{v}_0 - \eta\,\nabla L(\mathbf{v}_0)$ and returns the new velocity. The argument `rate` is the learning rate $\eta$.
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
# The gradient points in the direction in which the loss increases, and we want to go the opposite way.

# %% [markdown]
# Repeating this step 25 times gives the search path in Figure 1.3.

# %% figure Gradient descent for the initial velocity. Left: the 25 steps of the search on the map of Figure 1.2. Right: the trajectories of the first and the last throw.
path = [first_try]
for _ in range(25):
    path.append(improve(path[-1]))
path = jnp.stack(path)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
draw_map(axes[0])
axes[0].plot(*path.T, "o-", color=ORANGE, ms=4, lw=1.2)
for velocity, color, name in ((path[0], GREY, "first throw"), (path[-1], ORANGE, "last throw")):
    axes[1].plot(*throw(velocity).T, color=color, label=name)
axes[1].plot(*target, "x", color=INK, ms=9, mew=2, label="target")
axes[1].set(xlabel="x (m)", ylabel="y (m)")
axes[1].legend()
plt.show()
print("distance to the target after 25 steps: %.3f m" % loss(path[-1]) ** 0.5)

# %% [markdown]
# After 25 steps the distance to the target has decreased from 9.3 m to about 4 cm, and further steps reduce it further.
#
# The grid search needed 3,600 simulations. Gradient descent needed 25 gradients, each of which costs a few times as much as one simulation. As chapter 2 explains, this factor does not depend on the number of parameters, so the same method can be applied to simulations with thousands of them, although it may then need more steps.
#
# ## Overview of the course
#
# This example was an easy one, because the trajectory is a smooth function of the initial velocity. For the other classes, the gradient that a computer returns can be zero, wrong or too expensive, often without any warning.
#
# The remaining chapters of Part 1 stay with the smooth case. They explain how a computer finds the gradient ([chapter 2](02_autodiff.ipynb)), how to write simulations in JAX ([chapter 3](03_jax.ipynb)), and how to test a gradient ([chapter 4](04_checking.ipynb)). Part 2 is organised by the classes of this chapter. Random simulations are treated in chapters 5, 6 and 8, jumps and integers in chapters 6 and 7, integrals over moving regions in chapter 9, and implicit functions and chaotic systems in chapter 10. Part 3 uses gradients to fit parameters and to estimate their uncertainties, and the last two parts are concerned with large and unusual problems.
#
# ## Further topics

# %% deeper When a gradient is not needed
# If a simulation is fast and has only two or three parameters, a grid search is simple, hard to get wrong, and shows the whole landscape. A gradient describes only the immediate neighbourhood of a point. If the loss has several minima, gradient descent usually ends in one close to the starting point, and if it fluctuates rapidly, the gradient says little about the overall trend. In such cases it helps to start gradient descent from the best points of a coarse search. If the source code is not available, there are optimisation methods that need only the value of the loss, but their cost grows with the number of parameters.

# %% deeper Other starting points and learning rates
# Start the search from `jnp.array([24.0, 4.0])` and see whether it reaches the same velocity. Then vary the learning rate `rate` between 0.01 and 1 and predict what will happen before you run each case. Chapter 11 discusses how to choose the learning rate.

# %% [markdown]
# ## References
#
# - R. Newbury et al. (2024). *A Review of Differentiable Simulators*. IEEE Access 12, 97581–97604. [doi:10.1109/ACCESS.2024.3425448](https://doi.org/10.1109/ACCESS.2024.3425448). An overview of existing simulators and their applications.
# - N. Thuerey et al. (2021). *Physics-based Deep Learning*. [arXiv:2109.05237](https://arxiv.org/abs/2109.05237). A textbook on combining simulations with neural networks.
# - J. R. R. A. Martins and A. Ning (2021). *Engineering Design Optimization*. Cambridge University Press. [doi:10.1017/9781108980647](https://doi.org/10.1017/9781108980647). Covers derivatives and gradient-based design in depth.
# - M. B. Giles and N. A. Pierce (2000). *An Introduction to the Adjoint Approach to Design*. Flow, Turbulence and Combustion 65, 393–415. [doi:10.1023/A:1011430410075](https://doi.org/10.1023/A:1011430410075)
# - R.-E. Plessix (2006). *A Review of the Adjoint-State Method for Computing the Gradient of a Functional with Geophysical Applications*. Geophysical Journal International 167(2), 495–503. [doi:10.1111/j.1365-246X.2006.02978.x](https://doi.org/10.1111/j.1365-246X.2006.02978.x)
