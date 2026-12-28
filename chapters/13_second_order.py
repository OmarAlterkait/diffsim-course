# title: Second-order methods
# number: 13
# summary: Use the curvature to take better steps
# time: 45 minutes
# needs: chapter 12
# hardware: CPU
# part: Using gradients

# %% [markdown]
# The gradient tells you which way is downhill, but not **how far** to go. That is why Adam needs a learning rate and hundreds of steps.
#
# The second derivative knows more: it tells you how the slope changes, and so where the bottom is. With it, a fit often needs only a handful of steps. For simulations with few parameters this is usually the best choice.

# %% setup

# %% [markdown]
# ## The method
#
# Close to a point $\theta$, every smooth function looks like a parabola. This is the Taylor expansion up to second order, for a small step $s$:
#
# $$
# L(\theta + s) \approx L(\theta) + g^T s + \tfrac{1}{2}\,s^T H s.
# $$
#
# - $g = \nabla L$ is the **gradient**: one slope per parameter.
# - $H$ is the **Hessian**, the matrix of all second derivatives, $H_{ij} = \partial^2 L / \partial\theta_i \partial\theta_j$. It says how the slopes change.
#
# A parabola has its lowest point where its slope $g + H s$ is zero. So the best step is
#
# $$
# s = -H^{-1} g.
# $$
#
# This is **Newton's method**. Compare it with the general form in chapter 11: the matrix $P$ is now $H^{-1}$. In every direction, the step is divided by the curvature. So a bad condition number no longer matters, and we need no learning rate.
#
# **How to get second derivatives.** A gradient is a program too, so we can differentiate it again. For $n$ parameters:
#
# | What | In JAX | Cost, in gradients |
# |---|---|---|
# | the whole matrix $H$ | `jax.hessian(L)` | about $n$ |
# | only the product $H v$ | `jvp` of `grad(L)` | about 2 |
#
# **What can go wrong.** The parabola is only an approximation, so the step may be too long. And where the curvature is negative, the parabola has a highest point instead of a lowest one. Practical methods protect themselves against both.
#
# ## Jump to the bottom
#
# This is what a step looks like for a single parameter:

# %% figure
f = lambda x: x ** 2 + 0.5 * jnp.exp(x)
x0 = 2.0
g, H = jax.grad(f)(x0), jax.grad(jax.grad(f))(x0)
xs = jnp.linspace(-1.8, 2.7, 200)
x1 = x0 - g / H
fig, ax = plt.subplots()
ax.plot(xs, f(xs), color=INK, label="loss")
ax.plot(xs, f(x0) + g * (xs - x0) + H / 2 * (xs - x0) ** 2, color=BLUE, ls="--", label="parabola with the same slope and curvature")
ax.plot([x0, x1], [f(x0), f(x1)], "o", color=ORANGE)
ax.annotate("start", (x0, f(x0)), (8, -8), textcoords="offset points", color=INK)
ax.annotate("one step later", (x1, f(x1)), (-10, -18), textcoords="offset points", color=INK)
ax.set(xlabel="parameter", ylabel="loss", ylim=(-0.5, 11))
ax.legend(loc="upper center")
plt.show()

# %% [markdown]
# After one step we are much closer, but not yet there, because the loss isn't exactly a parabola. So we repeat.
#
# ::: exercise Exercise 1: a Newton step
# Use `jnp.linalg.solve(H, g)`, which computes $H^{-1} g$ without inverting the matrix.
# :::

# %% exercise
def newton_step(loss, x):
    g, H = jax.grad(loss)(x), jax.hessian(loss)(x)
    # GAP
    #~ return ...
    # SOLUTION
    return x - jnp.linalg.solve(H, g)
    # END

# %% check
valley = lambda x: (x[0] - 1) ** 2 + 100 * (x[1] - x[0]) ** 2
check("one step solves a quadratic problem", newton_step(valley, jnp.array([5.0, -3.0])), [1.0, 1.0], tol=0.01)

# %% hint
# Take the step from the formula: minus the solution, added to `x`.

# %% [markdown]
# The check used a long, narrow valley, which is torture for gradient descent. Newton's method needs a single step, because the Hessian knows the shape of the valley. For the same reason, it doesn't matter how the parameters are scaled.
#
# ## Example: the epidemic
#
# Now the fit from chapter 12, with the Poisson loss and the logarithms of `spread`, `recovery` and `start`.

# %%
PEOPLE, DAYS = 10_000, 80


def new_cases(logs, days=DAYS):
    """Expected number of new cases on each day."""
    spread, recovery, start = jnp.exp(logs)

    def day(state, _):
        healthy, infected = state
        new = spread * infected * healthy / PEOPLE
        return (healthy - new, infected + new - recovery * infected), new

    return jax.lax.scan(day, (PEOPLE - start, start), None, length=days)[1]


truth = jnp.log(jnp.array([0.4, 0.2, 10.0]))
data = jax.random.poisson(jax.random.key(0), new_cases(truth)).astype(float)


def loss(logs):
    mu = new_cases(logs)
    return jnp.sum(mu - data - data * jnp.log(mu / jnp.maximum(data, 1e-9)))


def run(step, x, steps=8):
    for i in range(steps):
        print(f"step {i}: loss {loss(x):10.2f}   parameters", jnp.exp(x))
        x = step(x)
    return x


near = jnp.log(jnp.array([0.38, 0.19, 12.0]))
_ = run(lambda x: newton_step(loss, x), near, 6)

# %% [markdown]
# A few steps, no learning rate. Now a start that is further away:

# %%
far = jnp.log(jnp.array([0.3, 0.1, 30.0]))
print("curvatures:", jnp.linalg.eigvalsh(jax.hessian(loss)(far)))
_ = run(lambda x: newton_step(loss, x), far, 5)

# %% [markdown]
# That goes wrong. One of the curvatures is **negative**: in this direction, the loss is not a valley but a hill. Newton's method then jumps to the *top* of the parabola.
#
# ## Gauss–Newton: a curvature that is never negative
#
# For fits to data, there is an elegant solution. The loss compares a model $\mu(\theta)$ with data. Its curvature has two sources: the loss itself is curved, and the model is curved. The trouble comes from the second one, and near a good fit it is small. So we leave it out:
#
# $$
# H \approx J^T W J, \qquad J = \frac{\partial \mu}{\partial \theta}.
# $$
#
# $J$ says how each day's number changes with each parameter. $W$ says how much each day counts: $1/\mu$ for Poisson data, or $1/\sigma^2$ for normal data. This matrix can't have negative curvatures, and it needs only **first** derivatives of the simulation. It is called the **Gauss–Newton** method.
#
# ::: exercise Exercise 2: Gauss–Newton
# Compute the matrix $J^T W J$. `J` has one row per day and one column per parameter, and `weight` has one number per day.
# :::

# %% exercise
def curvature(logs):
    mu = new_cases(logs)
    J = jax.jacfwd(new_cases)(logs)
    weight = 1 / mu
    # GAP
    #~ return ...
    # SOLUTION
    return J.T @ (weight[:, None] * J)
    # END

# %% check
H = curvature(truth)
J = np.asarray(jax.jacfwd(new_cases)(truth))
check("the matrix", H, np.einsum("di,d,dj->ij", J, 1 / np.asarray(new_cases(truth)), J), tol=1e-2)
check("no negative curvature", jnp.linalg.eigvalsh(curvature(far)).min() > 0, True)

# %% hint
# `weight[:, None] * J` multiplies each row by its weight. Then multiply by `J.T` from the left with `@`.

# %% [markdown]
# We use `jacfwd`, forward mode, because there are 3 parameters and 80 results (chapter 2).
#
# ## A safety net
#
# Even with a good curvature, a jump can be too long, because the loss isn't really a parabola. A simple protection: if the step makes the loss worse, halve it and try again.

# %%
def gauss_newton_step(x):
    step = jnp.linalg.solve(curvature(x), jax.grad(loss)(x))
    size = 1.0
    while not loss(x - size * step) <= loss(x) and size > 1e-4:
        size = size / 2
    return x - size * step


best = run(gauss_newton_step, far, 8)

# %% [markdown]
# From the same start, it now finds the minimum. Let's compare with Adam:

# %% figure
def adam(x, rate, steps):
    def step(state, i):
        x, m, v = state
        value, g = jax.value_and_grad(loss)(x)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g ** 2
        m_now, v_now = m / (1 - 0.9 ** (i + 1)), v / (1 - 0.999 ** (i + 1))
        return (x - rate * m_now / (jnp.sqrt(v_now) + 1e-8), m, v), value

    return jax.lax.scan(step, (x, 0 * x, 0 * x), jnp.arange(steps))[1]


lowest = float(loss(best))
path, x = [], far
for _ in range(9):
    path.append(float(loss(x)))
    x = gauss_newton_step(x)
fig, ax = plt.subplots()
ax.loglog(np.arange(1, 1001), np.maximum(adam(far, 0.03, 1000) - lowest, 1e-3), color=GREY, label="Adam")
ax.loglog(np.arange(1, 10), np.maximum(np.array(path) - lowest, 1e-3), "o-", color=BLUE, label="Gauss-Newton")
ax.set(xlabel="step", ylabel="loss above the minimum")
ax.legend()
plt.show()

# %% [markdown]
# A step of Gauss–Newton is more expensive than a step of Adam: here it needs the derivative for all three parameters and a few extra runs. But it needs far fewer of them.
#
# ## Many parameters
#
# With a million parameters, the Hessian has a million times a million entries, and we can't even store it. But often we don't need the matrix, only its **product with a vector**. This is the change of the gradient along one direction, and JAX computes it for the price of a few gradients: forward mode through reverse mode.
#
# ::: exercise Exercise 3: Hessian times vector
# `jax.jvp(f, (x,), (v,))` returns the value of `f` and its change along `v`. Which function do we need the change of?
# :::

# %% exercise
def hessian_vector(loss, x, v):
    # GAP
    #~ return jax.jvp(..., (x,), (v,))[1]
    # SOLUTION
    return jax.jvp(jax.grad(loss), (x,), (v,))[1]
    # END

# %% check
v = jnp.array([1.0, -2.0])
check("same as with the matrix", hessian_vector(valley, jnp.zeros(2), v), jax.hessian(valley)(jnp.zeros(2)) @ v)

# %% hint
# The Hessian is the derivative of the gradient. So take the change of `jax.grad(loss)`.

# %% [markdown]
# With this function, `jax.scipy.sparse.linalg.cg` solves the equation for the Newton step without ever building the matrix.
#
# ## Which method?
#
# | Situation | Start with |
# |---|---|
# | up to some hundred parameters, a fit to data | Gauss–Newton |
# | many parameters, smooth and exact gradients | L-BFGS (see below) |
# | noisy gradients, or neural networks | Adam |
#
# Second-order methods don't like noise. A slightly wrong gradient still points roughly downhill, but a slightly wrong curvature can send you far away.
#
# ## Go deeper

# %% deeper Levenberg–Marquardt
# If some direction has almost no curvature, the Gauss–Newton step becomes huge. A cure is to add a small number $\lambda$ to the diagonal of the matrix, times the diagonal itself. With a large $\lambda$, it takes short, careful steps, like gradient descent. With $\lambda = 0$, it is Gauss–Newton. The method lowers $\lambda$ after a good step and raises it after a bad one. The library *Optimistix* has it ready to use.

# %% deeper L-BFGS
# This method never computes second derivatives. It watches how the gradient changes from step to step and estimates the curvature from that. So it works with a million parameters, but it needs gradients without noise. You find it in *Optax* and *Optimistix*.

# %% deeper Second derivatives of random or relaxed programs
# A program can have a right gradient and a wrong Hessian. The tricks of Part 2 were built for the **first** derivative:
#
# - **Straight-through:** its second derivative is that of the soft version, with a much larger error.
# - **Score function:** the weight $e^{\log p - \text{stop}(\log p)}$ is also right for second derivatives. The common variant `stop(result) * log p` is not.
# - **Implicit differentiation:** a custom backward rule must itself be differentiable.
#
# So check the second derivative separately, for example with a finite difference of the gradient. Gauss–Newton avoids the problem, since it needs only first derivatives.
