# title: Solvers
# number: 10
# summary: Differentiate the answer, not the iterations
# time: 45 minutes
# needs: chapter 2
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# Many simulations contain a loop that repeats until nothing changes any more: a temperature settles, forces balance, an equation is solved. The loop may take ten turns or ten thousand.
#
# How should we differentiate it? We could go through all the turns. But the answer doesn't depend on **how** we found it. This chapter shows how to use that: we only need the equation that the answer satisfies.

# %% setup

# %% [markdown]
# ## The method
#
# A solver looks for the $x$ that satisfies some equation, which depends on a parameter $\theta$. We can always write it as
#
# $$
# F(x, \theta) = 0.
# $$
#
# If you change $\theta$ a little, the solution $x$ changes too, in such a way that the equation **stays true**. So the total change of $F$ is zero:
#
# $$
# \frac{\partial F}{\partial x}\,dx + \frac{\partial F}{\partial \theta}\,d\theta = 0
# \qquad\Rightarrow\qquad
# \frac{dx}{d\theta} = -\left(\frac{\partial F}{\partial x}\right)^{-1} \frac{\partial F}{\partial \theta}.
# $$
#
# This is **implicit differentiation**. How the solver found $x$ doesn't appear anywhere. We only need the derivatives of $F$ at the solution, and those come from autodiff.
#
# **In reverse mode** we have a loss $L(x)$ and want $dL/d\theta$. Then we do the same in a clever order. We solve **one** linear system for a vector $w$, and pass it on:
#
# $$
# \left(\frac{\partial F}{\partial x}\right)^{\!T} w = \frac{\partial L}{\partial x},
# \qquad
# \frac{dL}{d\theta} = -\,w^T\,\frac{\partial F}{\partial \theta}.
# $$
#
# One solve is enough, no matter how many parameters there are. This is known as the **adjoint method**.
#
# Two common forms of $F$:
#
# | The solver | $F(x, \theta)$ |
# |---|---|
# | repeats $x \leftarrow f(x, \theta)$ until nothing changes | $x - f(x, \theta)$ |
# | finds the minimum of an energy $E(x, \theta)$ | $\partial E / \partial x$ |
#
# ## Example: a heated rod
#
# A thin rod is heated evenly, and its two ends are kept cold. It also loses heat to the air. After a while, the temperature settles. How warm is the middle, and how does that depend on the cooling by the air?
#
# We divide the rod into pieces. In each sweep, every piece takes the value that balances its neighbours, the heating and the cooling. We repeat this until the temperatures stop changing.

# %%
PIECES = 21


def sweep(temperature, cooling):
    """One round: each piece adjusts to its neighbours."""
    h2 = 1 / (PIECES + 1) ** 2
    padded = jnp.pad(temperature, 1)                             # the cold ends
    return (padded[:-2] + padded[2:] + h2) / (2 + cooling * h2)


def settle(cooling, tolerance=1e-7):
    """Repeat until nothing changes."""
    def changing(state):
        new, old = state
        return jnp.max(jnp.abs(new - old)) > tolerance

    def again(state):
        new, _ = state
        return sweep(new, cooling), new

    start = jnp.zeros(PIECES)
    return jax.lax.while_loop(changing, again, (sweep(start, cooling), start))[0]


middle = lambda temperature: temperature[PIECES // 2]
cooling = 10.0
print("temperature in the middle: %.4f" % middle(settle(cooling)))
try:
    jax.grad(lambda c: middle(settle(c)))(cooling)
except ValueError as error:
    print("\nJAX says:", str(error)[:88], "...")

# %% [markdown]
# JAX refuses. To go backwards, it would have to remember every turn, and it can't know in advance how many there will be.
#
# ## First try: go through the loop
#
# We could run a fixed number of sweeps with `scan`. Then JAX can differentiate all of them.

# %%
def unrolled(cooling, sweeps):
    body = lambda t, _: (sweep(t, cooling), None)
    return middle(jax.lax.scan(body, jnp.zeros(PIECES), None, length=sweeps)[0])


def exact(cooling):
    """Direct solution of the equations; fine for a small rod."""
    A = jnp.eye(PIECES) - jax.jacfwd(sweep)(jnp.zeros(PIECES), cooling)
    return middle(jnp.linalg.solve(A, sweep(jnp.zeros(PIECES), cooling)))


true_value, true_slope = jax.value_and_grad(exact)(cooling)

# %% figure
counts = [10, 20, 50, 100, 200, 300, 400, 500, 600]
results = [jax.value_and_grad(unrolled)(cooling, n) for n in counts]
fig, ax = plt.subplots()
ax.semilogy(counts, [abs(v / true_value - 1) for v, _ in results], "o-", color=BLUE, label="temperature")
ax.semilogy(counts, [abs(g / true_slope - 1) for _, g in results], "o-", color=ORANGE, label="its gradient")
ax.set(xlabel="number of sweeps", ylabel="relative error")
ax.legend()
plt.show()

# %% [markdown]
# It works, but with two problems. First, the gradient needs **more sweeps** than the temperature to become equally good. If you stop when the temperature looks right, the gradient may still be off. Second, reverse mode has to **store every sweep**, which fills the memory for large problems.
#
# ## Better: use the equation
#
# At the end, the temperatures $x$ don't change any more. So they satisfy
#
# $$
# x = f(x, \theta),
# $$
#
# where $f$ is one sweep and $\theta$ is the cooling. This is the first case in the table above, with $F = x - f(x, \theta)$. The general formula becomes
#
# $$
# \Big(1 - \frac{\partial f}{\partial x}\Big)\,\frac{dx}{d\theta} = \frac{\partial f}{\partial \theta}.
# $$
#
# The iterations have disappeared. All we need is **one sweep at the solution**.
#
# ::: exercise Exercise 1: solve for the slope
# `J` is $\partial f/\partial x$ and `b` is $\partial f/\partial \theta$, both at the solution `x`. Solve for $dx/d\theta$ with `jnp.linalg.solve(A, b)`.
# :::

# %% exercise
def implicit_slope(cooling):
    x = settle(cooling)
    J = jax.jacfwd(sweep, argnums=0)(x, cooling)
    b = jax.jacfwd(sweep, argnums=1)(x, cooling)
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.linalg.solve(jnp.eye(PIECES) - J, b)
    # END

# %% check
check("the slope in the middle", middle(implicit_slope(cooling)), true_slope, tol=1e-5)

# %% hint
# The matrix `A` stands on the left of the last formula. The number 1 in it means the identity matrix, `jnp.eye(PIECES)`.

# %% [markdown]
# ## Without the matrix
#
# For 21 pieces, a matrix is fine. For a million pieces, it would have a million times a million entries. But we already know how to solve such equations without a matrix: by repeating until nothing changes!
#
# We use the adjoint method. Given $v$, the gradient of the result with respect to $x$, we look for the vector $w$ that satisfies
#
# $$
# w = v + \Big(\frac{\partial f}{\partial x}\Big)^{\!T} w.
# $$
#
# `jax.vjp` gives us a function that multiplies by the transposed matrix, without ever building it. At the end, we pass $w$ on to $\theta$.
#
# We tell JAX to use this rule with `jax.custom_vjp`. It wants two functions: one that runs forwards and saves what is needed later, and one that goes backwards.
#
# ::: exercise Exercise 2: iterate backwards
# Write one turn of the backward loop. `pull_x(w)` returns the product of the transposed matrix with `w`.
# :::

# %% exercise
@jax.custom_vjp
def solve(cooling):
    return settle(cooling)


def forwards(cooling):
    x = settle(cooling)
    return x, (x, cooling)                       # the result, and what we save


def backwards(saved, v):
    x, cooling = saved
    _, pull = jax.vjp(sweep, x, cooling)
    pull_x = lambda w: pull(w)[0]

    def again(state):
        w, _ = state
        # GAP
        #~ new = ...
        # SOLUTION
        new = v + pull_x(w)
        # END
        return new, w

    changing = lambda state: jnp.max(jnp.abs(state[0] - state[1])) > 1e-6
    w, _ = jax.lax.while_loop(changing, again, (v, jnp.zeros_like(v)))
    return (pull(w)[1],)


solve.defvjp(forwards, backwards)

# %% check
slope = jax.grad(lambda c: middle(solve(c)))(cooling)
check("same result as before", middle(solve(cooling)), true_value, tol=1e-4)
check("the gradient", slope, true_slope, tol=1e-5)

# %% hint
# It is the formula for $w$, with `pull_x(w)` as the last term.

# %% [markdown]
# Now `jax.grad` works on our solver, and it saves only **one** set of temperatures, however many sweeps it takes. In a larger program, you use `solve` like any other function.
#
# The recipe works for any loop that ends at a fixed point: chemical equilibrium, forces in balance, an implicit time step, the inner optimisation of another fit.
#
# ## What to watch out for
#
# - **The solution must be good.** The formula is true at the solution. If the loop stops too early, the gradient is off, usually by more than the result.
# - **Every parameter must be in the equation.** If the solver uses a parameter that $f$ doesn't know about, its gradient is silently missing.
# - **Start values don't matter.** They have no influence on the answer, so their gradient is zero. If there are several solutions, you get the slope of the one you found.
#
# ## Go deeper

# %% deeper Time steps that adapt
# Solvers for differential equations often choose their own time step: small when things change fast, large when they don't. The rule for the step depends on the state, so autodiff also differentiates the step sizes. That adds nothing useful, and can even spoil the gradient. Put a `stop_gradient` around the step size. The library *Diffrax* takes care of this and offers several ways to compute the gradient.

# %% deeper Adjoint equations
# For a long time evolution $\dot x = g(x, \theta)$, there are two roads. *Discretise, then differentiate* means running autodiff through the time steps, as in this course. It gives the exact gradient of what the computer did, but needs memory for all steps, or the checkpoints of chapter 17.
#
# *Differentiate, then discretise* means deriving a second differential equation for the gradient, the **adjoint equation**, and solving it backwards in time. It needs little memory, but its result only agrees with your simulation up to the step size, and running the state backwards can be unstable.

# %% deeper Chaos
# In a chaotic system, such as the weather or three stars around each other, a tiny change grows exponentially with time. The gradient of the final state is then correct, but enormous, and useless for a fit: it only describes a tiny neighbourhood.
#
# A quick test is to plot the size of the gradient against the length of the simulation. If it grows exponentially, fit shorter pieces, or use averages over many runs with one of the methods of chapters 6 and 8.
