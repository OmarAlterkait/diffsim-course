# title: Implicit differentiation
# number: 10
# summary: Gradients of iterative solvers from the equation they solve
# time: 60 minutes
# needs: chapter 2
# hardware: CPU
# part: Making physics differentiable

# %% [markdown]
# Many simulations contain a loop whose number of iterations is not known in advance. An iterative solver improves an approximate solution until it no longer changes, for example to find a stationary temperature distribution. Differentiating through all iterations is possible in principle, but it is expensive, and reverse mode cannot be applied to a loop of unknown length.
#
# The converged solution, however, is determined by an equation and not by the path along which it was found. The same equation also determines its derivative. This chapter derives that derivative, first in general and then for solvers that iterate to a fixed point.

# %% setup

# %% [markdown]
# ## The implicit function theorem
#
# Suppose that a solver determines $x$, a vector of $n$ numbers, from $n$ equations that contain the parameter $\theta$:
#
# $$
# F(x, \theta) = 0.
# $$
#
# If $\theta$ changes by $d\theta$, the solution changes by some $dx$ such that the equations remain satisfied. The total differential of $F$ therefore vanishes, and we can solve for the derivative of $x$:
#
# $$
# \frac{\partial F}{\partial x}\,dx + \frac{\partial F}{\partial \theta}\,d\theta = 0
# \qquad\Rightarrow\qquad
# \frac{dx}{d\theta} = -\left(\frac{\partial F}{\partial x}\right)^{-1} \frac{\partial F}{\partial \theta}.
# $$
#
# The **implicit function theorem** states that this is valid if $F$ is continuously differentiable near the solution and the matrix $\partial F/\partial x$ is invertible there. The second condition fails, for example, at a bifurcation, where solutions appear, merge or disappear. The derivatives of $F$ are evaluated at the solution and can be computed by automatic differentiation.
#
# Two forms of $F$ cover many solvers. For a **fixed-point iteration** $x \leftarrow f(x, \theta)$ we have $F = x - f(x, \theta)$. For the minimisation of an energy $E(x, \theta)$ we have $F = \partial E/\partial x$.
#
# ## The adjoint equation
#
# With many parameters, the matrix $dx/d\theta$ is large, and we need only the gradient of a loss $L(x, \theta)$. Let $\bar x = \partial L/\partial x$ be the cotangent of the solution, as in chapter 2. Inserting $dx/d\theta$ into the chain rule gives
#
# $$
# \frac{dL}{d\theta} = \frac{\partial L}{\partial \theta} - \underbrace{\bar x^\top \left(\frac{\partial F}{\partial x}\right)^{-1}}_{w^\top}\,\frac{\partial F}{\partial \theta}.
# $$
#
# As in reverse mode, we evaluate the product from the left. The first two factors form a vector $w^\top$, which is the solution of one linear system, the **adjoint equation**:
#
# $$
# \left(\frac{\partial F}{\partial x}\right)^{\!\top} w = \bar x .
# $$
#
# A single solve suffices for any number of parameters. All that remains is to multiply $w^\top$ by $\partial F/\partial\theta$.
#
# ## Example: stationary temperature of a heated rod
#
# A thin rod of length 1 is heated uniformly with power $q$ per unit length and loses heat to the surrounding air in proportion to its temperature, with cooling coefficient $c$. Its ends are kept at temperature zero. In suitable units, the stationary temperature $u(\xi)$ at position $\xi$ satisfies
#
# $$
# -\frac{d^2u}{d\xi^2} + c\,u = q, \qquad u(0) = u(1) = 0,
# $$
#
# and we set $q = 1$. On a grid of 21 interior points with spacing $h = 1/22$, the second derivative becomes $(u_{i-1} - 2u_i + u_{i+1})/h^2$. Solving the equation at point $i$ for $u_i$ gives the update
#
# $$
# u_i \leftarrow \frac{u_{i-1} + u_{i+1} + h^2 q}{2 + c\,h^2}.
# $$
#
# Applying it to all points at once, and repeating until the values converge, is called **Jacobi iteration**. We compute the temperature at the centre of the rod and its derivative with respect to $c$.

# %%
POINTS = 21


def sweep(temperature, cooling):
    """One Jacobi iteration with heating power 1."""
    h2 = 1 / (POINTS + 1) ** 2
    padded = jnp.pad(temperature, 1)  # temperature 0 at both ends
    return (padded[:-2] + padded[2:] + h2) / (2 + cooling * h2)


def iterate(cooling, tolerance=1e-7):
    """Repeat until no value changes by more than the tolerance."""
    def not_converged(state):
        new, old = state
        return jnp.max(jnp.abs(new - old)) > tolerance

    def update(state):
        new, _ = state
        return sweep(new, cooling), new

    start = jnp.zeros(POINTS)
    return jax.lax.while_loop(not_converged, update, (sweep(start, cooling), start))[0]


centre = lambda temperature: temperature[POINTS // 2]
cooling = 10.0
print("temperature at the centre: %.4f" % centre(iterate(cooling)))
try:
    jax.grad(lambda c: centre(iterate(c)))(cooling)
except ValueError as error:
    print("\nerror from JAX:", str(error)[:88], "...")

# %% [markdown]
# JAX raises an error, because reverse mode has to store the state of every iteration, and the number of iterations of a `while_loop` is not known when the program is compiled.
#
# ## Unrolled differentiation
#
# If we fix the number of iterations and use `scan`, JAX can differentiate through all of them. This is called **unrolled differentiation**. The equations of this example are linear, so we can also solve them directly and use the result as the exact value. Figure 10.1 compares the convergence of the temperature with that of its derivative.

# %%
def unrolled(cooling, sweeps):
    body = lambda t, _: (sweep(t, cooling), None)
    return centre(jax.lax.scan(body, jnp.zeros(POINTS), None, length=sweeps)[0])


def exact(cooling):
    """Direct solution of the linear equations."""
    A = jnp.eye(POINTS) - jax.jacfwd(sweep)(jnp.zeros(POINTS), cooling)
    return centre(jnp.linalg.solve(A, sweep(jnp.zeros(POINTS), cooling)))


true_value, true_derivative = jax.value_and_grad(exact)(cooling)

# %% figure Relative error of the temperature at the centre and of its derivative with respect to the cooling coefficient, for unrolled differentiation. The derivative needs more iterations to reach the same accuracy.
counts = [10, 20, 50, 100, 200, 300, 400, 500, 600]
results = [jax.value_and_grad(unrolled)(cooling, n) for n in counts]
fig, ax = plt.subplots()
ax.semilogy(counts, [abs(v / true_value - 1) for v, _ in results], "o-", color=BLUE, label="temperature")
ax.semilogy(counts, [abs(g / true_derivative - 1) for _, g in results], "o-", color=ORANGE, label="its derivative")
ax.set(xlabel="number of iterations", ylabel="relative error")
ax.legend()
plt.show()

# %% [markdown]
# After 200 iterations the temperature is accurate to 1.8%, whereas the derivative is still wrong by 8.5%. The error of the temperature decreases by a constant factor $\rho$ per iteration, in proportion to $\rho^k$. Differentiating $\rho^k$ with respect to $c$ produces a factor $k$, so the error of the derivative decreases more slowly, as $k\rho^k$. A second disadvantage is the memory, since reverse mode stores the state of every iteration.
#
# ## Implicit differentiation of the fixed point
#
# We now apply the general result. With $x$ for the vector of temperatures and $\theta = c$, one Jacobi iteration is the function $f(x, \theta)$, and the converged solution satisfies $x = f(x, \theta)$. Inserting $F = x - f(x, \theta)$ into the implicit function theorem gives
#
# $$
# \Big(I - \frac{\partial f}{\partial x}\Big)\,\frac{dx}{d\theta} = \frac{\partial f}{\partial \theta},
# $$
#
# where $I$ is the identity matrix. Only the derivatives of a single iteration at the solution are needed.
#
# ::: exercise Exercise 1: The derivative from the implicit function theorem
# Complete the function so that it returns $dx/d\theta$ for all grid points. The matrix `J` is $\partial f/\partial x$ and the vector `b` is $\partial f/\partial \theta$, both evaluated at the solution `x`. The function `jnp.linalg.solve(A, b)` solves $A\,y = b$ for $y$.
# :::

# %% exercise
def implicit_derivative(cooling):
    x = iterate(cooling)
    J = jax.jacfwd(sweep, argnums=0)(x, cooling)
    b = jax.jacfwd(sweep, argnums=1)(x, cooling)
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.linalg.solve(jnp.eye(POINTS) - J, b)
    # END

# %% check
check("the derivative at the centre", centre(implicit_derivative(cooling)), true_derivative, tol=1e-5)

# %% hint
# Identify the matrix $A$ on the left-hand side of the equation above. The identity matrix is `jnp.eye(POINTS)`.

# %% [markdown]
# ## Solving the adjoint equation without a matrix
#
# For 21 points the matrix is small, but for a million points it would have $10^{12}$ entries. We can avoid it by solving the adjoint equation with a fixed-point iteration as well. For $F = x - f(x, \theta)$ the adjoint equation reads
#
# $$
# w = \bar x + \Big(\frac{\partial f}{\partial x}\Big)^{\!\top} w,
# \qquad
# \frac{dL}{d\theta} = w^\top\,\frac{\partial f}{\partial \theta},
# $$
#
# if $L$ depends on $\theta$ only through $x$. We start with $w = \bar x$ and evaluate the right-hand side repeatedly (Christianson, 1994). The product with the transposed matrix is a vector-Jacobian product, which `jax.vjp` computes without forming the matrix. The iteration converges if all eigenvalues of $\partial f/\partial x$ at the solution have absolute value below 1. This is also the condition under which the solver itself converges from a nearby starting point, and the rate of convergence is the same.
#
# To make JAX use this method, we define the derivative of the solver with `jax.custom_vjp`. It takes two functions. The first runs the solver and saves what the backward pass needs, and the second receives the saved values and $\bar x$ and returns the cotangent of the parameter.
#
# ::: exercise Exercise 2: The adjoint iteration
# Complete the update of `w` in the function `backwards`. The argument `x_bar` is $\bar x$, and `pull_x(w)` returns the product of the transposed matrix with `w`.
# :::

# %% exercise
@jax.custom_vjp
def solve(cooling):
    return iterate(cooling)


def forwards(cooling):
    x = iterate(cooling)
    return x, (x, cooling)                       # the result, and what we save


def backwards(saved, x_bar):
    x, cooling = saved
    _, pull = jax.vjp(sweep, x, cooling)
    pull_x = lambda w: pull(w)[0]

    def update(state):
        w, _ = state
        # GAP
        #~ new = ...
        # SOLUTION
        new = x_bar + pull_x(w)
        # END
        return new, w

    not_converged = lambda state: jnp.max(jnp.abs(state[0] - state[1])) > 1e-6
    w, _ = jax.lax.while_loop(not_converged, update, (x_bar, jnp.zeros_like(x_bar)))
    return (pull(w)[1],)


solve.defvjp(forwards, backwards)

# %% check
derivative = jax.grad(lambda c: centre(solve(c)))(cooling)
check("the temperature at the centre", centre(solve(cooling)), true_value, tol=1e-4)
check("its derivative", derivative, true_derivative, tol=1e-5)

# %% hint
# The new value of `w` is the right-hand side of the adjoint equation.

# %% [markdown]
# The function `solve` can now be used inside a larger program and differentiated with `jax.grad`. The backward pass needs only the converged solution, so the memory does not depend on the number of iterations. Blondel et al. (2022) treat this construction for general equations and optimisation problems.
#
# ## Accuracy and limitations
#
# The formula holds at the exact solution, so the solver has to converge well. The size of the last update is a poor measure of this. Here the convergence factor is $\rho \approx 0.98$, and the remaining error is larger than the last update by a factor of $\rho/(1-\rho) \approx 48$, the sum of the geometric series of all later updates. If we stop when the updates fall below $10^{-5}$, the temperature is wrong by 0.8% and the implicit derivative by 0.7%.
#
# Every parameter that influences the solution must appear in $f$ as a differentiable argument. If the solver uses a parameter in any other way, its contribution to the gradient is silently missing. The starting value does not influence the solution as long as the iteration converges to the same fixed point, and its derivative is then zero. If there are several fixed points, we obtain the derivative of the one that was found.
#
# ## Further topics

# %% deeper Adaptive time steps
# Many solvers for differential equations choose the size of each time step from an estimate of the local error. Since this estimate depends on the state, automatic differentiation also differentiates the step sizes. This usually adds nothing useful and can degrade the gradient. One therefore applies `stop_gradient` to the step size. The library [Diffrax](https://docs.kidger.site/diffrax/api/adjoints/) does this and offers several methods for the gradient, which Kidger (2022) discusses.

# %% deeper Discrete and continuous adjoints
# For an evolution equation $\dot x = G(x, \theta)$ there are two ways to a gradient. *Discretise, then differentiate* means reverse mode through the time steps, as in this course. It gives the exact gradient of the discretised simulation, but needs memory for all steps or the checkpoints of chapter 17.
#
# *Differentiate, then discretise* means deriving a differential equation for the adjoint $\bar x(t)$ first and solving it backwards in time. If the state is recomputed backwards as well, very little memory is needed, but this recomputation can be unstable. The result agrees with the gradient of the simulation only up to the discretisation error. Giles and Pierce (2000) compare the two approaches.

# %% deeper Chaotic systems
# In a chaotic system, such as the atmosphere or three gravitating bodies, a small perturbation grows exponentially with time. The gradient of the final state is then correct but very large, and it describes the response only within a very small neighbourhood of the parameters. A plot of the size of the gradient against the length of the simulation reveals this behaviour.
#
# One can fit shorter segments of the trajectory instead. Averaging the gradient over many initial conditions does not help, because its variance grows exponentially as well. If the model contains explicit random forces, the score function of chapter 6 can be applied to their distribution. For long-time averages of deterministic chaotic systems there are *shadowing methods* (Wang et al., 2014).

# %% [markdown]
# ## References
#
# - M. Blondel et al. (2022). *Efficient and Modular Implicit Differentiation*. NeurIPS. [arXiv:2105.15183](https://arxiv.org/abs/2105.15183)
# - B. Christianson (1994). *Reverse Accumulation and Attractive Fixed Points*. Optimization Methods and Software 3(4). [doi:10.1080/10556789408805572](https://doi.org/10.1080/10556789408805572). The method of Exercise 2.
# - M. B. Giles, N. A. Pierce (2000). *An Introduction to the Adjoint Approach to Design*. Flow, Turbulence and Combustion 65. [doi:10.1023/A:1011430410075](https://doi.org/10.1023/A:1011430410075)
# - P. Kidger (2022). *On Neural Differential Equations*. PhD thesis, University of Oxford. [arXiv:2202.02435](https://arxiv.org/abs/2202.02435)
# - Q. Wang, R. Hu, P. Blonigan (2014). *Least Squares Shadowing Sensitivity Analysis of Chaotic Limit Cycle Oscillations*. Journal of Computational Physics 267. [doi:10.1016/j.jcp.2014.03.002](https://doi.org/10.1016/j.jcp.2014.03.002)
