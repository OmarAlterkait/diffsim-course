# title: Second-order methods
# number: 13
# summary: Using the curvature of the loss to choose the step
# time: 45 minutes
# needs: chapter 12
# hardware: CPU
# part: Using gradients

# %% [markdown]
# The gradient gives the direction in which the loss decreases fastest, but it does not say how far away the minimum is. For this reason gradient descent and Adam need a learning rate, and usually hundreds of steps. The second derivatives describe how the gradient changes from place to place, and from this we can estimate where it vanishes.
#
# Methods that use this information often converge in fewer than ten steps, provided that the loss is smooth and free of statistical noise. This chapter introduces Newton's method, shows how it can fail far from the minimum, and derives the Gauss-Newton method, which avoids this problem for fits to data and needs only first derivatives of the simulation.

# %% setup

# %% [markdown]
# ## Newton's method
#
# Close to a point $\theta$, we can approximate a smooth loss by its Taylor expansion up to second order. For a small step $\Delta\theta$,
#
# $$
# L(\theta + \Delta\theta) \approx L(\theta) + \nabla L^\top \Delta\theta + \tfrac{1}{2}\,\Delta\theta^\top H\,\Delta\theta,
# \qquad H_{jk} = \frac{\partial^2 L}{\partial\theta_j\,\partial\theta_k}.
# $$
#
# The matrix $H$ of second derivatives is called the **Hessian**. Its eigenvalues are the curvatures of the loss along its eigenvectors. If all of them are positive, $H$ is called *positive definite*, and the approximation is a parabola that opens upwards in every direction. Its minimum is the point at which its gradient $\nabla L + H\,\Delta\theta$ vanishes, which gives the step
#
# $$
# \Delta\theta = -H^{-1}\,\nabla L.
# $$
#
# **Newton's method** repeats this step until the parameters no longer change. In the notation of chapter 11, the preconditioner is $P = H^{-1}$ and the learning rate is 1. The gradient is divided by the curvature in each direction, so if the loss is exactly quadratic, a single step leads to the minimum, whatever the condition number.
#
# Two things can go wrong far from the minimum. If the loss is not close to quadratic, the step can be too long and even increase the loss. If one of the eigenvalues of $H$ is negative, the approximation has no minimum, and in the corresponding direction the step leads to its maximum.
#
# ## Second derivatives in JAX
#
# Since the gradient is computed by a program, we can differentiate it again. The function `jax.hessian(L)` returns the full matrix. It applies forward mode to the gradient once for each of the $n$ parameters, so its cost is proportional to $n$.
#
# Often only the product $H u$ with a given vector $u$ is needed. This is the directional derivative of the gradient along $u$, and one forward-mode pass through `jax.grad(L)` computes it, at a small multiple of the cost of a gradient.
#
# ## A Newton step in one dimension
#
# Figure 13.1 shows a single step for the function $L(x) = x^2 + \tfrac{1}{2}e^x$.

# %% figure One step of Newton's method. The dashed parabola has the same value, slope and curvature as the loss at the starting point, and its minimum determines the next point.
f = lambda x: x ** 2 + 0.5 * jnp.exp(x)
x0 = 2.0
slope, second = jax.grad(f)(x0), jax.grad(jax.grad(f))(x0)
x1 = x0 - slope / second
xs = jnp.linspace(-1.8, 2.7, 200)
fig, ax = plt.subplots()
ax.plot(xs, f(xs), color=INK, label="loss")
ax.plot(xs, f(x0) + slope * (xs - x0) + second / 2 * (xs - x0) ** 2, color=BLUE, ls="--", label="quadratic approximation")
ax.plot([x0, x1], [f(x0), f(x1)], "o", color=ORANGE)
ax.plot([x1, x1], [f(x1), f(x0) + slope * (x1 - x0) + second / 2 * (x1 - x0) ** 2], color=ORANGE, ls=":", lw=1.4)
ax.annotate("start", (x0, f(x0)), (8, -8), textcoords="offset points", color=INK)
ax.annotate("after one step", (x1, f(x1)), (-10, -18), textcoords="offset points", color=INK)
ax.set(xlabel="parameter", ylabel="loss", ylim=(-0.5, 11))
ax.legend(loc="upper center")
plt.show()

# %% [markdown]
# The new point is much closer to the minimum but does not reach it, because the loss is not exactly a parabola. The approximation improves as we approach the minimum. In the final phase, each step roughly squares the relative error, so the number of correct digits doubles.
#
# ::: exercise Exercise 1: A Newton step
# Complete the function so that it returns the parameters after one step. Do not invert the matrix. The function `jnp.linalg.solve(H, g)` computes $H^{-1} g$ directly, which is faster and more accurate.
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
quadratic = lambda x: (x[0] - 1) ** 2 + 100 * (x[1] - x[0]) ** 2
check("one step solves a quadratic problem", newton_step(quadratic, jnp.array([5.0, -3.0])), [1.0, 1.0], tol=0.01)

# %% hint
# The solution of the linear system gives $H^{-1}\,\nabla L$. Pay attention to the sign of the step.

# %% [markdown]
# The condition number of this function is about 400, for which gradient descent would need hundreds of steps. A rescaling of the parameters, or any other linear change of variables, has no effect on Newton's method.
#
# ## Example: fitting the epidemic
#
# We fit the SIR model of chapter 11 again, using the Poisson likelihood of chapter 12. The variables are the logarithms of the transmission rate $\beta$, the recovery rate $\gamma$ and the initial number of infected people $I_0$, and from now on `new_cases` takes these logarithms as its argument.
#
# The loss is written in a slightly different form,
#
# $$
# L = \sum_i \left(\mu_i - n_i + n_i \log\frac{n_i}{\mu_i}\right),
# $$
#
# which differs from the previous one only by terms that do not depend on the parameters, and is zero if the model reproduces the data exactly. Each term is approximately equal to $(n_i - \mu_i)^2 / 2\mu_i$, which has the expectation $\tfrac12$ if the model is correct. A good fit to 80 points therefore has a loss of about 40, with a standard deviation of about 6.

# %%
POPULATION, DAYS = 10_000, 80


def new_cases(logs, days=DAYS):
    """Number of new cases on each day, from the SIR model of chapter 11."""
    beta, gamma, I0 = jnp.exp(logs)

    def day(state, _):
        S, I = state
        new = beta * I * S / POPULATION
        return (S - new, I + new - gamma * I), new

    return jax.lax.scan(day, (POPULATION - I0, I0), None, length=days)[1]


truth = jnp.log(jnp.array([0.4, 0.2, 10.0]))                 # beta, gamma, I0
data = jax.random.poisson(jax.random.key(0), new_cases(truth)).astype(float)


def loss(logs):
    mu = new_cases(logs)
    # 1e-9 for days with n = 0
    return jnp.sum(mu - data - data * jnp.log(mu / jnp.maximum(data, 1e-9)))


def run(step, x, steps=8):
    """Print the loss and the parameters before each step."""
    for i in range(steps):
        print(f"step {i}: loss {loss(x):10.2f}   parameters", jnp.exp(x))
        x = step(x)
    return x


near = jnp.log(jnp.array([0.38, 0.19, 12.0]))
_ = run(lambda x: newton_step(loss, x), near, 6)

# %% [markdown]
# From a starting point near the solution, the fit has converged after three steps, without a learning rate. We now start from the first guess of chapter 11, which is further away, and also print the eigenvalues of the Hessian at this point.

# %%
far = jnp.log(jnp.array([0.3, 0.1, 30.0]))
print("curvatures at the start:", jnp.linalg.eigvalsh(jax.hessian(loss)(far)))
_ = run(lambda x: newton_step(loss, x), far, 5)

# %% [markdown]
# This time the method diverges. The first step still reduces the loss, but the next two increase it, and after the fourth it is no longer a finite number. One of the curvatures at the start is negative, so the step moves towards the maximum of the quadratic approximation along the corresponding direction.
#
# ## The Gauss-Newton matrix
#
# For fits to data we can replace the Hessian by a similar matrix without negative eigenvalues. The loss has the form $L(\theta) = \sum_i \ell_i(\mu_i(\theta))$, in which $\ell_i$ is the loss of data point $i$. Let $J_{ij} = \partial\mu_i/\partial\theta_j$ be the Jacobian of the simulation. Differentiating once gives $\partial L/\partial\theta_j = \sum_i \ell_i'\,J_{ij}$, and differentiating this product again gives two terms:
#
# $$
# H_{jk} = \underbrace{\sum_i \ell_i''\,J_{ij}\,J_{ik}}_{\text{curvature of the loss per point}} + \underbrace{\sum_i \ell_i'\,\frac{\partial^2 \mu_i}{\partial\theta_j\,\partial\theta_k}}_{\text{curvature of the simulation}}.
# $$
#
# The first term contains only first derivatives of the simulation. Since $\ell_i'' \ge 0$ for normal and Poisson data, it has no negative eigenvalues. The second term can have either sign, and is responsible for the negative curvature. It is small if the simulation is nearly linear in the parameters, or if the model is close to the data, so that the $\ell_i'$ are small. The **Gauss-Newton** method omits it.
#
# For normal data $\ell_i'' = 1/\sigma_i^2$. For Poisson data,
#
# $$
# \ell_i = \mu_i - n_i\log\mu_i, \qquad \ell_i' = 1 - \frac{n_i}{\mu_i}, \qquad \ell_i'' = \frac{n_i}{\mu_i^2}.
# $$
#
# If the model is correct, the expected value of $n_i$ is $\mu_i$. The expectation of $\ell_i'$ is then zero and that of $\ell_i''$ is $1/\mu_i$. Using these expectations, we obtain in both cases
#
# $$
# H \approx J^\top W J, \qquad W_{ii} = \frac{1}{\mathrm{Var}[n_i]},
# $$
#
# where $W$ is a diagonal matrix. The calculation shows that $J^\top W J$ is the *expected* Hessian at the true parameters. The method with these weights is therefore also called *Fisher scoring* (Martens, 2020), and chapter 14 uses the same matrix to compute uncertainties.
#
# ::: exercise Exercise 2: The Gauss-Newton matrix
# Compute $J^\top W J$ for Poisson data. In the code, `J` has one row per day and one column per parameter, and the array `weight` contains the diagonal of $W$, with one entry per day.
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
# It is not necessary to build the $80 \times 80$ matrix $W$. The expression `weight[:, None] * J` multiplies each row of `J` by its weight, which is the product $W J$.

# %% [markdown]
# The Jacobian is computed with forward mode, `jax.jacfwd`, because the simulation has 3 parameters and 80 results (chapter 2).
#
# ## Backtracking line search
#
# If $J^\top W J$ is positive definite, the loss initially decreases along the Gauss-Newton step, but the step can still be too long. A simple protection is a **backtracking line search**. If the full step does not reduce the loss, we halve it, and repeat this until it does.

# %%
def gauss_newton_step(x):
    step = jnp.linalg.solve(curvature(x), jax.grad(loss)(x))
    size = 1.0
    # "not <=" also catches nan
    while not loss(x - size * step) <= loss(x) and size > 1e-4:
        size = size / 2
    return x - size * step


best = run(gauss_newton_step, far, 8)

# %% [markdown]
# From the starting point at which Newton's method diverged, the fit now converges in four steps. The loss at the minimum is 28, which is rather low but within two standard deviations of the expected value. The next figure compares the convergence with that of Adam.

# %% figure The loss above its minimum for Adam (learning rate 0.03) and Gauss-Newton, both from the same starting point, which is counted as evaluation 1. Differences below $10^{-3}$ are affected by rounding and are drawn as $10^{-3}$.
def adam(x, rate, steps):
    """Adam from chapter 11. Returns the loss before each step."""
    def step(state, i):
        x, m, v = state
        value, g = jax.value_and_grad(loss)(x)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g ** 2
        m_hat, v_hat = m / (1 - 0.9 ** (i + 1)), v / (1 - 0.999 ** (i + 1))
        return (x - rate * m_hat / (jnp.sqrt(v_hat) + 1e-8), m, v), value

    return jax.lax.scan(step, (x, 0 * x, 0 * x), jnp.arange(steps))[1]


lowest = float(loss(best))
path, x = [], far
for _ in range(9):
    path.append(float(loss(x)))
    x = gauss_newton_step(x)
fig, ax = plt.subplots()
ax.loglog(np.arange(1, 1001), np.maximum(adam(far, 0.03, 1000) - lowest, 1e-3), color=GREY, label="Adam")
ax.loglog(np.arange(1, 10), np.maximum(np.array(path) - lowest, 1e-3), "o-", color=BLUE, label="Gauss-Newton")
ax.set(xlabel="evaluation of the gradient", ylabel="loss above the minimum")
ax.legend()
plt.show()

# %% [markdown]
# Gauss-Newton reaches the level of the rounding error after three steps, Adam after almost 300. A single step of Gauss-Newton is more expensive, since it needs the derivatives with respect to all three parameters and additional runs for the line search, but for a small number of parameters this is far outweighed by the smaller number of steps.
#
# ## Large numbers of parameters
#
# For a million parameters the Hessian has $10^{12}$ entries and cannot be stored. The Newton step can nevertheless be computed, because iterative methods for linear systems need only products of the matrix with vectors. Such a *Hessian-vector product* is the directional derivative of the gradient, as described above.
#
# ::: exercise Exercise 3: The Hessian-vector product
# Compute $H u$ for the loss function `loss` at the point `x` without building $H$. The function `jax.jvp(f, (x,), (u,))` returns a pair: the value of `f` at `x`, and its directional derivative along `u`. Choose `f`.
# :::

# %% exercise
def hessian_vector(loss, x, u):
    # GAP
    #~ return jax.jvp(..., (x,), (u,))[1]
    # SOLUTION
    return jax.jvp(jax.grad(loss), (x,), (u,))[1]
    # END

# %% check
u = jnp.array([1.0, -2.0])
check("same result as with the matrix", hessian_vector(quadratic, jnp.zeros(2), u), jax.hessian(quadratic)(jnp.zeros(2)) @ u)

# %% hint
# The Hessian is the Jacobian of the gradient, so `f` must be the function that returns the gradient.

# %% [markdown]
# The *conjugate gradient* method, `jax.scipy.sparse.linalg.cg`, uses such a function to solve $H\,\Delta\theta = -\nabla L$ iteratively. It requires a positive definite matrix. Away from the minimum we should therefore use the Gauss-Newton matrix, whose product $J^\top(W(J u))$ takes one forward and one reverse pass through the simulation.
#
# ## Choosing a method
#
# For a fit to data with up to a few hundred parameters, Gauss-Newton with a line search is a good first choice. With many more parameters, and a loss and gradient without statistical noise, L-BFGS (below) or Gauss-Newton with conjugate gradients are suitable. For noisy gradients, and for neural networks, Adam is usually more robust.
#
# Second-order methods are sensitive to noise because an error in the matrix is amplified by the inversion, above all in the directions with a small curvature, and can lead to very long steps in a wrong direction.
#
# ## Further topics

# %% deeper The Levenberg-Marquardt method
# If the data hardly constrain some direction, the corresponding eigenvalue of $J^\top W J$ is close to zero and the Gauss-Newton step becomes very long. The Levenberg-Marquardt method (Marquardt, 1963) solves
#
# $$
# \big(J^\top W J + \lambda D\big)\,\Delta\theta = -\nabla L,
# $$
#
# where $D$ is the diagonal part of $J^\top W J$. For $\lambda = 0$ this is the Gauss-Newton step, and for large $\lambda$ it becomes a short step along the scaled gradient. The method decreases $\lambda$ after a step that reduces the loss, and increases it otherwise. The library *Optimistix* contains an implementation.

# %% deeper L-BFGS
# The L-BFGS method (Liu and Nocedal, 1989) does not compute second derivatives. It constructs an approximation to $H^{-1}\,\nabla L$ from the changes of the parameters and of the gradient over the last few steps. The memory and the cost per step are proportional to the number of parameters, so it can be used with millions of them. Because it relies on differences between gradients, it requires gradients without statistical noise. It is available in *Optax* and *Optimistix*.

# %% deeper Second derivatives of random or relaxed simulations
# The methods of Part 2 provide a correct or useful *first* derivative. This does not guarantee a correct second derivative.
#
# The straight-through estimator of chapter 7 assigns to a hard decision the derivatives of its relaxed version. The second derivative of a steep sigmoid is large and changes sign at the threshold, so the resulting curvature has little to do with that of the expected loss. For implicit differentiation (chapter 10), the custom backward rule must itself be differentiable.
#
# For the score function method, the result depends on the implementation. With the weight $e^{\log p - \text{stop}(\log p)}$ of chapter 6, derivatives of all orders are unbiased. Foerster et al. (2018) introduced it for this purpose. The common alternative, which differentiates `stop_gradient(f) * log_p`, gives the correct first derivative but a wrong second derivative.
#
# A second derivative should therefore be tested separately, for example against a finite difference of the gradient. Gauss-Newton is less demanding, since it needs only first derivatives of the predicted values.

# %% [markdown]
# ## References
#
# - J. Nocedal, S. J. Wright (2006). *Numerical Optimization*, 2nd ed. Springer. [doi:10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5). Newton, Gauss-Newton and quasi-Newton methods, and line searches.
# - J. Martens (2020). *New Insights and Perspectives on the Natural Gradient Method*. JMLR 21(146), 1–76. [jmlr.org](https://www.jmlr.org/papers/v21/17-678.html). The relation between the Gauss-Newton and Fisher matrices.
# - D. W. Marquardt (1963). *An Algorithm for Least-Squares Estimation of Nonlinear Parameters*. J. SIAM 11(2), 431–441. [doi:10.1137/0111030](https://doi.org/10.1137/0111030)
# - D. C. Liu, J. Nocedal (1989). *On the Limited Memory BFGS Method for Large Scale Optimization*. Math. Program. 45, 503–528. [doi:10.1007/BF01589116](https://doi.org/10.1007/BF01589116)
# - J. Foerster et al. (2018). *DiCE: The Infinitely Differentiable Monte Carlo Estimator*. ICML. [PMLR 80](https://proceedings.mlr.press/v80/foerster18a.html). Score function estimates of higher derivatives.
