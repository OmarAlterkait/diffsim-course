# title: Automatic differentiation
# number: 2
# summary: How a program is differentiated, what it costs, and which derivatives it misses
# time: 65 minutes
# needs: chapter 1
# hardware: CPU
# part: Foundations

# %% [markdown]
# In chapter 1, a single call of `jax.grad` gave us the gradient of a simulation with 200 time steps. The method behind it is called **automatic differentiation**, or *autodiff*. It is built into JAX and you will never have to write it yourself, but two questions about it come up whenever a simulation is differentiated: how much the derivative costs, and whether it is the derivative we want.
#
# We first describe how automatic differentiation works in general and apply it in JAX to a falling ball. We then return to the classes of functions from chapter 1 and see for which of them the method gives the desired derivative. The chapter ends with a formula for the derivative of an average, which shows what is missing in the other cases. Part 2 of the course is built on this formula.

# %% setup

# %% [markdown]
# ## Ways to compute a derivative
#
# There are several ways to obtain the derivative of a program. We can derive it by hand, or with a computer algebra system, but the resulting expressions become unmanageable for a long program. We can use a **finite difference**, that is, run the program twice with slightly different parameters and divide the difference of the results by that of the parameters. This is easy, but it is only an approximation, and it needs at least one additional run for each parameter.
#
# Automatic differentiation applies the chain rule to every elementary operation of the program and combines the results. No approximation is involved, so the derivative is exact up to round-off. It does not construct a formula for the whole program either. It adds operations that compute the derivative from the intermediate results.
#
# The result is the exact derivative of the program, including its discretisation. A simulation with a finite time step approximates a physical model, and the derivative of the simulation approximates that of the model with a similar kind of error.
#
# ## The chain rule for a program
#
# While it runs, a program carries out a sequence of elementary operations, such as additions, multiplications and sines. It evaluates a composition
#
# $$
# y = f_K(\dots f_2(f_1(x))),
# $$
#
# where $x$ contains the inputs that we want to differentiate with respect to. Each operation $f_k$ takes some numbers and returns some numbers, and its partial derivatives form a Jacobian $J_k$. According to the chain rule, the Jacobian of the program is the product
#
# $$
# J = J_K \cdots J_2\,J_1.
# $$
#
# An implementation of automatic differentiation therefore needs two ingredients. The first is a table with the derivative of every elementary operation. This table is short and its entries are elementary: a product $c = ab$ has the partial derivatives $b$ and $a$, and $c = \sin a$ has the derivative $\cos a$. The second ingredient is an order in which to multiply the matrices. The product is the same for every order, but the cost is not.
#
# ## Forward and reverse mode
#
# The matrices $J_k$ can be very large, and they are never formed explicitly. Instead we multiply a vector by one matrix after another, and we can begin at either end of the product.
#
# **Forward mode** begins at the input. We choose a small change $\dot x$ of the input, called a **tangent**, and compute how each operation passes it on:
#
# $$
# \dot y = J_K \cdots \big(J_2\,(J_1\,\dot x)\big) = J\,\dot x.
# $$
#
# If $\dot x$ is 1 for one input and 0 for all others, the result $\dot y$ is the corresponding column of $J$. It contains the derivatives of all results with respect to this one input.
#
# **Reverse mode** begins at the output. We assign a weight $\bar y$ to each result and compute how strongly each earlier quantity influences the weighted sum of the results:
#
# $$
# \bar x^\top = \big((\bar y^\top J_K) \cdots J_2\big)\,J_1 = \bar y^\top J.
# $$
#
# A quantity with a bar is called a **cotangent** or **adjoint**. If $\bar y$ is 1 for one result and 0 for all others, $\bar x$ is the corresponding row of $J$, with the derivatives of this one result with respect to all inputs. The two modes compare as follows.
#
# | | Forward mode | Reverse mode |
# |---|---|---|
# | **One pass gives** | one column of $J$: all results, one parameter | one row of $J$: one result, all parameters |
# | **Operations, compared with one run** | up to about 2.5 times | up to about 4 times |
# | **Additional memory** | about as much as the run itself | grows with the length of the program |
# | **Suited to** | few parameters, many results | many parameters, few results |
#
# The costs include the run itself and follow from counting operations. Each elementary operation requires only a few additional ones, for example two multiplications and an addition for the tangent of a product. Griewank and Walther (2008) derive the bounds in the table. They count arithmetic only, and the memory traffic of reverse mode can make it slower in practice.
#
# A loss is a single number, so its Jacobian has one row, and a single reverse pass gives the whole gradient. The cost is the same for ten parameters and for ten million.
#
# The disadvantage of reverse mode is its memory requirement. The derivative of an operation depends on the values of its inputs, as in the product $ab$ above. The reverse pass needs these values in the opposite order to that in which they were computed, so they have to be stored during the run. The stored values are called **residuals**, and chapter 17 shows how to reduce their number.
#
# ## A small example by hand
#
# We carry out both modes once for the function $y = x_1 x_2 + \sin x_1$ at $x_1 = 2$ and $x_2 = 3$. Figure 2.1 shows its three operations as a graph, in which every arrow carries a partial derivative, together with the numbers that each mode computes.

# %% figure Both modes on the graph of $y = x_1 x_2 + \sin x_1$ at $x_1 = 2$ and $x_2 = 3$. The label of each arrow is the partial derivative of the operation at its head with respect to the input at its tail. Left: forward mode with $\dot x_1 = 1$ and $\dot x_2 = 0$ carries tangents from the inputs to the output. Right: reverse mode carries adjoints from the output to the inputs.
places = {"x₁": (0, 1), "x₂": (0, 0), "a = x₁·x₂": (1.15, 0.15), "b = sin x₁": (1.15, 1), "y = a + b": (2.3, 0.6)}
arrows = [("x₁", "a = x₁·x₂", "3"), ("x₂", "a = x₁·x₂", "2"), ("x₁", "b = sin x₁", "−0.416"),
          ("a = x₁·x₂", "y = a + b", "1"), ("b = sin x₁", "y = a + b", "1")]
modes = {"forward mode: one input, all operations": (BLUE, "-|>", ("ẋ₁ = 1", "ẋ₂ = 0", "ȧ = 3", "ḃ = −0.416", "ẏ = 2.584")),
         "reverse mode: one output, all inputs": (ORANGE, "<|-", ("x̄₁ = 2.584", "x̄₂ = 2", "ā = 1", "b̄ = 1", "ȳ = 1"))}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, (title, (color, style, carried)) in zip(axes, modes.items()):
    for start, end, slope in arrows:
        (x0, y0), (x1, y1) = places[start], places[end]
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=style, color=color, lw=1.4, shrinkA=16, shrinkB=28 if x1 > 2 else 31))
        ax.text(0.55 * x0 + 0.45 * x1, 0.55 * y0 + 0.45 * y1, slope, color=INK, fontsize=9, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1.5))
    for (name, (x, y)), value in zip(places.items(), carried):
        ax.text(x, y, name, ha="center", va="center", color=INK, fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="#eef2f7", ec="none"))
        ax.text(x, y + (0.18 if y > 0.5 else -0.18), value, ha="center", va="center", color=color, fontsize=10, fontweight="bold")
    ax.set(xlim=(-0.35, 2.65), ylim=(-0.25, 1.25), title=title)
    ax.axis("off")
plt.show()

# %% [markdown]
# On the graph, the product of matrices becomes a simple rule: multiply the derivatives along each path from the input to the output, and add the contributions of all paths. Two paths lead from $x_1$ to $y$, and together they give $3 \times 1 + (-0.416) \times 1 = 2.584$.
#
# Forward mode follows the arrows. For the derivative with respect to $x_1$ we set $\dot x_1 = 1$ and $\dot x_2 = 0$, and compute the tangent of each operation together with its value:
#
# $$
# \begin{aligned}
# a &= x_1 x_2 = 6, & \dot a &= x_2\,\dot x_1 + x_1\,\dot x_2 = 3, \\
# b &= \sin x_1 = 0.909, & \dot b &= \cos(x_1)\,\dot x_1 = -0.416, \\
# y &= a + b = 6.909, & \dot y &= \dot a + \dot b = 2.584.
# \end{aligned}
# $$
#
# The derivative with respect to $x_2$ would require a second pass with $\dot x_1 = 0$ and $\dot x_2 = 1$.
#
# Reverse mode first computes the values $a$, $b$ and $y$, and then follows the arrows backwards, starting with $\bar y = 1$. Each operation adds a contribution to the adjoints of its inputs:
#
# $$
# \begin{aligned}
# y &= a + b: & \bar a &= \bar y = 1, \qquad \bar b = \bar y = 1, \\
# b &= \sin x_1: & \bar x_1 &= \cos(x_1)\,\bar b = -0.416, \\
# a &= x_1 x_2: & \bar x_1 &\leftarrow \bar x_1 + x_2\,\bar a = 2.584, \qquad \bar x_2 = x_1\,\bar a = 2.
# \end{aligned}
# $$
#
# This one pass has given the derivatives with respect to both inputs.
#
# ## Simulations in time
#
# In a simulation, the operations can be grouped into time steps $x_{t+1} = \text{step}(x_t, \theta)$ with $t = 0, \dots, T-1$. The parameter $\theta$ enters in every step, and its contributions add up. Forward mode carries the tangent of the state along with the state itself:
#
# $$
# \dot x_{t+1} = \frac{\partial\,\text{step}}{\partial x}\,\dot x_t + \frac{\partial\,\text{step}}{\partial \theta}\,\dot\theta.
# $$
#
# Reverse mode runs the simulation once and stores the states. It then goes back in time from $t = T-1$ to $0$ and accumulates the gradient:
#
# $$
# \bar x_t = \left(\frac{\partial\,\text{step}}{\partial x}\right)^{\!\top} \bar x_{t+1}, \qquad
# \bar\theta \leftarrow \bar\theta + \left(\frac{\partial\,\text{step}}{\partial \theta}\right)^{\!\top} \bar x_{t+1}.
# $$
#
# All derivatives are evaluated at the stored states. If the loss depends on the final state only, the backward run starts from $\bar x_T = \partial L/\partial x_T$ and $\bar\theta = 0$. If it also depends on intermediate states, each of them adds its own term $\partial L/\partial x_t$ to $\bar x_t$, and a direct dependence on $\theta$ adds $\partial L/\partial\theta$ to $\bar\theta$.
#
# In physics and engineering this procedure is known as the *discrete adjoint method*. The *continuous* adjoint method differs from it: it first derives a differential equation for the adjoint, and then discretises that equation. The two agree only up to the discretisation error (chapter 10).
#
# ## Example: the speed of a falling ball
#
# A ball falls vertically through air. Its speed $v$ increases because of the gravitational acceleration $g$ and is limited by a drag that is proportional to $v^2$, with a coefficient $k$ in units of 1/m:
#
# $$
# \frac{dv}{dt} = g - k v^2, \qquad v_{t+1} = v_t + \Delta t\,(g - k v_t^2).
# $$
#
# The second equation is the time step of the simulation. We take the speed after each of 20 steps of 0.1 s as the results, and the drag coefficient, the gravitational acceleration and the initial speed as the parameters. The function `jax.lax.scan` performs the time loop and is explained in chapter 3. Here only the input, three parameters, and the output, 20 speeds, matter.

# %%
def speeds(parameters):
    """Speed (m/s) after each of 20 time steps of 0.1 s."""
    drag, gravity, start = parameters

    def step(v, _):
        v = v + 0.1 * (gravity - drag * v ** 2)
        return v, v

    return jax.lax.scan(step, start, None, length=20)[1]


parameters = jnp.array([0.1, 9.8, 0.0])
print(speeds(parameters))

# %% [markdown]
# The ball approaches its terminal speed $\sqrt{g/k} = 9.9$ m/s, at which drag and gravity balance.
#
# The Jacobian of this simulation has 20 rows and 3 columns. In JAX, a forward pass is computed by `jax.jvp` and a reverse pass by `jax.vjp`. These are the *Jacobian-vector product* $J\,\dot x$ and the *vector-Jacobian product* $\bar y^\top J$.
#
# ::: exercise Exercise 1: The derivative with respect to the drag
# The function below should return the derivative of all 20 speeds with respect to the drag coefficient, which is one column of $J$. Choose the tangent $\dot x$ of the parameters, called `tangent` in the code, that selects this column.
# :::

# %% exercise
def change_with_drag(parameters):
    # GAP
    #~ tangent = ...
    # SOLUTION
    tangent = jnp.array([1.0, 0.0, 0.0])
    # END
    values, changes = jax.jvp(speeds, (parameters,), (tangent,))
    return changes

# %% check
h = jnp.array([1e-2, 0.0, 0.0])
check("agrees with a finite difference", change_with_drag(parameters),
      (speeds(parameters + h) - speeds(parameters - h)) / 0.02, tol=0.03)

# %% hint
# The tangent has one entry per parameter, in the order drag, gravity, initial speed. Only the drag coefficient changes.

# %% [markdown]
# ::: exercise Exercise 2: The gradient of the final speed
# The function below should return the derivatives of the last speed with respect to all three parameters, which form one row of $J$. Choose the cotangent $\bar y$ of the 20 results, called `cotangent` in the code, that selects this row.
# :::

# %% exercise
def gradient_of_last_speed(parameters):
    values, backward = jax.vjp(speeds, parameters)
    # GAP
    #~ cotangent = ...
    # SOLUTION
    cotangent = jnp.zeros(20).at[-1].set(1.0)
    # END
    return backward(cotangent)[0]

# %% check
check("agrees with jax.grad", gradient_of_last_speed(parameters), jax.grad(lambda p: speeds(p)[-1])(parameters))

# %% hint
# The cotangent has one entry per result, and only the last result counts. JAX arrays cannot be modified in place, but `x.at[i].set(value)` returns a copy of `x` in which entry `i` has been replaced.

# %% [markdown]
# In practice you will rarely call `jvp` and `vjp` directly, because JAX provides functions that combine them. For a function that returns a single number, `jax.grad` computes the gradient with one reverse pass. The full Jacobian is computed by `jax.jacfwd` with one forward pass per parameter, or by `jax.jacrev` with one reverse pass per result.
#
# With 3 parameters and 20 results, `jacfwd` is the better choice. The Jacobian shows which parameter matters at which time. To compare parameters with different units, Figure 2.2 multiplies each column by a typical change of the parameter: 100% of the drag coefficient, 100% of the gravitational acceleration, and 1 m/s of the initial speed.

# %% figure Sensitivity of the speed of the falling ball to its three parameters. Each curve is a column of the Jacobian, multiplied by the change of the parameter given in the legend.
J = jax.jacfwd(speeds)(parameters)
times = 0.1 * jnp.arange(1, 21)
fig, ax = plt.subplots()
for column, color, name in zip((J * jnp.array([0.1, 9.8, 1.0])).T, (BLUE, ORANGE, AQUA), ("drag + 100%", "gravity + 100%", "initial speed + 1 m/s")):
    ax.plot(times, column, color=color, label=name)
ax.axhline(0, color=GREY, lw=1)
ax.set(xlabel="time (s)", ylabel="change of the speed (m/s)")
ax.legend()
plt.show()

# %% [markdown]
# At first the speed depends only on gravity and on the initial speed, because the drag is negligible while the ball is slow. The influence of the initial speed then decays. As the ball approaches its terminal speed $\sqrt{g/k}$, a relative change of $g$ and the same relative change of $k$ have effects of equal size and opposite sign. After 2 seconds the two curves, at 5.5 and −4.2 m/s, are approaching this limit.

# %% answer Which mode suits a simulation with 5 parameters that returns an image?
# Forward mode, since it needs only 5 passes. Each pass gives the change of the whole image with one parameter, whereas reverse mode would need one pass per pixel. If the image is compared with data and only the resulting loss is differentiated, there is a single result, and one reverse pass gives the gradient.

# %% [markdown]
# ## Results for the classes of functions
#
# Automatic differentiation applies the chain rule to the operations that were actually executed. For a loop this is a longer composition, and for an `if` it is the branch that was taken. The result is the exact derivative of the run that took place, with its random numbers and its decisions held fixed. We now examine whether this is the derivative that we want.
#
# The next cell contains one small function of a parameter $x$ for each class of chapter 1, together with the desired derivative at $x = 0.4$. For random functions we want the derivative of the **expectation** $\mathbb{E}[\cdot]$, also called the expected value, which is the average over all possible random numbers. The program replaces it by the average over 100,000 samples. For the integer we want the overall trend of the staircase. Try to predict which of the results will be correct before you run the cell.

# %%
key1, key2 = jax.random.split(jax.random.key(0))
uniform = jax.random.uniform(key1, (100_000,))
normal = jax.random.normal(key2, (100_000,))
normal_density = jax.scipy.stats.norm.pdf


def square_root(x):
    """Solve y * y = x for y by iteration."""
    y = 1.0
    for _ in range(10):
        y = 0.5 * (y + x / y)
    return y


def chaotic(x):
    y = 0.5
    for _ in range(60):
        y = (3.5 + x) * y * (1 - y)
    return y


classes = {                     # function, and the desired derivative at x = 0.4
    "smooth":                       (lambda x: jnp.sin(x), jnp.cos(0.4)),
    "kink":                         (lambda x: jnp.maximum(x, 0.0), 1.0),
    "integer, overall trend":       (lambda x: jnp.round(10 * x), 10.0),
    "expectation, smooth function": (lambda x: jnp.mean((x * normal) ** 2), 0.8),
    "expectation, threshold":       (lambda x: jnp.mean(jnp.where(normal < x, 1.0, 0.0)), normal_density(0.4)),
    "expectation, random choice":   (lambda x: jnp.mean(jnp.where(uniform < x, 3.0, 1.0)), 2.0),
    "integral, moving boundary":    (lambda x: jnp.mean(jnp.where(uniform < x, uniform, 0.0)), 0.4),
    "implicit, by iteration":       (square_root, 0.5 / 0.4 ** 0.5),
}
print(f"{'':30} autodiff  desired")
for name, (f, desired) in classes.items():
    print(f"{name:30} {jax.grad(f)(0.4):8.3f} {desired:8.3f}")
print(f"{'chaotic':30} {jax.grad(chaotic)(0.4):8.0e}")

# %% [markdown]
# The results fall into three groups. For the smooth function, the kink, the expectation of a smooth function and the converged iteration, automatic differentiation gives the desired derivative. The small deviation in the fourth row, 0.796 in place of 0.8, is the statistical error of the finite sample.
#
# In the second group the result is exactly zero, and there is no error message. This happens for the integer, the threshold, the random choice and the moving boundary, because in each of them the parameter acts only through a comparison or a rounding operation, whose derivative is zero wherever it exists.
#
# The chaotic function forms the third group. Its derivative is of the order of $10^{14}$, because a small perturbation grows in every iteration. The linear approximation then holds only for changes of $x$ far below the resolution of the numbers in the computer, and the derivative is of no practical use.
#
# ## The derivative of an expectation
#
# The zeros in the second group have a common explanation. Many results of simulations are an expectation or, more generally, an integral over a region $\Omega$,
#
# $$
# A(\theta) = \mathbb{E}\big[f_\theta(x)\big] = \int_{\Omega(\theta)} p_\theta(x)\,f_\theta(x)\,dx.
# $$
#
# Here $x$ stands for everything random in a run, and $f_\theta(x)$ is the result of the run. The symbol $p_\theta$ denotes a probability if $x$ is discrete, in which case the integral becomes a sum, and a probability density if $x$ is continuous. The parameter can appear in three places: in the result, in the probabilities, and in the region of integration.
#
# We first take a single variable $x$ between the limits $a(\theta)$ and $b(\theta)$. When $\theta$ increases by a small amount $\Delta\theta$, two things happen to the area under the curve $p_\theta f_\theta$. The curve itself changes at every point, which contributes $\Delta\theta \int \partial(p f)/\partial\theta\,dx$. In addition, the upper limit moves by $b'(\theta)\,\Delta\theta$, which adds a narrow strip of this width and of height $p f$, evaluated at $b$. The lower limit removes a strip in the same way. Dividing by $\Delta\theta$ gives the *Leibniz rule*,
#
# $$
# \frac{dA}{d\theta} = \int_a^b \frac{\partial (p_\theta f_\theta)}{\partial\theta}\,dx
# + p_\theta f_\theta\Big|_{x=b} b'(\theta) - p_\theta f_\theta\Big|_{x=a} a'(\theta).
# $$
#
# In several dimensions the end points become the boundary $\partial\Omega$ of the region, and the strips become a thin layer along it. The thickness of this layer is $v_n\,\Delta\theta$, where the **normal velocity** $v_n$ is the distance by which the boundary moves outwards per unit change of $\theta$. In one dimension, $v_n = b'$ at the upper limit and $v_n = -a'$ at the lower one, in agreement with the formula above. Chapter 9 treats this case in detail.
#
# With the product rule for $\partial(pf)/\partial\theta$, the derivative has three terms:
#
# $$
# \frac{dA}{d\theta} =
# \underbrace{\int_\Omega p_\theta\,\frac{\partial f_\theta}{\partial \theta}\,dx}_{\text{ordinary term}}
# + \underbrace{\int_\Omega \frac{\partial p_\theta}{\partial \theta}\,f_\theta\,dx}_{\text{probability term}}
# + \underbrace{\int_{\partial\Omega} p_\theta\,f_\theta\,v_n\,dS}_{\text{boundary term}}.
# $$
#
# This is the *Reynolds transport theorem* applied to the product $p_\theta f_\theta$. The formula requires that $p_\theta$ and $f_\theta$ are smooth in $\theta$ inside the region.
#
# A jump of $f_\theta$ inside the region acts like a boundary. In the threshold example, $f$ falls from 1 to 0 at the point $x = \theta$. When $\theta$ increases, this point moves to the right with velocity 1 and leaves the value 1 behind it. The derivative is the height of the jump times the probability density at that point, here the normal density at 0.4, which is the desired value 0.368 in the output above. In general, a jump contributes the integral of $p_\theta\,[f_\theta]\,v_n$ over the surface on which it occurs. Here $v_n$ is the velocity of this surface along its normal, and $[f_\theta]$ is the value of $f_\theta$ behind the moving surface minus the value ahead of it.
#
# ## The terms that are missing
#
# A program estimates $A$ by drawing samples $x_1, \dots, x_N$ from $p_\theta$ and averaging $f_\theta(x_i)$. When we differentiate this average with the samples held fixed, we obtain
#
# $$
# \frac{1}{N}\sum_{i=1}^{N} \frac{\partial f_\theta(x_i)}{\partial\theta},
# $$
#
# which is an estimate of the ordinary term alone. A sample does not record how its probability would have changed, and with probability one no sample lies exactly on the boundary or on a jump. The other two terms are therefore missing. If both of them happen to be zero, the gradient is correct. If the ordinary term is zero, the gradient vanishes, as in the table. The most dangerous case is the one in between, in which the ordinary term is different from zero and the program returns a plausible but incomplete gradient. Figure 2.3 shows the three terms.

# %% figure The three places in which a parameter can appear, before (grey) and after (blue) a small increase of it. The orange areas are the changes that the three terms describe. The dots are samples that a program has drawn. They stay where they are, so automatic differentiation finds only the change of the result.
from jax.scipy.stats import norm

x = np.linspace(-2.6, 2.6, 400)
samples = norm.ppf((np.arange(7) + 0.5) / 7)
result = lambda x, shift=0: 0.45 + 0.12 * x + shift
panels = {"ordinary term": ("result $f$", result(x), result(x, 0.13)),
          "probability term": ("density $p$", norm.pdf(x), norm.pdf(x, 0.45)),
          "boundary term": ("$p\\,f$ in the region", norm.pdf(x) * (x < 0.8), norm.pdf(x) * (x < 1.15))}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True)
for ax, (title, (label, before, after)) in zip(axes, panels.items()):
    ax.fill_between(x, before, after, color=ORANGE, alpha=0.6, lw=0)
    ax.plot(x, before, color=GREY, lw=1.4)
    ax.plot(x, after, color=BLUE)
    ax.set(title=title, xlabel="$x$", ylabel=label, xticks=[], yticks=[], ylim=(-0.1, None))
    ax.grid(False)
for sample in samples:
    axes[0].annotate("", (sample, result(sample, 0.15)), (sample, result(sample)), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2, shrinkA=2, shrinkB=0))
axes[0].plot(samples, result(samples), "o", color=INK, ms=4)
for ax in axes[1:]:
    ax.plot(samples, 0 * samples - 0.04, "o", color=INK, ms=4)
for ax, seen in zip(axes, ("found by autodiff", "missed by autodiff", "missed by autodiff")):
    ax.text(0.5, -0.24, seen, transform=ax.transAxes, ha="center", color=INK, fontsize=9)
plt.show()

# %% [markdown]
# How a parameter is assigned to the three terms depends partly on how the simulation is written. In the random choice above, we may regard the uniform number as the random variable $x$, and the parameter then moves a boundary at which $f$ jumps. We may equally regard the outcome of the choice as $x$, and the parameter then changes its probability. Both descriptions give the same derivative, $3 - 1 = 2$.
#
# Part 2 makes use of this freedom. Chapter 5 rewrites the random draw so that the probability term becomes an ordinary one, whereas chapter 6 estimates the probability term directly. Chapter 7 replaces jumps by smooth functions. Chapter 8 computes some of the averages exactly, so that no samples are needed for them. Chapter 9 calculates the boundary term, or removes it by a change of variables.
#
# ## Further topics

# %% deeper The derivative at a kink
# At the kink itself the slopes on the two sides differ, and automatic differentiation has to return some value. For example, `jax.grad(lambda x: jnp.maximum(x, 0.0))(0.0)` gives 0.5, the mean of the two slopes. This rarely matters, because a simulation almost never arrives exactly at such a point, unless a value is set to it on purpose, such as an initial value of zero.

# %% deeper How JAX implements the two modes
# JAX uses a single set of derivative rules for both modes. A call of `jax.grad(f)` proceeds in three stages (Radul et al., 2023).
#
# 1. **Tracing.** JAX runs the Python function with placeholders in place of numbers and records the elementary operations in a list called a *jaxpr*.
# 2. **Linearisation.** Each operation is supplemented by the rule for its tangent, as in forward mode. The tangents depend linearly on $\dot x$, and this linear part is separated from the computation of the values.
# 3. **Transposition.** The linear part is the map $\dot x \mapsto J\,\dot x$. JAX transposes it operation by operation, which gives the map $\bar y \mapsto J^\top \bar y$ of reverse mode.
#
# Every elementary operation needs a rule for its tangent, and only the linear ones also need a rule for their transpose. The result is again a program, which can be compiled or differentiated once more. The following code prints the recorded operations of the gradient that we calculated by hand:
#
# ```python
# f = lambda x1, x2: x1 * x2 + jnp.sin(x1)
# print(jax.make_jaxpr(jax.grad(f, argnums=(0, 1)))(2.0, 3.0))
# ```
#
# The list contains the steps of our calculation, including the sum of the two contributions to $\bar x_1$ in the operation `add_any`.

# %% deeper Measuring the cost of the two modes
# For a function with 1,000 parameters and one result, forward mode needs 1,000 passes and reverse mode one. The following code measures both:
#
# ```python
# f = lambda x: jnp.sum(jnp.sin(x) * jnp.cumsum(x) / 1000)
# x = jnp.linspace(0, 1, 1000)
# for derivative in (jax.jit(jax.jacfwd(f)), jax.jit(jax.grad(f))):
#     derivative(x).block_until_ready()          # the first call compiles
#     %timeit derivative(x).block_until_ready()
# ```
#
# On two CPU cores we measured about 10 ms for forward mode and 0.06 ms for reverse mode. The ratio is less than 1,000 because JAX evaluates the forward passes together.

# %% deeper Custom derivative rules
# It is possible to supply the derivative of a function yourself. This is useful if you know a better formula than the one JAX derives, or if the function calls a program outside JAX. For forward mode, the rule receives the values of the inputs (`primals`) and their tangents, and returns the value and the tangent of the result:
#
# ```python
# @jax.custom_jvp
# def f(x):
#     return ...
#
# @f.defjvp
# def f_rule(primals, tangents):
#     (x,), (dx,) = primals, tangents
#     return f(x), derivative_of_f(x) * dx
# ```
#
# Because the returned tangent is linear in `dx`, JAX can transpose this rule and use it in reverse mode as well. The function `jax.custom_vjp` defines a rule for reverse mode directly, and is used in chapter 10.

# %% deeper Second derivatives
# The derivative of a function is again a function that JAX can differentiate. For example, `jax.grad(jax.grad(jnp.sin))(0.1)` gives the second derivative $-\sin(0.1)$. Chapter 13 uses second derivatives to accelerate a fit.

# %% [markdown]
# ## References
#
# - A. Griewank and A. Walther (2008). *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, 2nd ed. SIAM. [doi:10.1137/1.9780898717761](https://doi.org/10.1137/1.9780898717761). The standard textbook, including the bounds on the cost.
# - A. G. Baydin, B. A. Pearlmutter, A. A. Radul and J. M. Siskind (2018). *Automatic Differentiation in Machine Learning: a Survey*. Journal of Machine Learning Research 18(153), 1–43. [jmlr.org](https://www.jmlr.org/papers/v18/17-468.html). An accessible introduction with a history of the subject.
# - A. Radul, A. Paszke, R. Frostig, M. J. Johnson and D. Maclaurin (2023). *You Only Linearize Once: Tangents Transpose to Gradients*. Proceedings of the ACM on Programming Languages 7(POPL), 1246–1274. [doi:10.1145/3571236](https://doi.org/10.1145/3571236). The construction used in JAX.
# - H. Flanders (1973). *Differentiation Under the Integral Sign*. The American Mathematical Monthly 80(6), 615–627. [doi:10.2307/2319163](https://doi.org/10.2307/2319163). The Leibniz rule and its generalisation to several dimensions.
# - JAX documentation. [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html). Practical examples of `jvp`, `vjp` and related functions.
