# title: Automatic differentiation
# number: 2
# summary: How a program is differentiated, and which functions it works for
# time: 60 minutes
# needs: chapter 1
# hardware: CPU
# part: Foundations

# %% [markdown]
# How can a computer find the derivative of a whole program? The method is called **automatic differentiation**, or *autodiff*. JAX does it for you, so you never have to write it yourself. But you should know what it does: it explains what a gradient costs, and when it is wrong.
#
# This chapter has three parts: how autodiff works in general, how to use it in JAX, and what it does with each class of function from chapter 1.

# %% setup

# %% [markdown]
# ## Ways to get a derivative
#
# There are four, and it helps to keep them apart:
#
# | Way | How | Problem |
# |---|---|---|
# | **By hand** | derive a formula on paper | impossible for a long program |
# | **Symbolic** | let a computer algebra system do that | the formulas become enormous |
# | **Finite differences** | run the program twice, with a small change | not exact, and one more run for each parameter |
# | **Automatic** | apply the chain rule to each step of the program | needs access to the code |
#
# Automatic differentiation is **not** an approximation. It gives the exact derivative of the program, up to rounding. And it never writes down a formula for the whole: it only works with **numbers**, one step at a time.
#
# ## The idea: a chain of simple functions
#
# In the end, every program is a chain of simple operations, such as add, multiply and sine:
#
# $$
# y = f_K(\dots f_2(f_1(x))).
# $$
#
# Each operation $f_k$ takes some numbers and returns some numbers. Its **local slopes** form a small matrix, the Jacobian $J_k$. The chain rule says that the Jacobian of the whole program is the product:
#
# $$
# J = J_K \cdots J_2\,J_1.
# $$
#
# So autodiff needs only two things:
#
# 1. **A rule for each simple operation.** There are not many, and each is in every textbook:
#
# | Operation | Local slopes |
# |---|---|
# | $c = a + b$ | 1 for $a$, 1 for $b$ |
# | $c = a \times b$ | $b$ for $a$, $a$ for $b$ |
# | $c = \sin a$ | $\cos a$ |
# | $c = e^a$ | $e^a$ |
# | $c = A\,b$ (matrix times vector) | $A$ for $b$ |
#
# 2. **An order in which to multiply.** The result is the same for every order, but the cost is not.
#
# ## Two orders: forward and reverse
#
# The matrices can be huge, so we never build them. We start with a **vector** at one end, and multiply it by one matrix after the other. There are two ends to start from.
#
# **Forward mode** starts at the input, with a small change $\dot x$, and asks: *what does this change do to everything after it?*
#
# $$
# \dot y = J_K \cdots \big(J_2\,(J_1\,\dot x)\big) = J\,\dot x.
# $$
#
# **Reverse mode** starts at the output, with a weight $\bar y$ for each result, and asks: *how much does everything before it matter for this?*
#
# $$
# \bar x^T = \big((\bar y^T J_K) \cdots J_2\big)\,J_1 = \bar y^T J.
# $$
#
# | | Forward mode | Reverse mode |
# |---|---|---|
# | **One pass gives** | one **column** of $J$: all results, one parameter | one **row** of $J$: one result, all parameters |
# | **One pass costs** | about 2 runs | about 3 to 4 runs |
# | **Memory** | small | grows with the length of the program |
# | **Good for** | few parameters, many results | many parameters, few results |
#
# A loss is a single number, so its $J$ has only one row. One reverse pass gives the whole gradient, whether there are ten parameters or ten million. This is what makes it possible to train neural networks and to fit large simulations.
#
# The price is memory. The local slopes depend on the values in the program: the slope of $a \times b$ is $b$. Reverse mode needs them in the opposite order, so it has to **store them** during the run.
#
# ## A small example by hand
#
# Take $y = x_1 x_2 + \sin(x_1)$ at $x_1 = 2$, $x_2 = 3$. The program has three operations. Each arrow means "goes into", and carries its local slope:

# %% figure
places = {"x₁": (0, 1), "x₂": (0, 0), "a = x₁·x₂": (1.5, 0.25), "b = sin x₁": (1.5, 1), "y = a + b": (3, 0.6)}
arrows = [("x₁", "a = x₁·x₂", "x₂ = 3"), ("x₂", "a = x₁·x₂", "x₁ = 2"), ("x₁", "b = sin x₁", "cos x₁ = −0.42"),
          ("a = x₁·x₂", "y = a + b", "1"), ("b = sin x₁", "y = a + b", "1")]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
for start, end, slope in arrows:
    (x0, y0), (x1, y1) = places[start], places[end]
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4, shrinkA=22, shrinkB=40))
    ax.text(0.55 * x0 + 0.45 * x1, 0.55 * y0 + 0.45 * y1, slope, color=INK, fontsize=9, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=2))
for name, place in places.items():
    ax.text(*place, name, ha="center", va="center", color="white", bbox=dict(boxstyle="round,pad=0.5", fc=BLUE, ec="none"))
ax.set(xlim=(-0.4, 3.5), ylim=(-0.2, 1.2))
ax.axis("off")
plt.show()

# %% [markdown]
# The product of matrices becomes a simple rule on the graph: **multiply** the slopes along a path, and **add up** all paths. From $x_1$ to $y$ there are two paths: $3 \times 1 + (-0.416) \times 1 = 2.584$.
#
# **Forward**, for $x_1$. Start with $\dot x_1 = 1$, $\dot x_2 = 0$, and go down:
#
# | Operation | Value | Change |
# |---|---|---|
# | $a = x_1 \times x_2$ | 6 | $\dot a = \dot x_1 x_2 + x_1 \dot x_2 = 3$ |
# | $b = \sin(x_1)$ | 0.909 | $\dot b = \cos(x_1)\,\dot x_1 = -0.416$ |
# | $y = a + b$ | 6.909 | $\dot y = \dot a + \dot b = 2.584$ |
#
# For $x_2$, we would have to start again.
#
# **Reverse.** Start with $\bar y = 1$, and go up:
#
# | Operation, in reverse | Hands on to its inputs |
# |---|---|
# | $y = a + b$ | $\bar a = 1$, $\quad \bar b = 1$ |
# | $b = \sin(x_1)$ | $\bar x_1 = \cos(x_1)\,\bar b = -0.416$ |
# | $a = x_1 \times x_2$ | $\bar x_1 \mathrel{+}= x_2\,\bar a = 3$, $\quad \bar x_2 = x_1\,\bar a = 2$ |
#
# In the end $\bar x_1 = 2.584$ as before, and we got $\bar x_2 = 2$ for free.
#
# ## The same for a simulation in time
#
# Now let the operations be the time steps of a simulation, $x_{t+1} = \text{step}(x_t, \theta)$. The parameter enters in **every** step, so its effects add up.
#
# **Forward:** carry the change of the state along with the state.
#
# $$
# \dot x_{t+1} = \frac{\partial\,\text{step}}{\partial x}\,\dot x_t + \frac{\partial\,\text{step}}{\partial \theta}\,\dot\theta.
# $$
#
# **Reverse:** first run the simulation and store the states. Then go back in time and collect the gradient:
#
# $$
# \bar x_t = \left(\frac{\partial\,\text{step}}{\partial x}\right)^{\!T} \bar x_{t+1}, \qquad
# \bar\theta \mathrel{+}= \left(\frac{\partial\,\text{step}}{\partial \theta}\right)^{\!T} \bar x_{t+1}.
# $$
#
# If the loss also looks at the states on the way, each one adds its own share to $\bar x_t$. In physics and engineering, the reverse recipe is known as the **adjoint method**, and $\bar x$ as the adjoint state. It is the same thing.
#
# ## Example: a falling ball
#
# Three parameters, many results. A ball falls through air. Its speed grows because of gravity $g$ and is held back by drag $k$:
#
# $$
# v \leftarrow v + \Delta t\,(g - k v^2).
# $$

# %%
def speeds(parameters):
    """Speed after each of 20 time steps of 0.1 s."""
    drag, gravity, start = parameters

    def step(v, _):
        v = v + 0.1 * (gravity - drag * v ** 2)
        return v, v

    return jax.lax.scan(step, start, None, length=20)[1]


parameters = jnp.array([0.1, 9.8, 0.0])
print(speeds(parameters))

# %% [markdown]
# Here $J$ has 20 rows and 3 columns. In JAX, the two kinds of pass are called `jvp` (*Jacobian times vector*) and `vjp` (*vector times Jacobian*).
#
# ::: exercise Exercise 1: one forward pass
# How does **every** speed change with the drag? Choose the change of the parameters $\dot x$ that gives this column of $J$.
# :::

# %% exercise
def change_with_drag(parameters):
    # GAP
    #~ direction = ...
    # SOLUTION
    direction = jnp.array([1.0, 0.0, 0.0])
    # END
    values, changes = jax.jvp(speeds, (parameters,), (direction,))
    return changes

# %% check
h = jnp.array([1e-2, 0.0, 0.0])
check("agrees with a finite difference", change_with_drag(parameters),
      (speeds(parameters + h) - speeds(parameters - h)) / 0.02, tol=0.03)

# %% hint
# The parameters are drag, gravity and start, in this order. We want to change the first one, and leave the others alone.

# %% [markdown]
# ::: exercise Exercise 2: one reverse pass
# How does the **last** speed change with every parameter? Choose the weights $\bar y$ of the 20 results that give this row of $J$.
# :::

# %% exercise
def change_of_last_speed(parameters):
    values, backward = jax.vjp(speeds, parameters)
    # GAP
    #~ weights = ...
    # SOLUTION
    weights = jnp.zeros(20).at[-1].set(1.0)
    # END
    return backward(weights)[0]

# %% check
check("agrees with jax.grad", change_of_last_speed(parameters), jax.grad(lambda p: speeds(p)[-1])(parameters))

# %% hint
# There are 20 weights. All are 0 except the last. You can write `jnp.zeros(20).at[-1].set(1.0)`.

# %% [markdown]
# You will rarely call `jvp` and `vjp` yourself. The usual functions are made of them:
#
# | Function | Gives | Mode |
# |---|---|---|
# | `jax.grad(f)` | the gradient of a single number | one reverse pass |
# | `jax.jacfwd(f)` | the full Jacobian | one forward pass per parameter |
# | `jax.jacrev(f)` | the full Jacobian | one reverse pass per result |
#
# With 3 parameters and 20 results, `jacfwd` is the right choice. The Jacobian is already an answer: it shows which parameter matters, and when.

# %% figure
J = jax.jacfwd(speeds)(parameters)
times = 0.1 * jnp.arange(1, 21)
fig, ax = plt.subplots()
for column, color, name in zip((J * jnp.array([0.1, 9.8, 1.0])).T, (BLUE, ORANGE, AQUA), ("drag + 100%", "gravity + 100%", "start + 1 m/s")):
    ax.plot(times, column, color=color, label=name)
ax.axhline(0, color=GREY, lw=1)
ax.set(xlabel="time (s)", ylabel="change of the speed (m/s)", title="linear estimate from the Jacobian")
ax.legend()
plt.show()

# %% [markdown]
# At first, only gravity and the start matter. Later the drag takes over, and the start is forgotten.

# %% answer Your simulation has 5 parameters and returns an image. Which mode?
# Forward mode. It needs 5 passes, one per parameter, and each gives the change of the whole image. Reverse mode would need one pass per pixel. But if you compare the image with data and get a single loss, reverse mode needs only one pass.

# %% [markdown]
# ## How JAX does it
#
# When you call `jax.grad(f)`, three things happen:
#
# 1. **Trace:** it runs your function once with placeholders, and gets the list of steps. This list is called a *jaxpr*.
# 2. **Forward rule:** it replaces each step by a pair: the step itself, and its change. This is forward mode.
# 3. **Transpose:** the part with the changes is linear, so it can be run backwards. This is reverse mode.
#
# So JAX needs only the forward rule for each operation, and derives the backward one. The result is again a program, which can be compiled, or differentiated once more. Look at the function we did by hand:

# %%
f = lambda x1, x2: x1 * x2 + jnp.sin(x1)
print("The steps:")
print(jax.make_jaxpr(f)(2.0, 3.0))
print("\nThe gradient for both inputs:")
print(jax.make_jaxpr(jax.grad(f, argnums=(0, 1)))(2.0, 3.0))
print("\nvalues:", *jax.grad(f, argnums=(0, 1))(2.0, 3.0))

# %% [markdown]
# You can recognise each line from the tables: the cosine as the local slope, and the two shares for $x_1$ that are added up.
#
# ## What autodiff does with each class
#
# Autodiff applies the chain rule to the operations that were **really executed**. For a loop, that is a longer chain. For an `if`, it is only the branch that was taken. So it gives the exact derivative of *the run that happened*. Is that the derivative you want?
#
# Here is one small function for each class of chapter 1. **Before you go on, guess for which ones autodiff gives the right answer.**

# %%
key = jax.random.key(0)
uniform = jax.random.uniform(key, (100_000,))
normal = jax.random.normal(key, (100_000,))
normal_curve = jax.scipy.stats.norm.pdf


def solve(x):
    """The square root of x: repeat until y * y = x."""
    y = 1.0
    for _ in range(10):
        y = 0.5 * (y + x / y)
    return y


def chaotic(x):
    y = 0.5
    for _ in range(60):
        y = (3.5 + x) * y * (1 - y)
    return y


classes = {                     # function, and the derivative we want at x = 0.4
    "smooth":                   (lambda x: jnp.sin(x), jnp.cos(0.4)),
    "kink":                     (lambda x: jnp.maximum(x, 0.0), 1.0),
    "whole number, its trend":  (lambda x: jnp.round(10 * x), 10.0),
    "average, smooth inside":   (lambda x: jnp.mean((x * normal) ** 2), 0.8),
    "average, jump inside":     (lambda x: jnp.mean(jnp.where(normal < x, 1.0, 0.0)), normal_curve(0.4)),
    "average, random choice":   (lambda x: jnp.mean(jnp.where(uniform < x, 3.0, 1.0)), 2.0),
    "integral, region moves":   (lambda x: jnp.mean(jnp.where(uniform < x, uniform, 0.0)), 0.4),
    "implicit, by iteration":   (solve, 0.5 / 0.4 ** 0.5),
}
print(f"{'':25} autodiff   wanted")
for name, (f, wanted) in classes.items():
    print(f"{name:25} {jax.grad(f)(0.4):8.3f} {wanted:8.3f}")
print(f"{'chaotic':25} {jax.grad(chaotic)(0.4):8.0e}")

# %% [markdown]
# There are three groups:
#
# - **It works:** smooth functions, kinks, averages of something smooth, and iterations that settle.
# - **It is zero:** whenever a parameter acts only through a jump or a choice. There is no error message.
# - **It is right, but useless:** in the chaotic case, a tiny change grows in every step. The derivative is only valid for unimaginably small changes.
#
# ## The part that autodiff doesn't see
#
# The zeros have one common explanation. Very many results of simulations are an average, or an integral:
#
# $$
# A(\theta) = \int_{\text{region}(\theta)} p_\theta(x)\,f_\theta(x)\,dx.
# $$
#
# Here $x$ is everything random, $p_\theta$ its probability, and $f_\theta$ the result of one run. The parameter can appear in **three places**, and by the product rule the derivative has three parts:
#
# $$
# \frac{dA}{d\theta} =
# \underbrace{\int p\,\frac{\partial f}{\partial \theta}\,dx}_{\text{the result changes}}
# + \underbrace{\int \frac{\partial p}{\partial \theta}\,f\,dx}_{\text{the chances change}}
# + \underbrace{\int_{\text{edge}} p\,f\,v\,ds}_{\text{the edge moves}},
# $$
#
# where $v$ is the speed at which the edge moves outwards. A jump inside $f$ counts as an edge too.
#
# When you draw samples and average, **autodiff finds only the first part**. The samples are already drawn and the decisions are already made, so the other two are invisible. Part 2 is about getting them back:
#
# | What is missing | What to do | Chapter |
# |---|---|---|
# | the chances change | rewrite it, so that the samples move and it becomes part one | 5 |
# | the chances change | add it back, with the score function | 6 |
# | a decision jumps | smooth the jump | 7 |
# | either | compute the average instead of sampling | 8 |
# | the edge moves | add the edge, or stretch the region | 9 |
#
# ## Go deeper

# %% deeper At a kink
# At the kink itself there is no single slope, and autodiff has to pick a number. `jax.grad(lambda x: jnp.maximum(x, 0.0))(0.0)` gives 0.5, the middle of both sides. This rarely matters, because a simulation almost never lands exactly on that point. An exception is a value that is *set* to the kink, such as a start at exactly zero.

# %% deeper Measure the difference between the modes
# With 1,000 parameters and one result, forward mode needs 1,000 passes and reverse mode one. Try it:
#
# ```python
# f = lambda x: jnp.sum(jnp.sin(x) * jnp.cumsum(x) / 1000)
# x = jnp.linspace(0, 1, 1000)
# for derivative in (jax.jit(jax.jacfwd(f)), jax.jit(jax.grad(f))):
#     derivative(x).block_until_ready()          # the first call compiles
#     %timeit derivative(x).block_until_ready()
# ```
#
# The factor is smaller than 1,000, because JAX runs the forward passes side by side.

# %% deeper Your own rule
# Autodiff needs a rule for each operation, and you can add your own. Sometimes you know a better derivative than the one JAX finds, or the function comes from outside JAX. Then you can state the rule yourself:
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
# `jax.custom_vjp` does the same for the backward pass. We will use it in chapter 10.

# %% deeper Second derivatives
# Derivatives are programs too, so you can differentiate them again: `jax.grad(jax.grad(jnp.sin))(0.1)`. Chapter 13 puts this to use.
