# title: Skip the empty parts
# number: 15
# summary: Compute only what matters, with fixed sizes
# time: 60 minutes
# needs: chapters 3 and 4
# hardware: CPU
# part: Sparsity and scale

# %% [markdown]
# Most large simulations are mostly empty. Two particles far apart don't feel each other. A flame fills only a corner of the room. If we compute everything anyway, we waste nearly all the time on zeros.
#
# So we want to skip the empty parts. In JAX there is a catch: compiled code needs **fixed sizes**, but how much isn't empty changes all the time. The solution is always the same: reserve a fixed number of places, mark which ones are in use, and **make sure they never run out**.

# %% setup

# %% [markdown]
# ## The method
#
# Suppose we have to sum over $N$ things, but only $K$ of them aren't zero. We want to pay for $K$ instead of $N$. The general pattern has four steps:
#
# 1. **Find** which ones matter, and store their positions in a list.
# 2. **Gather** their values into a small array.
# 3. **Compute** on the small array.
# 4. **Scatter** the results back, adding up what belongs together.
#
# In JAX, the size of an array must be known before the program runs. But $K$ changes from case to case. So we fix a **capacity** $C$ that is large enough, and fill the places we don't need with dummies. A **mask** says which places are real.
#
# This leads to three rules:
#
# - **Dummies must not contribute,** neither to the result nor to the gradient.
# - **The capacity must suffice.** If $K > C$, something is lost. The program has to notice this.
# - **The gain must be worth it.** Finding, gathering and scattering cost time, too. If more than a few percent of the things matter, the simple way is often as fast.
#
# **What about the gradient?** The list consists of whole numbers, so it has no derivative, and JAX treats it as fixed. This is right as long as something that enters or leaves the list contributes *nothing* at that moment. In the language of chapter 9: the function must be zero at the edge.
#
# ## Example: particles that push each other away
#
# We have many soft discs of diameter 1 in a box. Two of them repel each other if they overlap, that is, if their distance $r$ is less than 1. The energy of such a pair is $\frac{1}{2}(1 - r)^2$. All other pairs contribute **nothing**.

# %%
def make_particles(n, key=jax.random.key(0)):
    """Random places, with the same density for any n."""
    return jax.random.uniform(key, (n, 2)) * (n / 0.8) ** 0.5


x = make_particles(1000)

# %% figure
fig, ax = plt.subplots(figsize=(4.4, 4.2))
r = np.linalg.norm(np.asarray(x) - np.asarray(x[430]), axis=1)
colors = np.where(r < 1, ORANGE, "#c9d8ea")
colors[430] = INK
for place, color in zip(np.asarray(x), colors):
    ax.add_patch(plt.Circle(place, 0.5, color=color, alpha=0.75, lw=0))
ax.set(xlim=(x[430, 0] - 7, x[430, 0] + 7), ylim=(x[430, 1] - 7, x[430, 1] + 7), aspect="equal", xticks=[], yticks=[])
ax.grid(False)
ax.set_title("one particle (black) and those that touch it (orange)")
plt.show()
print("pairs:       ", 1000 * 999 // 2)
distances = jnp.sqrt(jnp.sum((x[:, None] - x[None]) ** 2, -1))
print("that overlap:", int((distances < 1).sum() - 1000) // 2)

# %% [markdown]
# ## First: all pairs, with a mask
#
# The simplest program computes all pairs and sets the ones that don't matter to zero. Such a list of yes and no is called a **mask**. The force is minus the gradient of the energy, so `jax.grad` gives it for free.

# %%
def energy_naive(x):
    r = jnp.sqrt(jnp.sum((x[:, None] - x[None]) ** 2, -1))
    overlap = (r < 1) & ~jnp.eye(len(x), dtype=bool)             # not with itself
    return jnp.sum(jnp.where(overlap, 0.5 * (1 - r) ** 2, 0.0)) / 2    # each pair counts twice


print("energy:", energy_naive(x))
print("force on particle 430:", -jax.grad(energy_naive)(x)[430])

# %% [markdown]
# The energy is fine, but the force is `nan`! This is a famous trap.
#
# The distance of a particle to itself is 0, and the slope of a square root at 0 is infinite. We masked this value, but only **afterwards**. In the backward pass, JAX multiplies the infinite slope by the zero of the mask, and $0 \times \infty$ is `nan`.
#
# The rule: **make the input safe, before the dangerous function.** Where the mask is off, put in a harmless number. It doesn't matter which, as the result is thrown away.
#
# ::: exercise Exercise 1: a safe mask
# Replace the squared distance by 1 wherever there is no overlap.
# :::

# %% exercise
def pair_energy(squared, overlap):
    """Energy of pairs with a given squared distance; 0 without overlap."""
    # GAP
    #~ safe = ...
    # SOLUTION
    safe = jnp.where(overlap, squared, 1.0)
    # END
    return jnp.where(overlap, 0.5 * (1 - jnp.sqrt(safe)) ** 2, 0.0)

# %% check
check("energy at distance 0.5", pair_energy(0.25, True), 0.125)
check("no nan for a masked zero", jax.grad(pair_energy)(0.0, False), 0.0)

# %% hint
# `jnp.where(condition, a, b)` gives `a` where the condition holds. Here `a` is the real value, and `b` is the harmless one.

# %%
def energy_all_pairs(x):
    squared = jnp.sum((x[:, None] - x[None]) ** 2, -1)
    overlap = (squared < 1) & ~jnp.eye(len(x), dtype=bool)
    return jnp.sum(pair_energy(squared, overlap)) / 2


print("energy:", energy_all_pairs(x))
print("force on particle 430:", -jax.grad(energy_all_pairs)(x)[430])

# %% [markdown]
# Correct, but wasteful. We still compute all pairs, although less than one in a hundred matters.
#
# ## A list of neighbours
#
# Each particle gets a list with a fixed number of places for its neighbours. The places that aren't needed are filled with the number `n`, which belongs to no particle.
#
# `jnp.nonzero(..., size=...)` does that: it returns the positions of all `True` values, in an array of fixed size.

# %%
def find_neighbours(x, places, reach=1.2):
    """For each particle, up to `places` others within `reach`."""
    n = len(x)
    squared = jnp.sum((x[:, None] - x[None]) ** 2, -1)
    near = (squared < reach ** 2) & ~jnp.eye(n, dtype=bool)
    pick = lambda row: jnp.nonzero(row, size=places, fill_value=n)[0]
    return jax.vmap(pick)(near), near.sum(1).max()               # the lists, and the longest


neighbours, longest = find_neighbours(x, places=16)
print("shape:", neighbours.shape, "  longest list:", longest)
print("neighbours of particle 430:", neighbours[430])

# %% [markdown]
# ::: exercise Exercise 2: use the list
# `x[neighbours]` gives the position of each neighbour, with shape `(n, places, 2)`. Compute the squared distance of each particle to its neighbours, and the mask. Remember that the places filled with `n` don't count.
# :::

# %% exercise
def energy_list(x, neighbours):
    difference = x[:, None] - x[neighbours]
    squared = jnp.sum(difference ** 2, -1)
    # GAP
    #~ overlap = ...
    # SOLUTION
    overlap = (squared < 1) & (neighbours < len(x))
    # END
    return jnp.sum(pair_energy(squared, overlap)) / 2

# %% check
check("the energy", energy_list(x, neighbours), energy_all_pairs(x), tol=1e-2)
check("the forces", jax.grad(energy_list)(x, neighbours), jax.grad(energy_all_pairs)(x), tol=1e-3)

# %% hint
# Two conditions have to hold: the distance is below 1, **and** the place is in use. Combine them with `&`, and put each in brackets.

# %% [markdown]
# Making the list still looks at all pairs. But we don't need a new one in every step. We looked a bit further than necessary: `reach` is 1.2, while the force ends at 1. So the list stays valid until some particle has moved by 0.1, half of the difference.
#
# ## Is it faster?

# %% figure
def seconds(f, *args, repeats=5):
    f = jax.jit(f)
    f(*args).block_until_ready()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f(*args).block_until_ready()
        times.append(time.perf_counter() - start)
    return min(times)


sizes = [125, 250, 500, 1000, 2000, 4000]
dense, listed = [], []
for n in sizes:
    y = make_particles(n)
    dense.append(1000 * seconds(jax.grad(energy_all_pairs), y))
    listed.append(1000 * seconds(jax.grad(energy_list), y, find_neighbours(y, 16)[0]))
fig, ax = plt.subplots()
ax.loglog(sizes, dense, "o-", color=GREY, label="all pairs")
ax.loglog(sizes, listed, "o-", color=BLUE, label="list of neighbours")
ax.set(xlabel="number of particles", ylabel="time for all forces (ms)")
ax.set_xticks(sizes, sizes)
ax.minorticks_off()
ax.legend()
plt.show()

# %% [markdown]
# With twice as many particles, all pairs cost about four times as much, and the list about twice as much. 
# On a GPU, it looks different. We measured the same two functions on an NVIDIA A100:
#
# | Particles | All pairs | List |
# |---|---|---|
# | 125 | 0.10 ms | 0.11 ms |
# | 1,000 | 0.11 ms | 0.11 ms |
# | 4,000 | 0.32 ms | 0.11 ms |
# | 16,000 | 3.8 ms | 0.19 ms |
#
# Up to 1,000 particles, the list gains nothing. So **start with the simple version**, and measure on your own hardware before you change it.
#
# ## The silent error
#
# What happens if a particle has more neighbours than places?

# %%
print("places   energy      longest list")
for places in (2, 4, 8, 16):
    lists, longest = find_neighbours(x, places)
    print(f"{places:6} {energy_list(x, lists):9.3f} {longest:11}")
print(f" exact {energy_all_pairs(x):9.3f}")

# %% [markdown]
# With too few places, neighbours are lost. There is no error message, and the result looks reasonable. The gradient is wrong as well, and even the check from chapter 4 can't find it: the finite difference uses the same short lists and agrees perfectly!
#
# So a program with fixed sizes must **count, and report** if it runs out of places.
#
# ::: exercise Exercise 3: sound the alarm
# Return the energy, and `True` if at least one list was too short.
# :::

# %% exercise
def energy_checked(x, places):
    neighbours, longest = find_neighbours(x, places)
    # GAP
    #~ overflow = ...
    # SOLUTION
    overflow = longest > places
    # END
    return energy_list(x, neighbours), overflow

# %% check
check("enough places", energy_checked(x, 16)[1], False)
check("too few places", energy_checked(x, 4)[1], True)
exactly = int(find_neighbours(x, 16)[1])
check("exactly enough", energy_checked(x, exactly)[1], False)

# %% hint
# `longest` is the number of neighbours that the most crowded particle really has.

# %% [markdown]
# In a time loop, carry this flag along with the state and look at it at the end. If it is set, run again with more places.
#
# ## A whole simulation
#
# Now everything together: the particles push each other apart, and we make a new list every 10 steps. How does the final energy depend on the strength of the force?

# %%
def simulate(strength, x, places=16, rounds=5):
    def step(x, _, neighbours):
        return x - 0.02 * strength * jax.grad(energy_list)(x, neighbours), None

    def one_round(state, _):
        x, overflow = state
        neighbours, longest = find_neighbours(x, places)
        x, _ = jax.lax.scan(lambda x, i: step(x, i, neighbours), x, None, length=10)
        return (x, overflow | (longest > places)), None

    (x, overflow), _ = jax.lax.scan(one_round, (x, False), None, length=rounds)
    return energy_all_pairs(x), overflow


(energy, overflow), slope = jax.value_and_grad(simulate, has_aux=True)(1.0, x)
h = 0.01
difference = (simulate(1 + h, x)[0] - simulate(1 - h, x)[0]) / (2 * h)
print("final energy: %.4f   overflow: %s" % (energy, overflow))
print("gradient:     %.4f   finite difference: %.4f" % (slope, difference))

# %% [markdown]
# The gradient is right, although the lists consist of whole numbers and have no gradient. That is fine here for a reason: a pair that enters or leaves the list has **zero force** at that moment. If the force jumped at the edge of its range, something would be missing, as in chapter 9.
#
# ## The recipe
#
# 1. Write the simple version with a mask. Keep it, as a test for the fast one.
# 2. Make masked inputs safe **before** square roots, divisions and logarithms.
# 3. Reserve a fixed number of places, with some room to spare.
# 4. Count what you need, and report an overflow.
# 5. Make sure that the values go to zero smoothly where you start to skip.
#
# ## Go deeper

# %% deeper Lists without looking at all pairs
# For many particles, even making the list is too slow. Then divide the box into cells of the size of the reach. Sort the particles by cell. Each particle then only has to look at its own cell and the 8 around it. The cost grows in proportion to the number of particles. The library *JAX MD* has a well-tested version.

# %% deeper Sparse grids
# The same idea works for a field, such as smoke in a room. Store only the cells that aren't empty, as two arrays: their positions and their values. This is called **COO**, for *coordinates*. To add up contributions that land in the same cell, use `jax.ops.segment_sum(values, cells, num_segments)` or `grid.at[cells].add(values)`. Both have a correct gradient with respect to the values.
#
# Hardware likes blocks better than single cells. So a common compromise is to store small **tiles**, for example 8 by 8 cells, and to skip only tiles that are entirely empty.

# %% deeper Sparse Jacobians
# Derivatives can be sparse too. If each result depends on only a few neighbouring inputs, most of the Jacobian is zero. Then you can get several columns from **one** forward pass: choose inputs whose results don't overlap, and change them all together. For a chain where each result depends on 3 neighbours, 3 passes are enough, however long the chain is. This is called *colouring*.
