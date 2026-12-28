# title: Sparse interactions
# number: 15
# summary: Neighbour lists and masks with arrays of fixed size
# time: 60 minutes
# needs: chapters 3 and 4
# hardware: CPU
# part: Sparsity and scale

# %% [markdown]
# So far we have asked whether a gradient is correct. This part is about gradients that are correct but too expensive.
#
# In most large simulations, only a small part of the possible work contributes to the result. Particles interact with their neighbours and hardly at all with the rest of the system, and smoke may fill only a corner of a room. A program that treats every pair of particles and every cell of the grid alike spends nearly all of its time on terms that are zero.
#
# Leaving out these terms is difficult in JAX, because a compiled program works with arrays of fixed size, whereas the number of terms that matter changes from step to step. The usual solution is to reserve a fixed number of entries, to mark which of them are in use, and to check that the reserved number was sufficient. This chapter develops the method and applies it to a system of repelling particles.

# %% setup

# %% [markdown]
# ## Gather, compute, scatter
#
# Suppose that a sum has $N$ terms, of which only $K$ are different from zero. We would like to pay for $K$ terms instead of $N$, and proceed in four steps:
#
# 1. *Find* the terms that matter, and store their positions in a list.
# 2. *Gather* the corresponding values into a small array.
# 3. *Compute* on the small array.
# 4. *Scatter* the results back to their places, adding those that belong to the same place.
#
# The size of the small array must be known when the program is compiled, but $K$ is known only when it runs. We therefore choose a **capacity** $C$ that is expected to exceed $K$, and fill the unused entries with an arbitrary value. This is called **padding**. A **mask**, an array of true and false values, records which entries are real.
#
# The result is correct under two conditions. The padding must contribute nothing, neither to the result nor to the gradient. The capacity must also suffice. If $K > C$, some terms are lost without any error message, so the program has to check for this itself.
#
# Finding, gathering and scattering take time themselves, so there is little to gain if a large fraction of the terms matters.
#
# ## The gradient of a sparse sum
#
# The list consists of integers. It has no derivative, and automatic differentiation treats it as constant. A change of the parameters may nevertheless cause a term to enter or leave the list. The computed gradient is still correct if the term contributes nothing at that moment. If it contributes a finite amount, the sum jumps, and we have the situation of a moving boundary from chapter 9.
#
# For interacting particles, the interaction usually ends at a certain distance, the **cutoff**. The energy has to be zero at this distance if we differentiate it to obtain the forces. If we differentiate a trajectory, the force has to be zero there as well.
#
# ## Example: repelling particles
#
# We consider $n$ soft discs in a square box. Lengths are measured in units of the diameter of a disc, and there are 0.8 discs per unit area. Two discs repel each other if they overlap, that is, if the distance $r$ between their centres is less than 1. The energy of such a pair is
#
# $$
# E(r) = \begin{cases} \tfrac{1}{2}\,(1 - r)^2 & \text{if } r < 1, \\ 0 & \text{otherwise,} \end{cases}
# $$
#
# in units of the stiffness of the discs. The cutoff is 1, and both the energy and the force $1 - r$ vanish there. We place 1,000 discs at random and count the pairs that overlap.

# %%
def make_particles(n, key=jax.random.key(0)):
    """Random positions, with the same density for any n."""
    return jax.random.uniform(key, (n, 2)) * (n / 0.8) ** 0.5


x = make_particles(1000)
distances = jnp.sqrt(jnp.sum((x[:, None] - x[None]) ** 2, -1))
print("pairs:       ", 1000 * 999 // 2)
print("that overlap:", int((distances < 1).sum() - 1000) // 2)

# %% figure A part of the box. The orange particles overlap with the one that is marked in the centre. All others contribute nothing to its energy.
fig, ax = plt.subplots(figsize=(7.2, 3.6))
r = np.linalg.norm(np.asarray(x) - np.asarray(x[430]), axis=1)
colors = np.where(r < 1, ORANGE, "#c9d8ea")
colors[430] = INK
for i in np.argsort(-r):                                           # the particle in the centre is drawn last
    ax.add_patch(plt.Circle(np.asarray(x[i]), 0.5, color=colors[i], alpha=0.75, lw=0))
ax.set(xlim=(x[430, 0] - 8, x[430, 0] + 8), ylim=(x[430, 1] - 4, x[430, 1] + 4), aspect="equal", xticks=[], yticks=[])
ax.grid(False)
plt.show()

# %% [markdown]
# Of almost 500,000 pairs, 1,159 overlap, which is about 0.2%. Figure 15.1 shows a small part of the system.
#
# ## All pairs with a mask
#
# The simplest program computes the distances of all pairs and sets the energy of non-overlapping pairs to zero with a mask. The forces are the negative gradient of the energy, so we obtain them with `jax.grad`.

# %%
def energy_naive(x):
    r = jnp.sqrt(jnp.sum((x[:, None] - x[None]) ** 2, -1))
    # a particle does not overlap with itself
    overlap = (r < 1) & ~jnp.eye(len(x), dtype=bool)
    # each pair is counted twice
    return jnp.sum(jnp.where(overlap, 0.5 * (1 - r) ** 2, 0.0)) / 2


print("energy:", energy_naive(x))
print("force on particle 430:", -jax.grad(energy_naive)(x)[430])

# %% [markdown]
# The energy is correct, but the force is `nan` ("not a number"). The cause is the distance of each particle to itself, which is zero, where the derivative of the square root is infinite. The mask removes the corresponding energy only after the root has been taken. In the backward pass, the infinite derivative is multiplied by the zero that comes from the mask, and $0 \times \infty$ is `nan`.
#
# The mask must therefore act on the *input* of the square root. Wherever it is false, we replace the squared distance by a harmless number. Its value does not matter, because the second mask discards the result.
#
# ::: exercise Exercise 1: The energy of a pair with a safe mask
# The function receives the squared distance $r^2$ of a pair as `squared`, and the mask `overlap`, which is true if the pair overlaps. Define `safe`, which equals `squared` for overlapping pairs and 1 for all others.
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
check("the energy at distance 0.5", pair_energy(0.25, True), 0.125)
check("the derivative at a masked zero is 0", jax.grad(pair_energy)(0.0, False), 0.0)

# %% hint
# `jnp.where(condition, a, b)` returns `a` where the condition holds and `b` elsewhere. Here the condition is the mask.

# %% [markdown]
# With this function, the energy of all pairs has finite derivatives:

# %%
def energy_all_pairs(x):
    squared = jnp.sum((x[:, None] - x[None]) ** 2, -1)
    overlap = (squared < 1) & ~jnp.eye(len(x), dtype=bool)
    return jnp.sum(pair_energy(squared, overlap)) / 2


print("energy:", energy_all_pairs(x))
print("force on particle 430:", -jax.grad(energy_all_pairs)(x)[430])

# %% [markdown]
# The result is now correct, but the program still computes every pair, and its cost grows as $n^2$.
#
# ## Neighbour lists
#
# To avoid this, we give each particle a list of the particles close to it. All lists have the same length, the capacity. Unused entries are filled with the number `n`, which belongs to no particle because the indices run from 0 to `n - 1`. The function `jnp.nonzero(..., size=...)` creates such a list. It returns the positions of all true values in an array of fixed size and pads the rest.
#
# Reading `x[neighbours]` for a padded entry asks for particle `n`, which does not exist. NumPy would raise an error, but JAX returns the last particle instead. The padded entries contain wrong but finite numbers, and the mask has to remove them.
#
# We include all neighbours within the distance $1 + s$, where 1 is the cutoff and $s$ is called the **skin**. The purpose of the skin becomes clear below, when the particles move. Such a list is known as a *Verlet list* (Verlet, 1967).

# %%
def find_neighbours(x, capacity, skin=0.2):
    """For each particle, up to `capacity` others closer than cutoff + skin. Also returns the largest number found."""
    n = len(x)
    squared = jnp.sum((x[:, None] - x[None]) ** 2, -1)
    near = (squared < (1 + skin) ** 2) & ~jnp.eye(n, dtype=bool)
    pick = lambda row: jnp.nonzero(row, size=capacity, fill_value=n)[0]
    return jax.vmap(pick)(near), near.sum(1).max()


neighbours, longest = find_neighbours(x, capacity=16)
print("shape:", neighbours.shape, "  most neighbours of any particle:", longest)
print("neighbours of particle 430:", neighbours[430])

# %% [markdown]
# Particle 430 has five neighbours, and the other eleven entries of its list are padding. The energy can now be computed from an array with 16 columns instead of 1,000. Figure 15.2 shows that one of the five lies in the skin.

# %% figure The neighbour list of the same particle. The dots are the centres of the particles. The four in the inner circle (radius 1, orange) overlap with it. The list also contains the particles in the outer ring, the skin (green), which can come into contact during the next steps. The grey ones are not in the list.
skin = 0.2
near = np.asarray(x) - np.asarray(x[430])
r = np.linalg.norm(near, axis=1)
fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.add_patch(plt.Circle((0, 0), 1 + skin, color=AQUA, alpha=0.18, lw=0))
ax.add_patch(plt.Circle((0, 0), 1, fc="white", ec=ORANGE, lw=1.5))
for inside, color in ((r >= 1 + skin, "#b4b4b4"), ((r >= 1) & (r < 1 + skin), AQUA), ((r < 1) & (r > 0), ORANGE), (r == 0, INK)):
    ax.plot(*near[inside].T, "o", color=color, ms=9, clip_on=True)
ax.annotate("cutoff: 1", (-1, 0), (-3.1, 0), color=INK, va="center", arrowprops=dict(arrowstyle="-", color=GREY))
ax.annotate("skin: $s$ = 0.2", (-0.8, 0.75), (-3.1, 0.75), color=INK, va="center", arrowprops=dict(arrowstyle="-", color=GREY))
ax.set(xlim=(-3.3, 3.3), ylim=(-1.5, 1.5), aspect="equal", xticks=[], yticks=[])
ax.grid(False)
plt.show()

# %% [markdown]
# ::: exercise Exercise 2: The energy from the neighbour list
# The array `neighbours` has the shape `(n, capacity)`, and `squared` contains the squared distance of each particle to each of its listed neighbours, in the same shape. Compute the mask `overlap`. It is true if the two particles overlap and the entry of the list is not padding.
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
check("padding does not count", energy_list(jnp.zeros((2, 2)), jnp.full((2, 3), 2)), 0.0)

# %% hint
# A real entry of the list is smaller than `len(x)`. Combine the two conditions with `&`, and put each of them in brackets.

# %% [markdown]
# Energy and forces agree with the calculation over all pairs. The scatter operation is contained in the gradient: the derivative of the gathering `x[neighbours]` adds the force from each pair to the particles involved.
#
# ## Timing
#
# We measure the time for one evaluation of all forces. The time to build the lists is not included.

# %% figure Time to compute all forces on this computer, for the sum over all pairs and for the sum over neighbour lists. Both axes are logarithmic.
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
ax.loglog(sizes, listed, "o-", color=BLUE, label="neighbour lists")
ax.set(xlabel="number of particles", ylabel="time for all forces (ms)")
ax.set_xticks(sizes, sizes)
ax.minorticks_off()
ax.legend()
plt.show()

# %% [markdown]
# Doubling the number of particles quadruples the number of pairs but only doubles the total length of the lists, so the advantage of the lists grows with the size of the system. The measured times do not follow these factors exactly, because they also depend on how much of the data fits into the fast cache memory of the processor.
#
# The size at which the lists begin to pay depends on the hardware. A graphics processor (GPU) performs thousands of operations at the same time, so a small dense calculation occupies only a part of it, and skipping work saves no time. On an NVIDIA A100 (JAX 0.11.2, December 2026) we measured no gain up to 1,000 particles, and a factor of 20 with 16,000. It is therefore reasonable to begin with the simple version, and to replace it only if a measurement shows that it is too slow. It remains useful afterwards as a reference for testing the faster one.
#
# ## Overflow
#
# We now examine what happens if a particle has more neighbours than its list can hold.

# %%
print("capacity   energy   most neighbours")
for capacity in (2, 4, 8, 16):
    lists, longest = find_neighbours(x, capacity)
    print(f"{capacity:8} {energy_list(x, lists):8.3f} {longest:17}")
print(f"   exact {energy_all_pairs(x):8.3f}")

# %% [markdown]
# If the capacity is too small, neighbours are lost and the energy is too low. With 8 entries the error is less than 0.1%, and nothing about the result looks suspicious. The gradient is wrong as well, and the finite-difference test of chapter 4 cannot reveal this, because it calls the same program with the same short lists.
#
# The program has to compare the number of entries that it needs with the capacity. `find_neighbours` returns the first of these numbers, which it counts before the list is cut off.
#
# ::: exercise Exercise 3: An overflow flag
# The argument `capacity` is the length of the lists, and `longest` is the largest number of neighbours that any particle has. Compute `overflow`, which is true if at least one list was too short.
# :::

# %% exercise
def energy_checked(x, capacity):
    neighbours, longest = find_neighbours(x, capacity)
    # GAP
    #~ overflow = ...
    # SOLUTION
    overflow = longest > capacity
    # END
    return energy_list(x, neighbours), overflow

# %% check
check("sufficient capacity", energy_checked(x, 16)[1], False)
check("insufficient capacity", energy_checked(x, 4)[1], True)
exactly = int(find_neighbours(x, 16)[1])
check("exactly sufficient", energy_checked(x, exactly)[1], False)

# %% hint
# If a particle has as many neighbours as there are entries, the list is full but nothing is lost.

# %% [markdown]
# ## How long a list remains valid
#
# Building the lists as above still examines all pairs. The gain comes from using the same lists for several time steps, and this is the purpose of the skin. A pair that is missing from the list was at least a distance $1 + s$ apart when the list was built. In order to interact, the two particles have to approach each other by $s$, so at least one of them has to move by $s/2$. The list is therefore guaranteed to be complete as long as no particle has moved further than half the skin. A violation of this condition causes no error message either, so the program has to check it.
#
# ::: exercise Exercise 4: Displacement since the last list
# The arrays `x` and `start` contain the present positions and those at the time when the list was built, with shape `(n, 2)`. Return true if at least one particle has moved further than half the `skin`. To avoid the square root, compare the squares of both distances.
# :::

# %% exercise
def moved_too_far(x, start, skin):
    # GAP
    #~ return ...
    # SOLUTION
    return jnp.max(jnp.sum((x - start) ** 2, -1)) > (skin / 2) ** 2
    # END

# %% check
origin = jnp.zeros((3, 2))
one_moves = origin.at[1].set(jnp.array([0.3, 0.4]))      # by a distance of 0.5
check("further than half the skin", moved_too_far(one_moves, origin, 0.9), True)
check("less than half the skin", moved_too_far(one_moves, origin, 1.1), False)

# %% hint
# Sum the squared differences over the last axis, which contains the two coordinates, and take the maximum over the particles.

# %% [markdown]
# ## A simulation with neighbour lists
#
# We can now let the particles move. We assume that friction dominates, so that the velocity is proportional to the force. In suitable units, one time step is
#
# $$
# x \leftarrow x - \Delta t\,k\,\frac{\partial E}{\partial x},
# $$
#
# where $k$ is the strength of the repulsion and $E$ the total energy for $k = 1$. We follow the system for 50 steps with $\Delta t = 0.02$, and ask how the final value of $E$ depends on $k$. The function below builds a new list at the start of each round, uses it for several steps, and carries both flags along with the positions. With `has_aux=True`, `jax.value_and_grad` returns the flags next to the energy and differentiates only the energy.

# %%
DT = 0.02


def simulate(strength, x, skin, rounds, steps, capacity=16):
    """Final energy, and two flags: a list was too short, a particle moved too far."""
    def one_round(state, _):
        start, overflow, moved = state
        neighbours, longest = find_neighbours(start, capacity, skin)

        def step(state, _):
            x, moved = state
            # is the list still valid here?
            moved = moved | moved_too_far(x, start, skin)
            return (x - DT * strength * jax.grad(energy_list)(x, neighbours), moved), None

        (x, moved), _ = jax.lax.scan(step, (start, moved), None, length=steps)
        return (x, overflow | (longest > capacity), moved), None

    (x, overflow, moved), _ = jax.lax.scan(one_round, (x, False, False), None, length=rounds)
    return energy_all_pairs(x), (overflow, moved)


def simulate_all_pairs(strength, x):
    """The same 50 steps without lists, for comparison."""
    step = lambda x, _: (x - DT * strength * jax.grad(energy_all_pairs)(x), None)
    return energy_all_pairs(jax.lax.scan(step, x, None, length=50)[0])


h = 0.01
print("skin  rounds x steps   energy  gradient  finite diff.  overflow  moved too far")
for skin, rounds, steps in ((0.2, 1, 50), (0.2, 5, 10), (0.6, 5, 10)):
    f = jax.jit(lambda strength: simulate(strength, x, skin, rounds, steps))
    (energy, (overflow, moved)), gradient = jax.value_and_grad(f, has_aux=True)(1.0)
    difference = (f(1 + h)[0] - f(1 - h)[0]) / (2 * h)
    print(f"{skin:4} {rounds:7} x {steps:<5} {energy:8.4f} {gradient:9.3f} {difference:13.3f} {bool(overflow)!s:>9} {bool(moved)!s:>14}")
energy, gradient = jax.value_and_grad(simulate_all_pairs)(1.0, x)
print(f"all pairs            {energy:8.4f} {gradient:9.3f}")

# %% [markdown]
# In the first row, one list with a skin of 0.2 is used for all 50 steps. The gradient is wrong by more than 10%, and the finite difference agrees with the wrong value. Only the flag in the last column reveals the error.
#
# The second row uses a new list every 10 steps. The flag is still set, because some discs move further than 0.1 within the first ten steps. The error happens to be too small to see here, but nothing guarantees this for other initial positions. With a skin of 0.6, in the third row, the limit is 0.3. Both flags stay false, and energy and gradient agree with the calculation over all pairs. Instead of a fixed schedule, one can also rebuild the list whenever the displacement exceeds half the skin.
#
# The gradient is correct although the lists are made of integers, because energy and force are zero both at the distance $1 + s$, where a pair enters or leaves the list, and at the cutoff. If the force ended with a jump, the gradient would lack a boundary term. In practice, one then modifies the interaction so that it goes to zero smoothly at the cutoff.
#
# ## Further topics

# %% deeper Building the lists without examining all pairs
# For large systems, even an occasional calculation over all pairs is too expensive. The box is then divided into square cells whose side is at least the cutoff plus the skin. The neighbours of a particle can lie only in its own cell or in the 8 cells around it, so the cost grows in proportion to the number of particles. The cells need a capacity and an overflow flag of their own. The library *JAX MD* (Schoenholz and Cubuk, 2020) contains a tested implementation.

# %% deeper Sparse grids
# The same method works for a field that is zero in most of space, such as smoke in a room. We store only the cells that are not empty, in two arrays for their positions and their values. This is known as the *coordinate format*, or COO. Contributions to the same cell are added with `jax.ops.segment_sum(values, cells, num_segments)` or `grid.at[cells].add(values)`, and both are differentiable with respect to the values.
#
# Processors handle contiguous blocks of memory more efficiently than scattered cells. A common compromise is to store small *tiles*, for example of 8 by 8 cells, and to skip only those that are entirely empty.

# %% deeper Sparse Jacobians
# If each result depends on only a few neighbouring inputs, most entries of the Jacobian are zero, and a single forward pass can deliver several of its columns. To do so, we choose inputs that do not affect any result in common, and change all of them at once. For a chain in which each result depends on 3 neighbouring inputs, 3 forward passes give the whole Jacobian, however long the chain is. Finding such groups is a *graph colouring* problem (Gebremedhin et al., 2005).

# %% [markdown]
# ## References
#
# - L. Verlet (1967). *Computer "Experiments" on Classical Fluids. I. Thermodynamical Properties of Lennard-Jones Molecules*. Physical Review 159, 98–103. [doi:10.1103/PhysRev.159.98](https://doi.org/10.1103/PhysRev.159.98). The origin of the neighbour list.
# - M. P. Allen and D. J. Tildesley (2017). *Computer Simulation of Liquids*, 2nd ed.. Oxford University Press. [doi:10.1093/oso/9780198803195.001.0001](https://doi.org/10.1093/oso/9780198803195.001.0001). The standard textbook, with a detailed treatment of cutoffs, neighbour lists and cell lists.
# - S. S. Schoenholz and E. D. Cubuk (2020). *JAX, M.D.: A Framework for Differentiable Physics*. NeurIPS. [arXiv:1912.04232](https://arxiv.org/abs/1912.04232)
# - A. H. Gebremedhin, F. Manne and A. Pothen (2005). *What Color Is Your Jacobian? Graph Coloring for Computing Derivatives*. SIAM Review 47, 629–705. [doi:10.1137/S0036144504444711](https://doi.org/10.1137/S0036144504444711)
# - JAX documentation. [Gradients contain NaN where using `where`](https://docs.jax.dev/en/latest/faq.html#gradients-contain-nan-where-using-where). The safe mask of Exercise 1.
