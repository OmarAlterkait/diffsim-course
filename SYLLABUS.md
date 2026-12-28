# Differentiable simulation: syllabus

Draft 9. All 18 chapters and the two extended cases are written. Capstones and workshops are still under discussion.

## What this is

A hands-on course on taking derivatives of simulations, from the very basics to running at scale.

- **Reader:** a physics graduate student who knows NumPy and calculus, but not JAX.
- **Formats:** self-paced, and live workshops from the same chapters.
- **Fields:** general, with a little particle physics here and there.

## How a chapter works

Every chapter has two parts. First **the method**, in general: the idea, the maths, the steps, and when it applies. Then **one well-chosen example** that puts it to work, with exercises. The demonstration should be the simplest one that shows the idea, come from any field, and have a known answer where possible. Other uses are named in a sentence or a small table, not worked through. Anything heavier goes under **Further topics**; longer, specific cases belong in the capstones.

- One notebook per chapter, also shown as a web page.
- Readers fill in the key lines of working code.
- Every exercise has a small test, a hint and a full solution.

---

## Part 1: Foundations (agreed)

### 1. What is differentiable simulation?
- **Core:** a simulation as a function, and as a chain of functions; the Jacobian and the gradient; what derivatives are good for; **classes of functions** (smooth, kinks, jumps, whole numbers, random, chaotic, integrals, implicit) and what a derivative means for each; three rules for chains.
- **Example:** throw a ball so that it hits a target.
- **Further topics:** when it is not worth it.

### 2. Automatic differentiation
- **Core:** ways to get a derivative; the chain rule as a product of Jacobians; forward and reverse mode, by hand and for a simulation in time (adjoint); how JAX does it; what autodiff gives for each class of function; the three parts of the derivative of an average, of which autodiff finds one. Readers don't write their own autodiff.
- **Example:** a ball falling through air, with `jvp`, `vjp` and the full Jacobian.
- **Further topics:** kinks; custom derivative rules; second derivatives.

### 3. JAX for simulation
- **Example:** a pendulum, one and then many.
- **Core:** `grad`, `jit`, `vmap`, `scan`, random keys.
- **Further topics:** loops and branches; recompilation; timing correctly.

### 4. Testing a gradient
- **Example:** an object slowed by friction and kicked by molecules.
- **Core:** checking with finite differences; step size; error bars; shared random numbers.
- **Further topics:** float32 and float64; common ways gradients go wrong.

## Part 2: Making physics differentiable (agreed)

### 5. Reparameterisation
- **Idea:** move the sample.
- **Example:** a spreading drop of ink.
- **Further topics:** distributions without a simple inverse.

### 6. The score function
- **Idea:** keep the runs, change their weights.
- **Core:** moving samples or weighing them; derivation; scores of common distributions; a whole run as a sum; baselines and other ways to reduce noise; when it works.
- **Example:** molecules that are created and break down.
- **Further topics:** noise compared with moving the sample; Fisher information; stochastic AD; branching populations and showers.

### 7. Discontinuities
- **Idea:** relaxation and straight-through, for when the score function doesn't help.
- **Example:** a sensor with a threshold.
- **Further topics:** Gumbel-softmax; many decisions in a row; the best temperature; lowering it during a fit.

### 8. Marginalisation
- **Idea:** average instead of sampling.
- **Example:** light passing through fog.
- **Further topics:** losses on noisy averages; rare events.

### 9. Moving boundaries
- **Idea:** account for the edge when it moves.
- **Example:** light through a round opening.
- **Further topics:** shapes, shadows and visibility.

### 10. Implicit differentiation
- **Idea:** differentiate the answer, not the iterations.
- **Example:** a heated rod that settles.
- **Further topics:** adaptive time steps; adjoint methods; chaos.

The part ends with one page: **which method do I try?** (`site/which_method.qmd`)

## Part 3: Using gradients (agreed)

One simulation runs through this part: an epidemic with three unknown parameters, and simulated daily case counts.

### 11. Gradient-based fitting
- **Idea:** follow the gradient to the parameters that match the data.
- **Core:** choosing a loss; gradient descent and Adam; scaling parameters; noisy gradients.
- **Further topics:** flat and bumpy losses; starting points.

### 12. Likelihoods
- **Idea:** let the noise in the data decide the loss.
- **Core:** maximum likelihood as minimising the negative log-likelihood; Gaussian and Poisson data; priors.
- **Further topics:** likelihoods estimated from a noisy simulation, and their bias.

### 13. Second-order methods
- **Idea:** use curvature to take better steps.
- **Core:** second derivatives and Hessians; Hessian-vector products; Newton and Gauss-Newton; when they beat gradient descent.
- **Further topics:** L-BFGS; Levenberg-Marquardt; higher derivatives; second derivatives of relaxed and random programs, which need their own check.

### 14. Uncertainty estimation
- **Idea:** say how well the data determine each parameter.
- **Core:** Fisher information; error bars from curvature; passing uncertainties through a simulation; parameters the data cannot determine.
- **Further topics:** profile likelihoods; sampling with Hamiltonian Monte Carlo; designing a better experiment.

## Part 4: Sparsity and scale (agreed)

### 15. Sparse interactions
- **Idea:** compute only what matters, with fixed sizes.
- **Example:** particles with short-range forces.
- **Core:** masks; neighbour lists; capacity and overflow; what gradients do to them; when dense is better.
- **Further topics:** grids, tiles and COO; segment sums; sparse Jacobians.

### 16. Uneven workloads
- **Idea:** some items finish early, so keep the hardware busy.
- **Example:** photons that leave a cloud after different times. Measured on a CPU and an A100.
- **Core:** what `vmap` does to loops; measuring wasted work; refilling.
- **Further topics:** sorting and compaction.

### 17. Memory and checkpointing
- **Idea:** profile first, then split or recompute.
- **Example:** looking into the ground with waves.
- **Core:** peak memory of a gradient; chunking; checkpointing.
- **Further topics:** precision; reading a profile.

### 18. Multiple devices
- **Idea:** split the samples, then combine the results.
- **Example:** the drop of ink on 8 simulated devices.
- **Core:** sharding; combining sums and gradients; random keys across devices.
- **Further topics:** splitting space; several machines.

### Extended cases
Optional, for readers who need more than plain JAX.
- **19. `tallymap`:** uneven loops whose results are sums, revisiting chapter 16.
- **20. GPU kernels:** when a custom kernel is worth writing, calling one from JAX, and giving it a derivative. Uses NVIDIA Warp.

---

## Still to discuss

1. Capstones. Candidates: fluids, molecular dynamics, imaging, chemistry, a small detector.
2. Workshop versions.

