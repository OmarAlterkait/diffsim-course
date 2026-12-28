# Differentiable simulation

An open course on gradients of scientific simulations in JAX: how to obtain them, test them, use them, and compute them efficiently for large problems.

**Read it here: <https://omaralterkait.github.io/diffsim-course/>**

The course assumes Python with NumPy, calculus and basic probability, but no experience with JAX.

Each chapter presents a method in general form and then works through one example, whose key lines are left for the reader to write. Every exercise comes with a test, a hint and a full solution. On the website, each chapter can be opened in Colab or downloaded as a notebook.

| Part | About |
|---|---|
| 1. Foundations | classes of functions, automatic differentiation, JAX, testing a gradient |
| 2. Making physics differentiable | reparameterisation, the score function, discontinuities, marginalisation, moving boundaries, implicit differentiation |
| 3. Using gradients | fitting, likelihoods, second-order methods, uncertainty estimation |
| 4. Sparsity and scale | sparse interactions, uneven workloads, memory, multiple devices |
| Extended cases | uneven loops with `tallymap`, custom GPU kernels |

## Run the notebooks

In Colab or on your own computer: see [Set up](https://omaralterkait.github.io/diffsim-course/setup.html).

## Build the course

The source of each chapter is one Python file in `chapters/`. `tools/build.py` turns it into a notebook with gaps and a web page. It also tests that every solution passes its check, and that every gap fails it.

```
pip install -r requirements.txt
python tools/build.py build                              # needs Quarto; the website is in build/site
python tools/build.py build --test 02_autodiff.py        # test a single chapter
```

Every push to `main` builds and tests everything, and updates the website and the `notebooks` branch.

Please report errors and unclear passages by opening an issue.

## Licence

Text: CC BY 4.0. Code: MIT. See [LICENSE.md](LICENSE.md).
