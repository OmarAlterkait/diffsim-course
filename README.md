# Differentiable simulation

A hands-on course on taking derivatives of simulations in JAX, from the first gradient to large, sparse simulations.

**Read it here: <https://omaralterkait.github.io/diffsim-course/>**

You need Python with NumPy, calculus and a little probability. You don't need to know JAX.

Each chapter explains a method in general, then applies it to one example that you complete yourself. The exercises check themselves, and each has a hint and a full solution. On the website, every chapter has a button that opens its notebook in Colab, and one that downloads it.

| Part | About |
|---|---|
| 1. Foundations | what a derivative of a simulation is, automatic differentiation, JAX, checking a gradient |
| 2. Making physics differentiable | randomness, the score function, hard decisions, moving edges, solvers |
| 3. Using gradients | fitting, likelihoods, second-order methods, uncertainty |
| 4. Sparsity and scale | sparse interactions, uneven work, memory, several devices |
| Extended cases | uneven loops with `tallymap`, your own GPU kernel |

## Run the notebooks on your computer

Download a notebook from the website, then:

```
pip install jax matplotlib plotly jupyterlab
jupyter lab
```

## Build the course

The source of each chapter is one Python file in `chapters/`. `tools/build.py` turns it into a notebook with gaps and a web page. It also tests that every solution passes its check, and that every gap fails it.

```
pip install -r requirements.txt
python tools/build.py build                              # needs Quarto; the website is in build/site
python tools/build.py build --test 02_autodiff.py        # test a single chapter
```

Every push to `main` builds and tests everything, and updates the website and the `notebooks` branch.

Found a mistake, or something unclear? Please open an issue.

## Licence

Text: CC BY 4.0. Code: MIT. See [LICENSE.md](LICENSE.md).
