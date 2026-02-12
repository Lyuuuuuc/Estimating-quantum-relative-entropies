# Estimating-quantum-relative-entropies
Numerical experiments for paper *Estimating Quantum Relative Entropies*  
https://doi.org/10.48550/arXiv.2501.07292

This repository contains numerical experiments accompanying the paper **“Estimating Quantum Relative Entropies”**.  
The code implements variational quantum algorithms for estimating quantum relative entropy and related quantities using variational representations of quantum \( f \)-divergences and Gauss–Radau quadrature, and includes diagnostic experiments on trainability (barren plateau behavior).

---

## Repository structure

The repository currently consists of the following scripts:

### `Estimate_rel_entr.py`
Main numerical experiment for **estimating quantum relative entropy** \( D(\rho\|\sigma) \).

- Generates quantum states \( \rho \) and \( \sigma \) (or uses fixed instances).
- Computes exact reference values classically when feasible.
- Constructs Gauss–Radau quadrature rules for Stieltjes-type functions.
- Trains variational circuits \( V_\theta \) and \( U_\alpha \) to evaluate the variational objective at each quadrature node.
- Aggregates results to obtain an approximation of the quantum relative entropy.
- Saves intermediate data and final results in `.mat` format for post-processing.

---

### `With_adoptiveLR.py`
Variant of the main estimation experiment with an **adaptive learning-rate heuristic**.

- Extends `Estimate_rel_entr.py` by dynamically adjusting the learning rate during optimization.
- Uses short-window polynomial regression on recent loss values to detect stagnation or divergence.
- Intended to improve stability in difficult optimization regimes.
- Outputs are saved in `.mat` format, analogous to the non-adaptive version.

---

### `BarrenPlateau_test.py`
Numerical experiment for **barren plateau diagnostics**.

- Randomly samples circuit parameters for increasing circuit depth.
- Computes gradients of the variational objective with respect to circuit parameters.
- Logs gradient values across many random initializations.
- Designed to study gradient concentration and vanishing behavior as a function of circuit depth, providing empirical evidence regarding trainability.
