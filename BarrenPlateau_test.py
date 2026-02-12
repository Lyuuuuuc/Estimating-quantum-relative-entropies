"""
Barren plateau probe via gradient statistics.

This script:
1) Generates random full-rank density matrices (rho, sigma), then purifies them.
2) Defines a shallow ansatz (Hadamard + CZ chain + RX layer) and its dagger / controlled variant.
3) For each circuit depth (num_layers), samples many random parameters and computes the gradients
   of a variational objective (with closed-form optimal diagonal weights f_i).
4) Logs gradients for theta and alpha parameters and saves them to .mat.

Notes:
- Uses PennyLane's numpy (qml.numpy) for differentiable arrays.
- Uses lightning.qubit with analytic expectations (shots=None) for stable gradient statistics.
- Default is silent; enable VERBOSE for debug output.
"""

import os
from dataclasses import dataclass

import pennylane as qml
from pennylane import numpy as np
from scipy.io import savemat
from scipy.linalg import eigh


# ----------------------------- Config -----------------------------
@dataclass(frozen=True)
class Config:
    num_qubits: int = 2
    layer_list: tuple = (1, 2, 3, 4, 5)
    random_samples: int = 100000
    t_mix: float = 0.5
    seed: int = 0
    outdir: str = "barren_plateau_logs"
    verbose: bool = False


CFG = Config()
# ------------------------------------------------------------------


# ----------------------- Random state utils -----------------------
def random_density_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Random full-rank density matrix with trace 1 (Wishart-type)."""
    A = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return rho


def generate_rho_sigma(dim: int, rank: int, seed: int = 0):
    """
    Generate (rho, sigma) such that supp(rho) ⊆ supp(sigma).
    Here sigma is full rank and rho is projected into a rank-dimensional subspace of sigma.
    """
    rng = np.random.default_rng(seed)
    sigma = random_density_matrix(dim, rng=rng)

    _, eigvecs = eigh(sigma)
    P = eigvecs[:, -rank:] @ eigvecs[:, -rank:].conj().T

    rho = P @ random_density_matrix(dim, rng=rng) @ P
    rho /= np.trace(rho)
    return rho, sigma


def purify_density_matrix(rho: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """
    Purify rho into a vector in C^{d^2} (flattened).
    Keeps eigencomponents above eps to reduce numerical garbage.
    """
    evals, evecs = eigh(rho)
    evals = np.clip(evals, a_min=0, a_max=None)

    d = len(evals)
    psi = np.zeros((d, d), dtype=complex)
    eye = np.eye(d)

    for i in range(d):
        if evals[i] > eps:
            psi += np.sqrt(evals[i]) * np.outer(evecs[:, i], eye[:, i])

    return psi.flatten()
# ------------------------------------------------------------------


# --------------------------- Ansatz --------------------------------
def ansatz(params: np.ndarray, wires: list[int]):
    """Hardware-light ansatz: H on all, CZ chain, then RX per qubit."""
    num_q = len(wires)

    for w in wires:
        qml.Hadamard(wires=w)

    for i in range(num_q - 1):
        qml.CZ(wires=[wires[num_q - i - 1], wires[num_q - i - 2]])

    for i, w in enumerate(wires):
        qml.RX(params[i], wires=w)


def ansatz_dagger(params: np.ndarray, wires: list[int]):
    """Inverse of the ansatz (RX^-1, CZ chain, H)."""
    num_q = len(wires)

    for i, w in enumerate(wires):
        qml.RX(-params[i], wires=w)

    for i in range(num_q - 1):
        qml.CZ(wires=[wires[num_q - i - 1], wires[num_q - i - 2]])

    for w in wires:
        qml.Hadamard(wires=w)


def ansatz_ctrl(params: np.ndarray, wires: list[int], ctrl_wire: int):
    """Controlled ansatz used inside the controlled-SWAP overlap gadget."""
    num_q = len(wires)

    for w in wires:
        qml.ctrl(qml.Hadamard, control=ctrl_wire)(wires=w)

    for i in range(num_q - 1):
        qml.ctrl(qml.CZ, control=ctrl_wire)(wires=[wires[num_q - i - 1], wires[num_q - i - 2]])

    for i, w in enumerate(wires):
        qml.ctrl(qml.RX, control=ctrl_wire)(params[i], wires=w)
# ------------------------------------------------------------------


# ------------------------- Circuit factory -------------------------
def build_qnodes(num_qubits: int, num_layers: int, psi_rho: np.ndarray, psi_sigma: np.ndarray):
    """
    Build three qnodes needed for the objective and gradients:
    - measure_rho_V_theta: probabilities on data wires after V_theta applied on |rho>
    - measure_sigma_U_alpha: probabilities on data wires after U_alpha^† applied on |sigma>
    - measure_rho_VU: overlap gadget returning <Z_ctrl> (scalar)
    """
    num_wires = 2 * num_qubits
    dev_main = qml.device("lightning.qubit", wires=num_wires, shots=None)
    dev_swap = qml.device("lightning.qubit", wires=num_wires * 2 - 1, shots=None)

    data_wires = list(range(num_qubits))
    ref_wires = list(range(num_qubits, 2 * num_qubits))
    ctrl_wire = 3 * num_qubits  # matches your original layout

    @qml.qnode(dev_main)
    def measure_rho_V_theta(param_theta):
        qml.QubitStateVector(psi_rho, wires=list(range(2 * num_qubits)))
        for layer in range(num_layers):
            ansatz(param_theta[layer, :], wires=data_wires)

        # projectors onto computational basis states on data wires
        return np.stack(
            [
                qml.expval(
                    qml.Projector(
                        [int(x) for x in format(i, f"0{num_qubits}b")],
                        wires=data_wires,
                    )
                )
                for i in range(2**num_qubits)
            ]
        )

    @qml.qnode(dev_main)
    def measure_sigma_U_alpha(param_alpha):
        qml.QubitStateVector(psi_sigma, wires=list(range(2 * num_qubits)))
        for layer in range(num_layers):
            ansatz_dagger(param_alpha[num_layers - 1 - layer, :], wires=data_wires)

        return np.stack(
            [
                qml.expval(
                    qml.Projector(
                        [int(x) for x in format(i, f"0{num_qubits}b")],
                        wires=data_wires,
                    )
                )
                for i in range(2**num_qubits)
            ]
        )

    @qml.qnode(dev_swap, diff_method="adjoint")
    def measure_rho_VU(param_theta, param_alpha, basis_state: np.ndarray):
        """
        Controlled-SWAP overlap gadget.
        basis_state is a length-N one-hot state used as |i>.
        Returns ⟨Z_ctrl⟩ so (1 - ⟨Z⟩)/2 is the probability of measuring |1> on ctrl.
        """
        qml.QubitStateVector(basis_state, wires=list(range(num_qubits)))
        qml.QubitStateVector(psi_rho, wires=list(range(num_qubits, 3 * num_qubits)))

        qml.Hadamard(wires=ctrl_wire)

        for layer in range(num_layers):
            ansatz_ctrl(param_theta[layer, :], wires=list(range(num_qubits, 2 * num_qubits)), ctrl_wire=ctrl_wire)
        for layer in range(num_layers):
            ansatz_ctrl(param_alpha[layer, :], wires=data_wires, ctrl_wire=ctrl_wire)

        for i in range(num_qubits):
            qml.ctrl(qml.SWAP, control=ctrl_wire)(wires=[i, i + num_qubits])

        qml.Hadamard(wires=ctrl_wire)
        return qml.expval(qml.PauliZ(ctrl_wire))

    return measure_rho_V_theta, measure_sigma_U_alpha, measure_rho_VU
# ------------------------------------------------------------------


# ------------------------- Main experiment -------------------------
def one_hot(n: int, i: int) -> np.ndarray:
    v = np.zeros(n)
    v[i] = 1.0
    return v


def run_for_depth(num_qubits: int, num_layers: int, rho: np.ndarray, sigma: np.ndarray, cfg: Config):
    """
    Sample random parameters and log gradients for barren plateau statistics.
    """
    dim = 2**num_qubits
    psi_rho = purify_density_matrix(rho)
    psi_sigma = purify_density_matrix(sigma)

    measure_rho_V_theta, measure_sigma_U_alpha, measure_rho_VU = build_qnodes(
        num_qubits=num_qubits,
        num_layers=num_layers,
        psi_rho=psi_rho,
        psi_sigma=psi_sigma,
    )

    rng = np.random.default_rng(cfg.seed + 1000 * num_layers)

    # gradient logs: (num_samples + 1, num_params_flat)
    param_shape = qml.RandomLayers.shape(n_layers=num_layers, n_rotations=num_qubits)
    num_params = int(np.prod(np.array(param_shape)))
    log_theta = np.zeros((cfg.random_samples + 1, num_params))
    log_alpha = np.zeros((cfg.random_samples + 1, num_params))

    t = cfg.t_mix

    for k in range(cfg.random_samples):
        # sample fresh random parameters each time (uniform on [0, 2pi])
        param_theta = 2 * np.pi * rng.random(param_shape)
        param_alpha = 2 * np.pi * rng.random(param_shape)

        param_theta = np.array(param_theta, requires_grad=True)
        param_alpha = np.array(param_alpha, requires_grad=True)

        # compute required probabilities/expectations
        p_sigma = measure_sigma_U_alpha(param_alpha)      # shape (N,)
        p_rho = measure_rho_V_theta(param_theta)          # shape (N,)

        # compute optimal diagonal weights f_i (clipped at 0)
        f_i = np.zeros(dim)
        z_expect = np.zeros(dim)

        for i in range(dim):
            basis = one_hot(dim, i)
            z = measure_rho_VU(param_theta, param_alpha, basis)
            z_expect[i] = z

            denom = t * p_sigma[i] + (1.0 - t) * p_rho[i]
            # avoid division by ~0 (rare but can happen numerically)
            denom = np.maximum(denom, 1e-12)

            val = (1.0 - 2.0 * ((1.0 - z) / 2.0)) / denom
            # Your original used (1 - 2*prob0) form; here z -> prob1 mapping is explicit.
            f_i[i] = np.maximum(0.0, val)

        # gradients
        grad_sigma = qml.jacobian(measure_sigma_U_alpha, argnum=0)(param_alpha)  # (N, *shape)
        grad_rho = qml.jacobian(measure_rho_V_theta, argnum=0)(param_theta)      # (N, *shape)

        g_theta = np.zeros_like(param_theta)
        g_alpha = np.zeros_like(param_alpha)

        for i in range(dim):
            if f_i[i] <= 0:
                continue

            g_alpha += (f_i[i] ** 2) * grad_sigma[i] * t
            g_theta += (f_i[i] ** 2) * grad_rho[i] * (1.0 - t)

            basis = one_hot(dim, i)
            grad_vu = qml.grad(measure_rho_VU, argnum=[0, 1])(param_theta, param_alpha, basis)
            g_theta += 4.0 * f_i[i] * grad_vu[0]
            g_alpha += 4.0 * f_i[i] * grad_vu[1]

        log_theta[k + 1, :] = g_theta.reshape(1, -1)
        log_alpha[k + 1, :] = g_alpha.reshape(1, -1)

        if cfg.verbose and (k + 1) % 1000 == 0:
            print(f"[layers={num_layers}] samples={k+1}/{cfg.random_samples}")

    return log_theta, log_alpha


def main():
    os.makedirs(CFG.outdir, exist_ok=True)

    dim = 2 ** CFG.num_qubits
    rho, sigma = generate_rho_sigma(dim, rank=dim, seed=CFG.seed)

    for L in CFG.layer_list:
        log_theta, log_alpha = run_for_depth(CFG.num_qubits, L, rho, sigma, CFG)

        savemat(
            os.path.join(CFG.outdir, f"gradients_theta_{CFG.num_qubits}qubits_{L}layers.mat"),
            {"log_gradients_theta": log_theta},
        )
        savemat(
            os.path.join(CFG.outdir, f"gradients_alpha_{CFG.num_qubits}qubits_{L}layers.mat"),
            {"log_gradients_alpha": log_alpha},
        )


if __name__ == "__main__":
    main()