"""
Variational optimization for Gauss–Radau quadrature components of f-divergences.

This script:
1) Generates random full-rank (rho, sigma) on dimension N=4 (rank=N).
2) Computes Gauss–Radau quadrature nodes/weights and the corresponding exact
   (classical) f-divergence values at nodes.
3) Runs a variational optimization per quadrature node using PennyLane circuits.
4) Saves per-node and aggregated results to .mat files.

Notes:
- Uses PennyLane's numpy (qml.numpy) for trainable parameters in QNodes.
- Uses Torch only for classical spectral-decomposition based f-divergence evaluation.
"""

import os
import time
import math

import pennylane as qml
from pennylane import numpy as np
import torch

from scipy.io import savemat
from scipy.linalg import eigh, logm


# ----------------------------- Config -----------------------------
VERBOSE = False
SEED = 0

# problem size
N = 4
ALPHA = 1
M = 7
FIXED_T = 1  # 1 -> fixed node at +1 (iopt=0); 0 -> fixed node at -1 (iopt=1)
RANK_RHO = N  # use N for full-rank rho; smaller values create low-rank rho

# quantum circuit settings
NUM_WIRES = 4
NUM_LAYERS = 4
NUM_SAMPLES_1 = 5000
NUM_SAMPLES_2 = 5000

# optimization settings
NUM_EPOCHS = 200
LEARNING_RATE = 0.05
DEVIATION = 1.0
# -----------------------------------------------------------------


# ------------------------ Random states --------------------------
def random_density_matrix(dim: int):
    """Generate a random full-rank density matrix (Wishart-type) with trace 1."""
    A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return rho


def generate_rho_sigma(dim: int, rank=None):
    """
    Generate (rho, sigma) such that supp(rho) ⊆ supp(sigma).

    - sigma is full rank with high probability (random_density_matrix).
    - rho is constructed by projecting a random state onto a rank-'rank' subspace
      of sigma (when rank < dim). If rank == dim, rho is full-rank random.
    """
    sigma = random_density_matrix(dim)

    if rank is None:
        rank = np.random.randint(1, dim)

    _, eigvecs = eigh(sigma)
    P = eigvecs[:, -rank:] @ eigvecs[:, -rank:].conj().T
    rho = P @ random_density_matrix(dim) @ P
    rho /= np.trace(rho)
    return rho, sigma


def purify_density_matrix(rho):
    """Return a purification |psi_rho> in C^{d^2} (flattened) from eigendecomposition."""
    eigenvalues, eigenvectors = eigh(rho)
    eigenvalues = np.clip(eigenvalues, a_min=0, a_max=None)

    d = len(eigenvalues)
    psi = np.zeros((d, d), dtype=complex)
    for i in range(d):
        if eigenvalues[i] > 1e-10:
            psi += np.sqrt(eigenvalues[i]) * np.outer(eigenvectors[:, i], np.eye(d)[:, i])
    return psi.flatten()
# -----------------------------------------------------------------


# ------------------ Reference: quantum rel. entropy ---------------
def quantum_relative_entropy_base2(rho, sigma):
    """D(rho||sigma) with log base 2."""
    log_rho_2 = logm(rho) / np.log(2)
    log_sigma_2 = logm(sigma) / np.log(2)
    return np.real(np.trace(rho @ log_rho_2) - np.trace(rho @ log_sigma_2))
# -----------------------------------------------------------------


# ------------------- Gauss–Radau (Jacobi) ------------------------
def gauss(num_points, ab):
    """Nodes/weights from Jacobi matrix built from recurrence coefficients ab."""
    if ab.shape[0] < num_points:
        raise ValueError("Input array ab is too short.")

    J = np.zeros((num_points, num_points))
    for n in range(num_points):
        J[n, n] = ab[n, 0]
    for n in range(1, num_points):
        J[n, n - 1] = np.sqrt(ab[n, 1])
        J[n - 1, n] = J[n, n - 1]

    D, V = np.linalg.eigh(J)
    idx = np.argsort(D)
    D, V = D[idx], V[:, idx]
    return np.column_stack((D, ab[0, 1] * V[0, :] ** 2))


def r_jacobi(num, a=0.0, b=None):
    """Recurrence coefficients for monic Jacobi polynomials."""
    if b is None:
        b = a
    if num <= 0 or a <= -1 or b <= -1:
        raise ValueError("Parameter(s) out of range.")

    nu = (b - a) / (a + b + 2)
    if a + b + 2 > 128:
        mu = np.exp((a + b + 1) * np.log(2) +
                    (math.lgamma(a + 1) + math.lgamma(b + 1) - math.lgamma(a + b + 2)))
    else:
        mu = 2 ** (a + b + 1) * (math.gamma(a + 1) * math.gamma(b + 1)) / math.gamma(a + b + 2)

    if num == 1:
        return np.array([[nu, mu]])

    alpha = np.zeros(num)
    beta = np.zeros(num)
    alpha[0] = nu
    beta[0] = mu

    n = np.arange(1, num)
    nab = 2 * n + a + b
    alpha[1:] = (b ** 2 - a ** 2) / (nab * (nab + 2))

    beta[1] = 4 * (a + 1) * (b + 1) / ((a + b + 2) ** 2 * (a + b + 3))
    n = np.arange(2, num)
    nab = 2 * n + a + b
    beta[2:] = 4 * n * (n + a) * (n + b) * (n + a + b) / ((nab ** 2) * (nab - 1) * (nab + 1))

    return np.column_stack((alpha, beta))


def radau_jacobi(N, iopt, a=0.0, b=None):
    """Gauss–Radau quadrature (N+1 nodes) for Jacobi weight."""
    if b is None:
        b = a

    ab = r_jacobi(N + 1, a, b)

    if iopt == 1:  # fixed node at -1
        ab[N, 0] = -1 + 2 * N * (N + a) / ((2 * N + a + b) * (2 * N + a + b + 1))
    else:          # fixed node at +1
        ab[N, 0] = 1 - 2 * N * (N + b) / ((2 * N + a + b) * (2 * N + a + b + 1))

    return gauss(N + 1, ab)
# -----------------------------------------------------------------


# ----------------- f-divergence (classical eval) -----------------
def _to_torch(x):
    return torch.from_numpy(x) if isinstance(x, np.ndarray) else x


def standard_f_divergence(rho, sigma, f):
    """Compute sum_{j,k} lambda_j f(mu_k/lambda_j) |<p_j|q_k>|^2."""
    rho_t = _to_torch(rho)
    sigma_t = _to_torch(sigma)

    lam, P = torch.linalg.eigh(rho_t)
    mu, Q = torch.linalg.eigh(sigma_t)

    lam = torch.clip(lam, min=0)
    mu = torch.clip(mu, min=0)

    Df = 0.0
    for j in range(len(lam)):
        if lam[j] > 0:
            pj = P[:, j].to(torch.complex64)
            for k in range(len(mu)):
                if mu[k] > 0:
                    qk = Q[:, k].to(torch.complex64)
                    ratio = mu[k] / lam[j]
                    overlap = torch.abs(torch.dot(pj.conj(), qk)) ** 2
                    Df += lam[j] * f(ratio) * overlap

    return float(Df.item())
# -----------------------------------------------------------------


# --------------------- PennyLane circuits ------------------------
def ansatz_1(param, wires):
    qml.RY(param[0], wires=wires[0])
    qml.RX(param[1], wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.RZ(param[2], wires=wires[1])


def ansatz_1_dagger(param, wires):
    qml.RZ(-param[2], wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.RX(-param[1], wires=wires[1])
    qml.RY(-param[0], wires=wires[0])


def ansatz_1_ctrl(param, wires, ctrl_wire):
    qml.ctrl(qml.RY, control=ctrl_wire)(param[0], wires=wires[0])
    qml.ctrl(qml.RX, control=ctrl_wire)(param[1], wires=wires[1])
    qml.ctrl(qml.CNOT, control=ctrl_wire)(wires=[wires[0], wires[wires.index(wires[1])] if False else wires[1]])  # no-op; keeps structure
    qml.ctrl(qml.CNOT, control=ctrl_wire)(wires=[wires[0], wires[1]])
    qml.ctrl(qml.RZ, control=ctrl_wire)(param[2], wires=wires[1])


dev_single = qml.device("default.mixed", wires=NUM_WIRES, shots=NUM_SAMPLES_1)
dev_swap = qml.device("default.mixed", wires=NUM_WIRES * 2 - 1, shots=NUM_SAMPLES_2)

psi_rho = None
psi_sigma = None
psi_i = None


@qml.qnode(dev_single)
def measure_rho_V_theta(param_theta):
    qml.QubitStateVector(psi_rho, wires=[0, 1, 2, 3])
    for i in range(NUM_LAYERS):
        ansatz_1(param_theta[i, :], wires=[0, 1])
    return qml.probs(wires=[0, 1])


@qml.qnode(dev_single)
def measure_sigma_U_alpha(param_alpha):
    qml.QubitStateVector(psi_sigma, wires=[0, 1, 2, 3])
    for i in range(NUM_LAYERS):
        ansatz_1_dagger(param_alpha[NUM_LAYERS - 1 - i, :], wires=[0, 1])
    return qml.probs(wires=[0, 1])


@qml.qnode(dev_swap)
def measure_rho_VU(param_theta, param_alpha):
    qml.QubitStateVector(psi_i, wires=[0, 1])
    qml.QubitStateVector(psi_rho, wires=[2, 3, 4, 5])

    qml.Hadamard(wires=6)

    for i in range(NUM_LAYERS):
        ansatz_1_ctrl(param_theta[i, :], wires=[2, 3], ctrl_wire=6)
    for i in range(NUM_LAYERS):
        ansatz_1_ctrl(param_alpha[i, :], wires=[0, 1], ctrl_wire=6)

    qml.ctrl(qml.SWAP, control=6)(wires=[0, 2])
    qml.ctrl(qml.SWAP, control=6)(wires=[1, 3])

    qml.Hadamard(wires=6)
    return qml.probs(wires=6)
# -----------------------------------------------------------------


def main():
    global psi_rho, psi_sigma, psi_i

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    rho, sigma = generate_rho_sigma(N, rank=RANK_RHO)
    psi_rho = purify_density_matrix(rho)
    psi_sigma = purify_density_matrix(sigma)

    exact_rel_ent = quantum_relative_entropy_base2(rho, sigma)

    iopt = 0 if FIXED_T == 1 else 1
    xw = radau_jacobi(N=M, iopt=iopt, a=1 - ALPHA, b=ALPHA - 1)
    t_GQ = (xw[:, 0] + 1) * 0.5
    w_GQ = xw[:, 1] * 0.5
    nodes_num = t_GQ.shape[0]

    divergence_value = np.zeros(nodes_num)

    def f_t(x):
        t_tensor = torch.tensor(t_temp, dtype=x.dtype, device=x.device)
        return (x - 1) / (t_tensor * (x - 1) + 1)

    for ii in range(nodes_num):
        t_temp = t_GQ[ii]
        divergence_value[ii] = np.real(standard_f_divergence(rho, sigma, f_t))

    approx_rel_ent = np.sum(-w_GQ * divergence_value) / np.log(2)

    if VERBOSE:
        print("Exact D(rho||sigma):", float(exact_rel_ent))
        print("Quadrature approx:", float(approx_rel_ent))

    approx_node_value = np.zeros(nodes_num)
    save_loss = np.zeros((nodes_num, NUM_EPOCHS))

    folder_path = f"alpha{ALPHA}_rank{RANK_RHO}_fixt{FIXED_T}"
    os.makedirs(folder_path, exist_ok=True)

    for node_idx in range(nodes_num):
        t = t_GQ[node_idx]

        param_theta = np.random.random(qml.RandomLayers.shape(n_layers=NUM_LAYERS, n_rotations=3))
        param_alpha = np.random.random(qml.RandomLayers.shape(n_layers=NUM_LAYERS, n_rotations=3))
        param_theta = np.array(param_theta, requires_grad=True)
        param_alpha = np.array(param_alpha, requires_grad=True)

        f_i = DEVIATION * np.random.rand(4, 1)

        approx_minu_D_ft = None
        for epoch in range(1, NUM_EPOCHS):
            start_time = time.time()

            loss = 0.0
            result_sigma = measure_sigma_U_alpha(param_alpha)
            result_rho = measure_rho_V_theta(param_theta)

            result_rho_VU = np.zeros((4, 2))
            for ii in range(4):
                vec = np.zeros(4)
                vec[ii] = 1.0
                psi_i = vec

                result_rho_VU[ii] = measure_rho_VU(param_theta, param_alpha)
                loss += (
                    2 * f_i[ii] * (2 * result_rho_VU[ii][0] - 1)
                    + t * (f_i[ii] ** 2) * result_sigma[ii]
                    + (1 - t) * (f_i[ii] ** 2) * result_rho[ii]
                )

            save_loss[node_idx, epoch] = loss
            approx_minu_D_ft = -(1 + loss) / t

            gradients_theta = np.zeros_like(param_theta)
            gradients_alpha = np.zeros_like(param_alpha)

            grad_sigma = qml.gradients.param_shift(measure_sigma_U_alpha)(param_alpha)
            for ii in range(4):
                gradients_alpha += (f_i[ii] ** 2) * grad_sigma[ii] * t

            grad_rho = qml.gradients.param_shift(measure_rho_V_theta)(param_theta)
            for ii in range(4):
                gradients_theta += (f_i[ii] ** 2) * grad_rho[ii] * (1 - t)

            for ii in range(4):
                vec = np.zeros(4)
                vec[ii] = 1.0
                psi_i = vec

                grad_vu = qml.gradients.param_shift(measure_rho_VU)(param_theta, param_alpha)
                gradients_theta += 4 * f_i[ii] * grad_vu[0][0]
                gradients_alpha += 4 * f_i[ii] * grad_vu[1][0]

            param_theta -= LEARNING_RATE * gradients_theta
            param_alpha -= LEARNING_RATE * gradients_alpha

            gradients_f = np.zeros_like(f_i)
            for ii in range(4):
                gradients_f[ii] += 2 * f_i[ii] * result_sigma[ii] * t
                gradients_f[ii] += 2 * f_i[ii] * result_rho[ii] * (1 - t)
                gradients_f[ii] += 2 * (2 * result_rho_VU[ii][0] - 1)

            f_i -= LEARNING_RATE * gradients_f

            if VERBOSE and (epoch % 10 == 0):
                elapsed = time.time() - start_time
                print(f"[node {node_idx}] epoch {epoch}: loss={float(loss):.6f}, dt={elapsed:.3f}s")

        approx_node_value[node_idx] = approx_minu_D_ft

        file_path = os.path.join(
            folder_path,
            f"data_2qubit_lr{LEARNING_RATE}_alpha{ALPHA}_sample{NUM_SAMPLES_1}_Radau_node{node_idx}.mat",
        )
        savemat(
            file_path,
            {
                "rho": rho,
                "sigma": sigma,
                "python_m": M,
                "python_t": t_GQ,
                "python_w": w_GQ,
                "python_save_loss": save_loss,
                "python_Approx_D_ftj": approx_minu_D_ft,
                "exact_rel_ent": exact_rel_ent,
                "approx_rel_ent": approx_rel_ent,
            },
        )

    file_path_all = os.path.join(
        folder_path,
        f"data_2qubit_lr{LEARNING_RATE}_alpha{ALPHA}_sample{NUM_SAMPLES_1}_Radau_all.mat",
    )
    savemat(
        file_path_all,
        {
            "rho": rho,
            "sigma": sigma,
            "python_m": M,
            "python_t": t_GQ,
            "python_w": w_GQ,
            "python_save_loss": save_loss,
            "python_Dtf": divergence_value,
            "approx_node_value": approx_node_value,
            "exact_rel_ent": exact_rel_ent,
            "approx_rel_ent": approx_rel_ent,
        },
    )


if __name__ == "__main__":
    main()