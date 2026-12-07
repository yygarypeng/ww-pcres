"""W+ W- spin density matrix from lepton decay angles (ANA-HIGP-2024-27-INT1, Sec. 6, App. K)."""

import numpy as np

# Gell-Mann matrices T^1..T^8 in the single-W spin basis (+, 0, -) along k.
GELL_MANN = np.array(
    [
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
        [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
        [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]],
        np.diag([1, 1, -2]) / np.sqrt(3),
    ],
    dtype=np.complex128,
)

# Rows of |+->, |00>, |-+> in the pair basis |W+ W->, W- varying fastest.
SCALAR_STATES = (2, 4, 6)


def _wigner_p_symbols(theta, phi, charge):
    """Wigner P symbols of Eqs. (K.24)-(K.31); charge is +1 for l+ and -1 for l-."""
    x, y, z = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
    up, down = np.sqrt(2) * (5 * z + charge), np.sqrt(2) * (-5 * z + charge)
    return np.stack(
        [
            up * x,
            up * y,
            (15 * z**2 - 5) / 2 + charge * z,
            5 * (x**2 - y**2),
            10 * x * y,
            down * x,
            down * y,
            (5 + 6 * charge * z - 15 * z**2) / (2 * np.sqrt(3)),
        ],
        axis=-1,
    )


def wigner_p_moments(angles, weights=None):
    """Coefficients (f, g, h) as (weighted) means of P symbols, Eqs. (6.8)-(6.10).

    Rows of angles are (theta+, phi+, theta-, phi-) in the (n, r, k) basis with k along W-.
    """
    angles = np.asarray(angles, dtype=np.float64)
    if angles.ndim != 2 or angles.shape[1] != 4 or len(angles) == 0:
        raise ValueError("Expected a nonempty (events, 4) array of decay angles.")
    if not np.isfinite(angles).all():
        raise ValueError("Decay angles must be finite.")
    weights = np.ones(len(angles)) if weights is None else np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(angles),) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Expected one finite weight per event with a positive sum.")

    weights = weights / weights.sum()
    p_pos = _wigner_p_symbols(*angles[:, :2].T, charge=1)
    p_neg = _wigner_p_symbols(*angles[:, 2:].T, charge=-1)
    return weights @ p_pos / 6, weights @ p_neg / 6, p_pos.T @ (weights[:, None] * p_neg) / 4


def ww_density_matrix_from_moments(f, g, h):
    """Eq. (6.3) as a complex 9x9 matrix in the pair basis |W+ W->, W- varying fastest."""
    # With T^0 = 1, rho = sum_ij c_ij T^i (x) T^j where c = [[1/9, g], [f, h]].
    coefficients = np.zeros((9, 9))
    coefficients[0, 0], coefficients[1:, 0], coefficients[0, 1:] = 1 / 9, f, g
    coefficients[1:, 1:] = h
    basis = np.concatenate([np.eye(3)[None], GELL_MANN])
    return np.einsum("ij,iab,jcd->acbd", coefficients, basis, basis).reshape(9, 9)


def ww_spin_density_matrix(angles, weights=None):
    """Unit-trace estimate of rho from decay angles; eigenvalues can be negative."""
    return ww_density_matrix_from_moments(*wigner_p_moments(angles, weights))


def _lo_coefficients(h):
    """(h_T1, h_T2, h_L2) of Eqs. (6.32), (6.33), (6.35) from h[..., i, j], 0-indexed."""
    # h[..., 0, 5] is the note's h_16.
    return (
        h[..., 0, 5] + h[..., 1, 6] + h[..., 5, 0] + h[..., 6, 1],
        h[..., 3, 3] + h[..., 4, 4],
        h[..., 2, 2] + 3 * h[..., 7, 7],
    )


def per_event_lo_coefficients(angles):
    """Each event's term in the Eq. (6.9) means of h_T1, h_T2 and h_L2, as a dict of arrays."""
    angles = np.asarray(angles, dtype=np.float64)
    if angles.ndim != 2 or angles.shape[1] != 4 or not np.isfinite(angles).all():
        raise ValueError("Expected finite (events, 4) rows of (theta+, phi+, theta-, phi-).")
    p_pos = _wigner_p_symbols(*angles[:, :2].T, charge=1)
    p_neg = _wigner_p_symbols(*angles[:, 2:].T, charge=-1)
    h = p_pos[:, :, None] * p_neg[:, None, :] / 4
    return dict(zip(("h_T1", "h_T2", "h_L2"), _lo_coefficients(h)))


def slide7_spin_density_matrix(h):
    """Leading-order CP-even scalar matrix of Eq. (6.31), built from the measured h."""
    h_t1, h_t2, h_l2 = _lo_coefficients(h)
    transverse, longitudinal, lt, tt = 1 / 4 - h_l2 / 2, 1 / 2 + h_l2, h_t1 / 2, h_t2  # Eq. (K.144)

    rho = np.zeros((9, 9))
    rho[np.ix_(SCALAR_STATES, SCALAR_STATES)] = [
        [transverse, lt, tt],
        [lt, longitudinal, lt],
        [tt, lt, transverse],
    ]
    return rho


def _truth_four_vectors(particles, *, energy_from_mass=False):
    """Lab (px, py, pz, E) of the positive then the negative particle, shape (events, 8)."""
    if particles.ndim != 2 or particles.shape[1] != 2:
        raise ValueError("Expected two truth particles per event.")
    particles = np.take_along_axis(particles, np.argsort(-particles["charge"], axis=1), axis=1)
    if not np.all(particles["charge"] == [1, -1]):
        raise ValueError("Expected one positive and one negative truth particle per event.")

    pt, eta, phi = particles["pt"], particles["eta"], particles["phi"]
    energy = particles["energy"]
    if energy_from_mass:
        energy = np.hypot(pt * np.cosh(eta), particles["mass"])
    vectors = np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), energy], axis=-1)
    return vectors.reshape(-1, 8)


def main() -> None:
    import argparse
    from pathlib import Path

    import h5py
    import matplotlib
    import torch

    from physics.torchBoost import Booster

    parser = argparse.ArgumentParser(description="Plot the truth WW spin density matrix.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("/root/data/danning_h5/h5/PhPy8_HWW_ggF_train.h5"),
        help="HDF5 file with atlas/truth_leptons, atlas/truth_Ws and atlas/eventWeight",
    )
    parser.add_argument("--output-dir", type=Path, help="directory for the plots and NumPy archive")
    args = parser.parse_args()
    output_dir = args.output_dir or (
        Path(__file__).resolve().parents[1] / "outputs" / "density_matrix" / args.data_path.stem
    )

    with h5py.File(args.data_path, "r") as handle:
        events = handle["atlas"]
        leptons = _truth_four_vectors(events["truth_leptons"][...])
        # Stored W energies are sometimes inconsistent; E from (p, m) matches l + nu.
        bosons = _truth_four_vectors(events["truth_Ws"][...], energy_from_mass=True)
        weights = events["eventWeight"][...]

    with torch.inference_mode():
        booster = Booster(torch.from_numpy(leptons), torch.from_numpy(bosons))
        valid, angles = booster.lep_theta_phi_with_validity()
    if not valid.all():
        raise ValueError(f"{(~valid).sum().item():,} events have undefined decay angles.")

    angles = angles.numpy()
    f, g, h = wigner_p_moments(angles, weights)
    rho = ww_density_matrix_from_moments(f, g, h)

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    from notebooks.plottingtool import plot_spin_density_matrices, save_figure

    for part, fig in zip(("real", "imag"), plot_spin_density_matrices(rho)):
        save_figure(fig, output_dir, f"density_matrix_{part}")
        plt.close(fig)
    np.savez_compressed(
        output_dir / "density_matrix.npz",
        rho=rho,
        f=f,
        g=g,
        h=h,
        angles=angles,
        weights=weights,
        beam_frame="lab",
    )

    print(f"{len(angles):,} events from {args.data_path}, weighted by eventWeight (Eq. 6.10).")
    print("Basis: k along W- in the WW frame, lab beam axis, phi = atan2(p.r, p.n).")
    print(
        f"Trace {rho.trace().real:.8f}, max |Im| {np.abs(rho.imag).max():.6f}, "
        f"min eigenvalue {np.linalg.eigvalsh(rho)[0]:.6f}"
    )
    print(f"Saved the plots and coefficients in {output_dir}")


if __name__ == "__main__":
    main()
