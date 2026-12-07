from itertools import product

import matplotlib
import numpy as np
import pytest
from matplotlib import pyplot as plt

from notebooks.plottingtool import plot_spin_density_matrices, save_figure
from physics.density_matrix import (
    per_event_lo_coefficients,
    slide7_spin_density_matrix,
    wigner_p_moments,
    ww_spin_density_matrix,
)

matplotlib.use("Agg")

# Spin-1 operators (S_x, S_y, S_z) in the (+, 0, -) basis.
SPIN_RAISE = np.diag([np.sqrt(2), np.sqrt(2)], k=1)
SPIN = np.array(
    [(SPIN_RAISE + SPIN_RAISE.T) / 2, (SPIN_RAISE - SPIN_RAISE.T) / 2j, np.diag([1, 0, -1])]
)


def test_independent_isotropic_directions_give_maximally_mixed_state():
    # The six Cartesian directions integrate all degree-two angular moments.
    cardinal_angles = [(0, 0), (np.pi, 0)] + [(np.pi / 2, i * np.pi / 2) for i in range(4)]
    angles = np.array([pos + neg for pos, neg in product(cardinal_angles, repeat=2)])

    np.testing.assert_allclose(ww_spin_density_matrix(angles), np.eye(9) / 9, atol=1e-14)


def test_density_matrix_agrees_with_spin_one_dual_operators():
    # Build the dual operator from the spin generators independently of the P symbols.
    spin_x, spin_y, spin_z = SPIN
    pos_spin = (3 * spin_x + 4 * spin_z) / 5
    neg_spin = (4 * spin_y - 3 * spin_z) / 5
    pos_dual = 5 * (pos_spin @ pos_spin) + pos_spin - 3 * np.eye(3)
    neg_dual = 5 * (neg_spin @ neg_spin) - neg_spin - 3 * np.eye(3)

    matrix = ww_spin_density_matrix([[np.arccos(4 / 5), 0, np.arccos(-3 / 5), np.pi / 2]])

    np.testing.assert_allclose(matrix, np.kron(pos_dual, neg_dual), atol=1e-14)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-14)
    np.testing.assert_allclose(np.trace(matrix), 1, atol=1e-14)
    assert np.any(matrix.imag)
    assert np.linalg.eigvalsh(matrix).min() < 0


def _decay_matrix(theta, phi, charge):
    """V-A decay matrix of Eq. (K.7): projector on spin = charge along the lepton direction."""
    direction = [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    spin = np.einsum("k...,kab->...ab", direction, SPIN)
    return (spin @ spin + charge * spin) / 2


def test_exact_angular_distribution_recovers_random_density_matrix():
    # Gauss-Legendre in cos(theta) and uniform phi integrate these harmonics exactly.
    cos_theta, cos_weights = np.polynomial.legendre.leggauss(6)
    theta, phi = np.meshgrid(np.arccos(cos_theta), np.arange(8) * np.pi / 4, indexing="ij")
    theta, phi, solid_angle = theta.ravel(), phi.ravel(), np.repeat(cos_weights, 8) * np.pi / 4

    rng = np.random.default_rng(0)
    amplitudes = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
    rho = amplitudes @ amplitudes.conj().T
    rho /= np.trace(rho)
    pos_decay, neg_decay = _decay_matrix(theta, phi, 1), _decay_matrix(theta, phi, -1)
    probability = np.einsum("acbd,mba,ndc->mn", rho.reshape(3, 3, 3, 3), pos_decay, neg_decay).real
    weights = np.outer(solid_angle, solid_angle) * probability

    points = np.column_stack([theta, phi])
    pairs = np.broadcast_arrays(points[:, None], points[None])
    angles = np.concatenate(pairs, axis=-1).reshape(-1, 4)
    np.testing.assert_allclose(ww_spin_density_matrix(angles, weights.ravel()), rho, atol=1e-13)


def test_weights_act_like_repeated_events():
    angles = np.array([[0.3, 1.0, 2.0, -0.5], [1.2, -2.0, 0.4, 2.5]])

    np.testing.assert_allclose(
        ww_spin_density_matrix(angles, [2, 1]),
        ww_spin_density_matrix(angles[[0, 0, 1]]),
        atol=1e-14,
    )


@pytest.mark.parametrize("weights", [[1.0], [1.0, np.nan], [1.0, -1.0]])
def test_density_matrix_rejects_bad_weights(weights):
    with pytest.raises(ValueError, match="weight"):
        ww_spin_density_matrix(np.zeros((2, 4)), weights)


@pytest.mark.parametrize("angles", [np.empty((0, 4)), np.zeros((2, 3)), np.zeros(4)])
def test_density_matrix_rejects_empty_or_wrongly_shaped_inputs(angles):
    with pytest.raises(ValueError, match="nonempty"):
        ww_spin_density_matrix(angles)


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf])
def test_density_matrix_rejects_nonfinite_angles(nonfinite):
    with pytest.raises(ValueError, match="finite"):
        ww_spin_density_matrix([[0, nonfinite, 0, 0]])


def test_slide7_matrix_reconstructs_real_scalar_spin_state():
    amplitudes = np.zeros(9)
    amplitudes[[2, 4, 6]] = [1, -3, 1]

    # Gell-Mann moments of (|+-> - 3 |00> + |-+>) / sqrt(11).
    h = np.zeros((8, 8))
    h[[0, 1, 5, 6], [5, 6, 0, 1]] = -3 / 22
    h[3, 3] = h[4, 4] = 1 / 22
    h[2, 2], h[7, 7] = 9 / 44, 5 / 132

    np.testing.assert_allclose(slide7_spin_density_matrix(h), np.outer(amplitudes, amplitudes) / 11)


def test_per_event_coefficients_average_to_the_slide7_values():
    rng = np.random.default_rng(3)
    angles = np.column_stack(
        [
            np.arccos(rng.uniform(-1, 1, 200)),
            rng.uniform(-np.pi, np.pi, 200),
            np.arccos(rng.uniform(-1, 1, 200)),
            rng.uniform(-np.pi, np.pi, 200),
        ]
    )
    rho = slide7_spin_density_matrix(wigner_p_moments(angles)[2])
    expected = {"h_T1": 2 * rho[2, 4], "h_T2": rho[2, 6], "h_L2": rho[4, 4] - 0.5}

    estimates = per_event_lo_coefficients(angles)
    assert set(estimates) == set(expected)
    for name, values in estimates.items():
        assert values.shape == (200,)
        np.testing.assert_allclose(values.mean(), expected[name])
    with pytest.raises(ValueError, match="finite"):
        per_event_lo_coefficients([[0.1, np.nan, 0.2, 0.3]])


def test_density_matrix_plot_shares_scales_and_saves_pdf(tmp_path):
    truth = np.eye(9) / 9
    reco = ww_spin_density_matrix([[0, 0, np.pi / 2, np.pi / 2]])
    real_fig, imag_fig = plot_spin_density_matrices(truth, reco)
    try:
        assert len(real_fig.axes) == len(imag_fig.axes) == 3
        truth_real, reco_real = [axis.images[0] for axis in real_fig.axes[:2]]
        truth_imag, reco_imag = [axis.images[0] for axis in imag_fig.axes[:2]]
        assert truth_real.norm is reco_real.norm is truth_imag.norm is reco_imag.norm
        limit = max(np.abs(truth).max(), np.abs(reco.real).max(), np.abs(reco.imag).max())
        assert truth_real.get_clim() == (-limit, limit)
        np.testing.assert_array_equal(truth_real.get_array(), truth.real)
        np.testing.assert_array_equal(reco_real.get_array(), reco.real)
        np.testing.assert_array_equal(truth_imag.get_array(), truth.imag)
        np.testing.assert_array_equal(reco_imag.get_array(), reco.imag)
        for fig, part in [(real_fig, "real"), (imag_fig, "imag")]:
            path = save_figure(fig, tmp_path, f"density_matrix_{part}")
            assert path.read_bytes().startswith(b"%PDF")
    finally:
        plt.close(real_fig)
        plt.close(imag_fig)
