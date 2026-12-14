from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("hist")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from HH4b.postprocessing import postprocessing as pp

N_EIG = pp.N_PDF_EIGENVECTORS


def _members(central: np.ndarray, eigen_shift: np.ndarray, alphas: tuple | None = None):
    """Member histograms: central, then N_EIG eigenvectors shifted by ``eigen_shift`` (one value
    per bin, all eigenvectors alike), then optionally the two alpha_s members."""
    members = [central] + [central + eigen_shift] * N_EIG
    if alphas is not None:
        members += [central + alphas[0], central + alphas[1]]
    return np.array(members, dtype=float)


def test_pdf_symmhessian():
    central = np.array([10.0, 20.0])
    nom = np.array([11.0, 19.0])
    up, down = pp._pdf_updown(nom, _members(central, np.array([0.1, -0.2])))
    rel = np.sqrt(N_EIG * np.array([0.1, 0.2]) ** 2) / central
    np.testing.assert_allclose(up, nom * (1 + rel))
    np.testing.assert_allclose(down, nom * (1 - rel))


def test_pdf_alphas_envelope():
    # alpha_s members 3 below and 1 above the central: +1 adds to up, 3 to down (in quadrature)
    central = np.array([10.0])
    nom = np.array([10.0])
    up, down = pp._pdf_updown(nom, _members(central, np.array([0.2]), alphas=(-3.0, 1.0)))
    err2_pdf = N_EIG * 0.2**2
    np.testing.assert_allclose(up, nom * (1 + np.sqrt(err2_pdf + 1.0**2) / central))
    np.testing.assert_allclose(down, nom * (1 - np.sqrt(err2_pdf + 3.0**2) / central))


def test_pdf_alphas_one_side():
    # both alpha_s members above the central: no alpha_s term in the down template
    central = np.array([10.0])
    up, down = pp._pdf_updown(central, _members(central, np.array([0.2]), alphas=(0.5, 2.0)))
    err2_pdf = N_EIG * 0.2**2
    np.testing.assert_allclose(up, central * (1 + np.sqrt(err2_pdf + 2.0**2) / central))
    np.testing.assert_allclose(down, central * (1 - np.sqrt(err2_pdf) / central))


def test_pdf_empty_bins_finite():
    central = np.array([0.0, 10.0, 0.0])
    nom = np.array([0.0, 10.0, 1e-3])
    up, down = pp._pdf_updown(nom, _members(central, np.array([0.0, 0.5, 0.0])))
    assert np.isfinite(up).all()
    assert np.isfinite(down).all()
    np.testing.assert_allclose(up[[0, 2]], nom[[0, 2]])
    np.testing.assert_allclose(down[[0, 2]], nom[[0, 2]])


def test_pdf_capped():
    central = np.array([1.0])
    up, down = pp._pdf_updown(central, _members(central, np.array([5.0])))
    np.testing.assert_allclose(up, [2.0])
    np.testing.assert_allclose(down, [0.0])


@pytest.mark.parametrize("n_members", [102, 104, 1])
def test_pdf_member_count(n_members):
    with pytest.raises(ValueError, match="PDF members"):
        pp._pdf_updown(np.ones(2), np.ones((n_members, 2)))


def test_scale_envelope_includes_nominal():
    nom = np.array([10.0, 10.0, 10.0])
    variations = np.array([[11.0, 9.0, 12.0], [12.0, 8.0, 9.0], [10.5, 9.5, 10.5]])
    up, down = pp._scale_envelope(nom, variations)
    np.testing.assert_allclose(up, [12.0, 10.0, 12.0])
    np.testing.assert_allclose(down, [10.0, 8.0, 9.0])
