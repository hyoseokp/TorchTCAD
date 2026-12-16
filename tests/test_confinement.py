from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import electron_mass, hbar

from torchtcad.confinement import box_states, inversion


def test_dirichlet_quantum_well():
    L = 8e-9
    m = 0.916
    width = 240
    ev, y = box_states(np.zeros(width + 1), L / width, m, 3)
    analytical = hbar**2 * np.pi**2 * np.arange(1.0, 4.0) ** 2 / (2 * m * electron_mass * L**2)
    np.testing.assert_allclose(ev, analytical, rtol=2.0e-4)
    np.testing.assert_allclose((y.T @ y) * L / width, np.eye(3), atol=5.0e-12)
    assert np.all(y[[0, -1]] == 0.0)


def test_charge_and_state_count():
    a = inversion([0.5, 0.9], intervals=256, states=20)
    b = inversion([0.9], intervals=256, states=32)
    p, q = a["points"]
    assert p["charge_C_m2"] < q["charge_C_m2"]
    assert q["centroid_nm"] < p["centroid_nm"]
    assert q["charge_C_m2"] == pytest.approx(b["points"][0]["charge_C_m2"], rel=5.0e-6)
    assert sum(sum(group["occupations_m2"]) for group in q["bands"]) * 1.0e-4 == pytest.approx(
        q["electrons_cm2"], rel=1.0e-10
    )
    assert q["residual_C_m2"] < 2.0e-11
    assert q["max_last_fraction"] < 1.0e-5
    with pytest.raises(ValueError):
        inversion([np.nan])
