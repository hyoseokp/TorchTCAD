"""Physical postprocessing and continuation regression checks."""

import numpy as np
import pytest

from torchtcad import example, simulate
from torchtcad.fields import cut_current, vectors
from torchtcad.inverse import NAMES, structure


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_resistor_uniform_field_and_flux(dim):
    r = simulate(example("resistor", dim=dim), [{"drain": 0.1}])
    field = vectors(r.mesh, r.fields[0])
    assert field["J_A_cm2"].shape == (r.mesh.n, dim)
    np.testing.assert_allclose(field["E_V_m"][:, 0], -0.1 / 500.0e-9, rtol=1.0e-9)
    np.testing.assert_allclose(
        field["J_A_cm2"][:, 0], -r.current()[0] / (100.0 * 60.0 * 1.0e-14), rtol=1.0e-8
    )
    if dim > 1:
        assert np.max(abs(field["J_A_cm2"][:, 1:])) < 1.0e-7
    for x in [0.0, 175.0, 455.0]:
        np.testing.assert_allclose(cut_current(r, x)["total_A"], -r.current(), rtol=1.0e-8)
    with pytest.raises(ValueError):
        cut_current(r, 500.0)


def test_flux_cut_3d():
    r = simulate(example("gaa", resolution=0.52), [dict(gate=0.6, drain=0.42)], strict=True)
    assert r.ok
    for x in (4.0, 20.0, 37.0):
        np.testing.assert_allclose(cut_current(r, x)["total_A"], -r.current(), rtol=1.0e-7)


def test_extrapolation_voltage_path():
    d = example("double_gate", resolution=0.55)
    spec = [dict(gate=q, drain=0.3) for q in (0.2, 0.24, 0.3, 0.35, 0.4, 0.45, 0.38, 0.33)] + [
        dict(gate=0.33, drain=0.12)
    ]
    one = simulate(d, spec, strict=True)
    two = simulate(d, spec, predictor="extrapolate", strict=True)
    assert two.stats["quadratic_predictors"] >= 1
    np.testing.assert_allclose(one.current(), two.current(), rtol=2e-7, atol=1.0e-18)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_low_current_conservation_regression(backend):
    from scipy.stats import qmc

    from torchtcad.splg import RANGES

    sample = qmc.Sobol(4, scramble=True, seed=410839).random_base2(5)[10]
    x = RANGES[:, 0] + sample * (RANGES[:, 1] - RANGES[:, 0])
    dev = structure(0.68, **dict(zip(NAMES, x)))
    a = simulate(
        dev,
        [dict(drain=0.7)],
        learned=True,
        closure="balanced",
        strict=True,
        backend=backend,
        predictor="extrapolate",
        atol=2.0e-10,
        rtol=1.0e-10,
    )
    assert a.points[0]["kcl_A"] < 1.0e-20
    assert a.current()[0] == pytest.approx(7.989281657e-14, rel=1.0e-7, abs=1.0e-21)
    assert a.options.rtol == 1.0e-10
