import json

import numpy as np
import pytest

from torchtcad import __version__, capabilities, citation, solve_moscap
from torchtcad.cli import main


def test_offline_interfaces(capsys):
    assert main(["cite"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec == citation() and rec["version"] == __version__
    assert rec["license"] == "MIT" and rec["doi"] is None
    assert "DC transistor I-V" in capabilities()["supported"]
    assert main(["cite", "--format", "bibtex"]) == 0
    assert "@software" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kw",
    [
        {"p0_cm3": -1},
        {"enrichment": 3.1},
        {"eot_nm": float("nan")},
        {"eot_nm": True},
        {"decay_debye": 0},
        {"backend": "other"},
        {"model": "unknown"},
    ],
)
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        solve_moscap(**kw)


def test_error_is_not_a_valid_curve(capsys):
    assert main(["moscap", "--eot-nm", "-0.1"]) == 1
    captured = capsys.readouterr()
    assert not captured.out and not json.loads(captured.err)["ok"]


@pytest.mark.parametrize("model", ["base128", "learned24", "learned32"])
def test_numerical_reference(model):
    from torchtcad.model import cpu

    result = solve_moscap(model=model)
    points = result["points"]
    assert len(points) == 33 and result["quality"]["all_steps_converged"]
    assert result["source_sha256"] and result["citation"]["version"] == __version__
    assert (result["weights_sha256"] is None) == (model == "base128")
    a = np.zeros((1, 4))
    truth = (4 * cpu(a, 1024, 6.0) - cpu(a, 512, 6.0)) / 3
    for j, row in enumerate(points):
        assert abs(row["Q_div_Cox_V"] - truth[0, j, 0]) < 1e-4
        assert abs(row["C_div_Cox"] - truth[0, j, 1]) < 0.001
        assert 0 < row["C_div_Cox"] < 1
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_cpu_cli(capsys):
    assert main(["check"]) == 0
    assert json.loads(capsys.readouterr().out)["points"] == 33


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["base128", "learned24", "learned32"])
def test_cuda(name):
    def curve(device):
        points = solve_moscap(model=name, backend=device)["points"]
        return np.array([[r["Q_div_Cox_V"], r["C_div_Cox"]] for r in points])

    np.testing.assert_allclose(curve("cpu"), curve("cuda"), rtol=1e-8, atol=2e-9)
