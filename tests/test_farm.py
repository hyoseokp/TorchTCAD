import io

import numpy as np
import pytest

from torchtcad import batch, example, load, simulate
from torchtcad.dataset import combine
from torchtcad.distributed import recv, send


def test_rank_protocol():
    stream = io.BytesIO()
    a = np.arange(17, dtype=np.uint8)
    count = send(stream, "sweep", dict(deck=a))
    stream.seek(0)
    cmd, packet, n = recv(stream)
    assert cmd == "sweep" and count == n
    np.testing.assert_array_equal(packet["deck"], a)
    stream.seek(0)
    with pytest.raises(ValueError):
        recv(stream, limit=10)


def test_dynamic_two_ranks(tmp_path):
    m = dict(
        template="resistor",
        parameters={"dim": 1},
        grid={"length_nm": [100.0, 200.0, 300.0, 400.0]},
        options={"keep_fields": True},
        frequencies_Hz=[1.0e4],
    )
    r = batch(m, tmp_path, devices=["cpu", "cpu"], dynamic=True)
    assert r["dynamic"] and r["accepted"] == 4 and r["failures"] == 0, r
    assert len(r["slots"]) == 2 and sum(s["cases"] for s in r["slots"]) == 4
    for row in r["records"]:
        case = load(tmp_path / row["id"])
        assert case.ok and len(case.fields) == 5 and len(case.ac) == 5
        a = simulate(example("resistor", dim=1, length_nm=(row["index"] + 1) * 100.0))
        np.testing.assert_allclose(case.current(), a.current(), rtol=1.0e-8, atol=1.0e-18)
    assert batch(m, tmp_path, devices=["cpu", "cpu"], dynamic=True)["cache_hits"] == 4
    assert combine(tmp_path, tmp_path / "curves.csv")["exported_rows"] == 20


def test_rank_failure_is_recorded(tmp_path):
    class Offline:
        def __init__(self, identifier):
            raise RuntimeError("unavailable")

    m = dict(template="resistor", parameters={"dim": 1})
    r = batch(m, tmp_path, devices=["cpu"], connect=Offline)
    assert r["failures"] == 1 and r["slots"][0]["error"] == "unavailable"
    with pytest.raises(ValueError):
        combine(tmp_path, tmp_path / "failure.csv")
    assert batch(m, tmp_path)["accepted"] == 1
