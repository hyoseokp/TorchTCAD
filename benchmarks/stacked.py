"""Explicit EOT/metal multi-sheet test cases on shared S/D contacts."""

from pathlib import Path

from torchtcad import example, simulate
from torchtcad.metrics import metrics
from torchtcad.results import verify


def run(res, folder, backend):
    d = example("stack", sheets=3, resolution=res)

    def info(v):
        if v["kind"] == "point":
            print(res, v["V"]["gate"], v["I_A"]["drain"], v["accepted"], flush=True)

    if Path(folder).exists():
        verify(folder)
        return
    r = simulate(d, backend=backend, frequencies=[1.0e6], progress=info)
    print(res, r.mesh.n, r.ok, metrics(r), flush=True)
    r.save(folder)


if __name__ == "__main__":
    for res in [0.5, 1.0, 1.6]:
        run(res, "validation/stack" + str(res), "cuda")
