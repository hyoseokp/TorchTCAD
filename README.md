# TorchTCAD

[![Check installed packages](https://github.com/hyoseokp/TorchTCAD/actions/workflows/test.yml/badge.svg)](https://github.com/hyoseokp/TorchTCAD/actions/workflows/test.yml)
[Install](https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/install.txt) · [Release files](https://github.com/hyoseokp/TorchTCAD/releases) · [Agent guide](AGENTS.md) · [MCP setup](docs/AGENT_QUICKSTART.md) · [Citation](CITATION.cff) · [SPLGTCAD](https://github.com/hyoseokp/SPLGTCAD)

**TorchTCAD** solves semiconductor device equations on CPU and NVIDIA CUDA. Define a geometry, generate a mesh, run DC and AC sweeps, inspect fields and verify the result from Python, a terminal or the local workbench.

**0.4.0 · alpha research release.** Validate the physical model and mesh independently for your process. The templates are illustrative. No proprietary PDK or commercial solver is required.

![TorchTCAD Studio with a three-dimensional nanosheet and a saved current sweep](docs/images/TorchTCAD_Studio.png)

## First run

Use a clean Python 3.10 or later environment. This command checks the SHA-256 of each project wheel. It resolves third-party dependencies with pip.

~~~console
python -m pip install -r https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/install.txt
torchtcad capabilities
torchtcad qualify
torchtcad run gaa --strict --frequencies 1000000 -o my-gaa
torchtcad verify my-gaa
torchtcad cite --format bibtex
~~~

[Download the tested MCP configuration](https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/mcp.github.json) for uvx or [read the CLI guide](docs/AGENT_QUICKSTART.md).

Start on CPU. For the workbench install `torchtcad[studio,io]` and run `torchtcad studio --open --port 0`. For NVIDIA CUDA install `torchtcad[cuda12]`, run `torchtcad doctor` and require both the CUDA and cuDSS checks to pass. For local MCP tools install `torchtcad[mcp]` and start `torchtcad mcp`. See the [agent instructions](AGENTS.md) for return codes, acceptance checks and provenance.

## Three-sheet GAA devices

The new [GAA3D workflow](docs/GAA3D.md) resolves the source, drain, three Si sheets, explicit dielectrics, spacers and substrate on one tetrahedral grid. Switch between a connected body and buried oxide. Inspect terminal and lateral substrate currents separately. Optional leakage models couple local Hurkx interband generation and WKB electron transfer to the same DC solution.

~~~console
torchtcad gaa3d --grid tiny --leakage both --drain 0.05 --gate 0 0.05 --fields -o stack-run
torchtcad verify stack-run
torchtcad export stack-run --all-points -o stack.html
~~~

Open stack.html to rotate the device, change bias and sample the central section. In Studio select **Full 3D GAA**. For a connected bulk device select the tunneling models and PTS doping. For an isolated body select a StackDG operator. Use the CLI for the full 2,592,483-element case.

![GAA3D geometry, field and signed terminal currents](docs/images/gaa3d.png)

[Download the offline GAA3D viewer](https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/GAA3D.html) and open it locally. The file includes the simulated fields and works without a server.

These DC research models have no process certification. The legacy stack, single-sheet, nanowire and AC examples remain available.

## Three-sheet adjoint design

Differentiate current, charge and internal DC fields on a fixed mesh topology. The [design guide](docs/ADJOINT.md) covers PyTorch, gate leakage, body current, geometry gradients and independent verification. In Studio select **Inverse design** and choose a three-sheet family.

~~~console
torchtcad stack-design --gradients --grid tiny --leakage both -o sensitivity.json
torchtcad stack-design --grid coarse --leakage both --backend cuda --reference-grid control -o design.json
~~~

[Compare designs offline](https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/AdjointGAA.html) · [Numerical checks and limitations](docs/ADJOINT_RESULTS.md) · [Reproduction script](benchmarks/stack_adjoint.py)

![Direct 3D sweeps of initial and refined geometries](docs/images/adjoint-curves.png)

## Installing a source checkout


Use a fresh environment with Python 3.10 or later. An installation from the extracted source is self-contained apart from the packages installed by pip.

```console
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` in Bash.

```console
python -m pip install ".[studio,io]"
torchtcad doctor
torchtcad qualify
torchtcad example gaa -o sheet.json
torchtcad validate sheet.json
torchtcad run sheet.json --frequencies 1000000 --strict -o run1
torchtcad verify run1
torchtcad studio --open --port 0
```

To use NVIDIA CUDA, install the optional runtime and check both the compiled kernel and the sparse solve.

```console
python -m pip install ".[cuda12]"
torchtcad doctor
torchtcad qualify --backend cuda
torchtcad run sheet.json --backend cuda --frequencies 1000000 --strict -o run2
torchtcad compare run2 run1
torchtcad replay run1 --backend cuda -o replay1
```

The driver is supplied by the host. The optional CUDA 12 adapter targets cuDSS 0.7.1. Select `--backend cuda` explicitly in scripts. A missing CUDA dependency causes an error. The CPU extras `pardiso`, `io`, `torch`, `mcp`, `test`, `reference` and `webtest` enable separate workflows. The default package imports without PyTorch.

## What it solves

| Capability | Implementation |
| --- | --- |
| Geometry | Parameterized PN junction, MOS capacitor, resistor, planar MOSFET, double gate, FinFET, nanosheet GAA, shared-contact stacked sheets and [cylindrical nanowires](docs/NANOWIRE.md) |
| Mesh | Graded orthogonal cells with interface alignment, explicit dielectrics, holes and geometry masks. First-order simplex mesh import through Gmsh physical groups |
| Physics | Poisson, electron and hole continuity, Scharfetter–Gummel flux, doping and field mobility, SRH, Auger, radiative generation and recombination, fixed interface charge |
| Boundaries | Ohmic, finite carrier exchange, ideal metal, effective oxide capacitance and insulating surfaces |
| Optional coupled equations | Fermi–Dirac statistics, density-gradient and Bohm quantum confinement terms, and a Python example of dynamic trapping |
| DC and AC | Adaptive bias continuation, small-signal admittance matrix, differential charge, gate capacitance, current and potential fields |
| CUDA | NVRTC kernels for face fluxes, Jacobian assembly, scaling, update and line search. GPU sparse factorization with cuDSS |
| Parallel execution | Independent cases across local or SSH workers. Experimental domain decomposition for one classical DC solve |
| Differentiation | Terminal adjoints for classical and coupled statistical/quantum current and charge, constrained optimization, calibration and an optional PyTorch first-order binding |
| Outputs | JSON, CSV, NPZ, VTU, HDF5, Newton log, integrity manifest, paired refinement checks, replay and resumable batches |

## Python

```python
from torchtcad import example, simulate, sweep
from torchtcad.fields import cut_current
from torchtcad.metrics import metrics

device = example("gaa", length_nm=20, width_nm=15, height_nm=6)
path = sweep("gate", 0, 0.7, 29, fixed={"drain": 0.7})
r = simulate(device, path, backend="cpu", frequencies=[1e6], strict=True)
print(metrics(r))
print(r.current("drain")[-1], r.charge("gate")[-1])
print(cut_current(r, 20.0)["total_A"][-1])
r.save("nanosheet-run")
```

Lengths in decks use nm and doping uses cm⁻³. A positive terminal current flows into the device. Terminal charge is in C, voltage in V and capacitance in F. Planar devices have a specified extrusion width. Device currents are absolute and are never silently divided by this width.

## Studio and datasets

Run `torchtcad studio --open`. Studio is a local, single-user interface on loopback. The starting view contains archived CUDA results. Editing a device invalidates the displayed solution. Inspect the mesh, launch a new solve, inspect cuts or bias points and export the saved job. The **Validation** tab separates measured planar data, numerical mesh comparisons and hardware timings.

```console
torchtcad run src/torchtcad/examples/idvd.json --backend cuda --strict -o output-family
torchtcad export output-family --out drain.vtu
torchtcad export output-family --out curves.h5
torchtcad batch src/torchtcad/examples/batch.json --devices cuda:0 -o study
torchtcad combine study -o curves.csv
```

Repeat the batch command with the same directory and engine to resume. The collector excludes missing, unverified and quarantined cases. Use a fresh run directory for ordinary solves. See [workflows](docs/WORKFLOWS.md) for calibration, custom equations, remote ranks, Python integration and dataset details.

## Mesh convergence and inverse design

The base solver includes the frozen reference operators for its low-level API and Studio. The separate [SPLGTCAD package](https://github.com/hyoseokp/SPLGTCAD) owns the Nanosheet API, the splgtcad command and its agent tools. It installs the compatible TorchTCAD dependency automatically.

```console
torchtcad refine gaa --resolutions 0.68 1 1.55 2.25 --backend cuda --rtol 0.02 -o grids
torchtcad inverse --backend cuda --verify-resolution 2.25 -o design
python -m pip install -r https://github.com/hyoseokp/SPLGTCAD/releases/download/v0.4.0/install.txt
splgtcad info
splgtcad check --backend cuda --closure balanced
splgtcad solve --backend cuda --closure sweep --drain 0.35 --ac -o learned-ac
splgtcad inverse --backend cuda --closure balanced --geometry-only --verify-resolution 2.25 -o shape
splgtcad inverse --backend cuda --closure balanced --objective delay --verify-resolution 2.25 -o delay
```

Refinement may exit with status 2 if one observable changes more than the stated tolerance. Review the per-terminal evidence. The inverse command uses a 270-node design grid by default and checks the selected endpoints with the correction disabled on a denser grid. The optional delay objective uses a static gate-charge change divided by drive current at fixed drain bias. It does not measure a circuit propagation delay.

**Always check the [model card](MODEL_CARD.md) before choosing a learned operator.** The single-sheet operators cover one synthetic family with fixed area, total length and EOT. StackDG covers a separate isolated 300 K three-sheet family. They reject devices outside their supported domain. The standalone 1D MOS-capacitor demonstration remains available through `torchtcad moscap` and `torchtcad check`.

## Data generation example

The [geometry dataset guide](docs/GEOMETRY_DATA.md) describes 256 silicon GAA structures with five independently varied physical dimensions. Direct DC and 1 MHz AC labels use 3,311 nodes. The optional browser compares their curves and selectable rank statistics. The geometry-only learning dataset has a wider parameter domain than the fixed-area neural correction models.

## Citation

Park, Hyoseok (2026). *TorchTCAD*, version 0.4.0. [GitHub release](https://github.com/hyoseokp/TorchTCAD/releases/tag/v0.4.0). Use the [BibTeX entry](CITATION.bib) or the command line to record the release that produced your data.

## Verification and reuse

- [Migration and solver comparison](docs/MIGRATION.md) and [release notes](CHANGELOG.md)
- [Numerical formulation](docs/PHYSICS.md) and [operating guide](docs/WORKFLOWS.md)
- [Benchmark definitions and reproduction](docs/BENCHMARKS.md)
- [Instructions for scientific agents](AGENTS.md) and [contribution guide](CONTRIBUTING.md)
- [CITATION.cff](CITATION.cff), [BibTeX](CITATION.bib) and [component licenses](NOTICES.md)

Use `torchtcad capabilities` for a machine-readable scope and `torchtcad cite` for the installed version. No DOI has been assigned to this release. If you use the bundled measured-data excerpts, also acknowledge the IHP Open PDK authors and identify the upstream revision.
