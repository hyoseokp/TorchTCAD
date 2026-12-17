# Using the workbench, CLI and Python API

## Installation

The source uses a src layout. Install it from its top-level directory. To run the reference studies use a supported 64-bit Python. Windows 11 with Python 3.12 and Linux under WSL2 with Python 3.10 have been exercised. Check the release report for the exact optional packages that ran. A Linux CI definition is included. Other platforms require local verification.

```console
python -m pip install ".[studio,io,mcp,cuda12]"
python -m torchtcad doctor
python -m torchtcad check --backend cuda
```

On CPU omit the cuda12 extra and use the default backend. PARDISO is optional. The basic CPU path uses SciPy and Numba. The first call may compile kernels. The CUDA extra includes a particular cuDSS ABI and CUDA 12 runtime packages. It does not install the system driver. Both the CUDA and cuDSS probes in the doctor output must succeed for a full GPU solve. The `check` command exercises the older capacitor kernel. For a device test also run `torchtcad run pn --strict -o diode`.

Windows users can launch **Launch Studio.cmd**. On Linux run `sh "Launch Studio.sh"`. They set up an isolated directory on first use if no compatible runtime is provided. A network connection may be needed to install dependencies. An existing installation can be selected with the TORCHTCAD_PYTHON environment variable pointing to that Python executable. Set TORCHTCAD_CPU_ONLY to 1 for a CPU-only first setup. The server binds to loopback with a free port. Keep the terminal open while working. Stop it with Ctrl+C. No user account, public web service or cloud credential is needed.

## Studio

1. **Device** opens a saved 3D transfer sweep. Select geometry, mesh, potential, carrier concentration, quasi-Fermi potential, electric field or current-density magnitude. Drag to rotate, roll the wheel to zoom and use a section plane and slice slider for interior data. Select a voltage with the chart, table or slider. Electrode thicknesses in the schematic view are illustrative.
2. Select a device family and edit its parameters. The mesh check constructs the actual numerical mesh. Open **Deck** to inspect or replace a JSON deck. The server does not execute scripts in a deck. A preview does not imply a converged solution.
3. Choose CPU or CUDA and run the sweep. Review the Newton log, current balance and AC table. Export the full result ZIP for unrounded data. The visible CSV is for inspection. The complete AC matrices are in the run JSON and the full AC CSV.
4. **Inverse design** has examples for the classical search, a learned search, fixed gate offset and the charge/current objective. Each compares a selected structure against the same initial device. Change the constraints to start a new solve. Both final geometries are checked with learning disabled. The archive buttons load earlier results and their original constraints.
5. **Datasets** sweeps one template parameter. Use the CLI for multiple variables, sharding, retries, large fields or multiple hosts. **Validation** contains the recorded numerical and experimental comparisons. All plots in this tab are from saved data.
6. **Runs** reopens persisted jobs. The default directory is `torchtcad-runs` under the working directory. Use `torchtcad studio --root study --port 0 --open` to select another. The offline HTML is a read-only reference. It cannot execute Python or control a GPU.

The local UI limits mesh size, output volume and bias count to keep one desktop responsive. For a large sweep run `--no-fields` from the CLI and save selected operating states separately. Treat a stopped or cancelled job as incomplete.

## Deck anatomy

The editable JSON format is `torchtcad.device/1`. Use `torchtcad example stack -o stack-expanded.json` to expand an example. Compact inputs such as the following construct the full geometry deterministically.

```json
{
  "template": "gaa",
  "parameters": {
    "length_nm": 20, "height_nm": 6, "width_nm": 15,
    "eot_nm": 1, "channel_intervals": 8, "resolution": 1
  },
  "temperature_K": 300,
  "model": {"mobility": "doping", "vsat": true, "srh": true},
  "sweep": {
    "terminal": "gate",
    "values": [0.0, 0.2, 0.4, 0.6, 0.7],
    "fixed": {"drain": 0.7}
  }
}
```

A sweep can also be a list of voltage dictionaries. Each describes one complete requested bias and unspecified electrodes take zero voltage. For a two-dimensional I–V surface use separate constant-drain transfer sweeps. This avoids combining different drain voltages into a single threshold extraction.

### Geometry and material rules

- The axes of a structured device are strictly increasing arrays in nm. A range and maximum step can also be specified, as in [custom.json](../src/torchtcad/examples/custom.json). The Python axis helper accepts segments with an endpoint, number of intervals and optional last-to-first interval ratio.
- A region has a unique name, material and bounds. A null bound spans that axis. Later regions replace earlier ones inside overlaps. The reserved material `void` removes cells. First-order contacts select exposed facets using an oriented axis, optional window, region or location. Matching names combine surface patches into one electrical terminal.
- Semiconductor parameters include relative permittivity, intrinsic density, carrier mobility and SRH lifetimes. Extend a known material with `base`. Use `intrinsic_shift_V` for a specified intrinsic-level displacement and verify junction behavior independently. Doping profiles support constant, Gaussian, tanh, erfc and explicit nodal values. Use `combine: "replace"` only where existing profiles should be cleared.
- Use `model.statistics = "fermi"` for parabolic Fermi–Dirac carrier statistics. An optional dictionary under `model.quantum` specifies `method`, `mass_n`, `mass_p`, `axes` and `penetration_nm`. The gate surface or explicit dielectric must exist for finite penetration. See [moscap.json](../src/torchtcad/examples/moscap.json).
- Set a fixed charge density in elementary charges per cm² using `fixed_charge_cm2` on the EOT contact or `model.interface_charge_cm2` on resolved dielectric interfaces. The latter can be a number or a map from insulator material name to density. Use one convention per physical interface.
- A Schottky contact specifies `surface_potential_V`, `sn_cm_s` and `sp_cm_s`. These are phenomenological exchange parameters. This release has no barrier-lowering or field-emission solver.

### Import an existing Gmsh mesh

```python
from torchtcad.unstructured import from_gmsh
from torchtcad import simulate

bar = from_gmsh(
    "bar.msh",
    {"Silicon": {"material": "Si", "doping_cm3": 1e17}},
    {"Left": {"name": "source", "kind": "ohmic"},
     "Right": {"name": "drain", "kind": "ohmic"}},
    length_unit_nm=1.0,
)
result = simulate(bar, [{"drain": 0.05}], strict=True)
```

The names must correspond to physical groups. The importer uses meshio. Use first-order simplices and consistent orientation with a monotone assembled dual. Dimensions supplied in µm require `length_unit_nm=1000`. The source tests build a minimal example. Arbitrary CAD repair and automatic remeshing of a nonmonotone tetrahedral grid are outside the current implementation.

## Physics extensions

```python
import numpy as np
from torchtcad import example, simulate
from torchtcad.laws import Mobility, Rate, Traps

d = example("double_gate", resolution=0.5)
bias = [{"gate": 0.3, "drain": 0.05}]
mobility = Mobility(lambda a, b: (0.90, 0.95))
rate = Rate(lambda p: 1e-14 * (p.n_cm3 * p.p_cm3 - 1e20))
curve = simulate(d, bias, models=[mobility, rate], strict=True)
traps = simulate(d, bias, extra_equation=Traps, frequencies=[1e6])
```

The example rate is illustrative for a fixed intrinsic concentration at 300 K. A bulk rate is in cm⁻³ s⁻¹. Rates on a named contact or a resolved insulator interface use cm⁻² s⁻¹. A mobility callback returns positive electron and hole multipliers for each edge. Keep it symmetric under endpoint exchange and independent between rows. Local numerical differences are taken only for the callback.

`ContactFlux("source", law)` replaces particle exchange at a named Schottky electrode. The law receives densities and electrode-referenced potentials and returns two outward particle fluxes in cm⁻² s⁻¹. Changing the electrostatic contact equation requires a separate boundary implementation. Python extensions are trusted local code. Preserve the exact callback source alongside the result because JSON cannot reconstruct it.

The Traps class demonstrates an additional implicit state equation. A Python extension provides variable count, initialization and state coupling in `prepare`, the added residual and Jacobian blocks in `matrices`, free indices, field output and optionally dynamic storage. For AC, also supply the consistent mass matrix or decline that analysis. Test the full Jacobian against directional differences and verify the terminal responses before using a new equation. A general extension block and the built-in density-gradient block cannot currently be combined.

## Dataset and cluster execution

```console
torchtcad batch src/torchtcad/examples/batch.json --devices cuda:0 cuda:1 --dynamic -o grid
torchtcad combine grid -o training.csv
torchtcad batch src/torchtcad/examples/batch.json --devices cuda:0 clusterB/cuda:0 -o paired
```

Use only SSH aliases on trusted machines with an already verified host key and the same installed sources. The remote noninteractive PATH must resolve `torchtcad`. Persistent workers receive numerical decks and their run files return to the coordinator. The protocol does not transmit arbitrary Python callbacks. No listening rank server is required. Use `--dynamic` on uneven local hardware. Static workers can be faster for very small batches. Set `--shards 4 --shard 0` through `--shards 4 --shard 3` on peers with a shared filesystem that supports hard links for the common dataset lock.

A batch stores one case per hash of the data configuration and full device. The same engine and inputs can resume a partially completed directory. Each case includes its own manifest. Receipts capture failures separately. A checksum mismatch is an error. Preserve damaged records for investigation and start a clean directory for a replacement run if necessary. `combine` rejects incomplete collections by default. `--allow-partial` explicitly reports skipped cases. Group your machine-learning split by device identity or design family before splitting individual voltage points.

```console
torchtcad run gaa --linear schur --ranks cuda:0 clusterB/cuda:0 -o split
```

This experimental mode partitions one Newton linear system. The coordinator assembles the global matrix and solves the dense separator. The workers factor the independent interiors and perform back substitution. The interface can become memory- or communication-limited. Measure a single-GPU baseline first. This mode covers classical DD. AC and added equation blocks have separate solver requirements.

## Calibration and differentiation

A calibration file has `parameters` and `curves`. Each parameter has a lower bound, starting value and upper bound. Dotted paths address scalar deck attributes. Each curve contains a name, device, terminal, bias list, measurement vector, a positive scaling floor in physical units and a fit or test split. The optional type is `current` or `charge`. The objective uses signed inverse-hyperbolic-sine residuals so that zero current is valid. A custom Python builder can link parameter values across device shapes.

```console
torchtcad calibrate src/torchtcad/examples/calibration.json -o fitted
```

The supplied calibration control has synthetic measurements. Inspect near-bound parameters, the normalized Jacobian singular values, test-set error and mesh sensitivity. A full-rank local Jacobian alone does not prove that fitted parameters are physical. [The IHP family example](../benchmarks/ihp_family.py) uses the Python builder for a multi-length fit.

```python
import torch
from torchtcad.torch import NanosheetLayer

x = torch.tensor([20.0, 6.0, 0.0, -0.08], dtype=torch.float64, requires_grad=True)
model = NanosheetLayer(gate_V=(0.0, 0.7), learned=True, closure="balanced")
y = model(x)
objective = -torch.log(y[1, 0]) + 0.25 * torch.log(y[0, 0])
objective.backward()
print(model.variables, x.grad)
```

The last input dimension is gate length, sheet height, signed underlap and gate offset. Outputs are drain current and gate charge in that order. A leading batch is supported with sequential solves. Backpropagation contracts terminal adjoints with the upstream gradient. It does not support second derivatives or differentiation with respect to arbitrary mesh topology. Use `backend="cuda"` to request CUDA even with a CPU input tensor. CUDA tensors must be on the first visible device. For a different fixed-topology device, provide a builder and perturbation sizes to DeviceLayer. The added statistical and confinement states are differentiated jointly with the potential and log activities. See [the nanowire workflow](NANOWIRE.md).

## Acceptance and export

- `verify` checks hashes, device identity, point counts, terminal values and charge/current acceptance. It verifies consistency with the stored manifest. It does not verify the identity of whoever created an archive.
- `replay` takes the actual voltages from the saved run, including explicit Python paths, checks the active weights and re-solves the data. It reports whether the source digest changed. A stored custom callback requires reconstruction by the developer.
- `refine` expects a compact template or template name. For a custom device call `torchtcad.convergence.refinement` with a Python mesh factory. Specify `consecutive=2` to require the last two successive refinements to pass. The default comparison checks every terminal current and charge and every available Y entry with a mixed absolute and relative threshold.
- `export` selects the named point for VTU. HDF5 contains the complete run. Inspect fields in ParaView with coordinates in nm. NPZ files use ordinary numeric arrays and load with pickle disabled.
- A transfer curve needs a fixed drain voltage and distinct gate values. Threshold uses log interpolation at 100 nA per device. Subthreshold swing is a positive-slope linear fit over 1 pA to 1 nA requiring three or more points and a span above half a decade. Set these thresholds explicitly when comparing a different device width or measurement convention.

## Full GAA and leakage

Use [GAA3D](GAA3D.md) for DC examples on three shared-contact sheets. The connected and isolated substrate models are different from the earlier stack template.
