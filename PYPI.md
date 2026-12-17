# TorchTCAD

[GitHub](https://github.com/hyoseokp/TorchTCAD) · [Agent instructions](https://github.com/hyoseokp/TorchTCAD/blob/main/AGENTS.md) · [Physical models](https://github.com/hyoseokp/TorchTCAD/blob/main/docs/PHYSICS.md) · [Validation](https://github.com/hyoseokp/TorchTCAD/blob/main/docs/BENCHMARKS.md) · [Cite](https://github.com/hyoseokp/TorchTCAD/blob/main/CITATION.cff)

**TorchTCAD** solves semiconductor device equations on CPU and NVIDIA CUDA in double precision. It includes drift–diffusion, DC I–V, multi-terminal AC, C–V, physical fields, terminal adjoints and a local device workbench. Start with a PN junction, a planar MOSFET, FinFET, stacked nanosheets or a cylindrical gate-all-around wire.

## Install and check

```console
python -m pip install torchtcad
torchtcad capabilities
torchtcad qualify
torchtcad run gaa --strict --frequencies 1000000 -o my-gaa
torchtcad verify my-gaa
torchtcad cite --format bibtex
```

Use a new result folder per solve. The CPU controls run locally against bundled numerical data. The first call can take longer while operators compile. The optional extras support distinct workflows.

```console
python -m pip install "torchtcad[studio,io]"
torchtcad studio --open --port 0
python -m pip install "torchtcad[cuda12]"
torchtcad doctor
torchtcad qualify --backend cuda
```

Install `torchtcad[mcp]` for a local stdio MCP server and `torchtcad[torch]` for first-order PyTorch differentiation. Select CUDA explicitly. Check that the driver, kernel and cuDSS tests pass on the target host.

## Python

```python
import torchtcad as tc

device = tc.example("gaa", length_nm=20, width_nm=15, height_nm=6)
path = tc.sweep("gate", 0, 0.7, 15, fixed={"drain": 0.7})
result = tc.simulate(device, path, strict=True)
assert result.ok and len(result.points) == 15
print(result.current("drain")[-1], result.charge("gate")[-1])
print(tc.citation())
```

Voltages use V, dimensions nm, concentrations cm⁻³, device currents A and terminal charges C. Positive current flows into the device. The [operating guide](https://github.com/hyoseokp/TorchTCAD/blob/main/docs/WORKFLOWS.md) covers meshing, custom models and dataset generation. [SPLGTCAD](https://github.com/hyoseokp/SPLGTCAD) provides the high-level learned nanosheet API.

This is **alpha research software**. Validate each model, contact and mesh for the intended technology. The templates carry no foundry qualification. Original code and synthetic weights are MIT licensed. The [IHP measured-data excerpts](https://github.com/hyoseokp/TorchTCAD/blob/main/NOTICES.md) are under Apache-2.0.

## Citation

Park, Hyoseok (2026). *TorchTCAD*, version 0.4.0. [Software and citation metadata](https://github.com/hyoseokp/TorchTCAD/releases/tag/v0.4.0). Record the calculation inputs and version alongside the citation.

## Four-terminal 3D GAA

Model three Si sheets and a connected substrate on a common tetrahedral grid. The optional local BTBT and direct electron gate tunneling laws enter the carrier balances. Inspect the signed gate, body and section currents and export a single-file 3D view.

~~~console
torchtcad gaa3d --leakage both --drain 0.05 --gate 0 0.05 --fields -o stack
torchtcad verify stack
torchtcad export stack --all-points -o stack.html
~~~

Use [the GAA3D guide](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/docs/GAA3D.md) for parameter ranges, fields and restart commands. This family supports DC only. StackDG corrections require the separate isolated-body geometry and frozen input family.

## Three-sheet inverse design

Run `torchtcad stack-design --gradients` for OFF and ON sensitivities. Remove `--gradients` to optimize the gate length, sheet width and thickness. Add `--reference-grid control` to check the initial and final geometries on an independent grid. The [first-order DC guide](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/docs/ADJOINT.md) explains the mesh restrictions and the optional PyTorch adapter.
