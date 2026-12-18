# Release notes

## Unreleased

- solvers.json lists the five related solvers (TorchFDTD, SPLG-FDTD, SPECTRA-RCWA, TorchTCAD, SPLGTCAD) with scope, install, MCP command and citation; AGENTS.md points to it.

## 0.4.0

- Differentiate three-sheet DC terminal and field objectives on a fixed topology. Include the nonlocal electron barrier derivative, contact contributions, local interband generation and both DG equations.
- Add the stack-design command, geometry continuation, independent finer-grid checks, direct re-optimization and two new MCP tools.
- Add bulk and isolated three-sheet workflows to Studio. Export initial and optimized solutions with their fields.
- Stabilize orientation and midplane decisions under small geometry perturbations.

## 0.3.0

- Solve the GAA3D stack on CPU or CUDA with a connected or isolated silicon substrate, electron and hole DG, PTS doping, local Hurkx interband terms and direct electron tunneling.
- Inspect current paths, record volume fields and export standalone HTML or VTU. Added the Full 3D GAA preset in Studio.
- Added two verified StackDG checkpoints and optional fine-grid initialization. The existing single-sheet and stack templates retain their original behavior.

## 0.2.0

First public distribution. The solver, the low-level operator implementation and its frozen numerical controls ship as torchtcad. The separate splgtcad package supplies the high-level design API, CLI and agent tools. The GitHub repositories provide reproduction code. This remains an alpha research tool.


## 0.2.0a2

- Added exact annular integration for orthogonal axisymmetric devices, a full cylindrical nanowire template and a public cross-model benchmark.
- Added a power-law Bohm quantum potential term and extended current and charge adjoints to built-in Fermi and confinement equations. The same derivatives are available in the calibration and PyTorch paths.
- Added analytical coaxial capacitance checks, current cuts, a radial model panel, 2D cell-material display and new acceptance tests.
- Existing Cartesian deck hashes remain stable when the default coordinate system is omitted. A change of engine source starts a distinct resumable dataset series.

## 0.2.0a1

- Added a coupled drift–diffusion solver for structured and simplex geometry, AC, density-gradient and Fermi–Dirac corrections.
- Added CUDA resident Newton kernels and cuDSS, multiple backend scheduling, dataset manifests, mesh checks and the local workbench.
- Added the GAA SPLGTCAD operator family, current and charge inverse design, public planar calibration and first-order PyTorch differentiation.
- Archived the initial numerical experiments with their original source fingerprints.

## 0.1.0a1

- Classical one-dimensional capacitor controls, FP64 CPU and CUDA demonstrations and learned electrostatic coefficients. The original reproduction archive remains available.
