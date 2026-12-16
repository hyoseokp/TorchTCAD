# Release notes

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
