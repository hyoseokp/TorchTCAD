# Comparing solvers and migrating a device

Choosing a TCAD tool depends on the equations, mesh, calibration and measured outputs. These notes distinguish documented capabilities from the cases actually run for this distribution. The published material alone cannot establish a speed ranking.

| Starting point | What to preserve | What TorchTCAD can check | Important boundary |
|---|---|---|---|
| [DEVSIM equation models](https://devsim.net/models.html), [3D MOS example](https://github.com/devsim/devsim_3dmos) | Material constants, sign conventions, control volumes, contacts, source terms and symbolic model derivatives | Independent diode DC/AC and 3D nanosheet controls, a Gmsh adapter and Python material hooks | The two systems use distinct variables. An expression written for one engine needs explicit translation. |
| [DEVSIM density-gradient example](https://github.com/devsim/devsim_density_gradient) | Which carriers are coupled, the surface barrier and quantum boundary equations | Coupled band corrections for both species and checks on a separate equilibrium eigenproblem | The upstream example describes a limited MOS-capacitor test domain. Neither validation automatically establishes transistor accuracy. |
| [Charon](https://charon.sandia.gov/) | Global assembly strategy and partition ownership across MPI ranks | Independent whole-device scheduling and a small verified two-host Schur decomposition | Charon targets large distributed problems. TorchTCAD uses a centralized separator and has no demonstrated large-cluster scaling curve. |
| [ViennaSHE API](https://viennashe.sourceforge.net/doc/manual-page-api.html) | Transport equation and scattering assumptions, preconditioner and solver precision | FP64 CUDA drift–diffusion, direct sparse factorization and optional CPU Krylov methods | ViennaSHE includes a distinct transport formulation and an OpenCL solver option. A DD calculation cannot reproduce a full distribution function. |
| [Genius-TCAD-Open](https://github.com/cogenda/Genius-TCAD-Open/blob/master/README) | Multiphysics couplings, temperature assumptions and solver settings | 3D electrostatic and carrier transport, multi-terminal AC, multi-device scheduling | The open README describes exclusions of 3D structure and parallel computation. TorchTCAD does not supply the full electrothermal or mixed-mode workflow. |
| [Sesame](https://sesame.readthedocs.io/en/latest/) | Generation profile, material discontinuities and recombination at defects | Python-defined bulk and surface rates, geometry-dependent terminal measurements | Validate each junction separately. The material offset model does not cover all heterojunction interface physics. |
| A commercial device deck | Actual geometry, calibrated processes, work-function convention, mobility, statistics, boundary models and parameter version | Scalar JSON parameters, named Gmsh groups, physical output comparisons at matched biases | Proprietary deck languages, TDR structure files, process features and licensed physical models are not automatically imported. |

## A transfer experiment

1. Retain a reference from the original tool, including raw DC current, charge and Y matrices if available. Verify units, area normalization and the direction of the terminal current. Set an electrical error budget before modifying the candidate deck.
2. Translate the geometry and contacts first. Use explicit windows and inspect the areas. The axisymmetric convention revolves a meridional plane by 2π. A planar width multiplier must not be applied to a full wire.
3. Start with constant mobility and Boltzmann statistics on matched coordinates. Check equilibrium, sign reversal, Kirchhoff current balance and the charge sum. For the reference calculation, estimate discretization error independently.
4. Introduce additional physics individually. Check the temperature and the definition of the field used by saturation. Never infer an effective offset directly from an absolute metal work function. Verify the density of states and contact reference.
5. Compare the transfer and output curves separately. A global L2 current score gives high weight to strong inversion. Also report the log-current RMS, off-state behavior and threshold under a declared convention. Verify small-signal derivatives at multiple operating points.
6. Calibrate only on designated geometries. Compare to withheld lengths, voltages, polarities or temperatures. Check parameter bounds, rank and the impact of mesh refinement. Report any unmodeled mechanism.
7. Benchmark with the complete voltage path, equivalent accuracy, the same field-output policy and the same host. Record setup, first-call compilation, sparse factorization, file output and worker startup separately.

## Cases in this release

- [Numerical controls](BENCHMARKS.md) compare a separately assembled DEVSIM problem with the TorchTCAD result. There is no dependency on a commercial executable.
- [Cylindrical GAA study](NANOWIRE.md) tests a model against published simulation tables attributed to Silvaco Victory Device. It measures discrepancies between models. It cannot establish a commercial runtime or a prediction error relative to experimental silicon.
- The IHP experiment compares measured planar devices. Device dimensions and electrical responses came from the [public SG13G2 files](https://github.com/IHP-GmbH/IHP-Open-PDK/tree/5e6d592e4002946a4616f798c357f0f3c06cf3b6/ihp-sg13g2/libs.doc/meas/MOS). They are not the geometry of a modern gate-all-around process.

Use a qualified incumbent flow for production decisions until the candidate passes the required process-specific benchmark. Report failed cases as well as successful comparisons.
