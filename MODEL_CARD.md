# TorchTCAD · physical scope and learned operators

The general engine solves coupled drift–diffusion in one, two or three dimensions. See [physics and discretization](docs/PHYSICS.md) for the assumptions, signs and contact models. The general engine requires no learned components. This release contains three separate families of numerical corrections.

## StackDG for three-sheet quantum drift–diffusion

The isolated three-sheet family uses a different device and grid from the original rectangular single-sheet operators. At 300 K, vary length from 10.75 to 13.25 nm, width from 13.25 to 16.75 nm, and thickness from 4.5 to 5.5 nm. Use grounded source and body, gate 0 to 1.5 V and drain 0.05 or 0.70 V. Direct high-resolution solves require no weights. Connected substrate or tunneling configurations reject learned corrections.

| Operator | Fitting data | File SHA-256 |
|---|---|---|
| stackdg | 11 geometries × 13 points on a 36,987-node reference | `c259d20526b333338795837ca8441ba9fbd2d8f37fe06883bdd6e4272857a2c8` |
| stackdg-anchored | Same model plus 13 nominal 456,370-node reference samples for the intercept | `9a0bea3a0649653811e81f5857287025ccc5310123a31febd1c0a4039e021569` |

Both use low-drain simulated current and charge. The later intercept fit is exploratory. Training and benchmark examples do not provide a guarantee of manufactured-device accuracy. On the two held-out shapes, the anchored 31-point current MARE was 1.98% to 3.56% across the two drain voltages. Worst OFF deviation was 17.58%. A geometry-only correction sometimes increased high-drain error.

See [the method and controls](https://github.com/hyoseokp/SPLGTCAD/blob/v0.4.0/docs/STACKDG.md).

## SPLGTCAD · single-sheet GAA

The 3D operator takes a vector of four physical coordinates. A tanh network produces seven bounded log multipliers. Geometry-dependent basis functions weight longitudinal and transverse electrostatics, transport near source and drain, channel transport and Robin gate capacitance. Exponentiation preserves positive couplings. Each face supplies one flux and opposite endpoint contributions. No multiplier is fitted to the drain current after solving.

This construction preserves local flux cancellation. It does not guarantee Newton convergence, mesh-independent fields, universal accuracy, passive small-signal response or agreement with an actual manufacturing process. No voltage is a feature. All coefficients remain fixed over a sweep.

### Admitted inputs

| Quantity | Supported value |
|---|---|
| Device | One rectangular silicon n-channel nanosheet, standard template profiles |
| Gate length | 14 to 24 nm |
| Sheet thickness | 4.8 to 7.5 nm |
| Width | 90 nm² divided by thickness |
| Junction underlap | −1.5 to 1.5 nm. A negative value means overlap |
| Gate offset | −0.17 to 0.02 V relative to intrinsic Si |
| Extent and oxide | 40 nm total length and 1 nm EOT |
| Temperature and source | 300 K and grounded source |
| Gate | 0 to 0.7 V |
| Physics | Classical Boltzmann drift–diffusion, template doping and mobility, SRH and electric-field saturation |
| Mesh | Exact fixed topology at scale 0.68 with eight nominal channel intervals, 270 nodes |

Use `splgtcad.Nanosheet` or `torchtcad example splg-gaa` to construct this family. Renaming another deck or editing its metadata cannot put it into the training domain. Arbitrary materials, stacked sheets, other temperatures, p-channel, DG, Fermi statistics and different grids require a direct calculation or a separately developed operator.

### Model registry

| CLI closure | File | Operating domain | SHA-256 |
|---|---|---|---|
| current | gaa_dd.npz | DC, drain 0.70 V | f6a0b1173a688ac56d964cf10c2abefe027cae3f69a452e3faf6a474bd9c8edf |
| balanced | gaa_balanced.npz | DC, drain 0.70 V | 0b0da7fd92c0d17ad6ef92ca32cf445ddc5961cb3b4e6a17f595a87934a6ed37 |
| sweep | gaa_sweep.npz | DC, drain 0 to 0.70 V. Exploratory AC at 1 MHz | 6f2abdf251b9f0c69b2c16d63380e6d1ed6db5ba869ee4da5b51dd9e9745ec3d |

The first network has 20 hidden units. The other two have 24. Training uses 128 scrambled Sobol geometries and 32 separate validation geometries. Each geometry supplies seven reference gate voltages at a fixed drain setting from the 3,311-node numerical model. The sweep operator shares parameters across low and high drain voltages of 0.05 and 0.70 V. Training alternates discrete sensitivity computations with regularized, trust-region-weighted local response fits. Fitting has a finite iteration budget. The networks may reach that limit before optimizer convergence.

### Numerical evaluation

| Test | Reference | Mean absolute relative drain-current error | Relative gate-charge L2 error |
|---|---|---:|---:|
| Current operator, 64 unseen shapes × 29 gate points | 8,235 nodes | 0.436% | 3.10% |
| Same shapes and coarse grid without correction | 8,235 nodes | 2.546% | 4.32% |
| Balanced operator, new 32 shapes × 29 gate points | 8,235 nodes | 0.396% | 0.536% |
| Current operator on that same new split | 8,235 nodes | 0.438% | 3.115% |
| Sweep operator, new 16 shapes × 6 drain voltages × 15 gate points | 3,311 nodes | 0.502% | 0.707% |

At zero drain bias, a relative current error is undefined. The sweep metric uses the remaining 1,200 points. All 1,440 points enter gate charge and small-signal comparisons. At 1 MHz the relative L2 errors were 1.92% for Cgg, 2.06% for signed Cgd, 1.08% for gm and 0.446% for gds. The maximum relative current error at nonzero drain bias was 2.69%. Discrete interpolation tests do not establish accuracy at all points in the input interval.

Timing, control devices, held-out partitions, failed checks and hardware are described in the [benchmark guide](docs/BENCHMARKS.md). Compare against an uncorrected grid at the same cost. Most of the speed benefit is from fewer mesh points. The learned correction reduces discretization bias. Reference grids themselves have numerical error. All training and evaluation data in this section come from the same classical model family. The public IHP measurements are a separate, planar calibration study.

## Legacy 1D MOS capacitor

The base solver treats the oxide as an ideal series capacitance and solves a 1D Poisson–Boltzmann problem with a prescribed spatial acceptor profile, a gate Robin condition and a grounded back boundary. The grid uses 24 bulk Debye lengths and is clustered near the interface. Carrier statistics are classical. The normalized capacitance is the differential response at a DC operating point. There is no AC loss model.

### Learned operators

A two-layer tanh network reads four normalized physical descriptors. It assigns a positive flux coefficient and splits a positive integration width between the endpoints of each interval. The widths sum to the original interval length. Shared fluxes enter neighboring control volumes with opposite signs. These constraints do not bound local field errors or guarantee agreement with experiments. The network is evaluated once per device and reused during the voltage sweep.

| Name | Intervals | Parameter file | SHA-256 |
|---|---:|---|---|
| base128 | 128 | none | none |
| learned32 | 32 | dual150.npz | b74a95fe939c48a2254d082006a1c03c592c38d2e83182a28e4cf3407c68df29 |
| learned24 | 24 | dual24_150.npz | d38b6b9fe4b62eea288b34c391fa5c0c4f2b58f48f632141fe83e52af213daa0 |

Both models used 400 synthetic training geometries, including boundary cases. A separate validation set contained 1,024 geometries. The targets came from refined numerical solutions. No private fabrication data or external pretrained model is needed. See [training code for 32 intervals](reproduce/fit_dual.py) and [24 intervals](reproduce/fit_dual24.py). The optimizer stopped at its iteration budget. The calibration is specific to the model, input box, temperature, mesh, voltage range and outputs in this release.

The default installation check compares the learned solution on one geometry against 512/1,024-interval Richardson extrapolation. Tolerances on absolute differences are 0.1 mV for Q/Cox and 0.001 for C/Cox. They are project-level numerical tests. For internal potential, a finer classical grid was more accurate than either learned variant in the recorded study. For process claims, independent measured data and a suitable physical model are necessary.

### Evidence

See [raw reference errors](reproduce/accuracy_dual.json), [timings](reproduce/performance_dual.json) and [the report in Korean](reproduce/TorchTCAD_CUDA_ko.md). On a 32,768-device batch, the learned 32-interval sweep measured 23.42 ms on RTX 5880 Ada compared with 80.33 ms for classical CUDA at 128 intervals and 746.90 ms on a Xeon w3-2435 with 16 threads. The 20/40-interval CUDA extrapolation took 43.44 ms. These are warm medians, excluding training, setup, compilation and disk I/O. GPU transfers are included. These results concern this 1D benchmark only.

## Three-sheet sensitivities

The first-order DC adjoint includes geometry-dependent operator corrections at fixed checkpoint weights. It does not train the model, extend the published domain or differentiate changes in mesh connectivity. Inspect the [design study](docs/ADJOINT_RESULTS.md) for transfer to independent direct solutions. A small gradient discrepancy on one grid does not bound mesh or model error.
