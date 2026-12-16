# Cylindrical devices and the external numerical check

## Coordinate system

For a structured two-dimensional deck set the top-level field `coordinate_system` to `axisymmetric`. Use x for distance along the axis and y for radius, both in nm. All y coordinates must be nonnegative. A domain may start at zero or have an inner radius. An electrode cannot be placed on the symmetry axis. The mesh integrates a full revolution and ignores the planar width convention. Current and capacitance apply to one complete wire.

For an axial segment of length \(h\) and radial interval \([r_0,r_1]\), set \(r_m=(r_0+r_1)/2\). The axial transmissibilities use the two annuli \(\pi(r_m^2-r_0^2)\) and \(\pi(r_1^2-r_m^2)\), divided by \(h\). A radial edge receives half the circumference-weighted lateral area divided by the radial spacing. The four vertex subvolumes use the corresponding annular areas times \(h/2\). This avoids the zero-volume failure associated with multiplying a Cartesian node volume by its radius at the axis.

Two numerical checks are included in `torchtcad qualify`. A cylindrical insulator is compared with the analytical capacitance \(2\pi\epsilon L/\log(r_{\rm out}/r_{\rm in})\). A coupled wire also checks a current cut against the terminal value. Additional tests cover nonuniform radii, annular port areas, conservation of bulk volume and equality to a one-dimensional bar of the same cross-section. The unstructured importer remains Cartesian.

## Quantum closure

The built-in density-gradient and optional Bohm-type correction share the log-density formulation. For an isotropic constant mass and \(y=n^\alpha\), the term added to the log-density equation is
\[
 w=\frac{\gamma\hbar^2}{2m^\ast k_BT}\frac{\nabla^2 y}{y}.
\]
A corresponding hole term can have separate coefficients. For this discretization the density-gradient choice is \(\alpha=1/2,\gamma=1/3\). Set `model.quantum.method` to `bqp` for independent `alpha_n`, `gamma_n`, `alpha_p`, `gamma_p`. A zero gamma disables the quantum term for the selected carrier. Exponents lie in (0,1]. The finite extrapolation length is applied to the selected power of the carrier density. The mass, reference band profile, boundary treatment and Fermi correction enter the solution. This is an independent numerical approximation with its own boundary model.

The coupled current and charge adjoint includes the algebraic band states and the shift of the boundary concentrations. The Jacobian accounts for the exponent through the power-law flux. The parameter derivative reassembles perturbed residuals on fixed connectivity. DeviceLayer exposes these derivatives for first-order optimization.

```console
torchtcad example wire -o reference.json
torchtcad run reference.json --backend cuda --strict --frequencies 1000000 -o wire
torchtcad run src/torchtcad/examples/wire_effective.json --backend cuda --strict --frequencies 1000000 -o effective
torchtcad refine wire --resolutions 0.55 1 1.5 --backend cuda -o refinement
```

## Pinned comparison data

The [public characterization repository](https://github.com/sosapio/gaa-nanowire-bsimcmg/tree/add66117c462e282263a5fc1de8eb959d16f1738/characterization) describes forward-only Si nanowire simulations using Silvaco Victory Device. Read the [upstream methodology](https://github.com/sosapio/gaa-nanowire-bsimcmg/blob/add66117c462e282263a5fc1de8eb959d16f1738/characterization/README.md) before interpreting the comparison. The project describes these runs as uncalibrated numerical data. Our experiment did not run the commercial engine or measure silicon. No runtime ratio to this product can be inferred. The exact third-party CSVs are retrieved on request by the benchmark, never during normal installation, startup or simulation.

| Observable source | Rows | SHA-256 |
|---|---:|---|
| dataset_iv.csv | 13,428 | 47ed223d045a7174869a5a09aad4b7a7bc743c03a8170743c6422e63fe4b6589 |
| dataset_cv.csv | 1,740 | 989ff9b90bfb3b9df82a23f9803b77df298d833be6d442acf8e59939b5168e06 |

The two models use the same nominal wire diameter, gate length, 0.40 nm interfacial oxide, 2.82 nm high-k film, spacer dimensions and asymmetric axial junction positions. The external description includes stress, band-gap narrowing, an inversion mobility model and tunneling in its low-drain transfer curves. The present wire template uses a simpler mobility law and omits those additional mechanisms. Doping discontinuities are volume integrated. The metal offset in TorchTCAD uses an intrinsic silicon reference, so the external absolute metal work function cannot be copied as an offset.

The geometry grid is diameter 5, 6 or 7 nm crossed with gate length 15, 20, 30 or 50 nm. Four corner geometries supplied eight transfer curves, sampled at eight gates and two drain voltages at 300 K. The fit uses five shared effective parameters. The remaining eight geometries were withheld from the fit. A preliminary nominal-device comparison guided the modeling choice. This is an exploratory comparison. No capacitance or output sweep entered the loss. The fitted electron multiplier reached its upper search bound. The fitted parameters must not be interpreted as measured constants.

| Observable at 300 K, eight withheld geometries | Median relative L2 | Largest relative L2 |
|---|---:|---:|
| Id versus Vg, Vd = 25 mV | 9.44% | 12.24% |
| Id versus Vg, Vd = 0.70 V | 2.58% | 6.15% |
| Id versus Vd, Vg = 0.70 V | 3.29% | 5.10% |
| Cgg at 1 MHz, Vd = 0 | 5.62% | 6.33% |
| Cgg at 1 MHz, Vd = 0.70 V | 23.51% | 31.31% |

These are norms of current or capacitance over each voltage curve. Inspect the log-current RMS and low-current endpoint errors before using the fit for leakage. At a mesh scale of 0.55, the low-drain median current error reached 29.03% at 250 K and 32.46% at 398 K. Temperature, high-field capacitance and leakage require further model work. Predictions reproduced in the UI are TorchTCAD outputs. The scalar discrepancy statistics come from comparing them with the pinned reference tables.

```console
python benchmarks/wire_benchmark.py fetch
python benchmarks/wire_benchmark.py fit --backend cuda
python benchmarks/wire_benchmark.py evaluate --backend cpu --resolution 0.55
python benchmarks/wire_benchmark.py evaluate --backend cuda --resolution 1 --stages default fitted output cv
```

The script checks both SHA-256 values, reads the specified curves and interpolates only within their sampled voltage range. The fit uses a scale of 0.55 and the 300 K table reports the scale-1 repeat. Currents at 0 and 0.7 V gate are the off and on endpoints of the transfer sweeps. Output currents use 18 drain voltages from 0.02 to 0.70 V. The grounded-drain Cgg check uses 14 gate points from 0.05 to 0.70 V. The high-drain Cgg check uses 15 points from 0 to 0.70 V.
