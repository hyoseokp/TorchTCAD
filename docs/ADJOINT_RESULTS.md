# Three-sheet DC adjoint study

[Run the demo](ADJOINT.md) · [Numerical records](adjoint_study.json) · [Compare the designs](https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/AdjointGAA.html) · [Inspect the final 3D fields](https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/GAA3D.html)

The experiment varies gate length, sheet width and sheet thickness in a reconstructed three-sheet nFET. The objective is maximum ON current with at least 25% less OFF drain current and a combined silicon cross-section no greater than 219 nm². The bias points are Vg = 0 and 0.70 V at Vd = 0.70 V, with source and body grounded at 300 K.

**Bulk OFF −25.50%, ON +3.05% and charging indicator +2.28%. Isolated OFF −25.50%, ON +3.78% and charging indicator +1.28%.** Each change uses its own starting device. The drive gains are specific to the 0.70 V gate target. At Vg = 0.50 V the refined bulk device carries 8.02% less drain current than its reference and the isolated device carries 6.45% less. A change in the charge-to-drive ratio cannot be interpreted as measured FO3 delay.

![Current and charge comparison on the full mesh](images/adjoint-curves.png)

## Design transfer and refinement

| Device | L × W × H (nm) | OFF (pA) | ON (µA) | ΔQg (aC) | ΔQg / ON (fs) | 15 points |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bulk · Initial | 12.0000 × 15.0000 × 5.0000 | 83.585 | 521.820 | 22.603 | 43.316 | 27 min 57 s |
| Bulk · Screened | 11.9153 × 16.6667 × 4.5000 | 56.408 | 525.935 | 23.916 | 45.473 | 28 min 36 s |
| Bulk · Refined | 11.7624 × 16.6667 × 4.5000 | 62.271 | 537.761 | 23.824 | 44.303 | 28 min 17 s |
| Isolated · Initial | 12.0000 × 15.0000 × 5.0000 | 33.191 | 522.256 | 21.840 | 41.819 | 21 min 19 s |
| Isolated · Screened | 11.8155 × 16.6667 × 4.5000 | 22.096 | 534.092 | 22.977 | 43.020 | 21 min 48 s |
| Isolated · Refined | 11.7156 × 16.6667 × 4.5000 | 24.727 | 541.978 | 22.955 | 42.353 | 21 min 34 s |

Each row is a fresh direct 15-point sweep with 456,370 nodes and 2,592,483 tetrahedra. Bias spacing is 50 mV. The two bodies have 1,377,864 and 1,368,744 free unknowns, respectively. Every reported point passed the current, cross-section and charge checks. Across the 90 bias points the largest terminal imbalance was 1.475e-19 A and the largest cut imbalance was 2.168e-19 A.

- Bulk uses a conducting substrate, a 6 × 10¹⁸ cm⁻³ PTS peak, local Hurkx interband terms and two-layer WKB electron transfer. Each fresh sweep includes generating a matched OFF state without tunneling, activating both terms and converging the modified system.
- The isolated family uses a buried oxide with no tunneling or PTS. Only the initial search uses the geometry-dependent anchored StackDG checkpoint. Both the subsequent optimization and all full-grid verification sweeps use uncorrected direct physics.
- The 8,759-node search targets a 30% OFF reduction. The full-grid refinement targets 25.5%, retaining a 0.5 percentage point margin. Each grid normalizes OFF and area to its own starting geometry. The same three box constraints are used throughout. The selected point approaches the lower thickness bound. This is a constrained local solution.
- Refinement used 5 bulk and 5 isolated geometry evaluations, including the initial reference. It used the stored fields for the reference and screened design, rechecked the nonlinear states, then continued across geometry. The full-grid optimization stage took 19 min 28 s for the connected substrate and 17 min 43 s for the isolated handle, excluding the earlier generation of those states. The maximum relative disagreement with fresh final OFF and ON solutions was 5.729e-14. Verification times in the table include initialization and the voltage sweep. They exclude optimization, rendering and transfer.

### Does the screened result transfer?

| Family | Grid | Nodes | OFF change | ON change |
| :--- | :--- | ---: | ---: | ---: |
| bulk | tiny | 4020 | −24.10% | −0.37% |
| bulk | coarse | 8759 | −30.00% | +0.67% |
| bulk | control | 36987 | −31.84% | +0.87% |
| bulk | full | 456370 | −32.51% | +0.79% |
| isolated | tiny | 4020 | −21.85% | +0.97% |
| isolated | coarse | 8759 | −29.13% | +2.13% |
| isolated | control | 36987 | −32.30% | +2.36% |
| isolated | full | 456370 | −33.43% | +2.27% |

The change is relative to the starting geometry on the same mesh. For each family the **same candidate** was solved on all four levels. Corrections are off throughout this table. The diagnostic mesh even reverses the sign of the small bulk drive gain. This is why both end states are recomputed during verification. The table evaluates four discrete mesh levels. Residual error at the finest level remains unknown.

### Where the OFF current flows

| Bulk | Drain (pA) | Gate (fA) | Backside (fA) | Body cut (fA) |
| :--- | ---: | ---: | ---: | ---: |
| Initial | 83.5848 | -115.321 | -234.685 | +84.792 |
| Screened | 56.4084 | -120.005 | -253.062 | +89.282 |
| Refined | 62.2707 | -119.762 | -248.943 | +86.465 |

Terminal currents are positive into the device. The body cut measures lateral current at the channel center from drain toward source. It is distinct from the vertical back-contact reaction. The ON/OFF constraint uses the solved drain current. Adding local pair rates or transfer currents to that reaction would double-count contributions.

## A second objective with terminal leakage limits

The three-variable search puts a current limit on the OFF drain reaction, with no separate gate or body limit. To study the charge penalty, a separate bulk search minimizes the charge-to-drive ratio subject to terminal budgets. It has its own constraints. The original current objective and all of its results are retained above.

The seven inputs are the original three dimensions plus underlap (1.57–2.87 nm), spacer length (3.4–4.6 nm), interfacial oxide thickness (0.435–0.565 nm) and high-k thickness (2.2–2.8 nm). Underlap moves the junction profile. Material constants and peak dopant concentrations are fixed. The bounds are illustrative. No fabrication tolerances or process design rules were supplied.

| Quantity | Ratio constraint | Observed change |
| :--- | ---: | ---: |
| OFF drain current | ≤ 74.5% | −25.50% |
| ON drain current | ≥ 100% | 0.00% |
| Gate charge swing | — | −3.26% |
| Charging indicator | Minimize | −3.26% |
| OFF gate magnitude | ≤ 90% | −44.19% |
| OFF body magnitude | ≤ 98% | −2.21% |
| ON gate magnitude | ≤ 95% | −5.00% |
| ON body magnitude | ≤ 100% | 0.00% |
| Silicon cross-section | ≤ 100% | −3.62% |

All listed bounds passed in the independent full-grid sweep with a relative feasibility tolerance of 10⁻⁶. Dimensions in L × W × H order were 10.7712 × 16.0798 × 4.5000 nm. Underlap was 2.87000 nm, spacer length 4.18934 nm, interfacial oxide 0.43500 nm and high-k thickness 2.64394 nm. The direct endpoint currents were 62.2707 pA and 521.820 µA. The OFF lateral substrate cut current fell 13.55%. The ON lateral component rose from about 105 to 183 fA. The imposed body constraints concern the back-contact reactions. The static indicator changed from 43.316 fs to 41.904 fs.

The first coarse trial with no ON body bound raised that terminal magnitude. A second search explicitly included it. Changing mesh shifted the tight constraints. Terminal magnitudes at the femtoampere scale are particularly sensitive to the contact and generation models.

A stricter supplementary run capped OFF at **74%**. At its last checked full-grid point ON drive was 0.046% below the floor, the OFF body magnitude was 98.055% of nominal against a 98% cap and the ON body magnitude exceeded its cap by 0.234%. The last two geometry evaluations differed by less than 2 × 10⁻⁹ nm in every dimension. Linearized constraints at both points had no feasible direction inside the box. We stopped after five converged geometry evaluations and retained their records. This is local evidence and does not rule out other solutions.

The table reports a separate search with the same **74.5%** limit as the three-variable refinement. The original 75% deployment threshold and all other terminal and area bounds remain fixed. This run reuses the nominal sensitivities. A linearized subproblem supplied the next starting geometry. The final point was checked with an independent sweep. To reproduce this supplementary objective set the seven-input example's `--off` option to `0.745`.

A separate 8,759-node sensitivity check perturbed all seven inputs independently. The peak sampled relative difference was 7.35e-07 for the reported current and charge derivatives. See the [seven-input example](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/benchmarks/stack_leakage.py). Its independent cold solves favor a simple reference implementation. The timed three-variable searches below are a separate experiment.

## What the gradients imply

| Body | Bias | Length | Width | Thickness |
| :--- | :--- | ---: | ---: | ---: |
| Bulk | OFF | −8.18% | +2.26% | +6.36% |
| Bulk | ON | −1.74% | +1.06% | +1.08% |
| Isolated | OFF | −13.59% | +3.10% | +8.64% |
| Isolated | ON | −1.74% | +1.06% | +1.08% |

Entries estimate the percentage change of the indicated current for a 1% increase in one dimension. They use local derivatives at L = 12 nm, W = 15 nm and H = 5 nm, with the other two dimensions held fixed. At fixed bevel and silicon area, a small relative width increase requires an equal relative thickness decrease to first order. Subtracting the thickness response from the width response for bulk gives −4.10% OFF and −0.02% ON per 1% extra width. This explains why the optimizer favors a wider, thinner sheet before trading some of the OFF margin for drive. Finite shape changes require a new nonlinear solve.

The bulk OFF slope with respect to length changes from -71.44 pA/nm on the coarse mesh to -56.98 pA/nm on the full mesh. A correct discrete derivative can still be mesh dependent.

![Current sensitivities at the two initial geometries](images/adjoint-sensitivities.png)

## Independent checks

The largest relative discrepancy in the 8,759-node geometry checks was 1.76e-06. These comparisons use cold symmetric nonlinear solves at ±2 pm for length and width and ±0.5 pm for thickness. The three-dimensional residual derivatives use smaller steps at fixed state. The largest difference for the independent **full-grid drain-current** comparisons was 1.20e-06. Full-grid checks use two new, separately converged states initialized from the same field. The first direction is [0.82, −0.50, 0.28] in L, W, H order and the second is pure length at the refined design. Both use a 0.002 nm step. These checks cover the specified directions. They do not bound the error for every component.

For the scalar field loss the full-grid directional checks are as follows.

| Body | Loss derivative | Central | Relative difference |
| :--- | ---: | ---: | ---: |
| bulk | 0.07016579 | 0.07016579 | 3.37e-09 |
| isolated | 0.04232058 | 0.04232058 | 3.12e-09 |

The loss combines log ON and OFF currents, gate charge swing, a smooth spatial integral of the electron density and the middle sheet current. The bulk version adds norms of the gate transfer and BTBT terms. PyTorch differentiates this objective, then an implicit transpose solve propagates the cotangents through each operating point. See the [field objective](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/benchmarks/stack_fields.py).

Weak derivatives require care. For example, changes in the ON-state body current due to an oxide barrier perturbation can be comparable to the numerical noise of the forward difference. The records include absolute changes as well as relative discrepancies. The maximum for the three geometry variables does not cover every model coefficient. In a separate low-bias diagnostic, a finite difference through a sum of absolute local rates changed 132 signs. The signed sum and smooth norm were stable under step refinement.

A sequential ±20 µV voltage check differed by 2.12% for one very small body self-conductance. Starting fresh on both sides reduced the relative discrepancy to 2.51 × 10⁻⁹ with the same step. The [voltage diagnostic](https://github.com/hyoseokp/TorchTCAD/blob/v0.4.0/benchmarks/stack_voltage.py) and numerical record include independent step controls.

## Same-system timings

| Search | CPU warm (s) | CUDA warm (s) | CPU / CUDA | CUDA cold (s) | Cold / warm |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Bulk | 220.04 | 16.08 | 13.69× | 34.24 | 2.13× |
| StackDG | 185.19 | 14.26 | 12.99× | 27.24 | 1.91× |

These are medians for complete two-bias, three-variable **coarse searches**, including assembly, setup and optimizer evaluations. Warm denotes geometry continuation with new convergence checks. Cold starts each trial from equilibrium. CPU timings use three warm searches with SuperLU. CUDA timings use four alternating pairs with cuDSS on the same workstation. Both exclude first-use compilation. The separate 15-point direct verification cost above is additional.

| Search | Primal + adjoint (s) | Six forwards (s) | Ratio |
| :--- | ---: | ---: | ---: |
| Bulk | 4.26 | 18.37 | 4.32× |
| StackDG | 3.38 | 13.54 | 4.00× |

The derivative comparison uses three repetitions on CUDA. Each adjoint measurement includes the two nominal operating points and all selected terminal derivatives. The reference uses six independent two-bias sweeps, one positive and one negative per parameter. The ratio changes with problem size, model and number of outputs. Do not multiply it by the continuation speedup.

## Learned and uncorrected coarse controls

| Geometry | Direct coarse | StackDG | Anchored | Anchored OFF | Anchored ON |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Initial | 7.80% | 11.71% | 4.43% | −0.12% | +2.42% |
| First candidate | 9.40% | 12.81% | 3.79% | +5.02% | +3.02% |
| Refined candidate | 9.16% | 13.16% | 3.83% | +4.65% | +3.02% |

The first three columns give mean absolute relative error in drain current over the 15 points compared with the matching full-grid solution of the isolated body. The last two columns give signed endpoint deviations. These checkpoints were fitted using low-drain numerical data. The nominal geometry contributed to anchoring. The screened and refined geometries were selected during this experiment and do not form an independent statistical holdout.

An isolated design search with **no learned operator** selected L = 11.82736 nm. Two full-grid states converged to OFF −34.30% and ON +2.09% relative to the same isolated baseline. The median warm search on the uncorrected isolated coarse mesh was 14.11 seconds over three runs. The anchored search took 14.26 seconds on the same grid. In this study the anchored correction improved current accuracy with about the same elapsed time. The speed ratios for CUDA, state reuse and the adjoint above are separate from this correction.

### Scope and provenance

The study used a Windows workstation with Intel(R) Xeon(R) w3-2435 and an NVIDIA RTX 5880 Ada. The process used FP64 with cuDSS for the CUDA solves. Numba, OpenMP and MKL thread limits were six. The OpenBLAS thread limit was one. The linked data include software details, mesh and operator digests, timing repetitions and gradient controls. Forward runs used the development source of this release. The package version in the early execution environment came from the installed 0.3.0 resource distribution. Final endpoints are checked with the release implementation. The solver is a numerical reconstruction with illustrative parameters. There is no comparison to a process-calibrated commercial deck or to measured silicon here.
