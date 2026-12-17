# Validation and reproduction

## GAA3D release checks

The 0.3.0 release candidate was exercised on Windows with an NVIDIA RTX 5880 Ada Generation (49,140 MiB), Python 3.14.2, NVRTC 12.9 and cuDSS 0.7.1. The following currents come from the four-terminal numerical example. The full mesh used 456,370 vertices and 2,592,483 tetrahedra. Source and backside were grounded. The gate was at 0 V and drain at 0.70 V.

| Connected silicon | Id | Gate current | Backside current | Lateral current below the stack |
|---|---:|---:|---:|---:|
| DG and SRH, extra tunneling disabled | 33.198 pA | 0 A | −1.457 aA | 12.055 aA |
| DG and SRH, local BTBT and gate exchange | 83.585 pA | −115.32 fA | −234.69 fA | 84.79 fA |

The first solve used cold equilibrium and bias continuation. The second used the stored fields to initialize a new coupled solve. Their initial conditions and runtime scopes differ. The [regression script](../benchmarks/check_gaa3d.py) performs both and exports the signed currents.

~~~console
python benchmarks/check_gaa3d.py --grid control --backend cuda --out checks-small
python benchmarks/check_gaa3d.py --grid full --backend cuda --out checks-large
~~~

The preceding reconstruction study also compared OFF current on five meshes. With both tunneling terms it changed from 104.20, 89.36, 88.05 and 84.77 pA to 83.58 pA as the grid was refined from 43,626 to 2,592,483 elements. The 0.70 V transfer curve of the isolated stack without tunneling had relative L2 error of about 7.72% against the digitized Sentaurus curve. The full device's OFF discrepancy was much larger. That plot gives roughly 21.75 pA. Original geometry, process profiles and tunneling settings were unavailable. No commercial solver was executed for these comparisons.

At the nominal gate and drain bias, deactivating just the additional PTS implant while retaining connected silicon and no tunneling gave a drain current of 20.51 nA. Approximately 99.84% crossed the mid-channel plane below the three sheets. The backside reaction remained below 0.1 aA. The sensitivity depends on the assumed junction profiles.

For a separate matched-backend test of the isolated stack, the 43,626-element grid used 23,606 free variables. Over 31 gate samples at drain 0.05 V, median times over three trials after initial warm-up were 137.21 s using CPU SuperLU and 2.88 s using CUDA cuDSS. The host was an Intel Xeon w3-2435, with six Numba threads and one OpenBLAS thread. Both paths used 144 linear solves. This is a comparison of those two implementations. Do not infer commercial solver speedups.

See [GAA3D physics and limits](GAA3D.md) and [the three-sheet learning study](https://github.com/hyoseokp/SPLGTCAD/blob/v0.3.0/docs/STACKDG.md).


Run the commands below at the root of a clean checkout with the distribution installed. The evidence bundle provides the original data under `validation/`. Unpack it in a separate directory for inspection. Some generation commands intentionally refuse to replace existing results. Separate fresh results from archived benchmarks. The original measurements span development snapshots. Manifests record the sources that actually generated them. The final wheel's source hash can differ.

```console
python -m pip install ".[cuda12,pardiso,reference,test,studio,io,mcp]"
python -c "from pathlib import Path; Path('validation').mkdir(exist_ok=True)"
torchtcad qualify
torchtcad qualify --backend cuda
```

## Independent numerical checks

The diode and GAA controls use [DEVSIM](https://devsim.net/solver.html) 2.13.0, separately installed. They compare two implementations of the same chosen models. Agreement does not establish the accuracy of these models for real devices.

```console
python benchmarks/devsim_diode.py 501 validation/devsim_diode.json --extended
python benchmarks/compare_diode.py validation/devsim_diode.json validation/diode_cpu.json cpu
python benchmarks/ac_check.py
python benchmarks/fermi.py
python benchmarks/confinement.py
python benchmarks/adjoint.py cpu .68
python benchmarks/adjoint.py cuda .68
python benchmarks/gaa_design.py validation/design cuda .68
python benchmarks/devsim_gaa.py reference .68
python benchmarks/devsim_gaa.py optimized .68
python benchmarks/devsim_gaa.py reference 1.0
python benchmarks/devsim_gaa.py reference .68 --fp64
python benchmarks/crosscheck_gaa.py
python scripts/build_controls.py
```

The pinned 502-node PN control covers 18 biases, 1 kHz and 1 MHz. Relative L2 differences in current density and capacitance were below 3 × 10⁻¹⁰ in the archived CPU comparison. The two conductance L2 differences were about 1.32 × 10⁻⁷ and 7.45 × 10⁻⁸. Pointwise relative differences can be large at near-zero current or near-zero AC conductance. Inspect absolute values and use a nonzero normalization floor.

The GAA comparison constructs a separate orthosimplex tetrahedral mesh in cm. It uses explicit carrier densities, DEVSIM's own geometric coefficients, symbolic derivatives and current evaluation. The TorchTCAD side uses log activities. Both receive the same physical dimensions, parameters and bias history. The reference and selected geometry have 270 nodes in the coarse runs. A second nominal comparison uses 945 nodes. The maximum relative drain-current difference in the extended references was below 1.5 × 10⁻¹³. The conventional FP64 comparison is less exact and is recorded separately. The GAA benchmark does not test scattering outside drift–diffusion or measured gate stacks.

The inversion reference uses a 160 nm domain, 1.5 nm EOT, 10¹⁷ cm⁻³ acceptors, 300 K and seven positive gate biases. At 1,280 intervals, increasing the number of subbands per valley group from 36 to 56 changed the gate-charge curve by 2.6 × 10⁻¹² in relative L2. At 36 states, going from 640 to 1,280 intervals changed that curve by about 0.063%. The density-gradient example uses an electron mass of one third, effectively classical holes and 0.10 nm finite penetration. Relative to the 56-state reference, the respective gate-charge errors of local transport and the dense DG example were 21.35% and 4.79%. The DG centroid discrepancy was 13.48%. The barrier conditions and local approximations matter.

## Timing comparisons

Use an idle host and set the intended thread counts in the environment. The tests below operate on a device sweep, including setup and continuation. The first-call compiler cost, external installation, neural fitting and output compression are excluded. The measurements are empirical and depend strongly on host load, driver and sparse solver. These experiments share a workstation and cannot guarantee an idle machine.

```console
python benchmarks/throughput.py
python benchmarks/compare_runtime.py --out validation/devsim_repeat.json --repeat 3 --scales .68 1.0 1.4
python benchmarks/farm_benchmark.py --devices cuda:0 clusterB/cuda:0
python benchmarks/schur.py
python benchmarks/stack_scale.py --output validation/stack_5880.json
python benchmarks/stack_scale.py --levels 4 --dc-only --output validation/stack_large.json
```

Use a large-memory GPU for the last test. A factorization can allocate more memory than is visible at converged bias points. Workstation 1 used an RTX 3060 and an i7-12700. Workstation 2 used an RTX 5880 Ada and a Xeon w3-2435. The matched tests used six configured MKL and OpenMP threads, one OpenBLAS thread and FP64. Medians are taken over three warmed trials per solver with shuffled order.

| GAA nodes | Fastest CPU on workstation 2 | cuDSS on workstation 2 | CPU / GPU |
|---:|---:|---:|---:|
| 270 | 0.478 s | 0.187 s | 2.56× |
| 945 | 1.918 s | 0.718 s | 2.67× |
| 2,268 | 5.009 s | 1.331 s | 3.76× |
| 4,455 | 10.455 s | 2.478 s | 4.22× |

The table compares the faster CPU median of SuperLU and PARDISO with TorchTCAD CUDA. It uses the same 29 requested gate points and no field files. The separate DEVSIM test explicitly includes 28 drain-ramp steps, 29 gate points and field readback. It compares complete solvers with different variable choices, convergence criteria and linear algebra. Read `devsim_runtime.json` and `devsim_repeat.json` together. For 945 nodes the measured DEVSIM / TorchTCAD CUDA ratio changed from 10.31× to 6.18× across campaigns. At 2,268 nodes the second campaign measured 62.00 s, 20.79 s and 4.38 s for DEVSIM CPU, the faster TorchTCAD CPU path and TorchTCAD CUDA respectively. Do not transfer these ratios to commercial tools, large process decks or arbitrary hardware.

The two-host test used persistent workers on separate machines. Twelve 2,268-node devices each had 15 gate points. Sending independent cases to both machines took 6.68 s versus 9.36 s on the faster single machine. A separate two-rank Schur decomposition of one 270-node test took 4.23 s versus 0.40 s locally, with a 2.68 × 10⁻¹⁶ current difference in relative L2. Startup and communication dominate small decompositions.

The three-sheet stack has shared source and drain volumes, SiO₂ and high-k cells and 15 gate biases. At 124,557 and 332,475 nodes the drive currents were 34.522 and 34.391 µA. The 332,475-node run used 679,071 free variables and 344.17 s on the 5880. This is a single classical DC run. The mesh and physics differ from published commercial demonstrations.

## Learning and inverse design

```console
python benchmarks/gaa_corpus.py validation/gaa_corpus --backend cuda
python benchmarks/gaa_train.py validation verify
python benchmarks/gaa_train.py validation prepare --stage 0
python benchmarks/gaa_train.py validation train --stage 0
python benchmarks/gaa_train.py validation prepare --stage 1
python benchmarks/gaa_train.py validation train --stage 1
python benchmarks/gaa_train.py validation prepare --stage 2
python benchmarks/gaa_validate.py validation cuda
python benchmarks/gaa_dense.py validation/dense --backend cuda
python benchmarks/train_balanced.py validation
python benchmarks/validate_balanced.py validation/balanced --backend cuda
python benchmarks/sweep_corpus.py
python benchmarks/train_sweep.py validation
python benchmarks/validate_sweep.py
```

The training commands fit independent copies. The validation commands use the frozen models in the installed distribution and check their digests. Reproducing a fit does not replace those weights. A newly trained model needs its own registered digest, evaluation split and provenance. The precomputed sensitivity fit is limited to 800 L-BFGS-B steps per stage. The archive includes checkpoint and stage records. Slight arithmetic changes in the CPU, BLAS and compiler can change the final bits or fitted parameters.

The original 64-device split uses independent scrambled Sobol seeds 912651, 762365 and 121667 for training, selection and test. The finer evaluation uses 29 gate points, 26 of which are absent from the training grid. A new seed 410839 covers 32 devices for current and charge. The quadratic continuation test exposed a converged Newton update with insufficient current balance at a low current. That operating point was retained as a regression. The full 32-device test was rerun after the additional convergence check, with no case dropped.

The third fit uses the same 128 structures, each at two drain voltages, 0.05 and 0.70 V. The 16 new test structures use seed 262941 and drain values 0, 0.05, 0.20, 0.35, 0.50 and 0.70 V. The gate grid has 15 points. The warm paired time ratio for a DC and 1 MHz AC sweep was 7.47× against a direct 3,311-node reference. Accuracy is summarized in the [model card](../MODEL_CARD.md).

Warm paired times for the 64- and 32-device tests use the median of same-geometry fine/coarse ratios. Both campaigns compared 270 and 8,235 nodes on the RTX 3060. The original operator gave 35.94×. A second campaign on a more heavily loaded workstation gave 19.00× with the balanced operator and 26.20× with the same operator and extrapolation. These are end-to-end numerical sweeps before file writing. The plain coarse model can be faster while less accurate. No speedups from separate hardware or algorithm comparisons are multiplied.

```console
python benchmarks/compare_design.py dd cuda 2.25
python benchmarks/compare_design.py dd cuda 1.4
python benchmarks/compare_design.py dg cuda 1
python benchmarks/compare_design.py learned cuda .68
torchtcad inverse --learned --leakage-fraction .73 --verify-resolution 2.25 --backend cuda -o validation/learned_design
torchtcad inverse --learned --closure balanced --geometry-only --leakage-fraction .73 --verify-resolution 2.25 --backend cuda -o validation/dimensions
torchtcad inverse --learned --closure balanced --objective delay --leakage-fraction .73 --verify-resolution 2.25 --backend cuda -o validation/delay
python benchmarks/refine_designs.py
```

Each optimization starts at a 20 nm gate, 6 nm thickness, 15 nm width, zero underlap and −80 mV offset. Total extent, cross-sectional area and EOT stay fixed. The optimizer searches on a coarse mesh. The two endpoint sweeps are solved independently at 8,235 nodes. A separate endpoint study uses 23,751 and 44,625 nodes. The design objective involving ΔQg/Ion is a static indicator at fixed drain voltage. It does not include parasitic capacitances, a driving circuit or a transient. The geometry-only and delay studies illustrate different objectives and should not be ranked by drive current alone.

## Measured planar silicon

The [IHP Open PDK](https://github.com/IHP-GmbH/IHP-Open-PDK/tree/5e6d592e4002946a4616f798c357f0f3c06cf3b6/ihp-sg13g2/libs.doc/meas/MOS) files use the terms in [NOTICES.md](../NOTICES.md). The retrieval step needs network access. It checks a pinned list of 228 files by SHA-256, dimensions and device labels. Raw MDM files are cached separately. The next steps select 10 µm wide devices at 27 °C and zero body bias.

```console
python benchmarks/ihp_inputs/ihp_audit.py benchmarks/ihp_inputs/temp/ihp
python benchmarks/ihp_reference.py benchmarks/ihp_inputs
python benchmarks/ihp_outputs.py benchmarks/ihp_inputs
python benchmarks/ihp_fit.py
python benchmarks/ihp_family.py
python benchmarks/ihp_transfer.py nmos
python benchmarks/ihp_transfer.py pmos
python benchmarks/ihp_transfer.py nmos --continue-from validation/ihp_nmos --folder validation/ihp_nmos_final --max-evaluations 56
python benchmarks/ihp_transfer.py pmos --continue-from validation/ihp_pmos --folder validation/ihp_pmos_final --max-evaluations 56
```

The original 13-point low-drain fit at L = 0.50 µm achieved 3.62% relative L2 when evaluated at 25 points on that same device. With L = 0.18 µm the discrepancy reached 37.12%. The multi-length exploratory fit used 104 samples from eight curves at four lengths and two drain voltages. It obtained a 12.43% median and a 21.56% maximum relative L2 over 16 withheld transfer curves. Three effective parameters reached a search boundary. Later complementary runs give additional weight to high gate voltages and use separate output sweeps. These fits estimate effective parameters, with no access to a confidential process profile. Never treat the 130 nm planar measurements as GAA measurement validation.

The complementary study fits 11 effective parameters, including an offset from drawn to electrical length, separately for NMOS and PMOS. The objective multiplies the squared asinh residual at each point by 1 + 5 × (Vg / 1.2 V)² before applying the robust loss. The first 32-evaluation budgets were exhausted. Both fits were continued from the last accepted parameters on precisely the same calibration data. The function tolerance was reached after another five NMOS and 20 PMOS evaluations. Four NMOS parameters reached bounds and none did in the PMOS fit. The results below are exploratory because earlier errors guided model development.

| Device | Other transfer curves, median / worst | Separate output curves, median / worst |
|---|---:|---:|
| NMOS | 4.65% / 7.05% | 6.00% / 47.25% |
| PMOS | 6.24% / 8.74% | 5.95% / 20.38% |

Each entry uses the per-curve L2 norm of drain-current discrepancies divided by the norm of the measured current. There are 16 transfer curves and 40 output curves per device polarity. Results for small currents, extrapolation and withheld lengths must be reviewed separately. The output filenames, source hashes and voltage arrays can be used to trace each observation to the pinned public data.

## Optional checks

Run `python benchmarks/examples.py` for full DC and 1 MHz sweeps, field persistence and reloads of nine examples. Run `python benchmarks/tensor_cuda.py` in a CUDA-enabled PyTorch environment to compare a two-design tensor VJP with a numerical directional derivative. [Geometry-only design data](GEOMETRY_DATA.md) has its own direct generation and sensitivity controls.

## Matched end-to-end CPU and CUDA comparison

Run the following in a fresh evidence directory on each workstation. Select six MKL, OpenMP and Numba threads and one OpenBLAS thread. The reference CPU path is PARDISO. For the second workstation, select a different output filename and transfer the JSON alongside the first workstation's record before plotting.

~~~console
python benchmarks/paired_speed.py --out validation/paired_speed.json
python benchmarks/paired_speed.py --out validation/paired_5880.json
python benchmarks/plot_paired.py
~~~

The fixed Sobol seed is 497255. Eight additional shapes, three randomized repeats per method, 29 high-drain transfer points per solve and the same FP64 tolerances are used on each host. Timings include geometry, equilibrium, internal bias steps and terminal readback. Compilation, training and disk writes are excluded. The precise inputs, trial order and individual measurements are in the archived JSON files.

| Mode | 3060 host, seconds | CPU / time | 5880 host, seconds | CPU / time | Id MARE | Charge L2 |
|---|---:|---:|---:|---:|---:|---:|
| cpu_fine | 35.144 | 1.00× | 6.970 | 1.00× | reference | reference |
| cuda_fine | 4.586 | 7.37× | 1.293 | 5.41× | <0.001% | <0.001% |
| cuda_medium | 2.322 | 15.64× | 0.463 | 15.21× | 0.722% | 1.097% |
| cuda_coarse | 0.962 | 34.80× | 0.188 | 37.07× | 2.238% | 3.980% |
| cuda_balanced | 1.699 | 27.38× | 0.211 | 33.00× | 0.274% | 0.337% |
| cuda_balanced_predictor | 0.804 | 47.35× | 0.160 | 43.31× | 0.274% | 0.337% |

The time column gives the median of each design's three-run median. The ratio column gives the median of the eight per-design ratios. These quantities are not identical when the distributions differ. The errors use the larger host aggregate and the 3,311-node PARDISO solution on each host. Timings on the shared desktop varied with load. The speed ratio includes the reduction in spatial unknowns and cannot be attributed to the neural network alone.
