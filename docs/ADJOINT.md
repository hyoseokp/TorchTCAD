# Adjoint design of a three-sheet GAA transistor

Use this workflow for first derivatives of a **converged DC state**. The device includes the shared source and drain, three chamfered sheets, gate dielectrics, spacers and substrate. The gate metal supplies Dirichlet boundary data. The [device description](GAA3D.md) gives the geometry, model assumptions and contact conventions.

## Run the demo

A small CPU example uses 4,020 nodes. The search command saves each trial, the selected index, the geometry, OFF and ON currents, charge swing, conservation checks, sensitivities, linear solver statistics and run settings. Use a new file for each command.

~~~console
torchtcad stack-design --gradients --grid tiny --leakage both -o slopes.json
torchtcad stack-design --grid tiny --leakage both --reference-grid coarse -o check.json
~~~

For a larger run, use a CUDA-enabled installation and check the backend first. The example below keeps all three sheets and the conducting substrate on both grids.

~~~console
torchtcad doctor
torchtcad stack-design --grid coarse --leakage both --backend cuda --off-fraction 0.70 --reference-grid control -o design.json
~~~

In Studio, open **Inverse design** and choose **Three sheets · bulk + leakage**. Choose the search mesh and a finer verification mesh. **Optimize** runs the search and then solves two fresh 15-point curves without learned corrections. **Open initial** and **Open optimized** load the saved volume fields. Use the CLI or Python for meshes larger than the 36,987-node Studio verification option.

The search maximizes the drain current at gate and drain voltages of 0.70 V. OFF uses the same drain voltage at zero gate voltage. Source and body are grounded. A requested OFF fraction of 0.70 means a 30% reduction relative to the starting geometry on the **same grid**. The combined silicon cross-section may shrink or remain unchanged. The total device length changes with gate length. The material parameters, lateral extensions and corner bevel stay fixed.

| Variable | Start | Minimum | Maximum |
|---|---:|---:|---:|
| Gate length L (nm) | 12 | 10.75 | 13.25 |
| Sheet width W (nm) | 15 | 13.25 | 16.75 |
| Sheet thickness H (nm) | 5 | 4.5 | 5.5 |

For a 1 nm bevel the combined area is \(3(WH-2)\) nm², initially 219 nm². SLSQP minimizes the negative logarithm of normalized ON current subject to the logarithmic OFF bound and the area bound. It works in scaled coordinates. The recorded stationarity residual uses nonnegative multipliers for the active constraints. A small residual supports local first-order optimality. It does not prove a global optimum.

## Check and refine a design in Python

~~~python
from torchtcad import GAA3D
from torchtcad.gaa3d import refine_design, verify_design

device = GAA3D(grid="coarse", body="bulk", leakage="both")
trial = device.inverse_design(backend="cuda", off_fraction=0.70)
if not trial["success"]:
    raise RuntimeError(trial["message"])
best = trial["history"][trial["selected"]]
print(best["geometry_nm"], best["off_A"], best["on_A"])
print(trial["optimality"])

# This example reserves 5 percentage points during the initial search.
direct = verify_design(trial, grid="control", backend="cuda", off_fraction=0.75)
print(direct["feasible"], direct["drive_improved"], direct["ratio"])

# Spend part of the remaining budget in a new direct optimization.
fine = refine_design(trial, grid="control", backend="cuda", off_fraction=0.745)
if fine["success"]:
    print(fine["history"][fine["selected"]]["geometry_nm"])
~~~

The default verification limit is the search limit. An explicitly supplied independent target is recorded with the validation. Check the drive ratio even if the constraints pass. A bound on area and leakage can force the best available drive below the starting value. A larger current can also come with a larger charge swing. The ratio \(|Q_g(0.70)-Q_g(0)|/I_\mathrm{on}\) is a static indicator of charging time. FO3 timing would require a circuit, its load and a switching trajectory.

The default optimizer reuses the last converged OFF and ON states as **initial guesses** on the next geometry. It rebuilds the physical operators and checks the node, cell and contact mapping. A new Newton solve and conservation checks are required for acceptance. If the predictor does not converge, the solver retries from a fresh continuation path. Pass `warm_start=False` or use `--cold` to disable geometry continuation. This setting is independent of learned correction.

## Request sensitivities

~~~python
from torchtcad import GAA3D

p = GAA3D(body="bulk", leakage="both")
r = p.gradients(
    gate_V=[0.0, 0.35, 0.7],
    drain_V=0.70,
    variables=("length_nm", "width_nm", "height_nm", "workfunction_V",
               "underlap_nm", "pts_cm3", "barrier.hk_offset_eV", "hurkx.A",
               "gate_shift_V", "drain_shift_V"),
    outputs=(("current","drain"), ("charge","gate"),
             ("current","gate"), ("current","body")),
)
for point in r["points"]:
    assert point["accepted"]
    drain, gate, *leakage = point["sensitivities"]
    print(point["V"]["gate"], drain["gradient"]["length_nm"])   # A/nm
    print(drain["gradient"]["gate_shift_V"])                     # S
    print(gate["gradient"]["gate_shift_V"])                      # F, quasi-static
~~~

The measurement units are A and C. Derivatives are per unit of the named variable. A voltage shift adds a common offset to that contact along the supplied bias path. The four names are `gate_shift_V`, `drain_shift_V`, `source_shift_V` and `body_shift_V`. The isolated body remains grounded. For StackDG, only the gate shift is continuous within the admitted bias window. The gate charge slope is quasi-static and has no frequency dependence.

Pass `steps` as a dictionary of positive half widths for residual differences. The report includes the actual intervals. Voltage columns use analytic derivatives and have a null interval. A box constraint clips a structural difference interval and produces a one-sided approximation at an endpoint. Check the increments for weak sensitivities. Changes to body type, sheet count, mesh level, quadrature order, ray sampling count or connectivity are discrete operations.

## PyTorch

Install the optional torch extra. The simulator works in FP64. By default the backend follows the input tensor. The terminal layer accepts leading batch dimensions. Samples are solved sequentially. State assembly uses the solver backend, with host-side geometry, leakage quadrature and residual partials.

~~~python
import torch
from torchtcad import GAA3D
from torchtcad.torch import GAA3DLayer

p = GAA3D(leakage="both")
layer = GAA3DLayer(p, gate_V=(0., 0.7), drain_V=0.7)
x = torch.tensor([12., 15., 5.], dtype=torch.float64, requires_grad=True)
y = layer(x)                       # [bias, observable] with Id and Qg
off, on = y[:, 0]
loss = -torch.log(on / 5e-4) + 0.1 * torch.log(off / 1e-10)
loss.backward()
print(x.grad)                      # gradient per nm
~~~

For losses involving volume, interface or edge fields use `GAA3DFieldLayer`. Each call takes one FP64 parameter vector. Select only what is needed, especially on a large grid. The layer keeps accepted states on the host, releases forward factors and reconstructs the system for the backward pass. It combines output weights from the loss into one right-hand side per contributing bias. This avoids forming a dense field Jacobian.

~~~python
from torchtcad.torch import GAA3DFieldLayer

field_layer = GAA3DFieldLayer(
    p, gate_V=[0., 0.7],
    fields=("I_A","n_cm3","active_volume_nm3","BTBT_recombination_A"),
)
x = torch.tensor([12., 15., 5.], dtype=torch.float64, requires_grad=True)
a = field_layer(x)
electrons = (a["n_cm3"][1] * a["active_volume_nm3"][1]).sum() * 1e-21
pair_norm = torch.linalg.vector_norm(a["BTBT_recombination_A"][0])
objective = (-torch.log(a["I_A"][1, 1] / 5e-4)
             + 0.03 * torch.log(electrons) + 0.01 * torch.log(pair_norm / 1e-12))
objective.backward()
print(x.grad)
~~~

| Output key | Trailing dimension and units |
|---|---|
| I_A, Q_C | Four terminals in source, drain, gate, body order |
| sheet_A, body_cut_A | Three sheets, bottom first, and scalar substrate cut current |
| phi_V, Fn_V, Fp_V, Qn_V, Qp_V | Nodal potentials, quasi-Fermi voltages and DG corrections |
| n_cm3, p_cm3, doping_cm3 | Nodal carrier concentrations and signed net doping |
| points_nm, volume_nm3, active_volume_nm3 | Coordinates and total or active control volumes |
| electron_A, hole_A, E_edge_V_m | Signed edge components in the native edge order |
| gate_e_transfer_A | Nodal electron exchange when gate tunneling is enabled |
| Si_field_V_cm, BTBT_recombination_A | Silicon field magnitude and signed pair recombination when the local model is active |

All arrays have a leading bias axis. A voltage or carrier field outside its physical material can be padded with zero. Use the active volumes for semiconductor integrals. Gate charge, sheet flux and terminal current follow the signed conventions in the device guide. A local pair source is not an additional drain current to add to the solved reaction.

## How the derivative is computed

The converged DD and electron and hole DG equations define \(F(z,p)=0\). The adjoint uses the interleaved free state and the nominal diagonal row scaling \(S\). For output \(g\),

\[
 (S F_z)^T \lambda = g_z^T,\qquad
 \frac{dg}{dp}=g_p-\lambda^T S F_p.
\]

The state derivative includes the local Hurkx field and occupation terms, the gate supply and **the nonlocal WKB barrier derivative**. The latter is lagged during Newton and restored for the adjoint. The pullback accounts for the emitter band edge and interpolated potentials in both dielectric layers. Contact reactions are differentiated before elimination. The disconnected handle uses the same grounded equilibrium constraints as the direct solver.

The voltage derivatives include the metal occupation and the pinned boundary data. A potential and quasi-Fermi lifting in the p-type substrate reduces cancellation of the back-contact conductance. For geometry and model parameters, two assemblies at the same free state approximate each residual partial. The code rebuilds contact values, material, transport and DG terms, ray weights and, when selected, the geometry-conditioned StackDG operator. No nonlinear re-solve is needed for each parameter. Multiple terminal right-hand sides share one transpose factorization per bias. Large GPU solves may release the forward factors before constructing the transpose.

This is a first-order, semi-analytic discrete adjoint. Remeshing, thresholded model choices, training the frozen checkpoints, higher derivatives, AC and transient states are outside this interface. There is no gradient through the Newton path. A guided fine solve differentiates the converged fine equations. Sharp masks, hard maxima and sums of absolute near-zero local rates can be nonsmooth. A finite perturbation can change the active set. Compare with a smaller step and consider a smooth loss when appropriate.

### Resolving a very small voltage response

At Vg = 0.33 V and Vd = 0.70 V on the connected coarse grid, the body self-conductance is approximately 1.78 × 10⁻¹³ S. A ±20 µV central difference subtracts currents only about 7.1 × 10⁻¹⁸ A apart. In the CUDA check, reusing the last solution across different terminal perturbations gave a 2.12% discrepancy for this entry. With fresh equilibrium starts at the same step, the discrepancy was 2.51 × 10⁻⁹. A Richardson estimate using 200 and 100 µV agreed to 2.06 × 10⁻¹² in relative terms. The original test failure is retained with the controls.

Use [the voltage check](../benchmarks/stack_voltage.py) to reproduce the independent calculation. For a weak response, confirm convergence at multiple steps and inspect the absolute change in amperes. Reusing states is efficient in design searches but can distort a finite-difference control when the current change is close to the numerical error of the forward solution.

## Supplementary terminal-constrained objective

The [seven-input script](../benchmarks/stack_leakage.py) uses the same DC model and terminal gradients with a different objective. It minimizes the static charging indicator, varies four additional dimensions and takes separate limits on the magnitudes of OFF and ON gate and body reactions. Gate and body changes are still counted self-consistently in continuity.

~~~console
python benchmarks/stack_leakage.py --grid coarse --backend cuda -o seven.json
python benchmarks/stack_leakage.py --grid intermediate --backend cuda --start seven.json -o seven-next.json
python benchmarks/stack_leakage.py --grid control --backend cuda --off 0.745 --start seven-next.json -o seven-control.json
~~~

The first derivative of log absolute current uses the signed derivative divided by the signed current. A vanishing reference cannot be normalized this way. The script skips a constraint with a zero budget argument. The returned ratios compare each geometry to its own nominal reference, in the order given by the metrics list. Inspect the new grid results independently. Underlap shifts the junction profile, so this experiment keeps peak doping fixed while changing its spatial distribution.

## Reproduce the checks

Use the [terminal benchmark](../benchmarks/stack_adjoint.py) for independent cold perturbations, alternating warm and cold trials and direct verification. The [field example](../benchmarks/stack_fields.py) differentiates a nonlinear loss involving charge, internal electron count, sheet current and tunneling. Its coefficients are illustrative.

~~~console
python benchmarks/stack_fields.py --backend cpu
python benchmarks/stack_adjoint.py --family bulk --backend cuda --gradcheck --compare 4 -o bulk-study
python benchmarks/stack_adjoint.py --family stackdg-anchored --backend cuda --reference-grid control --refine -o isolated-study
~~~

The [measured results](ADJOINT_RESULTS.md) distinguish derivative agreement, mesh transfer and timing. All three address numerical properties of this reconstruction. None is a measurement-based validation of a process.
