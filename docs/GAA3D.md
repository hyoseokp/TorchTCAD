# Full-device GAA3D

GAA3D is a four-terminal, three-sheet silicon nFET example with an explicit substrate. It runs on the same Simulation, Result, CLI and Studio interfaces as other TorchTCAD devices. It supports steady DC at 300 K. Model the quantity of interest on a sequence of meshes before interpreting a result.

## First solve on CPU

~~~python
from torchtcad import GAA3D, load

fet = GAA3D(grid="tiny", body="bulk", leakage="both")
result = fet.solve([0.0, 0.05], drain_V=0.05, keep_fields=True)
assert result.ok
r = result.points[0]
print(r["I_A"], r["sheet_A"], r["body_cut_A"])
print(r["kcl_A"], r["cut_error_A"])
result.save("bulk-dc")
load("bulk-dc").export_html("bulk.html", point=None)
~~~

The small case is for testing installation and connectivity. It can substantially misestimate leakage. The viewer embeds a rotatable mesh, field samples, a longitudinal section and path currents. A browser with WebGL 2 displays the surface. The section remains available without WebGL. Display values are quantized. Use the saved arrays for analysis.

~~~console
torchtcad example gaa3d -o stack.json
torchtcad validate stack.json
torchtcad gaa3d --body bulk --grid tiny --drain 0.05 --gate 0 0.05 --leakage both --fields -o run1
torchtcad verify run1
torchtcad inspect run1
torchtcad export run1 --all-points -o fields.html
torchtcad export run1 --point 0 -o off.vtu
torchtcad replay run1 -o replay1
~~~

Install the io extra for VTU and HDF5. Each result directory is immutable. The short command retains fields only with `--fields`. The general `run` command keeps them by default unless `--no-fields` is specified. `--steps 31` on the short command selects 0 through 1.5 V in 0.05 V increments. Use `--gate` for specific output points. One point is the default. The general run command accepts the same operator names with `--learned --closure stackdg` or `--learned --closure stackdg-anchored` on the isolated coarse deck. Add `--stack-guidance ramp` or `--stack-guidance sweep` for a finer isolated mesh. Omit both learned flags for an untrained two-grid comparison.

See the [bulk deck](../src/torchtcad/examples/gaa3d.json) and [isolated deck](../src/torchtcad/examples/gaa3d_isolated.json). For a template JSON file, set geometry and leakage in parameters and use a separate sweep. Run it with `torchtcad run case.json --strict -o sweep1`.

~~~json
{
  "template": "gaa3d",
  "parameters": {
    "length_nm": 12.0,
    "width_nm": 15.0,
    "height_nm": 5.0,
    "body": "bulk",
    "pts_cm3": 6e18,
    "grid": "tiny",
    "leakage": "both"
  },
  "sweep": {
    "terminal": "gate",
    "fixed": {"drain": 0.05},
    "values": [0.0, 0.05]
  }
}
~~~

`example` writes an expanded device with versioned generator inputs. Recreate a modified expanded deck from the template or the Python constructor so regions, contacts, material parameters and geometry stay consistent. This dedicated generator owns the constitutive models and grid. Use the standard `Device` interface for a free-form external mesh or custom equations.

## Mesh and contacts

| Grid | Vertices | Tetrahedra |
|---|---:|---:|
| tiny | 4,020 | 18,909 |
| coarse | 8,759 | 43,626 |
| intermediate | 18,775 | 97,128 |
| control | 36,987 | 196,896 |
| fine | 76,687 | 418,296 |
| refined | 150,967 | 839,916 |
| dense | 285,231 | 1,608,396 |
| full | 456,370 | 2,592,483 |

The nominal gate length is 12 nm. Three 15 × 5 nm sheets with 1 nm chamfers share raised source and drain blocks. Pitch is 15 nm. The 0.5 nm SiO₂ interfacial layer and 2.5 nm high-k layer are explicit. An equipotential metal boundary wraps each gate dielectric. The geometry includes nitride spacers, 12 nm extensions, a 4 nm lower dielectric and a 50 nm silicon handle. Source and drain end faces and the backside are ideal ohmic contacts. The conduction axis is x, height is y and width is z. The small chamfer on one outer edge of the substrate is part of the reconstructed mesh.

- **bulk** opens the oxide below the raised junctions. The whole semiconductor is connected. The nominal surface acceptor profile has a peak concentration of 6 × 10¹⁸ cm⁻³, a depth of 12 nm and an erfc width of 3 nm. Vary the punch-through stopper with `pts_cm3` or `--pts-cm3`. Setting it to zero retains background and backside doping.
- **isolated** leaves buried oxide across the base. It has two conducting components. With a single grounded contact and no excitation in the handle, both carrier quasi-Fermi potentials there are held at equilibrium. Poisson and the two quantum equations remain coupled. The original handle flux residual is checked separately. Nonzero PTS and tunneling are rejected in this configuration.

Every grid uses linear orthoscheme tetrahedra. Three orthogonal legs give all gradient components. The other pairs have zero stiffness. Nodal volume uses equal lumping. This construction and the corresponding sparsity pattern differ from general unstructured meshes. The full isolated and connected cases have 1,368,744 and 1,377,864 free unknowns, respectively.

## Leakage physics

The device solves Poisson, two continuity equations and density-gradient equations for electrons and holes. Its constants include a channel acceptor density of 10¹⁵ cm⁻³, source and drain peak doping of 2 × 10²⁰ cm⁻³, 2.22 nm underlap, 1.5 nm lateral junction width, 0.013 V effective gate offset, constant mobilities of 970 and 400 cm²/(V·s), mass ratios of 0.26 and 0.49, and boundary penetration length of 0.18 nm. Boltzmann statistics and SRH are enabled. High-field mobility saturation is disabled.

| leakage | Extra terms on the connected body |
|---|---|
| off | None. Carrier drift, diffusion and SRH are still active. |
| gate | Net direct electron exchange between silicon and metal |
| btbt | Local Hurkx interband generation and recombination |
| both | Both mechanisms coupled to the same DC solution |

The gate law constructs rays from interface triangles, including chamfer normals and the lower oxide. The nominal full grid has 13,520 rays. Carrier supply uses an effective Tsu–Esaki integral. Each oxide segment uses a WKB action for a linearly varying barrier. The barrier is recomputed at each Newton step. Its derivative is lagged, while the supply derivative enters the Jacobian. The terminal reaction and electron continuity equation use the same exchange. The default `GateBarrier` assumes offset/mass pairs of (3.1 eV, 0.40) and (1.10 eV, 0.20) and integrates from 0 to 3.2 eV.

For the local interband term, F is the magnitude of a silicon-only fitted potential gradient in V/cm. The signed pair rate is A F^γ exp(−B/F) D, where D = (np − nᵢ²)/[(n + nᵢ)(p + nᵢ)] uses quantum-corrected occupancy. At 300 K the default `Hurkx` parameters are A = 4 × 10¹⁴ in the corresponding cm, V and s units, B = 1.9 × 10⁷ V/cm, and γ = 2.5. The source and field derivatives are included in both continuity rows.

~~~python
from torchtcad import GAA3D, GateBarrier, Hurkx
test = GAA3D(
    leakage="both",
    barrier=GateBarrier(hk_offset_eV=2.05, hk_mass=0.11, nline=16, order=32),
    hurkx=Hurkx(A=4e14, B=1.9e7, gamma=2.5),
)
~~~

## Reading the currents

Current into the device from an electrode is positive. The section convention is positive from drain to source. The currents in paths.csv are in amperes.

| Output | Meaning |
|---|---|
| I_A / Q_C | Four signed terminal currents and charges |
| sheet_A | Gated section currents, ordered bottom, middle, top |
| body_cut_A | Lateral current below the stack at the same section |
| body_n_A, body_p_A | Electron and hole components of that lateral current |
| I_A["body"] | Current at the backside contact |
| gate_right_A, net_body_right_A | Gate and body reactions on the drain side |
| pair_gen_A, pair_loss_A | Integrated positive generation and recombination multiplied by q |
| cut_error_A, cut_left_error_A | Right and left subdomain balance errors |

The drain current equals the sum of the three section currents plus body_cut_A, minus the right-side body and gate reactions. Pair generation is already included in the coupled current. Adding the equivalent pair rate again double counts it. The channel path and body terminal use different integration surfaces.

The VTU export writes positively oriented cells, contact_id, Qn_V, Qp_V, exact cellwise J_cell_A_cm2 and projected nodal current vectors. Negative BTBT_recombination_A indicates generation. gate_e_transfer_A counts the gate reaction assigned to each interface vertex. Oxide current vectors exclude metallic or tunneling paths.

## GPU and restarts

Install the cuda12 extra and run `torchtcad doctor`. The CUDA path uses FP64 edge transport and cuDSS with host DG assembly. Larger grids reuse factors as a right preconditioner. An explicitly evaluated relative linear residual above 10⁻⁷ triggers factorization of the current Jacobian. Keep the solver, bias schedule and output settings fixed when timing.

~~~console
torchtcad gaa3d --backend cuda --grid control --drain 0.7 --gate 0 --fields -o seed
torchtcad gaa3d --backend cuda --grid control --drain 0.7 --gate 0 0.35 0.7 --leakage both --seed seed --fields -o coupled
torchtcad export coupled --all-points -o coupled.html
~~~

The seed must be an accepted bulk solve with fields, the same geometry, doping and transport parameters, and tunneling disabled. A positive-activity predictor initializes the coupled nonlinear solve. The first point must converge with the new sources. A restart excludes the cost of creating its seed. The replay command performs an independent cold solve from the saved physical deck. Large runs can be expensive. Use the CLI for meshes above Studio's quantum-device limit. The full CUDA case was tested on an RTX 5880 Ada with 49,140 MiB. A 12 GB GPU should start on a smaller grid.

## Evidence and limits

This model reconstructs the three-sheet geometry in [Mu et al., SISPAD 2024, figures 8–10](https://in4.iue.tuwien.ac.at/pdfs/sispad2024/SISPAD_2024_05.pdf#page=4). The gate length, sheet dimensions and number of tetrahedra match the reported values. No Synopsys deck, original mesh, private PDK or licensed solver output file is distributed. Unpublished profiles and coefficients were assumed or selected against the digitized 0.05 V transfer curve. The 0.70 V curve was held out of that fit. The connected substrate and the tunneling laws are separate sensitivity experiments.

See [Yoo et al.](https://doi.org/10.3390/nano12040591) on bottom isolation, the [Charon manual](https://www.sandia.gov/app/uploads/sites/106/2022/08/Charon_UserManual-v2_2.pdf#page=103) for local BTBT parameters, [Gehring](https://www.iue.tuwien.ac.at/phd/gehring/node123.html) for the gate supply integral, and [Berkeley table 4.1](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2002/ERL-02-19.pdf#page=104) and [Monaghan et al.](https://doi.org/10.1016/j.sse.2008.09.018) for example barrier parameters.

The model does not include hole gate tunneling, nonlocal interband tunneling, source-to-drain quantum transmission, trap-assisted tunneling, self-heating, wiring resistance or process variability. Its leakage and high-field constants are illustrative. The connected example has no measured process calibration. Do not use mesh agreement or conservation alone as evidence of silicon accuracy.
