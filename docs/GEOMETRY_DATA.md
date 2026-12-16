# GAA geometry-only dataset

This dataset is a worked use of the general solver. It contains synthetic numerical labels and no fitted current generator. The independent input variables are dimensions in nm. All materials and electrostatic offsets are fixed.

| Input | Minimum | Maximum |
|---|---:|---:|
| Gate length | 14 | 24 |
| Sheet width | 10 | 21 |
| Sheet thickness | 4.8 | 7.5 |
| Extension on either side | 8 | 13 |
| Signed junction underlap | −1 | 1 |

The design uses one n-channel rectangular Si nanosheet at 300 K with 1 nm equivalent oxide thickness. The gate offset is −80 mV and the source is grounded. The channel acceptor density is 10¹⁶ cm⁻³. The donors in the source and drain are 10¹⁹ cm⁻³ with an erfc transition scale of 1.5 nm. A negative underlap represents overlap. Total length and cross-section vary. The separate inverse demonstration fixes both of these quantities.

A scrambled five-dimensional Sobol design uses seed 147923. All points from a geometry stay in one partition. The partition contains 192 training devices, 32 validation devices and 32 test devices. Each device has two drain voltages, 0.05 and 0.70 V, with 29 gate values from 0 to 0.70 V. Each DC solution has one 1 MHz linearization. The classical calculation uses 3,311 nodes. Sixteen test devices also have an 8,235-node solve for a mesh audit. These larger-grid curves are separate from the training labels.

## Files

- `geometry.csv` maps design IDs to dimensions, split and the refinement flag.
- `curves.csv` contains one row per bias with currents, charge, transconductance, output conductance, signed capacitances and balance checks. A positive terminal current flows into the device. The gate is insulating.
- `metrics.csv` contains transfer metrics. On-current refers to the high gate endpoint at the stated drain bias. The constant-current threshold is 100 nA per device. The SS window is 1 pA to 1 nA. Missing or unbracketed quantities are left empty with an issue entry.
- `refinement.csv` records classical grid differences for both drain voltages on each audited device. The denser calculation also contains discretization error.
- `dataset.json` includes the seed, ranges, code digest, balance checks and hashes of the primary tables.
- `associations.csv` and `associations.json` summarize ordinary Spearman and partial rank correlations for each split. The partial coefficient is the correlation between residuals after linearly removing the other four geometry ranks from the selected input and the output rank. It describes the selected range. It cannot establish causation or predict behavior outside that range.
- `GAA_Explorer.html` is a self-contained Korean browser for the geometry data. It can pin a comparison curve, switch drain bias, plot different observables and export the selected data as CSV. A leakage ceiling and objective select the best sampled design in the active split. This is a discrete search. Use the device JSON button to export that geometry and voltage path. To recompute, import it in Studio using Open, or use the CLI with the 1 MHz option.
- `example_device.json` is the complete physical deck for the first design at high drain bias. Recompute with the same small-signal frequency. The generation code uses the extrapolation predictor and stricter state tolerances.

## Reproduction

```console
python benchmarks/geometry_dataset.py generate --backend cuda
python benchmarks/geometry_dataset.py collect --out validation/geometry_dataset
python benchmarks/geometry_analysis.py --out validation/geometry_dataset
python benchmarks/geometry_effects.py --backend cuda
```

The generator supports `--start`, `--stop`, `--shard` and `--shards`. Keep input and solver settings fixed across shards. It reuses a matching complete record. The collector requires a new destination and checks the full input set and signal alignment. The optional sensitivity experiment computes direct centered changes and discrete adjoints at the middle of the input box. The finite intervention changes one scalar by plus and minus 5% of its full span. Percent changes use the midpoint response as denominator.

For a dimension-only learning task use only the five named geometry values as free inputs. Train one output curve per drain bias or encode the bias explicitly. Do not feed sample identity, solver timing, split flags, mesh diagnostics or electrical quantities as geometry features. Reserve a separate set of designs for any new test if the public test labels guided model selection. A classic drift–diffusion result is not a substitute for measurement, calibrated scattering or quantum transport.
