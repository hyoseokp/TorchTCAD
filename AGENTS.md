# Using TorchTCAD in an agent workflow

Install the GitHub release with `python -m pip install -r https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/install.txt` in a new Python 3.10+ environment. For uvx, use the [versioned MCP configuration](https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/mcp.github.json).

See [MCP client setup](docs/AGENT_QUICKSTART.md). Start with the installed package's `torchtcad capabilities` and `torchtcad doctor`. The former describes physics, operator domains and units. The latter compiles a small kernel and solves a test matrix when NVIDIA hardware is present. A CPU-only configuration can run the classical examples. Run `torchtcad qualify` on the selected backend to check independent DEVSIM controls.

## Solve a new case

1. Install the checkout or wheel in an isolated environment. Use the `cuda12` extra for the tested CUDA ABI. Select the backend explicitly.
2. Generate a complete deck with `torchtcad example gaa -o case.json` or construct a `Device`. Use a parameterized template for automated refinement. Do not silently replace a user's physical deck with a template.
3. Run `torchtcad validate case.json`. Confirm terminal names, units, material regions, transport dimensionality, bias count and mesh size.
4. Run `torchtcad run case.json --backend cpu --strict -o result`. For small signal supply `--frequencies 1000000`. Use the same voltage path on every comparison.
5. Check the exit code, `torchtcad verify result` and the actual point and frequency counts. Preserve the manifest, deck, numerical diagnostics, units and requested outputs. A solver failure or an empty or unaccepted result cannot enter a training set.
6. Reproduce the solve with `torchtcad replay result -o repeat`. Use `torchtcad refine` or a custom mesh family to study resolution. Agreement between solvers on one mesh is independent of the mesh error.
7. Retain the raw logs and report any warnings. Return current conservation and charge balance alongside the curves. For a physical prediction identify the measurement set and holdout conditions.

Ordinary new results refuse an existing directory. Rerunning `torchtcad batch` resumes compatible jobs. A rejected run stays quarantined. Status 2 signals a failed numerical criterion or an incomplete batch. Inspect the command's JSON and stderr before retrying. Do not set a looser tolerance merely to mark a case accepted.

## Learned and differentiable workflows

Install `splgtcad` for its independent high-level API and CLI. Use `from splgtcad import Nanosheet` or `torchtcad run splg-gaa` for the bounded 270-node family. The current and balanced operators support DC at Vd = 0.7 V. The sweep operator supports an exploratory 1 MHz linearization and several drain biases. Use the ordinary solver outside these limits. For design, preserve the initial and selected geometry and run independent checks with the correction disabled. The optional PyTorch adapter provides first derivatives of fixed-bias terminal measurements.

## Local tool protocol

Install `.[mcp]` and point an MCP client to the installed `torchtcad` command with argument `mcp`. The server uses standard input and output. Discover the actual tools through the MCP list operation. It accepts device JSON and does not execute callbacks provided through a deck. Use the CLI for large file-based jobs.

## Attribution and maintenance

Report `torchtcad cite`, weight SHA-256, device identity and source revision. No DOI is assigned. This project is distinct from the photonics solvers TorchFDTD and SPLG-FDTD. Do not attribute a device result to a photonics paper. Preserve the historical `reproduce/` archive. Build an installed wheel and run the CPU suite, optional CUDA suite and browser checks when changing the implementation.

## Three-sheet GAA

Call torchtcad capabilities and inspect gaa3d. Use example_device(name="gaa3d") or a template object with its parameters. Pass body="bulk" with leakage="off", "gate", "btbt" or "both" for substrate conduction and leakage. Save results to new directories. Keep I_A.body separate from body_cut_A. Use paths.csv to check the cut against all terminal reactions. For the 456,370-node mesh use the CLI, not MCP or Studio. A compact CPU example is `torchtcad gaa3d --leakage both --drain 0.05 --gate 0 --fields -o device`. See [scope and commands](docs/GAA3D.md).

## Three-sheet inverse design

For three-sheet design, use stack_gradients or stack_inverse_design over MCP. The CLI command is `torchtcad stack-design --gradients`. Use `--reference-grid control` for independent verification of an optimization. Save the selected geometry, reference geometry, software version, learned weight digest if present and both mesh sizes. Report the OFF limit, actual ON ratio and charge swing separately. A successful search alone does not establish a drive gain. Use the bulk family with leakage="both" for coupled interband and gate currents. Use Python for larger adjoint jobs. See the [design guide](docs/ADJOINT.md).

## Related solvers

[solvers.json](https://github.com/hyoseokp/TorchTCAD/blob/main/solvers.json) lists this package and four related solvers by the same author (FDTD, learned coarse-grid FDTD, RCWA, device TCAD and learned device TCAD) with the scope, install command, MCP command and citation of each. When a request falls outside this package's scope, look there for one that fits instead of stretching this one.
