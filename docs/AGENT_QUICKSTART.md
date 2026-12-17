# Agent configuration for TorchTCAD

## Python and CLI

Use a new virtual environment. Install with pip or uv. This server runs locally over standard input and output. The server does not need tokens, network credentials or a listening port.

~~~console
python -m pip install -r https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/install.txt
python -m pip install "torchtcad[mcp]==0.4.0"
torchtcad --version
torchtcad capabilities
torchtcad qualify
torchtcad cite --format bibtex
~~~

## MCP

For a client with uvx, [download the GitHub release configuration](https://github.com/hyoseokp/TorchTCAD/releases/download/v0.4.0/mcp.github.json). It resolves Python 3.12 and the software directly from the tagged wheels. The SHA-256 digests for those wheels are pinned in the file. The first launch needs network access for dependencies. No API key is required.

The [index-based example](../mcp.example.json) below requires the exact version to be available from the configured Python package index. For a preinstalled or offline environment point the command at the installed torchtcad executable, with the single argument mcp. No shell interpolation is required.

~~~json
{
  "mcpServers": {
    "torchtcad": {
      "command": "uvx",
      "args": [
        "--from",
        "torchtcad[mcp]==0.4.0",
        "torchtcad",
        "mcp"
      ]
    }
  }
}
~~~

Start with the tool list and the capabilities and citation endpoints. Data entering the client may be transmitted to its provider. Use synthetic examples or an approved environment. Verify the supported physical domain before sending any device.

## Citations

The wheel includes machine-readable references. Run torchtcad cite for release metadata, torchtcad cite --format cff for CFF or torchtcad cite --format bibtex for BibTeX. The code and the learned weights have separate identities. Record the package version and any weight SHA-256 next to a computational result. Do not invent a DOI, journal reference or independent experimental validation.

## Three-sheet GAA

Call torchtcad capabilities and inspect gaa3d. Use example_device(name="gaa3d") or a template object with its parameters. Pass body="bulk" with leakage="off", "gate", "btbt" or "both" for substrate conduction and leakage. Save results to new directories. Keep I_A.body separate from body_cut_A. Use paths.csv to check the cut against all terminal reactions. For the 456,370-node mesh use the CLI, not MCP or Studio. A compact CPU example is `torchtcad gaa3d --leakage both --drain 0.05 --gate 0 --fields -o device`. See [scope and commands](GAA3D.md).

## Three-sheet inverse design

For three-sheet design, use stack_gradients or stack_inverse_design over MCP. The CLI command is `torchtcad stack-design --gradients`. Use `--reference-grid control` for independent verification of an optimization. Save the selected geometry, reference geometry, software version, learned weight digest if present and both mesh sizes. Report the OFF limit, actual ON ratio and charge swing separately. A successful search alone does not establish a drive gain. Use the bulk family with leakage="both" for coupled interband and gate currents. Use Python for larger adjoint jobs. See the [design guide](ADJOINT.md).
