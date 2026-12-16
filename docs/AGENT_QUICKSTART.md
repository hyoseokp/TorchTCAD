# Agent configuration for TorchTCAD

## Python and CLI

Use a new virtual environment. Install with pip or uv. This server runs locally over standard input and output. The server does not need tokens, network credentials or a listening port.

~~~console
python -m pip install "torchtcad[mcp]==0.2.0"
torchtcad --version
torchtcad capabilities
torchtcad qualify
torchtcad cite --format bibtex
~~~

## MCP

For an MCP client that accepts an mcpServers dictionary, copy the [example](../mcp.example.json) into the client's supported configuration. With uvx available the example resolves the exact published package on first run. For a preinstalled or offline environment point the command at the installed torchtcad executable, with the single argument mcp. No shell interpolation is required.

~~~json
{
  "mcpServers": {
    "torchtcad": {
      "command": "uvx",
      "args": [
        "--from",
        "torchtcad[mcp]==0.2.0",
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
