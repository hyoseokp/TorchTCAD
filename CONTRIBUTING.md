# Contributing

Use an isolated environment and keep the archived `reproduce/` files intact. Write a regression test for each numerical change. A model contribution should specify physical assumptions, units, supported domains, parameter provenance, a convergence study and an independent check. Use a separate data split for model selection and final evaluation.

A practical local check is `python -m pip install -e ".[test,io,studio,mcp]"`, followed by `python -m pytest -m "not cuda" -q`. Install the CUDA extra for the complete GPU suite. The PyTorch and browser checks are enabled by the corresponding optional dependencies. Use `ruff check --select F,I src tests benchmarks scripts`. Build the wheel and repeat tests outside the source tree before a release. Never upload private PDKs, hardware credentials, machine-specific paths or user device data.

Changes to the learned domain should update the model card, stored hashes, CLI constraints, Python checks and calibration data together. Record timings with the hardware, precision, mesh, enforced tolerances, voltage points, warm-up and measurement boundary.
