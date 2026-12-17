# Components and attribution

The MIT grant in [LICENSE](LICENSE) covers the project's original source, synthetic data and generated neural weights. Individual dependencies retain their own licenses. The wheel does not include the NVIDIA driver, NVIDIA runtime libraries, Intel MKL, PyTorch, DEVSIM, NumPy, SciPy, Numba or the MCP SDK. The CUDA backend uses a separately installed NVIDIA runtime, NVRTC and cuDSS. The CPU backend can run without NVIDIA packages.

## Measured data

Copyright 2025 IHP PDK Authors. The IHP Open PDK is licensed under Apache 2.0. The public [measurement directory](https://github.com/IHP-GmbH/IHP-Open-PDK/tree/5e6d592e4002946a4616f798c357f0f3c06cf3b6/ihp-sg13g2/libs.doc/meas/MOS) is pinned to revision `5e6d592e4002946a4616f798c357f0f3c06cf3b6`. A copy of the [upstream license](src/torchtcad/data/IHP-LICENSE.txt) accompanies the numerical excerpts. The catalog, extracted terminal values, selected and interpolated gate-voltage samples and associated fitted curves are derived data. The upstream PDK, models, raw MDM measurement files and process recipes are not bundled. No endorsement by the data authors is implied.

## External simulation comparison

The optional [nanowire study](docs/NANOWIRE.md) compares an independently constructed device to [public simulation tables by sosapio](https://github.com/sosapio/gaa-nanowire-bsimcmg/tree/add66117c462e282263a5fc1de8eb959d16f1738/characterization). The upstream program and tabulated reference curves are not bundled. The report contains TorchTCAD calculations and derived error statistics. The tables do not contain measured silicon data.

## Scientific references

Descriptions and numerical references are linked in [Numerical formulation](docs/PHYSICS.md) and [Benchmark reproduction](docs/BENCHMARKS.md). Independent DEVSIM checks call the separately installed public solver. No commercial TCAD executable or licensed process design kit was used. AI tools assisted with implementation, numerical tests and documentation.

## GAA3D

The stack generator, coupling laws and two new fitted matrices are original project work. The [model notes](docs/GAA3D.md) identify the physics references and assumptions. The distribution contains no commercial solver input files.
