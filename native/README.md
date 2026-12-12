# riskpulse-native (`rp_native`)

C++20 inference engine for RiskPulse model bundles. Design, parity contract and targets:
[ADR-0019](../docs/adr/0019-native-inference-engine.md).

- `include/rp/engine.hpp`, `src/engine.cpp`: the engine (no Python dependency).
- `src/python.cpp`: the pybind11 module `riskpulse_native._engine`.
- `bench/bench_engine.cpp`: standalone single-row and batch benchmark (no Python).
- `tests/test_engine.cpp`: C++ tests, including truncated and bit-flipped blobs; CI runs them
  under AddressSanitizer and UndefinedBehaviorSanitizer.

Build the Python module with the project's `native` extra (`uv sync --extra native`, or
`make native`). Build the C++ tools on their own with:

```bash
cmake -S native -B build/native -DRP_BUILD_PYTHON=OFF -DRP_BUILD_TOOLS=ON [-DRP_SANITIZE=ON]
cmake --build build/native && ctest --test-dir build/native --output-on-failure
```

The Python package `riskpulse` never requires this one. Without it, or for a model family
the engine does not support, scoring uses the Python reference path.
