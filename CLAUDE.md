# CLAUDE.md - Flower Codebase Guide for AI Assistants

This document provides essential context for AI assistants working with the Flower codebase.

## Project Overview

**Flower** (`flwr`) is a federated AI framework for building federated learning, federated evaluation, and federated analytics systems. It's framework-agnostic, supporting PyTorch, TensorFlow, JAX, Hugging Face, scikit-learn, XGBoost, Pandas, and many others.

- **Main package version**: 1.26.0
- **License**: Apache-2.0
- **Python support**: 3.10, 3.11, 3.12, 3.13

## Repository Structure

```
flower/
├── framework/          # Core Python framework (flwr package)
│   ├── py/flwr/        # Main Python source code
│   ├── proto/          # Protocol buffer definitions
│   ├── docs/           # Sphinx documentation
│   ├── dev/            # Development scripts (test.sh, format.sh)
│   └── docker/         # Docker configurations
├── datasets/           # flwr-datasets package (v0.5.0)
│   └── flwr_datasets/  # Federated dataset utilities
├── intelligence/       # On-device AI implementations
│   ├── swift/          # iOS/macOS SDK
│   ├── ts/             # TypeScript/Node.js library
│   └── kt/             # Kotlin/Android SDK
├── baselines/          # 30+ reference FL paper implementations
├── examples/           # 46+ usage examples
├── benchmarks/         # Performance benchmarks
├── dev/                # Root-level dev scripts (examples/benchmarks)
└── glossary/           # Terminology documentation
```

## Key Source Code Locations

### Framework Core (`framework/py/flwr/`)

| Module | Purpose |
|--------|---------|
| `app/` | Core application abstractions (ClientApp, ServerApp) |
| `cli/` | Command-line interface (`flwr` command) |
| `client/` | Client interface and implementations |
| `server/` | Server logic including strategies |
| `server/strategy/` | 25+ FL strategies (FedAvg, FedProx, FedAdam, etc.) |
| `common/` | Shared utilities, serialization, typing |
| `proto/` | Generated protobuf code (DO NOT edit manually) |
| `simulation/` | Ray-based simulation engine |
| `superlink/` | Central federation manager (LinkState, Fleet) |
| `supernode/` | Client-side federation node |
| `supercore/` | Core infrastructure components |

### Important Files

- `framework/pyproject.toml` - Main Python dependencies and config
- `framework/py/flwr/server/strategy/strategy.py` - Base Strategy class
- `framework/py/flwr/client/client.py` - Base Client interface
- `framework/proto/flwr/proto/*.proto` - Protocol buffer definitions

## Development Commands

### Setup

```bash
# Bootstrap development environment
./dev/bootstrap.sh

# Install framework with all extras
cd framework && poetry install --all-extras
```

### Testing

```bash
# Run all framework tests (from framework/ directory)
./dev/test.sh

# Run pytest only
python -m pytest --cov=py/flwr

# Run tests for examples/benchmarks (from root)
./dev/test.sh
```

### Formatting

```bash
# Format framework code (from framework/ directory)
./framework/dev/format.sh

# Format examples/benchmarks (from root)
./dev/format.sh
```

### Key Test Commands

The framework test script (`framework/dev/test.sh`) runs these checks in order:
1. `clang-format` - Proto file formatting
2. `isort` - Import sorting
3. `black` - Code formatting
4. `docformatter` - Docstring formatting
5. `docsig` - Docstring signature validation
6. `ruff` - Linting
7. `mypy` - Type checking
8. `pylint` - Static analysis
9. `pytest` - Unit tests
10. `mdformat` - Markdown formatting
11. `taplo` - TOML formatting

## Code Conventions

### File Naming
- Test files: `*_test.py` (same directory as module)
- Proto files: `*.proto` in `framework/proto/flwr/proto/`

### Copyright Header
All Python files require this copyright header:
```python
# Copyright 2025 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# ...
```

### Style Configuration
- **Line length**: 88 characters
- **Import sorting**: isort with black profile
- **Docstrings**: NumPy convention
- **Type hints**: Required (mypy strict mode)

### Key Style Rules (from pyproject.toml)
```toml
[tool.black]
line-length = 88
target-version = ["py310", "py311", "py312", "py313"]

[tool.isort]
profile = "black"
known_first_party = ["flwr", "flwr_tool"]

[tool.ruff.lint.pydocstyle]
convention = "numpy"

[tool.mypy]
strict = true
```

### Import Conventions
```python
# Standard library imports
import os
from typing import Any

# Third-party imports
import numpy as np

# Flower imports
from flwr.common import Context, RecordDict
from flwr.server.strategy import FedAvg
```

## Testing Patterns

### Test File Structure
```python
# Copyright header...
"""Module description tests."""

import pytest
from flwr.module import function_under_test

class TestClassName:
    """Test class description."""

    def test_specific_behavior(self) -> None:
        """Test specific behavior."""
        result = function_under_test(input)
        assert result == expected
```

### Running Specific Tests
```bash
# Run single test file
python -m pytest py/flwr/common/serde_test.py -v

# Run tests matching pattern
python -m pytest -k "test_fedavg" -v

# Run with coverage
python -m pytest --cov=py/flwr --cov-report=html
```

## CLI Entry Points

Defined in `framework/pyproject.toml`:
- `flwr` - Main CLI
- `flwr-simulation` - Simulation engine
- `flower-superlink` - Federation server
- `flower-supernode` - Federation client node
- `flwr-serverapp` - Server application
- `flwr-clientapp` - Client application

## Protocol Buffers

Proto files are in `framework/proto/flwr/proto/`. Key files:
- `message.proto` - Core FL messages
- `transport.proto` - Transport layer
- `federation.proto` - Server-node federation
- `recorddict.proto` - Data records

**Important**: Never edit files in `framework/py/flwr/proto/` directly. These are auto-generated from `.proto` files.

To regenerate protos:
```bash
./framework/dev/check-protos.sh
```

## Strategies

Available strategies in `flwr.server.strategy`:
- `FedAvg` - Federated Averaging (default)
- `FedProx` - FedAvg with proximal term
- `FedAdam`, `FedAdagrad`, `FedYogi` - Adaptive optimizers
- `FedAvgM` - FedAvg with momentum
- `FedMedian`, `FedTrimmedAvg` - Robust aggregation
- `Krum`, `Bulyan` - Byzantine-resilient
- `DPFedAvgFixed`, `DPFedAvgAdaptive` - Differential privacy
- `QFedAvg` - Fair federated learning
- `FedXgb*` - XGBoost variants

## Common Patterns

### Creating a Client
```python
from flwr.client import NumPyClient

class MyClient(NumPyClient):
    def get_parameters(self, config):
        return get_weights()

    def fit(self, parameters, config):
        set_weights(parameters)
        train()
        return get_weights(), len(data), {}

    def evaluate(self, parameters, config):
        set_weights(parameters)
        loss, accuracy = test()
        return loss, len(data), {"accuracy": accuracy}
```

### Creating a Strategy
```python
from flwr.server.strategy import FedAvg

strategy = FedAvg(
    fraction_fit=0.5,
    fraction_evaluate=0.5,
    min_fit_clients=2,
    min_evaluate_clients=2,
    min_available_clients=2,
)
```

## Intelligence (On-Device AI)

### TypeScript (`intelligence/ts/`)
```bash
pnpm install
pnpm build
pnpm test
```

### Swift (`intelligence/swift/`)
Uses Swift Package Manager. iOS 16+ / macOS 14+ required.

### Kotlin (`intelligence/kt/`)
Uses Gradle build system for Android.

## CI/CD

Main workflows in `.github/workflows/`:
- `framework.yml` - Python tests for all versions
- `framework-e2e.yml` - End-to-end tests
- `datasets.yml` - Datasets library tests
- `intelligence-*.yml` - Swift/TS/Kotlin tests
- `baselines.yml` - Baseline example tests

## Documentation

Build docs:
```bash
cd framework/docs && make html
```

Docs use Sphinx with:
- RST format
- NumPy docstring style
- Furo theme
- Multiple language translations

## Datasets Library

The `flwr-datasets` package provides federated dataset utilities:

```python
from flwr_datasets import FederatedDataset

fds = FederatedDataset(dataset="mnist", partitioners={"train": 10})
partition = fds.load_partition(0)
```

Key partitioners:
- `IidPartitioner` - IID distribution
- `DirichletPartitioner` - Non-IID with Dirichlet
- `PathologicalPartitioner` - Extreme non-IID
- `NaturalIdPartitioner` - Natural client grouping

## Best Practices for AI Assistants

1. **Always run tests** after making changes: `./framework/dev/test.sh`
2. **Format code** before committing: `./framework/dev/format.sh`
3. **Check types** with mypy: `python -m mypy py`
4. **Don't edit proto files** in `py/flwr/proto/` - edit `.proto` sources instead
5. **Follow NumPy docstring convention** for all public functions
6. **Add tests** for new functionality in `*_test.py` files
7. **Use type hints** everywhere - mypy runs in strict mode
8. **Keep line length** under 88 characters
9. **Use explicit imports** with `as` alias pattern in `__init__.py`

## Quick Reference

| Task | Command |
|------|---------|
| Run all tests | `cd framework && ./dev/test.sh` |
| Format code | `cd framework && ./dev/format.sh` |
| Type check | `cd framework && python -m mypy py` |
| Single test | `python -m pytest path/to/test.py -v` |
| Build docs | `cd framework/docs && make html` |
| Install dev | `cd framework && poetry install --all-extras` |
