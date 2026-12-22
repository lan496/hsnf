# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

hsnf is a Python library for computing Hermite normal form (HNF) and Smith normal form (SNF) of integer matrices, with transformation matrices. It also provides utilities for integer lattice operations and solving integer/modular linear systems.

## Development Commands

Tasks are defined in `mise.toml`; `mise tasks` lists them.

```bash
mise run install      # uv sync --all-extras
mise run test         # pytest
mise run lint         # pre-commit on all files: ruff, ty, uv-lock, pyproject-fmt, ...
mise run docs         # serve the zensical docs with live reload
mise run docs-build   # strict docs build, as on Read the Docs

# Run a single test file or function
uv run pytest tests/test_normal_form.py -v
uv run pytest tests/test_normal_form.py::test_snf_small -v

# Type check only
uv run ty check
```

## Architecture

The library has four modules under `hsnf/`:

- **Z_module.py** -- Core algorithms. `_lll_hermite_normal_form` computes row-style HNF with the LLL-based algorithm of Havas, Majewski, and Matthews (1998), which keeps the transformation matrix small. `ZmoduleHomomorphism.smith_normal_form` applies it to rows and columns alternately. Both run on Python integers (`dtype=object`) and convert to NumPy integers only at the end, raising `OverflowError` if a result does not fit. Public API functions (`smith_normal_form`, `row_style_hermite_normal_form`, `column_style_hermite_normal_form`) are thin wrappers that construct a `ZmoduleHomomorphism` with standard basis and call the corresponding method.
- **utils.py** -- Low-level helpers: extended GCD, Sieve of Eratosthenes for prime factorization, Chinese Remainder Theorem, and the `NDArrayInt` type alias.
- **integer_system.py** -- Solvers built on top of SNF/HNF: `solve_integer_linear_system` (Ax=b over Z), `solve_frobenius_congruent` (Ax=b mod R/Z), and `solve_modular_integer_linear_system` (Ax=b mod q). The modular solver uses prime-power decomposition + CRT.
- **lattice.py** -- Lattice operations: equivalence checking, union, intersection, and dual lattice computation. Uses the identity dual(L1 intersect L2) = union(dual(L1), dual(L2)).

Public API is re-exported from `hsnf/__init__.py`: `smith_normal_form`, `row_style_hermite_normal_form`, `column_style_hermite_normal_form`.

## Key Conventions

- Line length: 99 (black + flake8)
- Import sorting: isort with black profile
- Type annotations use `NDArrayInt` (alias for `npt.NDArray[np.int_]`) from `hsnf/utils.py`
- Version is inferred at build time via `setuptools_scm` (git tags)
- Python 3.8+ compatibility: uses `from __future__ import annotations` and `typing_extensions.TypeAlias`
- Default branch is `main`; CI runs on pushes and PRs to `main`
