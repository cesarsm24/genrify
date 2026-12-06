"""Comprobaciones básicas del paquete."""

import tomllib
from pathlib import Path

import genrify

RAIZ = Path(__file__).resolve().parents[1]


def test_version_coincide_con_pyproject() -> None:
    """La versión del paquete debe ser la misma que la de pyproject.toml."""
    with open(RAIZ / "pyproject.toml", "rb") as f:
        version = tomllib.load(f)["project"]["version"]
    assert genrify.__version__ == version
