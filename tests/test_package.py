"""Comprobaciones básicas del paquete y de las normas del repositorio.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import ast
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

import genrify

ROOT = Path(__file__).resolve().parents[1]

HEADER_FIELDS = ("Proyecto:", "Asignatura:", "Autor:", "Curso:", "Licencia:")

# Nombres con su forma habitual, que quedan fuera de la regla de minúsculas.
CONVENTIONAL_NAMES = {"README.md", "CHANGELOG.md", "SPEC.md", "AGENTS.md", "CLAUDE.md", "LICENSE"}
NAME_PATTERN = re.compile(r"[a-z0-9_]+(\.[a-z0-9]+)*|\.[a-z0-9_.-]+")


def test_version_matches_pyproject() -> None:
    """La versión del paquete es la misma que la de pyproject.toml."""
    with open(ROOT / "pyproject.toml", "rb") as f:
        version = tomllib.load(f)["project"]["version"]
    assert genrify.__version__ == version


def test_every_py_file_has_header() -> None:
    """Cada archivo .py del repositorio empieza con la cabecera común."""
    files = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts]
    missing = []
    for path in files:
        docstring = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        if not all(field in docstring for field in HEADER_FIELDS):
            missing.append(path.relative_to(ROOT).as_posix())
    assert not missing, f"Archivos sin cabecera: {missing}"


def test_file_names_are_lowercase_snake_case() -> None:
    """Los archivos versionados usan minúsculas, dígitos y guion bajo, sin tildes ni espacios."""
    try:
        output = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git no está disponible")
    wrong = [
        path
        for path in output.splitlines()
        for part in path.split("/")
        if part not in CONVENTIONAL_NAMES and not NAME_PATTERN.fullmatch(part)
    ]
    assert not wrong, f"Nombres que no siguen la regla: {wrong}"


def test_claude_md_imports_agents_md() -> None:
    """CLAUDE.md solo importa AGENTS.md, para que las normas vivan en un único archivo."""
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"
