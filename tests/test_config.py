"""Comprobaciones de la carga de configuraciones.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from pathlib import Path

import pytest

from genrify.config import load_config, merge


def test_merge_keeps_untouched_nested_keys() -> None:
    """Cambiar una clave anidada conserva sus hermanas."""
    base = {"audio": {"sample_rate": 22050, "chunk_seconds": 3.0}, "seed": 42}
    result = merge(base, {"audio": {"chunk_seconds": 5.0}})
    assert result == {"audio": {"sample_rate": 22050, "chunk_seconds": 5.0}, "seed": 42}
    assert base["audio"]["chunk_seconds"] == 3.0


def test_base_loads_from_configs_folder() -> None:
    """base.yaml se encuentra por su nombre y guarda name."""
    config = load_config("base.yaml")
    assert config["name"] == "base"
    assert config["audio"]["sample_rate"] == 22050


def test_repository_relative_path_works_from_any_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """configs/base.yaml se encuentra aunque el directorio actual sea otro, como en un notebook."""
    monkeypatch.chdir(tmp_path)
    assert load_config("configs/base.yaml")["name"] == "base"


def test_experiment_inherits_from_base(tmp_path: Path) -> None:
    """Un experimento hereda de su base y solo cambia lo que escribe."""
    (tmp_path / "base.yaml").write_text("seed: 1\naudio:\n  sample_rate: 22050\n  n: 2\n")
    (tmp_path / "e1_demo.yaml").write_text("base: base.yaml\naudio:\n  n: 3\nmodel: x\n")
    config = load_config(tmp_path / "e1_demo.yaml")
    assert config == {
        "seed": 1,
        "audio": {"sample_rate": 22050, "n": 3},
        "model": "x",
        "name": "e1_demo",
    }


def test_circular_inheritance_fails(tmp_path: Path) -> None:
    """Una herencia circular da un error claro."""
    (tmp_path / "a.yaml").write_text("base: b.yaml\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\n")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_missing_file_fails() -> None:
    """Un archivo que no existe da FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("no_existe.yaml")
