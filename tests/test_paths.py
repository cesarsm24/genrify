"""Pruebas de las rutas del proyecto.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from pathlib import Path

import pytest

from genrify import paths


def test_default_storage_is_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin GENRIFY_STORAGE, todas las carpetas de trabajo están en la raíz del repositorio."""
    monkeypatch.delenv("GENRIFY_STORAGE", raising=False)
    assert paths.data_dir() == paths.ROOT / "datos"
    assert paths.models_dir() == paths.ROOT / "modelos"
    assert paths.pretrained_dir() == paths.ROOT / "modelos" / "preentrenados"
    assert paths.results_dir() == paths.ROOT / "resultados"
    assert paths.figures_dir() == paths.ROOT / "figuras"
    assert (paths.ROOT / "pyproject.toml").exists()


def test_storage_can_be_moved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GENRIFY_STORAGE lleva las carpetas de trabajo a otra, como Google Drive en Colab."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
    assert paths.data_dir() == tmp_path / "datos"
    assert paths.gtzan_dir() == tmp_path / "datos" / "gtzan" / "genres"
    assert paths.results_dir() == tmp_path / "resultados"
    assert paths.figures_dir() == tmp_path / "figuras"


def test_downloads_follow_storage_or_their_own_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Las descargas van a datos/descargas salvo que GENRIFY_DOWNLOADS indique otra carpeta."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
    monkeypatch.delenv("GENRIFY_DOWNLOADS", raising=False)
    assert paths.downloads_dir() == tmp_path / "datos" / "descargas"
    monkeypatch.setenv("GENRIFY_DOWNLOADS", str(tmp_path / "local"))
    assert paths.downloads_dir() == tmp_path / "local"


def test_cache_follows_storage_or_its_own_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """La caché va a datos/cache salvo que GENRIFY_CACHE indique otra carpeta."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
    monkeypatch.delenv("GENRIFY_CACHE", raising=False)
    assert paths.cache_root() == tmp_path / "datos" / "cache"
    monkeypatch.setenv("GENRIFY_CACHE", str(tmp_path / "local"))
    assert paths.cache_root() == tmp_path / "local"
