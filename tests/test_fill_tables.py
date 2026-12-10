"""Pruebas del script que rellena las tablas de la memoria.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import fill_tables
import pytest

from genrify import paths


def test_fill_replaces_only_marked_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """Se sustituye lo que hay entre las marcas y el resto del texto queda igual."""
    monkeypatch.setitem(fill_tables.TABLES, "prueba", lambda: "| a |\n|---|\n| 1 |")
    text = "Antes\n\n<!-- tabla:prueba -->\nvieja\n<!-- /tabla:prueba -->\n\nDespués\n"
    result = fill_tables.fill(text, {})
    assert result == (
        "Antes\n\n<!-- tabla:prueba -->\n\n| a |\n|---|\n| 1 |\n\n"
        "<!-- /tabla:prueba -->\n\nDespués\n"
    )
    assert fill_tables.fill(result, {}) == result


def test_fill_rejects_unknown_table() -> None:
    """Una marca sin tabla que la genere es un error, no un hueco silencioso."""
    with pytest.raises(ValueError, match="Tabla desconocida"):
        fill_tables.fill("<!-- tabla:nada -->\n<!-- /tabla:nada -->", {})


def test_documents_are_up_to_date() -> None:
    """Las tablas escritas en la memoria y el README coinciden con los resultados guardados."""
    if not (paths.ROOT / "resultados" / "resumen.csv").is_file():
        pytest.skip("Sin resultados en el repositorio")
    assert fill_tables.build(check=True) == []
