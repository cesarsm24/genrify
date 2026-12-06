"""Pruebas del formato de las tablas de resultados.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import pandas as pd

from genrify import tables

DATA = pd.DataFrame(
    {"Modelo": ["CNN propia", "CNN14"], "Precisión": [0.6125, 0.85], "F1 macro": [0.6043, 0.8462]}
)
METRICS = ["Precisión", "F1 macro"]


def test_percentage_one_decimal_and_comma() -> None:
    """Las proporciones salen en porcentaje con un decimal y coma decimal."""
    assert tables.percentage(0.6125) == "61,3 %"
    assert tables.percentage(1.0) == "100,0 %"


def test_markdown_marks_best_in_bold() -> None:
    """En Markdown el máximo de cada métrica va en negrita y alineado a la derecha."""
    md = tables.markdown_table(DATA, METRICS)
    assert "**85,0 %**" in md
    assert "**61,3 %**" not in md
    assert "|---|---:|---:|" in md


def test_latex_uses_report_style() -> None:
    """En LaTeX se usan las macros de cabecera, se escapa el % y se marca el mejor valor."""
    tex = tables.latex_table(DATA, METRICS, ["3cm", "2cm", "2cm"], "Resultados.", "tab:res")
    assert r"\cabi{3cm}{Modelo}" in tex
    assert r"\textbf{85,0 \%}" in tex
    assert r"\label{tab:res}" in tex
