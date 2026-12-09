"""Pruebas del formato de las tablas de resultados.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import pandas as pd
import pytest

from genrify import tables

DATA = pd.DataFrame(
    {"Modelo": ["CNN propia", "CNN14"], "Accuracy": [0.6125, 0.85], "F1 macro": [0.6043, 0.8462]}
)
METRICS = ["Accuracy", "F1 macro"]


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


def test_percentage_rounds_halves_the_same_everywhere() -> None:
    """Una media justo en la mitad se redondea hacia arriba, venga por encima o por debajo."""
    assert tables.percentage(0.7664999999999998) == "76,7 %"
    assert tables.percentage(0.7665000000000002) == "76,7 %"


def test_percentage_with_standard_deviation() -> None:
    """Con desviación se escribe «media ± desviación %», y sin ella o con NaN solo la media."""
    assert tables.percentage(0.6904, 0.0123) == "69,0 ± 1,2 %"
    assert tables.percentage(0.6904, float("nan")) == "69,0 %"


def test_seed_summary_averages_each_configuration() -> None:
    """Las semillas de una configuración se resumen en su media y su desviación muestral."""
    summary = pd.DataFrame(
        {
            "experiment": ["e1", "e1", "e1", "e2"],
            "model": ["simple_cnn"] * 3 + ["resnet18"],
            "variant": ["base"] * 4,
            "split": ["valid"] * 4,
            "accuracy": [0.6, 0.7, 0.8, 0.9],
            "f1_macro": [0.5, 0.6, 0.7, 0.8],
            "config": ["configs/e1.yaml"] * 3 + ["configs/e2.yaml"],
            "seed": [42, 43, 44, 42],
        }
    )
    result = tables.seed_summary(summary)
    assert result["seeds"].tolist() == [3, 1]
    assert result.loc[0, "accuracy"] == pytest.approx(0.7)
    assert result.loc[0, "accuracy_std"] == pytest.approx(0.1)
    assert pd.isna(result.loc[1, "accuracy_std"])


def test_tables_write_spread_next_to_the_mean() -> None:
    """La desviación va junto a la media, sin columna propia, y la negrita sigue a la media."""
    data = DATA.assign(std=[0.012, 0.03])
    md = tables.markdown_table(data, METRICS, spread={"Accuracy": "std"})
    assert "**85,0 ± 3,0 %**" in md
    assert "61,3 ± 1,2 %" in md
    assert "std" not in md
    tex = tables.latex_table(
        data, METRICS, ["3cm", "2cm", "2cm"], "Resultados.", "tab:res", spread={"Accuracy": "std"}
    )
    assert r"\textbf{85,0 ± 3,0 \%}" in tex
