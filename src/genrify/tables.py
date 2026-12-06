"""Tablas de resultados con el formato común para la memoria, el README y las diapositivas.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Los CSV guardan las métricas entre 0 y 1. Aquí se pasan a porcentaje con un decimal y coma
decimal, y se marca en negrita el mejor valor de cada columna de métricas.
"""

import pandas as pd

# Columnas fijas de resultados/resumen.csv, en este orden.
SUMMARY_COLUMNS = [
    "experiment",
    "model",
    "variant",
    "split",
    "accuracy",
    "f1_macro",
    "epochs",
    "seed",
    "config",
    "commit",
]


def percentage(value: float) -> str:
    """Convierte una proporción en porcentaje con un decimal y coma decimal.

    Args:
        value: Proporción entre 0 y 1.

    Returns:
        Texto como «61,3 %».
    """
    return f"{value * 100:.1f}".replace(".", ",") + " %"


def _format_cells(df: pd.DataFrame, metrics: list[str], bold: str) -> list[list[str]]:
    """Formatea las celdas y aplica la negrita al máximo de cada métrica."""
    rows = []
    for _, row in df.iterrows():
        cells = []
        for column in df.columns:
            value = row[column]
            if column in metrics:
                text = percentage(value)
                if value == df[column].max():
                    text = bold.format(text)
                cells.append(text)
            else:
                cells.append(str(value))
        rows.append(cells)
    return rows


def markdown_table(df: pd.DataFrame, metrics: list[str]) -> str:
    """Genera una tabla Markdown con las métricas en porcentaje y el mejor valor en negrita.

    Args:
        df: Tabla con las columnas ya renombradas para mostrar.
        metrics: Columnas que contienen proporciones entre 0 y 1.

    Returns:
        Tabla en Markdown, con las métricas alineadas a la derecha.
    """
    header = "| " + " | ".join(df.columns) + " |"
    alignment = "|" + "|".join("---:" if c in metrics else "---" for c in df.columns) + "|"
    body = ["| " + " | ".join(r) + " |" for r in _format_cells(df, metrics, "**{}**")]
    return "\n".join([header, alignment, *body])


def latex_table(
    df: pd.DataFrame,
    metrics: list[str],
    widths: list[str],
    caption: str,
    label: str,
) -> str:
    """Genera una tabla LaTeX con el estilo de la memoria (cabecera en tinta y bordes).

    Usa las macros \\cabi y \\cab y los tipos de columna P y C definidos en memoria/estilo.tex.

    Args:
        df: Tabla con las columnas ya renombradas para mostrar.
        metrics: Columnas que contienen proporciones entre 0 y 1.
        widths: Ancho de cada columna, por ejemplo «3cm».
        caption: Pie de la tabla.
        label: Etiqueta para las referencias cruzadas.

    Returns:
        Entorno table completo, listo para incluir con \\input.
    """
    column_types = "|".join(
        f"C{{{w}}}" if c in metrics else f"P{{{w}}}"
        for c, w in zip(df.columns, widths, strict=True)
    )
    header = [f"\\cabi{{{widths[0]}}}{{{df.columns[0]}}}"] + [
        f"\\cab{{{w}}}{{{c}}}" for c, w in zip(df.columns[1:], widths[1:], strict=True)
    ]
    rows = [
        "    " + " & ".join(r).replace("%", "\\%") + r" \\ \hline"
        for r in _format_cells(df, metrics, "\\textbf{{{}}}")
    ]
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"  \centering",
            f"  \\begin{{tabular}}{{|{column_types}|}}",
            r"    \hline",
            "    " + " & ".join(header) + r" \\ \hline",
            *rows,
            r"  \end{tabular}",
            f"  \\caption{{{caption}}}",
            f"  \\label{{{label}}}",
            r"\end{table}",
        ]
    )
