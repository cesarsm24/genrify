"""Tablas de resultados con el formato común para la memoria, el README y las diapositivas.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Los CSV guardan las métricas entre 0 y 1, con una fila por semilla. Aquí se resumen las
semillas con su media y desviación típica, se pasan a porcentaje con un decimal y coma decimal,
y se marca en negrita el mejor valor de cada columna de métricas.
"""

import math
from decimal import ROUND_HALF_UP, Decimal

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


# Métricas que se resumen entre semillas y columnas que identifican una configuración.
METRIC_COLUMNS = ["accuracy", "f1_macro"]
RUN_COLUMNS = ["experiment", "model", "variant", "split", "config"]


def _decimal(value: float) -> str:
    """Proporción en porcentaje con un decimal y coma decimal, sin el símbolo.

    Las métricas llevan cuatro decimales, así que la media de tres semillas cae a menudo justo
    en la mitad, como 76,65 %. En coma flotante esa media sale un poco por encima o por debajo
    según la plataforma, y el redondeo cambiaría de un equipo a otro. Por eso se recorta antes
    a seis decimales y se redondea la mitad hacia arriba.
    """
    percent = Decimal(f"{value * 100:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return str(percent).replace(".", ",")


def percentage(value: float, std: float | None = None) -> str:
    """Convierte una proporción en porcentaje con un decimal y coma decimal.

    Args:
        value: Proporción entre 0 y 1.
        std: Desviación típica entre semillas, también como proporción. Si falta o no se puede
            calcular, porque solo hay una semilla, se escribe solo el valor.

    Returns:
        Texto como «61,3 %» o «61,3 ± 1,2 %».
    """
    if std is None or math.isnan(std):
        return _decimal(value) + " %"
    return f"{_decimal(value)} ± {_decimal(std)} %"


def seed_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Resume las filas de resumen.csv de cada configuración, una por semilla.

    Args:
        summary: Contenido de resultados/resumen.csv.

    Returns:
        Una fila por configuración y partición con el número de semillas, la media de cada
        métrica y su desviación típica muestral en la columna con el sufijo _std.
    """
    grouped = summary.groupby(RUN_COLUMNS, sort=False)
    result = grouped.size().rename("seeds").to_frame()
    for metric in METRIC_COLUMNS:
        result[metric] = grouped[metric].mean()
        result[f"{metric}_std"] = grouped[metric].std()
    return result.reset_index()


def _visible(df: pd.DataFrame, spread: dict[str, str]) -> list[str]:
    """Columnas que se muestran, sin las de desviación típica."""
    return [c for c in df.columns if c not in spread.values()]


def _format_cells(
    df: pd.DataFrame, metrics: list[str], bold: str, spread: dict[str, str]
) -> list[list[str]]:
    """Formatea las celdas y aplica la negrita al máximo de cada métrica."""
    rows = []
    for _, row in df.iterrows():
        cells = []
        for column in _visible(df, spread):
            value = row[column]
            if column in metrics:
                std = row[spread[column]] if column in spread else None
                text = percentage(value, std)
                if value == df[column].max():
                    text = bold.format(text)
                cells.append(text)
            else:
                cells.append(str(value))
        rows.append(cells)
    return rows


def markdown_table(
    df: pd.DataFrame, metrics: list[str], spread: dict[str, str] | None = None
) -> str:
    """Genera una tabla Markdown con las métricas en porcentaje y el mejor valor en negrita.

    Args:
        df: Tabla con las columnas ya renombradas para mostrar.
        metrics: Columnas que contienen proporciones entre 0 y 1.
        spread: Columna de desviación típica de cada métrica, que se escribe junto a la media
            con «±» y no aparece como columna propia.

    Returns:
        Tabla en Markdown, con las métricas alineadas a la derecha.
    """
    spread = spread or {}
    columns = _visible(df, spread)
    header = "| " + " | ".join(columns) + " |"
    alignment = "|" + "|".join("---:" if c in metrics else "---" for c in columns) + "|"
    body = ["| " + " | ".join(r) + " |" for r in _format_cells(df, metrics, "**{}**", spread)]
    return "\n".join([header, alignment, *body])


def latex_table(
    df: pd.DataFrame,
    metrics: list[str],
    widths: list[str],
    caption: str,
    label: str,
    spread: dict[str, str] | None = None,
) -> str:
    """Genera una tabla LaTeX con el estilo de la memoria (cabecera en tinta y bordes).

    Usa las macros \\cabi y \\cab y los tipos de columna P y C definidos en memoria/estilo.tex.

    Args:
        df: Tabla con las columnas ya renombradas para mostrar.
        metrics: Columnas que contienen proporciones entre 0 y 1.
        widths: Ancho de cada columna visible, por ejemplo «3cm».
        caption: Pie de la tabla.
        label: Etiqueta para las referencias cruzadas.
        spread: Columna de desviación típica de cada métrica, como en markdown_table.

    Returns:
        Entorno table completo, listo para incluir con \\input.
    """
    spread = spread or {}
    columns = _visible(df, spread)
    column_types = "|".join(
        f"C{{{w}}}" if c in metrics else f"P{{{w}}}" for c, w in zip(columns, widths, strict=True)
    )
    header = [f"\\cabi{{{widths[0]}}}{{{columns[0]}}}"] + [
        f"\\cab{{{w}}}{{{c}}}" for c, w in zip(columns[1:], widths[1:], strict=True)
    ]
    rows = [
        "    " + " & ".join(r).replace("%", "\\%") + r" \\ \hline"
        for r in _format_cells(df, metrics, "\\textbf{{{}}}", spread)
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
