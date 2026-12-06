"""Genera datos, figuras y tablas de ejemplo para ver la identidad visual aplicada.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Todos los números son inventados y solo sirven para mostrar el formato. No son resultados.
Uso: uv run python docs/ejemplos/make_examples.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from genrify import figures, tables

FOLDER = Path(__file__).resolve().parent
FIGURES = FOLDER / "figuras"
GENRES = list(figures.GENRE_COLORS)
NAMES = [figures.GENRE_NAMES[g] for g in GENRES]
MODEL_NAMES = {"simple_cnn": "CNN propia", "resnet18": "ResNet-18", "cnn14": "CNN14"}
VARIANT_NAMES = {"from_scratch": "Desde cero", "frozen": "Congelada", "fine_tuned": "Ajuste fino"}
rng = np.random.default_rng(42)


def summary() -> pd.DataFrame:
    """Tabla resumen inventada con las columnas fijas de resultados/resumen.csv."""
    rows = [
        (
            "e1",
            "simple_cnn",
            "from_scratch",
            "validation",
            0.6125,
            0.6043,
            38,
            42,
            "configs/e1_simple_cnn.yaml",
            "a1b2c3d",
        ),
        (
            "e2",
            "resnet18",
            "frozen",
            "validation",
            0.7000,
            0.6912,
            20,
            42,
            "configs/e2_resnet_frozen.yaml",
            "a1b2c3d",
        ),
        (
            "e2",
            "resnet18",
            "fine_tuned",
            "validation",
            0.7875,
            0.7801,
            24,
            42,
            "configs/e2_resnet_fine_tuned.yaml",
            "e4f5a6b",
        ),
        (
            "e3",
            "cnn14",
            "fine_tuned",
            "validation",
            0.8500,
            0.8462,
            18,
            42,
            "configs/e3_cnn14.yaml",
            "e4f5a6b",
        ),
    ]
    return pd.DataFrame(rows, columns=tables.SUMMARY_COLUMNS)


def per_genre() -> pd.DataFrame:
    """Precisión y F1 inventados por género para el mejor modelo."""
    accuracy = [0.78, 0.97, 0.74, 0.70, 0.76, 0.86, 0.95, 0.80, 0.73, 0.55]
    f1 = [p - rng.uniform(0.0, 0.04) for p in accuracy]
    return pd.DataFrame({"genre": GENRES, "accuracy": accuracy, "f1": np.round(f1, 4)})


def plot_comparison(df: pd.DataFrame) -> None:
    """Barras horizontales con la precisión en validación de cada modelo."""
    labels = [
        f"{MODEL_NAMES[m]}\n{VARIANT_NAMES[v].lower()}"
        for m, v in zip(df.model, df.variant, strict=True)
    ]
    colors = [figures.MODEL_COLORS[m] for m in df.model]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(labels, df.accuracy * 100, color=colors, height=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Precisión en validación (%)")
    ax.grid(axis="y", visible=False)
    best = df.accuracy.idxmax()
    ax.annotate(
        tables.percentage(df.accuracy[best]),
        (df.accuracy[best] * 100, best),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontweight="bold",
    )
    ax.set_title("Comparación de modelos")
    figures.save_figure(fig, "ejemplo_comparativa", FIGURES)
    plt.close(fig)


def plot_per_genre(df: pd.DataFrame) -> None:
    """Precisión por género con el color fijo de cada uno."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(NAMES, df.accuracy * 100, color=[figures.genre_color(g) for g in GENRES], width=0.7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Precisión (%)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", rotation=30)
    ax.set_title("Precisión por género (CNN14)")
    figures.save_figure(fig, "ejemplo_por_genero", FIGURES)
    plt.close(fig)


def plot_confusion(df: pd.DataFrame) -> None:
    """Matriz de confusión normalizada con la rampa azul del proyecto."""
    matrix = rng.uniform(0, 0.04, (10, 10))
    np.fill_diagonal(matrix, df.accuracy)
    matrix[9, 0], matrix[9, 6], matrix[3, 7], matrix[2, 9] = 0.15, 0.12, 0.12, 0.10
    matrix = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap=figures.SEQUENTIAL_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(10), NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), NAMES)
    ax.set_xlabel("Género predicho")
    ax.set_ylabel("Género real")
    ax.grid(False)
    for i in range(10):
        ax.text(
            i, i, f"{matrix[i, i] * 100:.0f}", ha="center", va="center", color="white", fontsize=10
        )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Proporción")
    ax.set_title("Matriz de confusión (validación)")
    figures.save_figure(fig, "ejemplo_confusion", FIGURES)
    plt.close(fig)


def plot_curves() -> None:
    """Curvas de aprendizaje con el entrenamiento en línea discontinua y validación continua."""
    epochs_axis = np.arange(1, 31)
    fig, ax = plt.subplots(figsize=(8, 4))
    for model, ceiling, speed in (
        ("simple_cnn", 0.62, 8),
        ("resnet18", 0.79, 5),
        ("cnn14", 0.85, 3),
    ):
        validation = ceiling * (1 - np.exp(-epochs_axis / speed)) + rng.normal(
            0, 0.008, epochs_axis.size
        )
        training = np.minimum(validation + 0.02 + epochs_axis * 0.004, 0.99)
        color = figures.MODEL_COLORS[model]
        ax.plot(epochs_axis, validation * 100, color=color, label=MODEL_NAMES[model])
        ax.plot(epochs_axis, training * 100, color=color, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Época")
    ax.set_ylabel("Precisión (%)")
    ax.set_ylim(0, 100)
    ax.legend(title="Validación (continua)\nEntrenamiento (discontinua)", loc="lower right")
    ax.set_title("Curvas de aprendizaje")
    figures.save_figure(fig, "ejemplo_curvas", FIGURES)
    plt.close(fig)


def plot_gradcam() -> None:
    """Espectrograma inventado en grises con un mapa Grad-CAM inferno encima."""
    spectrogram = gaussian_filter(rng.normal(0, 1, (128, 260)), (2, 1))
    spectrogram += np.linspace(2, -2, 128)[:, None]
    heat = np.zeros((128, 260))
    heat[15:45, 40:90], heat[20:60, 170:230] = 1.0, 0.7
    heat = gaussian_filter(heat, 10)
    heat /= heat.max()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.imshow(spectrogram, cmap="gray", origin="lower", aspect="auto", extent=(0, 3, 0, 128))
    layer = ax.imshow(
        heat,
        cmap=figures.GRADCAM_CMAP,
        alpha=0.55,
        origin="lower",
        aspect="auto",
        extent=(0, 3, 0, 128),
    )
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Banda mel")
    ax.grid(False)
    fig.colorbar(layer, ax=ax, fraction=0.03, pad=0.02, label="Importancia")
    ax.set_title("Grad-CAM sobre un trozo de rock")
    figures.save_figure(fig, "ejemplo_gradcam", FIGURES)
    plt.close(fig)


def write_tables(df: pd.DataFrame, genre: pd.DataFrame) -> None:
    """Escribe las tablas LaTeX y Markdown generadas desde los CSV."""
    view = pd.DataFrame(
        {
            "Modelo": [MODEL_NAMES[m] for m in df.model],
            "Variante": [VARIANT_NAMES[v] for v in df.variant],
            "Precisión": df.accuracy,
            "F1 macro": df.f1_macro,
        }
    )
    (FOLDER / "tabla_resumen.tex").write_text(
        tables.latex_table(
            view,
            ["Precisión", "F1 macro"],
            ["3.2cm", "3.2cm", "2.6cm", "2.6cm"],
            "Resultados en validación de cada modelo (datos de ejemplo).",
            "tab:resumen",
        )
        + "\n",
        encoding="utf-8",
    )
    (FOLDER / "tabla_resumen.md").write_text(
        tables.markdown_table(view, ["Precisión", "F1 macro"]) + "\n", encoding="utf-8"
    )
    genre_view = pd.DataFrame(
        {
            "Género": [f"\\genero{{{g}}}{{{figures.GENRE_NAMES[g]}}}" for g in genre.genre],
            "Precisión": genre.accuracy,
            "F1": genre.f1,
        }
    )
    (FOLDER / "tabla_por_genero.tex").write_text(
        tables.latex_table(
            genre_view,
            ["Precisión", "F1"],
            ["4cm", "2.6cm", "2.6cm"],
            "Precisión y F1 por género del mejor modelo (datos de ejemplo).",
            "tab:por_genero",
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    figures.apply_style()
    df = summary()
    genre = per_genre()
    df.to_csv(FOLDER / "resumen_ejemplo.csv", index=False, float_format="%.4f")
    genre.to_csv(FOLDER / "por_genero_ejemplo.csv", index=False, float_format="%.4f")
    plot_comparison(df)
    plot_per_genre(genre)
    plot_confusion(genre)
    plot_curves()
    plot_gradcam()
    write_tables(df, genre)
