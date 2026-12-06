"""Pruebas de la identidad visual de las figuras.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from genrify import figures

GTZAN_GENRES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]


def test_one_color_and_name_per_genre() -> None:
    """Los diez géneros de GTZAN tienen color y nombre, en orden alfabético."""
    assert list(figures.GENRE_COLORS) == GTZAN_GENRES
    assert list(figures.GENRE_NAMES) == GTZAN_GENRES


def test_colors_are_distinct_and_valid() -> None:
    """Todos los colores de género son hexadecimales y distintos entre sí."""
    colors = list(figures.GENRE_COLORS.values())
    assert len(set(colors)) == len(colors)
    assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in colors)


def test_models_do_not_use_genre_colors() -> None:
    """Los colores de los modelos no coinciden con ningún color de género."""
    assert not set(figures.MODEL_COLORS.values()) & set(figures.GENRE_COLORS.values())


def test_save_figure_writes_pdf_and_png(tmp_path: Path) -> None:
    """save_figure escribe los dos formatos con el estilo aplicado."""
    figures.apply_style()
    fig, ax = plt.subplots()
    ax.bar(["blues", "rock"], [0.7, 0.6], color=[figures.genre_color(g) for g in ("blues", "rock")])
    paths = figures.save_figure(fig, "prueba", tmp_path)
    plt.close(fig)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
