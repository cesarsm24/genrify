"""Genera el logo de Genrify en SVG, PDF y PNG a partir de la paleta del proyecto.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

El diseño parte de la propuesta generada con ChatGPT (carpeta chatgpt/) y se redibuja en
vectorial con los colores exactos de src/genrify/figures.py. El texto se convierte en trazos
con DejaVu Sans Bold, de modo que el logo se ve igual sin tener la fuente instalada.
Uso: uv run python docs/logo/make_logos.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from genrify.figures import GENRE_COLORS, INK

FOLDER = Path(__file__).resolve().parent
WHITE = "#ffffff"

# Alturas relativas de las barras, tomadas de la propuesta de ChatGPT.
HEIGHTS = [215, 295, 165, 330, 260, 410, 263, 340, 172, 243]
BAR_WIDTH = 66
BAR_STEP = 79
FONT = FontProperties(family="DejaVu Sans", weight="bold")


def _bars(ax, x0: float, y0: float, scale: float) -> float:
    """Dibuja las diez barras con la base en (x0, y0) y devuelve el ancho ocupado."""
    for i, (color, height) in enumerate(zip(GENRE_COLORS.values(), HEIGHTS, strict=True)):
        width = BAR_WIDTH * scale
        ax.add_patch(
            FancyBboxPatch(
                (x0 + i * BAR_STEP * scale, y0),
                width,
                height * scale,
                boxstyle=f"round,pad=0,rounding_size={width / 2.6}",
                facecolor=color,
                edgecolor="none",
            )
        )
    return (9 * BAR_STEP + BAR_WIDTH) * scale


def _wordmark(ax, x0: float, y0: float, cap_height: float, color: str, centered: bool) -> float:
    """Dibuja «Genrify» en trazos con la base en y0 y devuelve su ancho."""
    path = TextPath((0, 0), "Genrify", size=1, prop=FONT)
    glyph_box = TextPath((0, 0), "G", size=1, prop=FONT).get_extents()
    scale = cap_height / glyph_box.height
    width = path.get_extents().width * scale
    dx = x0 - width / 2 if centered else x0
    path = path.transformed(Affine2D().scale(scale).translate(dx, y0))
    ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none"))
    return width


def _canvas(width: float, height: float, background: str | None, radius: float):
    """Crea una figura del tamaño del lienzo con el fondo redondeado opcional."""
    fig = plt.figure(figsize=(width / 200, height / 200))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    if background:
        ax.add_patch(
            FancyBboxPatch(
                (0, 0),
                width,
                height,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=background,
                edgecolor="none",
            )
        )
    return fig, ax


def _save(fig, name: str) -> None:
    """Guarda el logo en SVG, PDF y PNG con fondo transparente."""
    for ext in ("svg", "pdf", "png"):
        fig.savefig(FOLDER / f"{name}.{ext}", transparent=True, dpi=200)
    plt.close(fig)


def main_logo() -> None:
    """Cuadrado con las barras arriba y el nombre debajo. Versión preferida."""
    fig, ax = _canvas(1000, 1000, INK, 200)
    _bars(ax, 108, 400, 1.0)
    _wordmark(ax, 500, 185, 140, WHITE, centered=True)
    _save(fig, "genrify_principal")


def icon() -> None:
    """Cuadrado solo con las barras, para el favicon y la demo."""
    fig, ax = _canvas(1000, 1000, INK, 200)
    _bars(ax, 108, 250, 1.0)
    _save(fig, "genrify_icono")


def horizontal(background: str | None, text_color: str, name: str) -> None:
    """Barras a la izquierda y el nombre a la derecha, para cabeceras y el README."""
    fig, ax = _canvas(2200, 600, background, 300)
    bars_width = _bars(ax, 200, 170, 0.72)
    _wordmark(ax, 200 + bars_width + 90, 170, 205, text_color, centered=False)
    _save(fig, name)


if __name__ == "__main__":
    main_logo()
    icon()
    horizontal(INK, WHITE, "genrify_horizontal")
    horizontal(None, INK, "genrify_horizontal_claro")
