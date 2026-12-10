"""Identidad visual común de las figuras.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Los valores coinciden con docs/identidad_visual.md. Si cambia uno, se cambia en los dos sitios.
"""

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

# Un color fijo por género, en orden alfabético de la clave. La paleta pasa el validador
# de daltonismo para pares vecinos en este orden, así que no se reordena.
GENRE_COLORS: dict[str, str] = {
    "blues": "#257de0",
    "classical": "#ee7fac",
    "country": "#ad1457",
    "disco": "#00b894",
    "hiphop": "#6a4ce2",
    "jazz": "#f47230",
    "metal": "#a35b1a",
    "pop": "#f2a600",
    "reggae": "#008a17",
    "rock": "#ec4647",
}

# Nombres que se muestran en figuras y tablas, en español.
GENRE_NAMES: dict[str, str] = {
    "blues": "Blues",
    "classical": "Clásica",
    "country": "Country",
    "disco": "Disco",
    "hiphop": "Hip-hop",
    "jazz": "Jazz",
    "metal": "Metal",
    "pop": "Pop",
    "reggae": "Reggae",
    "rock": "Rock",
}

INK = "#16182d"
TEXT = "#1f2328"
TEXT_SECONDARY = "#57606a"
GRID = "#d0d7de"
SOFT_BACKGROUND = "#f6f8fa"

# Los modelos se distinguen con tonos de tinta y gris para no confundirlos con los géneros.
MODEL_COLORS: dict[str, str] = {
    "simple_cnn": "#8c959f",
    "resnet18": "#57606a",
    "cnn14": INK,
}

SEQUENTIAL_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("genrify_blue", SEQUENTIAL_RAMP)
GRADCAM_CMAP = "inferno"
# Percentiles del espectrograma que marcan el tono más claro y el más oscuro de su escala. Con
# CNN14 el espectrograma va en dB absolutos y las bandas vacías por encima de la frecuencia de
# Nyquist de GTZAN bajan mucho el mínimo, así que la escala completa dejaría la música en un
# solo tono.
SPECTROGRAM_PERCENTILES = (25, 99.9)

FONT_SIZE = 12
PNG_DPI = 200


def apply_style() -> None:
    """Configura matplotlib con la identidad visual del proyecto."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": FONT_SIZE,
            "axes.titlesize": FONT_SIZE + 2,
            "axes.titleweight": "bold",
            "axes.labelsize": FONT_SIZE,
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=list(MODEL_COLORS.values())),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "image.cmap": "genrify_blue",
        }
    )
    if "genrify_blue" not in mpl.colormaps:
        mpl.colormaps.register(SEQUENTIAL_CMAP)


def genre_color(genre: str) -> str:
    """Devuelve el color fijo de un género a partir de su clave interna."""
    return GENRE_COLORS[genre]


def save_figure(fig: Figure, name: str, folder: Path) -> list[Path]:
    """Guarda la figura en PDF para la memoria y en PNG para las diapositivas.

    Args:
        fig: Figura de matplotlib.
        name: Nombre del archivo sin extensión.
        folder: Carpeta de destino, normalmente figuras/.

    Returns:
        Rutas de los dos archivos creados.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{name}.pdf", folder / f"{name}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=PNG_DPI)
    return paths
