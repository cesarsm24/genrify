"""Genera la presentación en un único HTML que funciona sin conexión.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Las diapositivas están en template.html. Este script rellena sus huecos con la fuente Inter, los
logos, las gráficas en SVG y las cifras, que salen siempre de resultados/resumen.csv. Así, cuando
llegan resultados nuevos, basta con volver a ejecutarlo («uv run poe slides»).
"""

import base64
import importlib.util
import io
import logging
from html import escape
from pathlib import Path
from string import Template
from typing import Any

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure

from genrify import figures, paths, tables
from genrify.cli import run_name
from genrify.config import load_config
from genrify.data.audio import load_audio
from genrify.data.gtzan import GENRES, genre_of, read_split
from genrify.environment import select_device
from genrify.prediction import GenreClassifier, Prediction

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
CONFIG = paths.ROOT / "configs" / "slides.yaml"
LOGO_SCRIPT = paths.ROOT / "docs" / "logo" / "make_logos.py"
# Primer parche del SVG del logo que es una barra (los anteriores son el fondo y los ejes).
LOGO_FIRST_BAR = 3

# Medidas del lienzo de cada diapositiva, en píxeles. El navegador lo escala a la pantalla.
SLIDE_WIDTH = 1920
SLIDE_HEIGHT = 1080


# Configuraciones de E1 a E3 en el orden en que se cuentan, con su nombre en la diapositiva.
BASELINES = [
    ("configs/e1_simple_cnn.yaml", "CNN propia", "E1"),
    ("configs/e2_resnet_frozen.yaml", "ResNet-18 congelada", "E2"),
    ("configs/e2_resnet_fine_tuned.yaml", "ResNet-18 con ajuste fino", "E2"),
    ("configs/e3_cnn14_frozen.yaml", "CNN14 congelada", "E3"),
    ("configs/e3_cnn14_fine_tuned.yaml", "CNN14 con ajuste fino", "E3"),
]

# Factores de E4 con sus valores en orden creciente. La configuración de partida es la de E3.
E4_BASE = "configs/e3_cnn14_frozen.yaml"
E4_FACTORS = {
    "Tasa de aprendizaje": {
        "0,0001": "configs/e4_lr_00001.yaml",
        "0,001": E4_BASE,
        "0,01": "configs/e4_lr_001.yaml",
    },
    "Duración del trozo": {
        "3 s": E4_BASE,
        "5 s": "configs/e4_chunk_5s.yaml",
        "10 s": "configs/e4_chunk_10s.yaml",
    },
    "Dropout": {
        "0,2": "configs/e4_dropout_02.yaml",
        "0,5": E4_BASE,
        "0,7": "configs/e4_dropout_07.yaml",
    },
}

# Técnicas de E5 sobre CNN14 congelada, de menos a más, y su versión con ajuste fino.
E5_FROZEN = {
    "Red congelada": {
        "Ninguna": E4_BASE,
        "Recorte aleatorio": "configs/e5_frozen_crop.yaml",
        "SpecAugment": "configs/e5_frozen_spec_augment.yaml",
        "Mixup": "configs/e5_frozen_mixup.yaml",
        "Las tres": "configs/e5_frozen_all.yaml",
    }
}
E5_FINE_TUNED = "configs/e5_fine_tuned_all.yaml"


def data_uri(content: bytes, mime: str) -> str:
    """Incrusta un archivo en el HTML para no depender de rutas ni de conexión."""
    return f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"


def inline_svg(path: Path, css_class: str) -> str:
    """SVG de un archivo sin la cabecera XML ni los metadatos, listo para incrustar."""
    svg = path.read_text(encoding="utf-8")
    svg = svg[svg.index("<svg") :]
    start, end = svg.find("<metadata>"), svg.find("</metadata>")
    if start != -1:
        svg = svg[:start] + svg[end + len("</metadata>") :]
    return svg.replace("<svg ", f'<svg class="{css_class}" ', 1)


def summary_by_config(split: str = "valid") -> pd.DataFrame:
    """Media y desviación de cada configuración en una partición, indexadas por su YAML."""
    summary = pd.read_csv(paths.results_dir() / "resumen.csv")
    overview = tables.seed_summary(summary[summary["split"] == split])
    return overview.set_index("config")


def baseline_chart(overview: pd.DataFrame) -> str:
    """Barras horizontales de E1 a E3, de 0 a 100 %, con la desviación entre semillas.

    La mejor configuración va en tinta y el resto en el gris de su modelo. Las barras crecen
    al entrar en la diapositiva.
    """
    label_width, bar_width, row, bar = 560, 1060, 112, 56
    height = row * len(BASELINES)
    best = max(
        (c for c, _, _ in BASELINES if c in overview.index),
        key=lambda c: overview.loc[c, "accuracy"],
    )
    parts = []
    for i, (config, name, experiment) in enumerate(BASELINES):
        if config not in overview.index:
            continue
        mean, std = overview.loc[config, ["accuracy", "accuracy_std"]]
        model = overview.loc[config, "model"]
        color = figures.INK if config == best else figures.MODEL_COLORS[model]
        y = i * row + (row - bar) / 2
        width = mean * bar_width
        low, high = (mean - std) * bar_width, (mean + std) * bar_width
        weight = 750 if config == best else 500
        parts.append(
            f'<g class="chart-row" style="--i: {i}">'
            f'<text x="0" y="{y + bar / 2}" class="chart-label" dominant-baseline="central"'
            f' font-weight="{weight}">{escape(name)}</text>'
            f'<text x="0" y="{y + bar / 2 + 38}" class="chart-note" dominant-baseline="central">'
            f"{experiment}</text>"
            f'<rect class="bar" x="{label_width}" y="{y}" width="{width:.1f}" height="{bar}"'
            f' rx="6" fill="{color}"/>'
            f'<line class="whisker" x1="{label_width + low:.1f}" x2="{label_width + high:.1f}"'
            f' y1="{y + bar / 2}" y2="{y + bar / 2}"/>'
            f'<text class="chart-value" x="{label_width + high + 24:.1f}" y="{y + bar / 2}"'
            f' dominant-baseline="central" font-weight="{weight}">{tables.percentage(mean)}</text>'
            "</g>"
        )
    axis = f'<line class="axis" x1="{label_width}" x2="{label_width}" y1="0" y2="{height}"/>'
    return (
        f'<svg class="chart" viewBox="0 0 {label_width + bar_width + 240} {height}"'
        f' role="img" aria-label="Accuracy por canción en validación de E1 a E3">'
        f"{''.join(parts)}{axis}</svg>"
    )


def factor_chart(
    overview: pd.DataFrame,
    factors: dict[str, dict[str, str]],
    base: str,
    highlight: str | None = None,
    label: str = "Accuracy por canción de cada variante de E4",
    height: int = 560,
) -> str:
    """Puntos con su desviación para cada valor de cada factor, sobre la banda de la partida.

    Un panel por factor, con el eje vertical común. La banda gris es la media ± desviación de
    la configuración de partida, así se ve de un vistazo qué valores se salen de ella.

    Args:
        overview: Resumen por configuración de summary_by_config.
        factors: Nombre de cada panel con sus valores y la configuración de cada uno.
        base: Configuración de partida, que marca la banda.
        highlight: Configuración que va en tinta. Si no se da, es la de partida.
        label: Descripción de la gráfica para los lectores de pantalla.
        height: Alto del dibujo en el lienzo, con las etiquetas de abajo incluidas.
    """
    gap, top, bottom = 70, 20, 90
    # Los paneles se reparten el mismo ancho total, haya uno o varios.
    panel = (1620 - gap * (len(factors) - 1)) / len(factors)
    highlight = highlight or base
    values = [overview.loc[c, "accuracy"] for f in factors.values() for c in f.values()]
    spreads = [overview.loc[c, "accuracy_std"] for f in factors.values() for c in f.values()]
    low = np.floor((min(values) - max(spreads)) * 100 - 0.5) / 100
    high = np.ceil((max(values) + max(spreads)) * 100 + 0.5) / 100

    def y_of(value: float) -> float:
        return top + (high - value) / (high - low) * (height - top - bottom)

    base_mean, base_std = overview.loc[base, ["accuracy", "accuracy_std"]]
    parts = []
    for p, (factor, options) in enumerate(factors.items()):
        x0 = 120 + p * (panel + gap)
        parts.append(
            f'<rect class="band" x="{x0}" width="{panel}" y="{y_of(base_mean + base_std):.1f}"'
            f' height="{y_of(base_mean - base_std) - y_of(base_mean + base_std):.1f}"/>'
            f'<text class="chart-label" x="{x0 + panel / 2}" y="{height + 10}"'
            f' text-anchor="middle">{escape(factor)}</text>'
        )
        for k, (option, config) in enumerate(options.items()):
            mean, std = overview.loc[config, ["accuracy", "accuracy_std"]]
            x = x0 + panel * (k + 0.5) / len(options)
            is_base = config == highlight
            color = figures.INK if is_base else figures.TEXT_SECONDARY
            parts.append(
                f'<g class="dot" style="--i: {p * len(options) + k}">'
                f'<line class="whisker" x1="{x}" x2="{x}" y1="{y_of(mean + std):.1f}"'
                f' y2="{y_of(mean - std):.1f}" stroke="{color}"/>'
                f'<circle cx="{x}" cy="{y_of(mean):.1f}" r="{14 if is_base else 11}"'
                f' fill="{color}"/>'
                f'<text class="chart-value small" x="{x + 26}" y="{y_of(mean):.1f}"'
                f' dominant-baseline="central">{tables.percentage(mean).replace(" %", "")}</text>'
                f'<text class="chart-note" x="{x}" y="{height - bottom + 44}"'
                f' text-anchor="middle">{option}</text>'
                "</g>"
            )
    ticks = np.arange(np.ceil(low * 100), np.floor(high * 100) + 1, 2) / 100
    for tick in ticks:
        parts.append(
            f'<text class="chart-note" x="96" y="{y_of(tick):.1f}" text-anchor="end"'
            f' dominant-baseline="central">{tick * 100:.0f} %</text>'
        )
    width = 120 + len(factors) * (panel + gap)
    return (
        f'<svg class="chart" viewBox="0 0 {width:.0f} {height + 40}" role="img"'
        f' aria-label="{escape(label)}">{"".join(parts)}</svg>'
    )


def test_predictions(chosen: str) -> pd.DataFrame:
    """Canciones de test de cada semilla de la configuración elegida, con su género predicho.

    Las escribe genrify evaluate en resultados/, un archivo por semilla.
    """
    config = load_config(chosen)
    return pd.concat(
        [
            pd.read_csv(paths.results_dir() / f"{run_name(config, seed)}_test.csv")
            for seed in config["seeds"]
        ],
        ignore_index=True,
    )


def genre_recall(predictions: pd.DataFrame) -> pd.Series:
    """Recall de cada género, de mayor a menor.

    Se cuenta sobre las canciones de todas las semillas juntas. Como cada semilla evalúa las
    mismas canciones, es la media del recall de cada semilla.
    """
    hits = predictions["genre"] == predictions["predicted"]
    return hits.groupby(predictions["genre"]).mean().sort_values(ascending=False, kind="stable")


def recall_chart(predictions: pd.DataFrame) -> str:
    """Columnas con el recall de cada género en test, de mayor a menor y con su color."""
    recall = genre_recall(predictions)
    order = recall.index
    column, bar, height, top, bottom = 162, 96, 380, 60, 60
    parts = []
    for i, genre in enumerate(order):
        x = i * column + (column - bar) / 2
        size = recall[genre] * (height - top - bottom)
        y = height - bottom - size
        parts.append(
            f'<g class="chart-row genre-{genre}" style="--i: {i}">'
            f'<rect class="column-bar" x="{x}" y="{y:.1f}" width="{bar}" height="{size:.1f}"'
            f' rx="6" fill="var(--genre)"/>'
            f'<text class="chart-value small" x="{x + bar / 2}" y="{y - 18:.1f}"'
            f' text-anchor="middle">{tables.percentage(recall[genre]).replace(" %", "")}</text>'
            f'<text class="chart-note" x="{x + bar / 2}" y="{height - bottom + 40}"'
            f' text-anchor="middle">{figures.GENRE_NAMES[genre]}</text>'
            "</g>"
        )
    axis = f'<line class="axis" x1="0" x2="{column * len(order)}" y1="{height - bottom}"'
    axis += f' y2="{height - bottom}"/>'
    return (
        f'<svg class="chart" viewBox="0 0 {column * len(order)} {height}" role="img"'
        f' aria-label="Recall por canción de cada género en test">{"".join(parts)}{axis}</svg>'
    )


def top_confusions(predictions: pd.DataFrame, count: int) -> list[tuple[str, str, float]]:
    """Pares de género real y predicho que más se confunden, en proporción del género real."""
    errors = predictions[predictions["genre"] != predictions["predicted"]]
    shares = errors.groupby(["genre", "predicted"]).size() / predictions["genre"].value_counts()
    shares = shares.dropna().sort_values(ascending=False, kind="stable").head(count)
    return [(real, predicted, share) for (real, predicted), share in shares.items()]


def waveform_svg(signal: np.ndarray, columns: int = 480) -> str:
    """Onda como columnas simétricas con el pico de cada grupo de muestras."""
    peaks = np.abs(signal[: len(signal) // columns * columns]).reshape(columns, -1).max(axis=1)
    peaks = peaks / peaks.max()
    lines = "".join(
        f'<line x1="{i * 3 + 1}" x2="{i * 3 + 1}" y1="{60 - 56 * p:.1f}" y2="{60 + 56 * p:.1f}"/>'
        for i, p in enumerate(peaks)
    )
    return (
        f'<svg class="wave" viewBox="0 0 {columns * 3} 120" preserveAspectRatio="none">'
        f"{lines}</svg>"
    )


def spectrogram_png(prediction: Prediction) -> str:
    """Espectrograma mel del ejemplo como imagen sin ejes, con la escala de la identidad."""
    fig = Figure(figsize=(14, 3.2), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    # Sin recortar los extremos casi todo queda en el mismo tono de azul.
    low, high = np.percentile(prediction.spectrogram, figures.SPECTROGRAM_PERCENTILES)
    ax.imshow(
        prediction.spectrogram,
        origin="lower",
        aspect="auto",
        cmap=figures.SEQUENTIAL_CMAP,
        vmin=low,
        vmax=high,
    )
    ax.set_axis_off()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return data_uri(buffer.getvalue(), "image/png")


def chunk_strip(prediction: Prediction) -> str:
    """Trozos sobre el eje del tiempo, cada uno con el color del género que oye la red.

    Los trozos se solapan, así que se dibujan en dos filas alternas para que se vea dónde
    empieza y acaba cada uno.
    """
    total = prediction.spectrogram.shape[1]
    boxes = []
    for i, (start, genre) in enumerate(
        zip(prediction.starts, prediction.chunk_genres, strict=True)
    ):
        left = start / total * 100
        width = prediction.size / total * 100
        boxes.append(
            f'<span class="chunk genre-{genre}" style="left: {left:.2f}%; width: {width:.2f}%;'
            f' top: {0 if i % 2 == 0 else 50}%; --i: {i}"></span>'
        )
    return f'<div class="chunks">{"".join(boxes)}</div>'


def vote_rows(prediction: Prediction, top: int) -> str:
    """Géneros más probables de la canción, como media de sus trozos."""
    order = np.argsort(prediction.probabilities)[::-1][:top]
    rows = []
    for rank, index in enumerate(order):
        genre = GENRES[index]
        value = float(prediction.probabilities[index])
        rows.append(
            f'<div class="vote genre-{genre}{" is-top" if rank == 0 else ""}" style="--i: {rank}">'
            f'<span class="vote-name">{figures.GENRE_NAMES[genre]}</span>'
            f'<span class="vote-track"><span class="vote-bar" style="width: {value * 100:.1f}%">'
            f'</span></span><span class="vote-value">{tables.percentage(value)}</span></div>'
        )
    return "".join(rows)


def genre_css() -> str:
    """Variables de color de cada género, con el nombre de su clave."""
    rules = [f".genre-{g} {{ --genre: {figures.GENRE_COLORS[g]}; }}" for g in GENRES]
    return "\n".join(rules)


def logo_heights() -> list[int]:
    """Alturas de las diez barras del logo, leídas del script que lo dibuja."""
    spec = importlib.util.spec_from_file_location("make_logos", LOGO_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HEIGHTS


def logo_bars() -> str:
    """Las barras del logo en HTML, para los separadores de sección."""
    heights = logo_heights()
    top = max(heights)
    return "".join(
        f'<span class="genre-{g}" style="height: {h / top * 100:.1f}%; --i: {i}"></span>'
        for i, (g, h) in enumerate(zip(GENRES, heights, strict=True))
    )


def cover_bars_css() -> str:
    """Animación de las barras del logo de la portada, que suben una detrás de otra.

    En el SVG que genera matplotlib cada barra es un parche numerado. Los dos primeros son el
    fondo y los ejes, así que las barras van del patch_3 al patch_12.
    """
    selectors = [f".logo #patch_{i + LOGO_FIRST_BAR} path" for i in range(len(GENRES))]
    rules = [
        f"{', '.join(selectors)} {{ transform-box: fill-box; transform-origin: bottom; }}",
        f".cover.is-active :is({', '.join(selectors)}) "
        "{ animation: rise 0.9s var(--ease) both; }",
    ]
    rules += [
        f".cover.is-active {selector} {{ animation-delay: {i * 0.07:.2f}s; }}"
        for i, selector in enumerate(selectors)
    ]
    return "\n".join(rules)


def genre_chips() -> str:
    """Los diez géneros con su color, en el orden fijo de la identidad visual."""
    return "".join(
        f'<span class="chip genre-{g}" style="--i: {i}">{figures.GENRE_NAMES[g]}</span>'
        for i, g in enumerate(GENRES)
    )


def example_values(settings: dict[str, Any]) -> dict[str, str]:
    """Huecos de la diapositiva del proceso, calculados con el modelo y la canción del YAML."""
    classifier = GenreClassifier.from_file(
        paths.models_dir() / settings["weights"], select_device()
    )
    path = paths.gtzan_dir() / settings["example"]
    prediction = classifier.predict_file(path, settings["max_seconds"])
    signal = load_audio(path, classifier.sample_rate)
    truth = genre_of(settings["example"])
    agree = sum(genre == truth for genre in prediction.chunk_genres)
    return {
        "example_genre": figures.GENRE_NAMES[truth],
        "example_wave": waveform_svg(signal),
        "example_spectrogram": spectrogram_png(prediction),
        "example_chunks": chunk_strip(prediction),
        "example_chunk_count": str(len(prediction.starts)),
        "example_chunk_seconds": f"{prediction.size * prediction.seconds_per_frame:.0f}",
        "example_agree": f"{agree} de {len(prediction.starts)}",
        "example_vote": vote_rows(prediction, settings["vote_top"]),
    }


def result_values(overview: pd.DataFrame, chosen: str) -> dict[str, str]:
    """Cifras de los resultados que aparecen en el texto de las diapositivas.

    Args:
        overview: Resumen por configuración de summary_by_config.
        chosen: Configuración elegida en validación, la que pasa a test.
    """
    e1 = overview.loc["configs/e1_simple_cnn.yaml", "accuracy"]
    e3 = overview.loc[E4_BASE]
    best = overview.loc[chosen]
    fine_tuned = overview.loc[E5_FINE_TUNED]
    gain = (e3["accuracy"] - e1) * 100
    return {
        "e1_accuracy": tables.percentage(e1),
        "e3_accuracy": tables.percentage(e3["accuracy"], e3["accuracy_std"]),
        "e3_gain": f"{gain:.0f}",
        "baseline_chart": baseline_chart(overview),
        "e4_chart": factor_chart(overview, E4_FACTORS, E4_BASE),
        "e5_chart": factor_chart(
            overview,
            E5_FROZEN,
            E4_BASE,
            highlight=chosen,
            label="Accuracy por canción de cada técnica de E5 sobre CNN14 congelada",
            height=430,
        ),
        "chosen_accuracy": tables.percentage(best["accuracy"], best["accuracy_std"]),
        "chosen_gain": f"{(best['accuracy'] - e3['accuracy']) * 100:.1f}".replace(".", ","),
        "e5_fine_tuned_accuracy": tables.percentage(
            fine_tuned["accuracy"], fine_tuned["accuracy_std"]
        ),
    }


def test_values(chosen: str) -> dict[str, str]:
    """Cifras de la evaluación en test de la configuración elegida.

    Args:
        chosen: Configuración elegida en validación, la que pasa a test.
    """
    test = summary_by_config("test").loc[chosen]
    valid = summary_by_config().loc[chosen]
    predictions = test_predictions(chosen)
    songs = len(predictions) / test["seeds"]
    # Error típico de una proporción con ese número de canciones, en puntos.
    sampling = np.sqrt(test["accuracy"] * (1 - test["accuracy"]) / songs) * 100
    (first, first_to, first_share), (second, second_to, second_share) = top_confusions(
        predictions, 2
    )
    names = {genre: figures.GENRE_NAMES[genre].lower() for genre in GENRES}
    worst = genre_recall(predictions).index[-1]
    return {
        "test_accuracy": tables.percentage(test["accuracy"]),
        "test_accuracy_std": tables.percentage(test["accuracy_std"]).replace(" %", ""),
        "test_f1": tables.percentage(test["f1_macro"]),
        "test_f1_std": tables.percentage(test["f1_macro_std"]).replace(" %", ""),
        "valid_accuracy": tables.percentage(valid["accuracy"]),
        "test_gap": f"{(test['accuracy'] - valid['accuracy']) * 100:.1f}".replace(".", ","),
        "test_sampling": f"{sampling:.1f}".replace(".", ","),
        "recall_chart": recall_chart(predictions),
        "worst_genre": figures.GENRE_NAMES[worst],
        "first_confusion": (
            f"Un {tables.percentage(first_share)} de las canciones de {names[first]} acaba en"
            f" {names[first_to]}."
        ),
        "second_confusion": f"Un {tables.percentage(second_share)} de las de {names[second]}, en"
        f" {names[second_to]}.",
    }


def split_values() -> dict[str, str]:
    """Tamaño de cada partición de la división filtrada."""
    split = read_split()
    total = sum(len(clips) for clips in split.values())
    values = {"split_total": f"{total:,}".replace(",", ".")}
    for name, clips in split.items():
        values[f"split_{name}"] = str(len(clips))
        values[f"split_{name}_share"] = f"{len(clips) / total * 100:.2f}"
    return values


def explainability_values() -> dict[str, str]:
    """Figuras de E7 que genera el notebook 06, incrustadas en la presentación."""
    folder = paths.figures_dir()
    return {
        f"{name}_figure": data_uri((folder / f"{name}.png").read_bytes(), "image/png")
        for name in ("e7_gradcam", "e7_shap")
    }


def asset_values() -> dict[str, str]:
    """Fuente, logos y colores incrustados."""
    font = paths.ROOT / "docs" / "fuente" / "inter_variable.woff2"
    return {
        "font": data_uri(font.read_bytes(), "font/woff2"),
        "logo": inline_svg(paths.ROOT / "docs" / "logo" / "genrify_horizontal_claro.svg", "logo"),
        "icon": data_uri(
            (paths.ROOT / "docs" / "logo" / "genrify_icono.png").read_bytes(), "image/png"
        ),
        "uex": data_uri(
            (HERE / "imagenes" / "uex_logotipo_horizontal.png").read_bytes(), "image/png"
        ),
        "epcc": data_uri(
            (paths.ROOT / "memoria" / "imagenes" / "epcc_logo.png").read_bytes(), "image/png"
        ),
        "genre_css": genre_css(),
        "genre_chips": genre_chips(),
        "logo_bars": logo_bars(),
        "cover_bars": cover_bars_css(),
        "ink": figures.INK,
        "text": figures.TEXT,
        "muted": figures.TEXT_SECONDARY,
        "grid": figures.GRID,
        "soft": figures.SOFT_BACKGROUND,
        "slide_width": str(SLIDE_WIDTH),
        "slide_height": str(SLIDE_HEIGHT),
    }


def build(settings: dict[str, Any]) -> str:
    """HTML completo de la presentación."""
    overview = summary_by_config()
    values = {
        **asset_values(),
        **split_values(),
        **result_values(overview, settings["chosen"]),
        **test_values(settings["chosen"]),
        **explainability_values(),
        **example_values(settings),
    }
    template = Template((HERE / "template.html").read_text(encoding="utf-8"))
    return template.substitute(values)


def main() -> None:
    """Genera la presentación en la ruta de configs/slides.yaml."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    output = paths.ROOT / settings["output"]
    output.write_text(build(settings), encoding="utf-8")
    logger.info("Presentación en %s (%.1f MB)", output, output.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
