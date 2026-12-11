"""Genera la presentación en un único HTML que funciona sin conexión.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Las diapositivas están en template.html. Este script rellena sus huecos con la fuente Inter, los
logos, las gráficas en SVG y las cifras, que salen siempre de resultados/ y de configs/. Así,
cuando llegan resultados nuevos, basta con volver a ejecutarlo («uv run poe slides»).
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
import torch
import yaml
from matplotlib.figure import Figure
from PIL import Image
from torch import nn

from genrify import figures, paths, tables
from genrify.cli import run_name
from genrify.config import load_config
from genrify.data.audio import load_audio
from genrify.data.gtzan import GENRES, genre_of, read_split
from genrify.data.spectrogram import chunk_frames
from genrify.environment import select_device
from genrify.experiments import BASELINES, E4_BASE, E4_FACTORS, E5_FINE_TUNED, E5_FROZEN
from genrify.prediction import GenreClassifier, Prediction, build_model, parameter_counts

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
CONFIG = paths.ROOT / "configs" / "slides.yaml"
DEMO_CONFIG = paths.ROOT / "configs" / "demo.yaml"
LOGO_SCRIPT = paths.ROOT / "docs" / "logo" / "make_logos.py"
QR = HERE / "imagenes" / "qr_repositorio.svg"
# Figuras de figuras/ que usan las diapositivas, generadas por los notebooks y la demo.
SLIDE_FIGURES = ("e2_e3_curvas", "e5_aumentos", "e6_confusion", "e7_gradcam", "e7_shap")
# Ilustraciones de los separadores de las cinco primeras secciones, en imagenes/. La de la
# demo es su captura real, recortada en closing_values.
SECTIONS = ("01", "02", "03", "04", "05")

# Medidas del lienzo de cada diapositiva, en píxeles. El navegador lo escala a la pantalla.
SLIDE_WIDTH = 1920
SLIDE_HEIGHT = 1080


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
        '<svg class="chart" preserveAspectRatio="xMinYMid meet"'
        f' viewBox="0 0 {label_width + bar_width + 240} {height}"'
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
        '<svg class="chart" preserveAspectRatio="xMinYMid meet"'
        f' viewBox="0 0 {width:.0f} {height + 40}" role="img"'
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
        '<svg class="chart" preserveAspectRatio="xMinYMid meet"'
        f' viewBox="0 0 {column * len(order)} {height}" role="img"'
        f' aria-label="Recall por canción de cada género en test">{"".join(parts)}{axis}</svg>'
    )


def top_confusions(predictions: pd.DataFrame, count: int) -> list[tuple[str, str, float]]:
    """Pares de género real y predicho que más se confunden, en proporción del género real."""
    errors = predictions[predictions["genre"] != predictions["predicted"]]
    shares = errors.groupby(["genre", "predicted"]).size() / predictions["genre"].value_counts()
    shares = shares.dropna().sort_values(ascending=False, kind="stable").head(count)
    return [(real, predicted, share) for (real, predicted), share in shares.items()]


def confusion_points(predictions: pd.DataFrame, count: int) -> str:
    """Las confusiones más frecuentes, cada una con su proporción y los colores de sus géneros."""
    rows = []
    for i, (real, predicted, share) in enumerate(top_confusions(predictions, count)):
        names = figures.GENRE_NAMES[real], figures.GENRE_NAMES[predicted]
        rows.append(
            f'<div class="confusion rise" style="--i: {i + 1}">'
            f"<b>{tables.percentage(share)}</b>"
            f'<p><span class="genre-{real}">{names[0]}</span> como'
            f' <span class="genre-{predicted}">{names[1].lower()}</span></p></div>'
        )
    return "".join(rows)


def cropped_png(path: Path, box: list[int]) -> str:
    """PNG recortado a la caja (izquierda, arriba, derecha, abajo), como data URI."""
    buffer = io.BytesIO()
    with Image.open(path) as image:
        image.crop(tuple(box)).save(buffer, format="PNG", optimize=True)
    return data_uri(buffer.getvalue(), "image/png")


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


def spectrogram_png(prediction: Prediction, size: tuple[float, float] = (14, 3.2)) -> str:
    """Espectrograma mel del ejemplo como imagen sin ejes, con la escala de la identidad."""
    fig = Figure(figsize=size, dpi=100)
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


def logo_bars(height: int) -> str:
    """Las barras del logo en tinta, con la altura en píxeles de la más alta.

    Son el adorno fijo de la esquina de cada diapositiva. Van en tinta para que el color quede
    solo para lo que significa un género.
    """
    heights = logo_heights()
    top = max(heights)
    return "".join(
        f'<span style="height: {h / top * height:.0f}px; --i: {i}"></span>'
        for i, h in enumerate(heights)
    )


def genre_tiles() -> str:
    """Mosaico de los diez géneros con su color, en el orden fijo de la identidad visual."""
    return "".join(
        f'<span class="tile genre-{g}" style="--i: {i}">{figures.GENRE_NAMES[g]}</span>'
        for i, g in enumerate(GENRES)
    )


def millions(value: int) -> str:
    """Número de parámetros en millones con un decimal y coma, como «79,7 M»."""
    # percentage escribe un decimal con coma, así que el total entre 10⁸ da los millones.
    return tables.percentage(value / 1e8).replace(" %", " M")


def thousands(value: int) -> str:
    """Entero con punto de miles, como en el resto de textos en español."""
    return f"{value:,}".replace(",", ".")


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


def network_values(overview: pd.DataFrame, chosen: str) -> dict[str, str]:
    """Tamaño y accuracy de cada red para sus tarjetas, y el diagrama de la elegida.

    Args:
        overview: Resumen por configuración de summary_by_config.
        chosen: Configuración elegida en validación, de la que se cuentan los parámetros
            entrenados.
    """
    values = {}
    for key, config in (
        ("cnn", "configs/e1_simple_cnn.yaml"),
        ("resnet", "configs/e2_resnet_fine_tuned.yaml"),
        ("cnn14", E4_BASE),
    ):
        total, _ = parameter_counts(load_config(config))
        values[f"{key}_parameters"] = millions(total)
        values[f"{key}_accuracy"] = tables.percentage(overview.loc[config, "accuracy"])
    config = load_config(chosen)
    total, trainable = parameter_counts(config)
    values["chosen_trainable"] = thousands(trainable)
    values["chosen_parameters"] = millions(total)
    values["architecture"] = architecture_svg(
        config, millions(total - trainable), thousands(trainable)
    )
    return values


def feature_maps(config: dict[str, Any]) -> list[tuple[str, int, int, int]]:
    """Canales, bandas y columnas a la salida de cada bloque convolucional de la red.

    Se obtienen pasando por la red un trozo vacío del tamaño de la configuración, así que el
    diagrama dibuja siempre la red tal como está en el código.

    Returns:
        Una tupla (nombre, canales, bandas, columnas) por bloque, en orden.
    """
    model = build_model(config).eval()
    spectrogram = config["spectrogram"]
    frames = chunk_frames(
        config["audio"]["chunk_seconds"], config["audio"]["sample_rate"], spectrogram["hop_length"]
    )
    shapes: list[tuple[str, int, int, int]] = []
    # Los mapas de CNN14 tienen el tiempo antes que la frecuencia.
    time_major = getattr(model, "time_major", False)

    def record(name: str):
        def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
            channels, first, second = output.shape[1:]
            bands, columns = (second, first) if time_major else (first, second)
            shapes.append((name, channels, bands, columns))

        return hook

    blocks = [(n, m) for n, m in model.named_children() if n.startswith("conv_block")]
    handles = [module.register_forward_hook(record(name)) for name, module in blocks]
    with torch.no_grad():
        model(torch.zeros(1, 1, spectrogram["n_mels"], frames))
    for handle in handles:
        handle.remove()
    return shapes


def architecture_svg(config: dict[str, Any], frozen: str, trainable: str) -> str:
    """Diagrama de la red de una configuración, de la entrada a los géneros.

    Cada bloque convolucional es un rectángulo cuya altura crece con las bandas que conserva y
    cuya anchura crece con sus canales, las dos en escala logarítmica. La parte congelada va
    sobre una banda gris y la capa nueva, en tinta.

    Args:
        config: Configuración de la red.
        frozen: Parámetros de la parte congelada, ya con formato.
        trainable: Parámetros que se entrenan, ya con formato.
    """
    maps = feature_maps(config)
    spectrogram = config["spectrogram"]
    frames = chunk_frames(
        config["audio"]["chunk_seconds"], config["audio"]["sample_rate"], spectrogram["hop_length"]
    )
    mid = 180
    # Separación entre cajas. Las últimas llevan rótulos largos y necesitan más sitio.
    gap, wide = 76, 150
    parts = []

    def box(x: float, w: float, h: float, cls: str, i: int) -> str:
        return (
            f'<rect class="arch-box {cls}" style="--i: {i}" x="{x:.0f}" y="{mid - h / 2:.0f}"'
            f' width="{w:.0f}" height="{h:.0f}" rx="10"/>'
        )

    def label(x: float, y: float, text: str, cls: str, i: int) -> str:
        return (
            f'<text class="{cls}" style="--i: {i}" x="{x:.0f}" y="{y:.0f}"'
            f' text-anchor="middle">{text}</text>'
        )

    def layer(x: float, w: float, h: float, cls: str, i: int, title: str, note: str = "") -> float:
        """Dibuja una caja con su rótulo encima y su nota debajo, y devuelve dónde acaba."""
        parts.append(box(x, w, h, cls, i))
        parts.append(label(x + w / 2, mid - 128, title, "arch-title", i))
        if note:
            parts.append(label(x + w / 2, mid + 150, note, "arch-note", i))
        return x + w

    x = layer(0, 140, 220, "input", 0, "Entrada", f"{spectrogram['n_mels']} × {frames}")
    start = x + gap / 2
    for k, (_, channels, bands, columns) in enumerate(maps, 1):
        w = 30 + 12 * np.log2(channels / 32)
        h = 50 + 30 * np.log2(bands)
        x = layer(x + gap, w, h, "block", k, thousands(channels), f"{bands} × {columns}")
    k = len(maps) + 1
    x = layer(x + wide - 20, 34, 100, "block", k, "Pooling")
    x = layer(x + wide, 34, 220, "block", k + 1, "Embedding", thousands(maps[-1][1]))
    end = x + wide / 2 - 10
    x = layer(x + wide, 34, 130, "new", k + 2, "Capa nueva", trainable)
    output = x + wide - 40
    parts.append(box(output, 210, 130, "output", k + 3))
    parts.append(label(output + 105, mid + 11, f"{len(GENRES)} géneros", "arch-output", k + 3))
    width = output + 210
    band = (
        f'<rect class="arch-band" x="{start:.0f}" y="{mid - 166}" width="{end - start:.0f}"'
        f' height="332" rx="22"/>'
        f'<text class="arch-band-label" x="{(start + end) / 2:.0f}" y="{mid + 210}"'
        f' text-anchor="middle">CNN14 de AudioSet, congelada. {frozen} parámetros</text>'
    )
    # Una línea recorre la red por detrás de las cajas y marca el sentido de los datos.
    link = f'<line class="arch-link" x1="140" x2="{output:.0f}" y1="{mid}" y2="{mid}"/>'
    return (
        '<svg class="chart arch" preserveAspectRatio="xMinYMid meet"'
        f' viewBox="-10 0 {width + 20:.0f} {mid + 230}" role="img"'
        ' aria-label="Arquitectura de CNN14 con la capa nueva">'
        f"{band}{link}{''.join(parts)}</svg>"
    )


def training_values(chosen: str) -> dict[str, str]:
    """Ajustes de entrenamiento de la configuración elegida, leídos de su YAML y de su red."""
    config = load_config(chosen)
    training = config["training"]
    # El dropout del embedding es un parámetro de la red con valor por defecto, no del YAML.
    model = build_model(config)
    dropout = getattr(model, "dropout", None)
    if dropout is None:
        dropout = next(m.p for m in model.modules() if isinstance(m, nn.Dropout))

    def decimal(value: float) -> str:
        return f"{value:g}".replace(".", ",")

    return {
        "train_learning_rate": decimal(training["learning_rate"]),
        "train_epochs": str(training["epochs"]),
        "train_label_smoothing": decimal(training["label_smoothing"]),
        "train_dropout": decimal(dropout),
        "train_seeds": str(len(config["seeds"])),
        "train_batch": str(config["loader"]["batch_size"]),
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
    e3_fine_tuned = overview.loc["configs/e3_cnn14_fine_tuned.yaml", "accuracy"]
    return {
        "e1_accuracy": tables.percentage(e1),
        "e3_accuracy": tables.percentage(e3["accuracy"], e3["accuracy_std"]),
        "e3_gain": tables.points(e3["accuracy"] - e1).lstrip("+"),
        "e3_fine_tuned_loss": tables.points(e3["accuracy"] - e3_fine_tuned).lstrip("+"),
        "baseline_chart": baseline_chart(overview),
        "e4_chart": factor_chart(overview, E4_FACTORS, E4_BASE, height=500),
        "e5_chart": factor_chart(
            overview,
            E5_FROZEN,
            E4_BASE,
            highlight=chosen,
            label="Accuracy por canción de cada técnica de E5 sobre CNN14 congelada",
            height=430,
        ),
        "chosen_accuracy": tables.percentage(best["accuracy"], best["accuracy_std"]),
        "chosen_gain": tables.points(best["accuracy"] - e3["accuracy"]).lstrip("+"),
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
    recall = genre_recall(predictions)
    worst = recall.index[-1]
    return {
        "test_accuracy": tables.percentage(test["accuracy"]),
        "test_accuracy_std": tables.percentage(test["accuracy_std"]).replace(" %", ""),
        "test_f1": tables.percentage(test["f1_macro"]),
        "test_f1_std": tables.percentage(test["f1_macro_std"]).replace(" %", ""),
        "valid_accuracy": tables.percentage(valid["accuracy"]),
        "test_gap": tables.points(test["accuracy"] - valid["accuracy"]).lstrip("+"),
        "test_sampling": f"{sampling:.1f}".replace(".", ","),
        "recall_chart": recall_chart(predictions),
        "worst_genre": figures.GENRE_NAMES[worst],
        "worst_recall": tables.percentage(recall[worst]),
        "confusion_points": confusion_points(predictions, 3),
    }


def literature_values(settings: dict[str, Any]) -> dict[str, str]:
    """Resultado de referencia en la literatura, con su fuente."""
    literature = settings["literature"]
    return {
        "literature_accuracy": tables.percentage(literature["accuracy"]),
        "literature_source": literature["source"],
    }


def split_values() -> dict[str, str]:
    """Tamaño de cada partición de la división filtrada."""
    split = read_split()
    total = sum(len(clips) for clips in split.values())
    values = {"split_total": thousands(total)}
    for name, clips in split.items():
        values[f"split_{name}"] = str(len(clips))
        values[f"split_{name}_share"] = f"{len(clips) / total * 100:.2f}"
    return values


def figure_values() -> dict[str, str]:
    """Figuras de figuras/ y las ilustraciones de los separadores, incrustadas."""
    folder = paths.figures_dir()
    values = {
        f"{name}_figure": data_uri((folder / f"{name}.png").read_bytes(), "image/png")
        for name in SLIDE_FIGURES
    }
    for section in SECTIONS:
        image = HERE / "imagenes" / f"seccion_{section}.png"
        values[f"seccion_{section}"] = data_uri(image.read_bytes(), "image/png")
    return values


def closing_values(settings: dict[str, Any]) -> dict[str, str]:
    """Enlace al repositorio, su código QR, la dirección de la demo y su captura."""
    demo = yaml.safe_load(DEMO_CONFIG.read_text(encoding="utf-8"))
    repository = settings["repository"]
    return {
        "repository": repository,
        "repository_label": repository.removeprefix("https://"),
        "qr": inline_svg(QR, "qr"),
        "colab": inline_svg(HERE / "imagenes" / "colab_logo.svg", "colab"),
        "pytorch": inline_svg(HERE / "imagenes" / "pytorch_logo.svg", "pytorch"),
        "uv": inline_svg(HERE / "imagenes" / "uv_logo.svg", "uv"),
        "yaml": inline_svg(HERE / "imagenes" / "yaml_icono.svg", "yaml"),
        "demo_url": f"http://127.0.0.1:{demo['server_port']}",
        "demo_figure": cropped_png(paths.figures_dir() / "demo_portada.png", settings["demo_crop"]),
    }


def asset_values() -> dict[str, str]:
    """Fuente, logos y colores incrustados."""
    font = paths.ROOT / "docs" / "fuente" / "inter_variable.woff2"
    return {
        "font": data_uri(font.read_bytes(), "font/woff2"),
        "logo_main": inline_svg(
            paths.ROOT / "docs" / "logo" / "genrify_horizontal.svg", "logo-main"
        ),
        "icon": data_uri(
            (paths.ROOT / "docs" / "logo" / "genrify_icono.svg").read_bytes(), "image/svg+xml"
        ),
        "uex": data_uri(
            (HERE / "imagenes" / "uex_logotipo_horizontal.png").read_bytes(), "image/png"
        ),
        "epcc": data_uri(
            (paths.ROOT / "memoria" / "imagenes" / "epcc_logo.png").read_bytes(), "image/png"
        ),
        "genre_css": genre_css(),
        "genre_tiles": genre_tiles(),
        "corner_bars": logo_bars(180),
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
    chosen = settings["chosen"]
    values = {
        **asset_values(),
        **split_values(),
        **network_values(overview, chosen),
        **training_values(chosen),
        **result_values(overview, chosen),
        **test_values(chosen),
        **literature_values(settings),
        **figure_values(),
        **closing_values(settings),
        **example_values(settings),
    }
    # Espacio que no se parte delante de «%», para que el símbolo no quede solo en una línea.
    values = {
        key: value.replace(" %", "&nbsp;%")
        if isinstance(value, str) and len(value) < 200
        else value
        for key, value in values.items()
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
