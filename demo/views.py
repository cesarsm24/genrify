"""Piezas visuales de la demo: HTML de resultados, figuras y estilo.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Todo sigue docs/identidad_visual.md. Los colores salen de genrify.figures y el nombre de cada
género va siempre escrito junto a su color, porque clásica, disco, jazz y pop tienen poco
contraste sobre blanco. La interfaz es clara y con letra grande para que se lea en un
proyector.
"""

import base64
from pathlib import Path

import librosa.display
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, ScalarFormatter

from genrify import figures, tables
from genrify.data.gtzan import GENRES, genre_of
from genrify.prediction import Prediction

# Separación entre marcas del eje de tiempo, en segundos.
TICK_SECONDS = 5
# Probabilidades que se muestran en el detalle de un trozo.
CHUNK_TOP = 3


def seconds(value: float) -> str:
    """Segundos con un decimal y coma decimal."""
    return f"{value:.1f}".replace(".", ",")


def name_of(genre: str) -> str:
    """Nombre en español de un género."""
    return figures.GENRE_NAMES[genre]


def pick_examples(clips: list[str], per_genre: int, seed: int) -> dict[str, str]:
    """Elige los ejemplos de la demo y los numera en un orden que no delata el género.

    Args:
        clips: Fragmentos de la partición de la que se eligen.
        per_genre: Ejemplos por género.
        seed: Semilla de la elección y del orden.

    Returns:
        Nombre visible de cada ejemplo («Ejemplo 1») y su ruta relativa en GTZAN.
    """
    rng = np.random.default_rng(seed)
    chosen = []
    for genre in GENRES:
        candidates = sorted(clip for clip in clips if genre_of(clip) == genre)
        chosen.extend(rng.choice(candidates, size=per_genre, replace=False).tolist())
    order = rng.permutation(len(chosen))
    return {f"Ejemplo {i}": chosen[j] for i, j in enumerate(order, 1)}


def logo_html(svg_path: Path) -> str:
    """Cabecera con el logo incrustado, para que se vea sin conexión."""
    svg = svg_path.read_text(encoding="utf-8")
    svg = svg[svg.index("<svg") :]
    return (
        f'<header class="brand">{svg}<p class="brand-note">Clasificación de géneros '
        "musicales con redes convolucionales</p></header>"
    )


def empty_html() -> str:
    """Lo que se ve antes de analizar."""
    return (
        '<div class="empty"><p>El género aparece aquí en cuanto se analiza un audio.</p>'
        '<p class="empty-steps">El audio se pasa a espectrograma mel, se corta en trozos, la '
        "red clasifica cada trozo y la canción se decide con la media de todos.</p></div>"
    )


def verdict_html(prediction: Prediction, chunk_seconds: float, truth: str | None) -> str:
    """Género de la canción en grande, con su color y lo que significa la cifra.

    Args:
        prediction: Resultado del clasificador.
        chunk_seconds: Duración de cada trozo.
        truth: Género real si el audio es un ejemplo de GTZAN, o None.
    """
    genre = prediction.genre
    start = prediction.chunk_seconds(0)[0]
    end = prediction.chunk_seconds(len(prediction.starts) - 1)[1]
    note = (
        f"{tables.percentage(prediction.probabilities.max())} de probabilidad media en "
        f"{len(prediction.starts)} trozos de {seconds(chunk_seconds)} s, "
        f"del segundo {seconds(start)} al {seconds(end)}."
    )
    truth_line = ""
    if truth is not None:
        outcome = "El modelo acierta." if truth == genre else "El modelo falla."
        truth_line = f'<p class="verdict-truth">Género real: {name_of(truth)}. {outcome}</p>'
    return (
        f'<section class="verdict" style="--genre: {figures.genre_color(genre)}">'
        f'<h2 class="verdict-name">{name_of(genre)}</h2>'
        '<div class="verdict-bar"></div>'
        f'<p class="verdict-note">{note}</p>{truth_line}</section>'
    )


def probability_rows(probabilities: np.ndarray, limit: int | None = None) -> str:
    """Barras horizontales de probabilidad, de mayor a menor.

    Args:
        probabilities: Probabilidad de cada género, en el orden de GENRES.
        limit: Número de géneros que se muestran. None los muestra todos.
    """
    order = np.argsort(probabilities)[::-1][:limit]
    rows = []
    for rank, index in enumerate(order):
        genre, value = GENRES[index], float(probabilities[index])
        leader = " is-leader" if rank == 0 else ""
        rows.append(
            f'<div class="prob-row{leader}">'
            f'<span class="prob-name">{name_of(genre)}</span>'
            f'<span class="prob-track"><span class="prob-fill" style="width: {value * 100:.2f}%;'
            f' background: {figures.genre_color(genre)}"></span></span>'
            f'<span class="prob-value">{tables.percentage(value)}</span></div>'
        )
    return f'<div class="probs">{"".join(rows)}</div>'


def segment_bounds(prediction: Prediction) -> list[tuple[float, float]]:
    """Intervalo de la línea de tiempo que representa cada trozo.

    Los trozos se solapan, así que cada uno ocupa desde su inicio hasta el inicio del
    siguiente, y el último llega hasta su final.
    """
    starts = [prediction.chunk_seconds(i)[0] for i in range(len(prediction.starts))]
    ends = [*starts[1:], prediction.chunk_seconds(len(starts) - 1)[1]]
    return list(zip(starts, ends, strict=True))


def legend_html(prediction: Prediction) -> str:
    """Leyenda de la franja de géneros, con cuántos trozos tiene cada uno."""
    genres = prediction.chunk_genres
    counts = {genre: genres.count(genre) for genre in dict.fromkeys(genres)}
    items = "".join(
        f'<span class="legend-item"><span class="swatch" style="background: '
        f'{figures.genre_color(genre)}"></span>{name_of(genre)}, {count} '
        f"{'trozo' if count == 1 else 'trozos'}</span>"
        for genre, count in sorted(counts.items(), key=lambda item: -item[1])
    )
    return f'<div class="legend">{items}</div>'


def chunk_html(prediction: Prediction, chunk: int) -> str:
    """Encabezado y probabilidades principales de un trozo."""
    start, end = prediction.chunk_seconds(chunk)
    return (
        f'<div class="chunk"><p class="chunk-title">Trozo {chunk + 1} de '
        f"{len(prediction.starts)}, del segundo {seconds(start)} al {seconds(end)}</p>"
        f"{probability_rows(prediction.chunk_probabilities[chunk], limit=CHUNK_TOP)}</div>"
    )


def timeline_figure(prediction: Prediction, spec: dict, sample_rate: int, selected: int):
    """Espectrograma de todo el audio con la franja del género de cada trozo debajo.

    Las dos partes comparten el eje de tiempo, así que el recuadro del trozo elegido cae en el
    mismo sitio en el espectrograma y en la franja.

    Args:
        prediction: Resultado del clasificador.
        spec: Sección spectrogram de la configuración del modelo.
        sample_rate: Frecuencia de muestreo del modelo.
        selected: Índice del trozo elegido.
    """
    fig = Figure(figsize=(13, 4.4), layout="constrained")
    top, strip = fig.subplots(2, 1, sharex=True, height_ratios=[4, 1])
    frames = prediction.spectrogram.shape[1]
    low, high = np.percentile(prediction.spectrogram, figures.SPECTROGRAM_PERCENTILES)
    librosa.display.specshow(
        prediction.spectrogram,
        vmin=low,
        vmax=high,
        sr=sample_rate,
        hop_length=spec["hop_length"],
        x_coords=prediction.offset + np.arange(frames) * prediction.seconds_per_frame,
        y_axis="mel",
        fmin=spec["f_min"],
        fmax=spec["f_max"],
        cmap=figures.SEQUENTIAL_CMAP,
        ax=top,
    )
    top.set(xlabel="", ylabel="Frecuencia (Hz)")
    for (start, end), genre in zip(
        segment_bounds(prediction), prediction.chunk_genres, strict=True
    ):
        strip.axvspan(start, end, color=figures.genre_color(genre), linewidth=0)
        strip.axvline(start, color="white", linewidth=1.5)
    strip.set(yticks=[], ylabel="Género", xlabel="Tiempo (s)")
    # specshow deja el eje de tiempo sin marcas, así que se ponen cada TICK_SECONDS segundos.
    strip.xaxis.set_major_locator(MultipleLocator(TICK_SECONDS))
    strip.xaxis.set_major_formatter(ScalarFormatter())
    strip.tick_params(axis="x", labelbottom=True)
    strip.grid(False)
    strip.spines["left"].set_visible(False)
    start, end = prediction.chunk_seconds(selected)
    for ax in (top, strip):
        low, high = ax.get_ylim()
        ax.add_patch(
            Rectangle(
                (start, low),
                end - start,
                high - low,
                fill=False,
                edgecolor=figures.INK,
                linewidth=3,
            )
        )
    return fig


def chunk_figure(
    prediction: Prediction,
    spec: dict,
    sample_rate: int,
    chunk: int,
    cam: np.ndarray,
    alpha: float,
):
    """Espectrograma del trozo elegido en grises con su mapa Grad-CAM encima.

    Args:
        prediction: Resultado de la clasificación.
        spec: Sección spectrogram de la configuración del modelo.
        sample_rate: Frecuencia de muestreo del modelo en Hz.
        chunk: Índice del trozo elegido.
        cam: Mapa Grad-CAM del trozo, de forma (bandas mel, columnas) y entre 0 y 1.
        alpha: Opacidad del mapa sobre el espectrograma.
    """
    fig = Figure(figsize=(6.5, 3.6), layout="constrained")
    ax = fig.subplots()
    begin = prediction.starts[chunk]
    start = prediction.chunk_seconds(chunk)[0]
    common = {
        "sr": sample_rate,
        "hop_length": spec["hop_length"],
        "x_coords": start + np.arange(prediction.size) * prediction.seconds_per_frame,
        "x_axis": "s",
        "y_axis": "mel",
        "fmin": spec["f_min"],
        "fmax": spec["f_max"],
        "ax": ax,
    }
    low, high = np.percentile(prediction.spectrogram, figures.SPECTROGRAM_PERCENTILES)
    librosa.display.specshow(
        prediction.spectrogram[:, begin : begin + prediction.size],
        cmap="gray_r",
        vmin=low,
        vmax=high,
        **common,
    )
    librosa.display.specshow(cam, cmap=figures.GRADCAM_CMAP, vmin=0, vmax=1, alpha=alpha, **common)
    ax.set(xlabel="Tiempo (s)", ylabel="Frecuencia (Hz)")
    return fig


def score_html(score: dict[str, int]) -> str:
    """Marcador del juego, con los aciertos del público y del modelo sobre las rondas jugadas."""
    rounds = score["rounds"]
    rows = "".join(
        f'<div class="score-row"><span class="score-who">{who}</span>'
        f'<span class="score-value">{score[key]}</span>'
        f'<span class="score-of">{"acierto" if score[key] == 1 else "aciertos"} de {rounds}</span>'
        "</div>"
        for who, key in (("Público", "audience"), ("Modelo", "network"))
    )
    return (
        '<div class="section-title"><h3>Marcador</h3><p>Cada acierto suma un punto.</p></div>'
        f'<div class="score">{rows}</div>'
    )


def prompt_html(waiting: bool, played: bool = False) -> str:
    """Indicación del juego según haya un trozo sonando o no.

    Args:
        waiting: Si hay un trozo sonando a la espera de respuesta.
        played: Si ya se ha jugado alguna ronda.
    """
    if waiting:
        text = "¿Qué género suena?"
    elif played:
        text = "Otra ronda con <strong>Escuchar un trozo</strong>."
    else:
        text = "Cada ronda empieza con <strong>Escuchar un trozo</strong>."
    return f'<p class="prompt">{text}</p>'


def reveal_waiting_html() -> str:
    """Hueco de la respuesta antes de contestar, del mismo tamaño que la respuesta."""
    return (
        '<div class="empty reveal-empty"><p>La respuesta del público, la del modelo y el '
        "género real aparecen aquí al elegir un género.</p></div>"
    )


def loader_head() -> str:
    """Pantalla de carga con las diez barras del logo, que se quita al abrir la app.

    Las barras suben y bajan como un ecualizador, cada una con el color de su género. Con
    movimiento reducido se quedan quietas.
    """
    heights = [46, 70, 54, 88, 62, 96, 58, 80, 50, 74]
    bars = "".join(
        f'<span style="background: {color}; height: {height}%; animation-delay: {i * 0.08:.2f}s">'
        "</span>"
        for i, (color, height) in enumerate(
            zip(figures.GENRE_COLORS.values(), heights, strict=True)
        )
    )
    loader = (
        f'<div id="genrify-loader"><div class="loader-bars">{bars}</div>'
        f'<p class="loader-name">Genrify</p><p class="loader-note">Preparando la demo</p></div>'
    )
    return f"""<style>
#genrify-loader {{ position: fixed; inset: 0; z-index: 10000; background: white;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 10px; font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
  transition: opacity 0.35s ease; }}
#genrify-loader.is-done {{ opacity: 0; pointer-events: none; }}
#genrify-loader .loader-bars {{ display: flex; align-items: flex-end; gap: 8px;
  height: 96px; margin-bottom: 14px; }}
#genrify-loader .loader-bars span {{ width: 14px; border-radius: 7px;
  transform-origin: bottom; animation: genrify-eq 1.1s ease-in-out infinite alternate; }}
#genrify-loader .loader-name {{ margin: 0; font-size: 40px; font-weight: 750;
  letter-spacing: -0.03em; color: {figures.INK}; }}
#genrify-loader .loader-note {{ margin: 0; font-size: 18px; color: {figures.TEXT_SECONDARY}; }}
@keyframes genrify-eq {{ from {{ transform: scaleY(0.35); }} to {{ transform: scaleY(1); }} }}
@media (prefers-reduced-motion: reduce) {{
  #genrify-loader .loader-bars span {{ animation: none; }} }}
</style>
<script>
document.addEventListener("DOMContentLoaded", () => {{
  document.body.insertAdjacentHTML("afterbegin", {loader!r});
}});
</script>"""


def reveal_html(guess: str, net: str, truth: str, probability: float) -> str:
    """Respuesta del público, del modelo y género real de un trozo del juego."""
    rows = [
        ("Público", guess, guess == truth),
        (f"Modelo, con un {tables.percentage(probability)}", net, net == truth),
    ]
    answers = "".join(
        f'<div class="answer {"is-right" if right else "is-wrong"}">'
        f'<span class="answer-who">{who}</span>'
        f'<span class="answer-genre"><span class="swatch" style="background: '
        f'{figures.genre_color(genre)}"></span>{name_of(genre)}</span>'
        f'<span class="answer-mark">{"Acierta" if right else "Falla"}</span></div>'
        for who, genre, right in rows
    )
    return (
        f'<div class="reveal">{answers}<p class="reveal-truth" style="--genre: '
        f'{figures.genre_color(truth)}">Era <strong>{name_of(truth)}</strong></p></div>'
    )


def font_face(font: Path) -> str:
    """Regla @font-face con la fuente incrustada, para que se vea igual sin conexión."""
    encoded = base64.b64encode(font.read_bytes()).decode("ascii")
    return (
        '@font-face { font-family: "Inter"; font-weight: 100 900; font-display: block; '
        f'src: url("data:font/woff2;base64,{encoded}") format("woff2"); }}'
    )


def stylesheet(font: Path) -> str:
    """CSS de la demo, con la fuente Inter y los colores de la identidad visual.

    Args:
        font: Archivo woff2 de Inter que se incrusta en la hoja de estilo.
    """
    genre_rules = "\n".join(
        f".genre-{genre} {{ --genre: {color}; }}" for genre, color in figures.GENRE_COLORS.items()
    )
    return f"""
{font_face(font)}
:root {{
  --ink: {figures.INK};
  --text: {figures.TEXT};
  --muted: {figures.TEXT_SECONDARY};
  --grid: {figures.GRID};
  --soft: {figures.SOFT_BACKGROUND};
}}
{genre_rules}
/* El contenedor ocupa siempre el mismo ancho, haya lo que haya en cada pestaña. Si se ajusta
   al contenido, cambia de tamaño al pasar de una pestaña a otra y en ventanas estrechas entra
   en un bucle de redimensionado. */
.gradio-container {{ width: 100% !important; max-width: 1320px !important;
  min-width: 0 !important; margin: 0 auto !important;
  font-feature-settings: "tnum" 1, "cv11" 1; }}
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain {{
  min-width: 0 !important; width: 100% !important; }}
.matplotlib img {{ max-width: 100% !important; height: auto !important; }}
footer {{ display: none !important; }}
button[role="tab"] {{ font-size: 19px !important; padding: 10px 18px !important; }}
button[role="tab"][aria-selected="true"] {{ color: var(--ink) !important; font-weight: 650; }}
/* El logo mide 64 px de alto y la palabra Genrify empieza a 92 px de su borde izquierdo y
   acaba a 12 px del inferior. El subtítulo se coloca justo debajo, alineado con la G. */
.brand {{ display: flex; flex-direction: column; align-items: flex-start; padding: 6px 0 16px;
  border-bottom: 1px solid var(--grid); margin-bottom: 8px; }}
.brand svg {{ height: 64px; width: auto; display: block; }}
.brand-note {{ color: var(--muted); font-size: 17px; line-height: 1.3; margin: -6px 0 0 92px; }}
.section-title h3, .section-title p {{ margin: 0; }}
.section-title h3 {{ font-size: 22px; font-weight: 650; color: var(--ink);
  letter-spacing: -0.01em; }}
.section-title p {{ color: var(--muted); font-size: 16px; margin-top: 4px; max-width: 70ch; }}
.example-pick input, .example-pick .wrap-inner, .example-pick svg {{ cursor: pointer !important; }}
.example-pick .wrap {{ background: var(--soft) !important; border: 1px solid var(--grid) !important;
  border-radius: 6px !important; }}
.example-pick input::placeholder {{ color: var(--muted) !important; opacity: 1; }}
.audio-drop {{ border: 1px dashed var(--grid) !important; border-radius: 6px !important; }}
.empty {{ border: 1px dashed var(--grid); border-radius: 6px; padding: 48px 32px;
  color: var(--muted); font-size: 20px; }}
.empty p {{ margin: 0; }}
.empty .empty-steps {{ margin-top: 12px; font-size: 17px; max-width: 52ch; }}
.verdict {{ padding: 4px 0 8px; }}
.verdict-name {{ font-size: 96px; line-height: 0.95; font-weight: 750; letter-spacing: -0.035em;
  color: var(--ink); margin: 0; }}
.verdict-bar {{ height: 14px; width: 100%; max-width: 420px; border-radius: 7px;
  background: var(--genre); margin: 18px 0 16px; }}
.verdict-note {{ font-size: 18px; color: var(--text); margin: 0; max-width: 56ch; }}
.verdict-truth {{ font-size: 18px; color: var(--muted); margin: 6px 0 0; }}
.probs {{ display: grid; gap: 10px; }}
.prob-row {{ display: grid; grid-template-columns: 8.5em 1fr 5.2em; align-items: center;
  gap: 14px; font-size: 18px; color: var(--text); }}
.prob-row.is-leader {{ font-weight: 650; color: var(--ink); }}
.prob-track {{ height: 14px; background: var(--soft); border-radius: 7px; overflow: hidden; }}
.prob-fill {{ display: block; height: 100%; border-radius: 7px; min-width: 2px; }}
.prob-value {{ text-align: right; font-variant-numeric: tabular-nums; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 10px 24px; margin: 4px 0 0; font-size: 17px; }}
.legend-item {{ display: inline-flex; align-items: center; gap: 8px; color: var(--text); }}
.swatch {{ width: 16px; height: 16px; border-radius: 4px; display: inline-block;
  flex: none; }}
.chunk-title {{ font-size: 18px; font-weight: 650; color: var(--ink); margin: 0 0 14px; }}
.score {{ display: grid; gap: 6px; margin-top: 14px; }}
.score-row {{ display: grid; grid-template-columns: 5.5em auto 1fr; align-items: baseline;
  gap: 14px; }}
.score-who {{ font-size: 22px; color: var(--text); }}
.score-of {{ font-size: 19px; color: var(--muted); }}
.score-value {{ font-size: 56px; font-weight: 750; line-height: 1.05; color: var(--ink);
  font-variant-numeric: tabular-nums; min-width: 1.3em; text-align: right; }}
.prompt {{ font-size: 20px; font-weight: 600; color: var(--ink); margin: 0;
  min-height: 1.5em; }}
.game-player {{ min-height: 150px; }}
.reveal-box {{ min-height: 250px; }}
.genre-grid {{ display: grid !important; grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 10px; }}
.genre-pick button, button.genre-pick {{ justify-content: flex-start !important; gap: 10px;
  font-size: 17px !important; font-weight: 550 !important; min-height: 56px;
  white-space: nowrap; padding-left: 12px !important; padding-right: 8px !important;
  border-left: 8px solid var(--genre) !important; }}
.reveal {{ display: grid; gap: 10px; margin-top: 18px; }}
.answer {{ display: grid; grid-template-columns: 11em 1fr auto; align-items: center; gap: 16px;
  font-size: 20px; padding: 12px 16px; border-radius: 6px; background: var(--soft); }}
.answer-who {{ color: var(--muted); white-space: nowrap; }}
.answer-genre {{ display: inline-flex; align-items: center; gap: 10px; font-weight: 650;
  color: var(--ink); }}
.answer-mark {{ font-weight: 650; }}
.answer.is-right .answer-mark {{ color: var(--ink); }}
.answer.is-wrong .answer-mark {{ color: var(--muted); }}
.answer.is-right {{ box-shadow: inset 0 0 0 2px var(--ink); }}
.reveal-truth {{ font-size: 28px; margin: 8px 0 0; color: var(--ink);
  border-left: 8px solid var(--genre); padding-left: 14px; }}
/* Las columnas se apilan con CSS y no con el ancho mínimo de Gradio, que en ventanas
   estrechas las pone y quita de la misma fila en bucle. */
@media (max-width: 900px) {{
  .split {{ flex-direction: column !important; }}
  .split > .column {{ width: 100% !important; }}
}}
@media (max-width: 760px) {{
  .verdict-name {{ font-size: 64px; }}
  .prob-row {{ grid-template-columns: 6.5em 1fr 4.6em; font-size: 16px; }}
  .answer {{ grid-template-columns: 1fr; }}
}}
"""
