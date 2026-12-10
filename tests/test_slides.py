"""Pruebas del generador de la presentación.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import base64
from string import Template

import numpy as np
import pandas as pd
import slides

from genrify import figures
from genrify.data.gtzan import GENRES
from genrify.prediction import Prediction


def overview() -> pd.DataFrame:
    """Resumen inventado con todas las configuraciones de E1 a E5."""
    configs = (
        [c for c, _, _ in slides.BASELINES]
        + [c for f in slides.E4_FACTORS.values() for c in f.values()]
        + [c for f in slides.E5_FROZEN.values() for c in f.values()]
        + [slides.E5_FINE_TUNED]
    )
    rows = {}
    for i, config in enumerate(dict.fromkeys(configs)):
        model = "simple_cnn" if "e1" in config else "resnet18" if "resnet" in config else "cnn14"
        rows[config] = {"model": model, "accuracy": 0.70 + i * 0.005, "accuracy_std": 0.01}
    return pd.DataFrame.from_dict(rows, orient="index")


def prediction(chunks: int = 5) -> Prediction:
    """Predicción de una canción con trozos de 4 columnas solapados a la mitad."""
    probabilities = np.full((chunks, len(GENRES)), 0.02)
    probabilities[:, GENRES.index("metal")] = 0.8
    probabilities[0] = np.roll(probabilities[0], 1)
    return Prediction(
        spectrogram=np.zeros((8, 4 + 2 * (chunks - 1))),
        starts=[2 * i for i in range(chunks)],
        size=4,
        seconds_per_frame=0.75,
        offset=0.0,
        chunk_probabilities=probabilities,
    )


def test_data_uri_round_trip() -> None:
    """El archivo incrustado se recupera tal cual."""
    uri = slides.data_uri(b"genrify", "text/plain")
    assert uri.startswith("data:text/plain;base64,")
    assert base64.b64decode(uri.split(",", 1)[1]) == b"genrify"


def test_inline_svg_drops_header_and_metadata(tmp_path) -> None:
    """El SVG incrustado no lleva la cabecera XML ni los metadatos y tiene su clase."""
    path = tmp_path / "logo.svg"
    path.write_text(
        '<?xml version="1.0"?><svg width="1"><metadata>x</metadata><g/></svg>', encoding="utf-8"
    )
    svg = slides.inline_svg(path, "logo")
    assert svg == '<svg class="logo" width="1"><g/></svg>'


def test_baseline_chart_marks_only_the_best() -> None:
    """Hay una barra por configuración de E1 a E3 y solo la mejor va en negrita."""
    chart = slides.baseline_chart(overview())
    assert chart.count('class="bar"') == len(slides.BASELINES)
    assert all(name in chart for _, name, _ in slides.BASELINES)
    assert chart.count('font-weight="750"') == 2


def test_factor_chart_has_a_dot_per_value() -> None:
    """Cada valor de cada factor de E4 tiene su punto y la partida se repite en cada panel."""
    chart = slides.factor_chart(overview(), slides.E4_FACTORS, slides.E4_BASE)
    assert chart.count('class="dot"') == sum(len(v) for v in slides.E4_FACTORS.values())
    assert chart.count('class="band"') == len(slides.E4_FACTORS)


def test_factor_chart_highlights_the_chosen() -> None:
    """En E5 va en tinta la configuración elegida y no la de partida."""
    chosen = slides.E5_FROZEN["Red congelada"]["Las tres"]
    chart = slides.factor_chart(overview(), slides.E5_FROZEN, slides.E4_BASE, highlight=chosen)
    assert chart.count(f'fill="{figures.INK}"') == 1
    assert chart.count('class="band"') == 1


def predictions() -> pd.DataFrame:
    """Diez canciones de rock y diez de jazz. Fallan cuatro de rock y una de jazz."""
    genre = ["rock"] * 10 + ["jazz"] * 10
    predicted = ["rock"] * 6 + ["blues"] * 3 + ["metal"] + ["jazz"] * 9 + ["classical"]
    return pd.DataFrame({"genre": genre, "predicted": predicted})


def test_recall_chart_sorts_genres() -> None:
    """Hay una columna por género evaluado, del que más acierta al que menos."""
    chart = slides.recall_chart(predictions())
    assert chart.count('class="column-bar"') == 2
    assert chart.index("Jazz") < chart.index("Rock")
    assert ">90,0<" in chart and ">60,0<" in chart


def test_top_confusions_are_shares_of_the_real_genre() -> None:
    """Las confusiones van de más a menos, en proporción de las canciones del género real."""
    confusions = slides.top_confusions(predictions(), 2)
    assert confusions[0] == ("rock", "blues", 0.3)
    # Rock a metal y jazz a clásica empatan en un 10 %, y el orden estable deja primero jazz.
    assert confusions[1] == ("jazz", "classical", 0.1)


def test_waveform_has_one_column_per_step() -> None:
    """La onda se dibuja con el número de columnas pedido."""
    svg = slides.waveform_svg(np.sin(np.linspace(0, 60, 9_000)), columns=90)
    assert svg.count("<line") == 90


def test_chunk_strip_alternates_rows() -> None:
    """Hay un trozo por inicio, en dos filas alternas y con el color de su género."""
    strip = slides.chunk_strip(prediction())
    assert strip.count('class="chunk ') == 5
    assert strip.count("top: 50%") == 2
    assert "genre-metal" in strip


def test_vote_rows_are_sorted_and_limited() -> None:
    """La votación muestra los géneros más probables, el primero destacado."""
    rows = slides.vote_rows(prediction(), top=3)
    assert rows.count('class="vote ') == 3
    assert rows.index("Metal") < rows.index("%")
    assert rows.count("is-top") == 1


def test_genre_css_has_every_color() -> None:
    """Cada género tiene su variable con el color de la identidad visual."""
    css = slides.genre_css()
    assert all(f".genre-{g} {{ --genre: {figures.GENRE_COLORS[g]}; }}" in css for g in GENRES)


def test_template_holes_are_filled() -> None:
    """Todos los huecos de la plantilla tienen valor, salvo los del ejemplo, que usa el modelo."""
    template = Template((slides.HERE / "template.html").read_text(encoding="utf-8"))
    known = {
        **slides.asset_values(),
        **slides.split_values(),
        **slides.result_values(slides.summary_by_config(), "configs/e5_frozen_all.yaml"),
        **slides.test_values("configs/e5_frozen_all.yaml"),
        **slides.explainability_values(),
    }
    missing = set(template.get_identifiers()) - set(known)
    assert missing
    assert all(name.startswith("example_") for name in missing)
