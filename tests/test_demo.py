"""Comprobaciones de la demo de Gradio: piezas visuales, ejemplos y eventos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from pathlib import Path

import gradio as gr
import numpy as np
import pytest
import soundfile as sf
import torch
from app import ANALYSIS_OUTPUTS, FONT, NEW_SCORE, Demo, build
from conftest import SR
from test_prediction import classifier, tone  # noqa: F401
from views import (
    legend_html,
    pick_examples,
    probability_rows,
    reveal_html,
    score_html,
    segment_bounds,
    stylesheet,
    timeline_figure,
    verdict_html,
)

from genrify import figures, paths
from genrify.data.gtzan import GENRES
from genrify.prediction import GenreClassifier

SETTINGS = {
    "max_seconds": 30,
    "cache_seconds": 3600,
    "examples": {"partition": "test", "per_genre": 1, "seed": 42},
    # El clasificador diminuto tiene dos bloques, así que su última capa es features.1.
    "gradcam": {"layers": {"simple_cnn": "features.1"}, "alpha": 0.5},
}


@pytest.fixture
def demo(
    classifier: GenreClassifier,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Demo:
    """Demo con el clasificador diminuto y los ejemplos de la división real.

    Basta con que exista la carpeta de GTZAN, porque los ejemplos no se leen hasta elegirlos.
    """
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
    paths.gtzan_dir().mkdir(parents=True)
    return Demo(SETTINGS, classifier)


def test_examples_cover_every_genre_in_hidden_order() -> None:
    """Hay un ejemplo por género, siempre los mismos, y su nombre no delata el género."""
    clips = [f"{genre}/{genre}.{i:05d}.wav" for genre in GENRES for i in range(5)]
    first = pick_examples(clips, per_genre=1, seed=42)
    assert first == pick_examples(clips, per_genre=1, seed=42)
    assert sorted(clip.split("/")[0] for clip in first.values()) == GENRES
    assert list(first) == [f"Ejemplo {i}" for i in range(1, 11)]
    assert [clip.split("/")[0] for clip in first.values()] != GENRES


def test_segments_cover_the_timeline(classifier: GenreClassifier) -> None:  # noqa: F811
    """Los trozos de la línea de tiempo van seguidos, sin huecos ni solapes."""
    prediction = classifier.predict_signal(tone(3.0))
    bounds = segment_bounds(prediction)
    assert len(bounds) == len(prediction.starts)
    for (_, end), (start, _) in zip(bounds, bounds[1:], strict=False):
        assert end == pytest.approx(start)
    assert bounds[-1][1] == pytest.approx(prediction.chunk_seconds(len(bounds) - 1)[1])


def test_legend_names_every_color(classifier: GenreClassifier) -> None:  # noqa: F811
    """Cada color de la franja de géneros tiene su nombre en la leyenda."""
    prediction = classifier.predict_signal(tone(3.0))
    html = legend_html(prediction)
    for genre in set(prediction.chunk_genres):
        assert figures.GENRE_COLORS[genre] in html
        assert figures.GENRE_NAMES[genre] in html


def test_timeline_figure_shares_time_axis(classifier: GenreClassifier) -> None:  # noqa: F811
    """El espectrograma y la franja comparten el eje de tiempo y ambos marcan el trozo."""
    prediction = classifier.predict_signal(tone(3.0))
    fig = timeline_figure(prediction, classifier.config["spectrogram"], SR, selected=1)
    top, strip = fig.axes[:2]
    assert top.get_xlim() == strip.get_xlim()
    assert all(len(ax.patches) >= 1 for ax in (top, strip))


def test_chunk_figure_draws_grad_cam_over_spectrogram(demo: Demo) -> None:
    """El detalle del trozo lleva el espectrograma y encima su mapa Grad-CAM, de 0 a 1."""
    prediction = demo.classifier.predict_signal(tone(3.0))
    cam = demo.grad_cam(prediction, 1)
    assert cam.shape == (prediction.spectrogram.shape[0], prediction.size)
    assert cam.min() >= 0 and cam.max() <= 1
    _, detail = demo.figures_for(prediction, 1)
    assert len(detail.axes[0].collections) == 2


def test_truth_only_for_examples(classifier: GenreClassifier) -> None:  # noqa: F811
    """El género real solo aparece cuando el audio es un ejemplo de GTZAN."""
    prediction = classifier.predict_signal(tone(3.0))
    assert "Género real" not in verdict_html(prediction, 1.0, None)
    right = verdict_html(prediction, 1.0, prediction.genre)
    assert "Género real" in right and "acierta" in right


def test_probability_rows_are_sorted_and_limited() -> None:
    """Las barras van de mayor a menor y se pueden limitar."""
    probabilities = np.linspace(0.01, 0.19, len(GENRES))
    html = probability_rows(probabilities, limit=3)
    assert html.count('class="prob-row') == 3
    assert html.index("Rock") < html.index("Reggae") < html.index("Pop")


def test_score_and_reveal_texts() -> None:
    """El marcador cuenta rondas y la revelación marca quién acierta."""
    assert "aciertos de 0" in score_html(NEW_SCORE)
    one = score_html({"audience": 1, "network": 0, "rounds": 1})
    assert 'score-value">1</span><span class="score-of">acierto de 1' in one
    html = reveal_html("rock", "metal", "rock", 0.5)
    assert html.count("Acierta") == 1 and html.count("Falla") == 1


def test_stylesheet_embeds_inter() -> None:
    """La fuente va incrustada en el CSS, así la demo no depende de la conexión."""
    assert 'font-family: "Inter"' in stylesheet(FONT)
    assert "data:font/woff2;base64," in stylesheet(FONT)


def test_stylesheet_has_every_genre_color() -> None:
    """El CSS define el color de cada género desde la identidad visual."""
    css = stylesheet(FONT)
    assert all(color in css for color in figures.GENRE_COLORS.values())


def test_analyze_and_answer(demo: Demo, tmp_path: Path) -> None:
    """Un audio propio se analiza sin género real y una respuesta suma al marcador."""
    path = tmp_path / "propia.wav"
    sf.write(path, tone(4.0), SR)
    outputs = demo.analyze(str(path), None)
    assert "Género real" not in outputs[0]
    prediction = outputs[-1]
    round_state = {"clip": "rock/rock.00001.wav", "path": str(path), "chunk": 0}
    reveal, _, score, cleared, *_ = demo.answer("rock", round_state, dict(NEW_SCORE))
    assert score["audience"] == 1 and score["rounds"] == 1
    assert cleared is None
    assert prediction.chunk_genres[0] in [g for g in GENRES if figures.GENRE_NAMES[g] in reveal]


def test_analyze_without_audio_explains_what_to_do(demo: Demo) -> None:
    """Sin audio, el error dice cómo seguir."""
    with pytest.raises(gr.Error):
        demo.analyze(None, None)


def test_empty_example_changes_nothing(demo: Demo) -> None:
    """Dejar vacío el desplegable de ejemplos no lanza error ni toca la interfaz."""
    outputs = demo.analyze_example(None)
    assert len(outputs) == 1 + ANALYSIS_OUTPUTS
    assert all(isinstance(output, type(gr.skip())) for output in outputs)


def test_interface_builds(demo: Demo) -> None:
    """La interfaz se monta sin abrir el servidor."""
    torch.manual_seed(0)
    assert len(demo.examples) == len(GENRES)
    blocks = build(demo)
    assert isinstance(blocks, gr.Blocks)
    assert "Adivinar el género" in str(blocks.config)


def test_uploaded_audio_is_not_kept(demo: Demo) -> None:
    """Las copias temporales de los audios caducan y se borran al cerrar la app."""
    assert build(demo).delete_cache == (3600, 3600)


def test_demo_without_gtzan_only_takes_own_audio(
    classifier: GenreClassifier,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sin GTZAN no hay ejemplos ni juego, pero un audio propio se analiza igual."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
    demo = Demo(SETTINGS, classifier)
    assert demo.examples == {}
    blocks = build(demo)
    assert "Adivinar el género" not in str(blocks.config)
    path = tmp_path / "propia.wav"
    sf.write(path, tone(4.0), SR)
    assert demo.analyze(str(path), None)[-1].chunk_probabilities.shape[1] == len(GENRES)
