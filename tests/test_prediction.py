"""Comprobaciones de la clasificación de un audio por trozos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from conftest import CONFIG, SR

from genrify.data.gtzan import GENRES
from genrify.prediction import GenreClassifier, build_model, central_excerpt, parameter_counts

PREDICTION_CONFIG = {**CONFIG, "model": "simple_cnn", "model_params": {"channels": [4, 8]}}


@pytest.fixture
def classifier(tmp_path: Path) -> GenreClassifier:
    """Clasificador sin entrenar guardado y cargado como un archivo de modelos/."""
    torch.manual_seed(0)
    checkpoint = {
        "state_dict": build_model(PREDICTION_CONFIG).state_dict(),
        "config": PREDICTION_CONFIG,
        "seed": 0,
        "normalization": {"mean": -40.0, "std": 20.0},
    }
    path = tmp_path / "modelo.pt"
    torch.save(checkpoint, path)
    return GenreClassifier.from_file(path, torch.device("cpu"))


def tone(seconds: float) -> np.ndarray:
    """Señal sintética con un tono y algo de ruido."""
    t = np.arange(round(seconds * SR)) / SR
    noise = np.random.default_rng(0).normal(0, 0.01, t.size)
    return (0.3 * np.sin(2 * np.pi * 440 * t) + noise).astype(np.float32)


def test_central_excerpt_keeps_the_middle() -> None:
    """De 60 s se toman los 30 centrales, y una señal corta se usa entera."""
    assert central_excerpt(np.zeros(60 * SR), SR, 30) == (15 * SR, 45 * SR)
    assert central_excerpt(np.zeros(10 * SR), SR, 30) == (0, 10 * SR)


def test_prediction_has_one_row_per_chunk(classifier: GenreClassifier) -> None:
    """Cada trozo tiene sus probabilidades y la canción es su media."""
    prediction = classifier.predict_signal(tone(3.0))
    n_chunks = len(prediction.starts)
    # Con trozos de 1 s y solape de la mitad, 3 s dan cuatro trozos completos.
    assert n_chunks == 4
    assert prediction.chunk_probabilities.shape == (n_chunks, len(GENRES))
    np.testing.assert_allclose(prediction.chunk_probabilities.sum(axis=1), 1, rtol=1e-5)
    np.testing.assert_allclose(
        prediction.probabilities, prediction.chunk_probabilities.mean(axis=0)
    )
    assert prediction.genre == GENRES[int(prediction.probabilities.argmax())]
    assert len(prediction.chunk_genres) == n_chunks


def test_chunk_seconds_include_the_offset(classifier: GenreClassifier) -> None:
    """Los segundos de cada trozo se cuentan desde el principio del audio original."""
    prediction = classifier.predict_signal(tone(3.0), offset=10.0)
    start, end = prediction.chunk_seconds(1)
    assert start == pytest.approx(10.0 + prediction.starts[1] * 512 / SR)
    assert end - start == pytest.approx(prediction.size * 512 / SR)


def test_short_audio_is_rejected(classifier: GenreClassifier) -> None:
    """Un audio más corto que un trozo no se puede clasificar."""
    with pytest.raises(ValueError, match="menos que un trozo"):
        classifier.predict_signal(tone(0.5))


def test_predict_file_uses_the_central_excerpt(classifier: GenreClassifier, tmp_path: Path) -> None:
    """Un archivo largo se recorta a max_seconds alrededor del centro."""
    path = tmp_path / "cancion.wav"
    sf.write(path, tone(8.0), SR)
    prediction = classifier.predict_file(path, max_seconds=4.0)
    assert prediction.offset == pytest.approx(2.0)
    assert prediction.spectrogram.shape[1] == pytest.approx(4.0 * SR / 512, abs=2)


def test_same_audio_gives_same_prediction(classifier: GenreClassifier) -> None:
    """La red está en modo de evaluación, así que el resultado no cambia entre llamadas."""
    first = classifier.predict_signal(tone(2.0)).chunk_probabilities
    second = classifier.predict_signal(tone(2.0)).chunk_probabilities
    np.testing.assert_array_equal(first, second)


def test_build_model_skips_pretrained_weights() -> None:
    """Las redes con pesos preentrenados se crean sin descargarlos."""
    config = {**PREDICTION_CONFIG, "model": "resnet18", "model_params": {"freeze": True}}
    model = build_model(config)
    assert model.classifier[-1].out_features == len(GENRES)


def test_parameter_counts_of_a_frozen_network() -> None:
    """Con la red congelada solo cuentan como entrenables los pesos de la capa nueva."""
    config = {**PREDICTION_CONFIG, "model": "resnet18", "model_params": {"freeze": True}}
    total, trainable = parameter_counts(config)
    assert trainable == 512 * len(GENRES) + len(GENRES)
    assert total > trainable
