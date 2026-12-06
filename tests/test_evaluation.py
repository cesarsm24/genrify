"""Comprobaciones del voto por canción y las métricas.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import numpy as np

from genrify.evaluation import classification_metrics, song_vote


def test_song_vote_averages_chunks() -> None:
    """La probabilidad de cada canción es la media de las de sus trozos."""
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])
    song_probs, song_labels = song_vote(probs, np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(song_probs, [[0.55, 0.45], [0.35, 0.65]])
    assert song_labels.tolist() == [0, 1]


def test_metrics_of_known_predictions() -> None:
    """Tres aciertos de cuatro dan precisión 0,75 y la matriz de confusión esperada."""
    labels = np.array([0, 0, 1, 1])
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]])
    metrics = classification_metrics(labels, probs)
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion"].tolist() == [[1, 1], [0, 2]]
    assert 0 < metrics["f1_macro"] < 1
