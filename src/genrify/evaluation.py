"""Predicción, voto por canción y métricas.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

La red clasifica trozos de unos 3 s. El género de un fragmento completo sale de promediar
las probabilidades de sus trozos, que es como se evalúa la tarea real.
"""

from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Calcula las probabilidades de cada trozo, en el orden del loader.

    Returns:
        Matriz de forma (trozos, géneros).
    """
    model.eval()
    batches = [torch.softmax(model(x.to(device)), dim=1).cpu() for x, _ in loader]
    return torch.cat(batches).numpy()


def song_vote(
    probabilities: np.ndarray, chunk_clip: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Agrupa los trozos por fragmento promediando sus probabilidades.

    Args:
        probabilities: Probabilidades de cada trozo.
        chunk_clip: Fragmento al que pertenece cada trozo.
        labels: Etiqueta de cada trozo.

    Returns:
        Probabilidades y etiqueta de cada fragmento, ordenados por índice de fragmento.
    """
    clips = np.unique(chunk_clip)
    song_probs = np.stack([probabilities[chunk_clip == c].mean(axis=0) for c in clips])
    song_labels = np.array([labels[chunk_clip == c][0] for c in clips])
    return song_probs, song_labels


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Precisión global, F1 macro y matriz de confusión.

    Args:
        labels: Etiquetas verdaderas.
        probabilities: Probabilidades de cada clase.

    Returns:
        Diccionario con accuracy, f1_macro y confusion.
    """
    predictions = probabilities.argmax(axis=1)
    n_classes = probabilities.shape[1]
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(
            f1_score(labels, predictions, average="macro", labels=range(n_classes), zero_division=0)
        ),
        "confusion": confusion_matrix(labels, predictions, labels=range(n_classes)),
    }
