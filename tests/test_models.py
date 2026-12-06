"""Comprobaciones de los modelos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import pytest
import torch

from genrify.models import create_model
from genrify.models.simple_cnn import SimpleCNN


def test_simple_cnn_output_shape() -> None:
    """Un lote de trozos de 128 x 129 da una puntuación por género."""
    model = SimpleCNN(n_classes=10)
    assert model(torch.zeros(2, 1, 128, 129)).shape == (2, 10)


def test_simple_cnn_accepts_other_chunk_lengths() -> None:
    """El pooling global admite trozos de otra duración, como los que estudia E4."""
    assert SimpleCNN(n_classes=10)(torch.zeros(1, 1, 128, 216)).shape == (1, 10)


def test_create_model_from_config() -> None:
    """create_model usa model y model_params de la configuración."""
    config = {"model": "simple_cnn", "model_params": {"channels": [8, 16], "dropout": 0.1}}
    model = create_model(config, n_classes=10)
    assert isinstance(model, SimpleCNN)
    assert model.classifier[1].in_features == 16


def test_unknown_model_fails() -> None:
    """Un nombre de modelo desconocido da ValueError."""
    with pytest.raises(ValueError, match="desconocido"):
        create_model({"model": "no_existe"}, n_classes=10)
