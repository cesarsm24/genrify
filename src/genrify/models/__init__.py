"""Modelos de clasificación y creación por nombre desde la configuración.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from typing import Any

from torch import nn

from genrify.models.cnn14 import CNN14
from genrify.models.resnet import ResNet18
from genrify.models.simple_cnn import SimpleCNN

MODELS = {"simple_cnn": SimpleCNN, "resnet18": ResNet18, "cnn14": CNN14}


def create_model(config: dict[str, Any], n_classes: int) -> nn.Module:
    """Crea el modelo indicado en la clave model, con los parámetros de model_params.

    Args:
        config: Configuración completa.
        n_classes: Número de géneros.

    Returns:
        Modelo de PyTorch sin entrenar.

    Raises:
        ValueError: Si el nombre del modelo no existe.
    """
    name = config["model"]
    if name not in MODELS:
        raise ValueError(f"Modelo desconocido: {name}. Disponibles: {sorted(MODELS)}")
    return MODELS[name](n_classes=n_classes, **config.get("model_params", {}))
