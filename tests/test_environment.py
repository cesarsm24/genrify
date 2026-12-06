"""Comprobaciones de la elección de dispositivo.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import pytest
import torch

from genrify.environment import describe, in_colab, select_device


def test_cpu_is_always_available() -> None:
    """La CPU se puede pedir siempre."""
    assert select_device("cpu") == torch.device("cpu")


def test_auto_returns_a_known_device() -> None:
    """auto elige uno de los tres dispositivos admitidos."""
    assert select_device("auto").type in {"cuda", "mps", "cpu"}


def test_invalid_preference_fails() -> None:
    """Un nombre de dispositivo desconocido da ValueError."""
    with pytest.raises(ValueError):
        select_device("tpu")


def test_describe_outside_colab() -> None:
    """Fuera de Colab el resumen indica el sistema operativo."""
    assert not in_colab()
    info = describe(torch.device("cpu"))
    assert info["device"] == "cpu"
    assert info["platform"] != "colab"
