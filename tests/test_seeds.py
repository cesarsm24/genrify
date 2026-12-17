"""Comprobaciones de las semillas.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import random

import numpy as np
import torch

from genrify.seeds import make_generator, set_seed


def _draw() -> tuple[float, float, float]:
    """Saca un número de cada fuente de azar."""
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_same_seed_gives_same_numbers() -> None:
    """Con la misma semilla salen los mismos números en Python, NumPy y PyTorch."""
    set_seed(42)
    first = _draw()
    set_seed(42)
    assert _draw() == first


def test_generator_fixes_shuffle_order() -> None:
    """Dos generadores con la misma semilla barajan igual."""
    first = torch.randperm(10, generator=make_generator(7))
    second = torch.randperm(10, generator=make_generator(7))
    assert torch.equal(first, second)
