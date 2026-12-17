"""Pruebas de Grad-CAM y SHAP con redes pequeñas y espectrogramas aleatorios.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import numpy as np
import pytest
import torch
from torch import nn

from genrify import explainability
from genrify.models.cnn14 import CNN14
from genrify.models.simple_cnn import SimpleCNN


@pytest.fixture
def model() -> nn.Module:
    torch.manual_seed(0)
    return SimpleCNN(3, channels=(4, 8)).eval()


def test_find_layer_returns_named_module(model: nn.Module) -> None:
    assert explainability.find_layer(model, "features.1") is model.features[1]


def test_find_layer_rejects_unknown_name(model: nn.Module) -> None:
    with pytest.raises(ValueError, match="no_existe"):
        explainability.find_layer(model, "no_existe")


def test_grad_cam_matches_input_size_and_range(model: nn.Module) -> None:
    inputs = torch.randn(2, 1, 16, 24)
    maps = explainability.grad_cam(model, inputs, "features.1", [0, 2])
    assert maps.shape == (2, 16, 24)
    assert maps.min() >= 0
    assert np.allclose(maps.max(axis=(1, 2)), 1)


def test_grad_cam_leaves_no_hook_or_gradient(model: nn.Module) -> None:
    inputs = torch.randn(1, 1, 16, 24)
    explainability.grad_cam(model, inputs, "features.1", [1])
    assert not model.features[1]._forward_hooks
    assert inputs.grad is None


def test_grad_cam_depends_on_target(model: nn.Module) -> None:
    inputs = torch.randn(1, 1, 16, 24)
    first = explainability.grad_cam(model, inputs, "features.1", [0])
    second = explainability.grad_cam(model, inputs, "features.1", [1])
    assert not np.allclose(first, second)


def test_grad_cam_turns_time_major_maps_back() -> None:
    torch.manual_seed(0)
    model = CNN14(3, freeze=True, pretrained=False).eval()
    maps = explainability.grad_cam(model, torch.randn(1, 1, 64, 40), "conv_block2", [0])
    assert maps.shape == (1, 64, 40)


def test_normalize_keeps_zero_maps() -> None:
    maps = np.stack([np.zeros((2, 2)), np.full((2, 2), 4.0)])
    assert np.array_equal(
        explainability.normalize(maps), np.stack([np.zeros((2, 2)), np.ones((2, 2))])
    )


def test_shap_values_shape_and_repeatable(model: nn.Module) -> None:
    inputs, background = torch.randn(2, 1, 16, 24), torch.randn(4, 1, 16, 24)
    options = {"samples": 10, "batch_size": 5, "seed": 0}
    first = explainability.shap_values(model, inputs, background, 2, **options)
    second = explainability.shap_values(model, inputs, background, 2, **options)
    assert first.shape == (2, 16, 24)
    assert np.allclose(first, second)


def test_shap_values_add_up_to_score_difference(model: nn.Module) -> None:
    """Los valores de un espectrograma suman su puntuación menos la media de la referencia."""
    inputs, background = torch.randn(1, 1, 16, 24), torch.randn(8, 1, 16, 24)
    values = explainability.shap_values(model, inputs, background, 1, 400, 50, 0)
    with torch.no_grad():
        expected = model(inputs)[0, 1] - model(background)[:, 1].mean()
    assert values.sum() == pytest.approx(expected.item(), abs=0.25 * abs(expected.item()) + 0.05)


def test_band_importance_averages_each_range() -> None:
    values = np.zeros((1, 4, 3))
    values[0, :2] = 1.0
    values[0, 2:] = -3.0
    centers = np.array([100.0, 200.0, 2000.0, 3000.0])
    result = explainability.band_importance(values, centers, [0, 1000, 8000])
    assert np.allclose(result, [[1.0, 3.0]])
