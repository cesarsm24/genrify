"""Explicabilidad de la red con Grad-CAM y SHAP sobre el espectrograma de un trozo.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Grad-CAM (Selvaraju et al., 2017) pondera los mapas de activación de una capa convolucional con
la media del gradiente del género sobre cada mapa. Da un mapa de calor con la resolución de esa
capa, que se amplía al tamaño del espectrograma. SHAP (Lundberg y Lee, 2017) reparte la
puntuación del género entre los píxeles del espectrograma. Aquí se calcula con GradientExplainer
de la librería shap, que estima los valores de Shapley con gradientes esperados frente a un
conjunto de espectrogramas de referencia, y da un valor por píxel.

Los dos métodos explican la puntuación sin normalizar (logit) de un género, la misma que el
softmax convierte después en probabilidad.
"""

import numpy as np
import shap
import torch
from torch import Tensor, nn


def find_layer(model: nn.Module, name: str) -> nn.Module:
    """Capa de la red con ese nombre, como la escribe named_modules (conv_block4, features.3).

    Raises:
        ValueError: Si la red no tiene ninguna capa con ese nombre.
    """
    layers = dict(model.named_modules())
    if name not in layers:
        raise ValueError(f"La red no tiene la capa {name}")
    return layers[name]


def grad_cam(model: nn.Module, inputs: Tensor, layer: str, targets: list[int]) -> np.ndarray:
    """Mapa Grad-CAM de cada espectrograma para el género indicado.

    Args:
        model: Red en modo de evaluación.
        inputs: Espectrogramas normalizados de forma (lote, 1, bandas mel, columnas).
        layer: Nombre de la capa convolucional cuyos mapas de activación se ponderan.
        targets: Índice del género que se explica en cada espectrograma.

    Returns:
        Mapas de forma (lote, bandas mel, columnas), entre 0 y 1 en cada espectrograma.
    """
    captured: dict[str, Tensor] = {}

    def keep(_module: nn.Module, _inputs: tuple, output: Tensor) -> None:
        output.retain_grad()
        captured["activations"] = output

    handle = find_layer(model, layer).register_forward_hook(keep)
    try:
        # Con la red congelada ningún peso pide gradiente. Se pide para la entrada, de modo que
        # el gradiente llegue hasta los mapas de activación.
        inputs = inputs.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(inputs)
            chosen = logits[torch.arange(len(targets)), torch.as_tensor(targets)]
            chosen.sum().backward()
    finally:
        handle.remove()
        # En una red sin congelar, backward también deja gradientes en los pesos.
        model.zero_grad(set_to_none=True)
    activations = captured["activations"]
    weights = activations.grad.mean(dim=(2, 3), keepdim=True)
    cam = nn.functional.relu((weights * activations).sum(dim=1, keepdim=True)).detach()
    # CNN14 trabaja con el tiempo antes que la frecuencia, al revés que la entrada.
    if getattr(model, "time_major", False):
        cam = cam.transpose(2, 3)
    cam = nn.functional.interpolate(
        cam, size=inputs.shape[2:], mode="bilinear", align_corners=False
    )
    return normalize(cam[:, 0].cpu().numpy())


def normalize(maps: np.ndarray) -> np.ndarray:
    """Lleva cada mapa al rango de 0 a 1. Un mapa todo a cero se queda a cero."""
    peaks = maps.reshape(len(maps), -1).max(axis=1)
    return maps / np.where(peaks > 0, peaks, 1)[:, None, None]


class GenreScore(nn.Module):
    """La red reducida a la puntuación de un solo género, la única salida que explica SHAP."""

    def __init__(self, model: nn.Module, target: int) -> None:
        super().__init__()
        self.model = model
        self.target = target

    def forward(self, inputs: Tensor) -> Tensor:
        return self.model(inputs)[:, self.target : self.target + 1]


def shap_values(
    model: nn.Module,
    inputs: Tensor,
    background: Tensor,
    target: int,
    samples: int,
    batch_size: int,
    seed: int,
) -> np.ndarray:
    """Valores SHAP de cada píxel del espectrograma para un género.

    Args:
        model: Red en modo de evaluación.
        inputs: Espectrogramas normalizados de forma (lote, 1, bandas mel, columnas).
        background: Espectrogramas de referencia con la misma forma por elemento.
        target: Índice del género que se explica en todos los espectrogramas.
        samples: Muestras con las que GradientExplainer estima cada valor.
        batch_size: Muestras que pasan juntas por la red.
        seed: Semilla de las muestras, para que el resultado se pueda repetir.

    Returns:
        Valores de forma (lote, bandas mel, columnas). Los positivos empujan hacia el género y
        los negativos lo alejan.
    """
    # GradientExplainer calcula un gradiente por cada salida de la red. Con una sola salida
    # hace diez veces menos pasadas que con los diez géneros.
    explainer = shap.GradientExplainer(GenreScore(model, target), background, batch_size=batch_size)
    values = np.asarray(explainer.shap_values(inputs, nsamples=samples, rseed=seed))
    return values.reshape(inputs.shape[0], *inputs.shape[2:])


def band_importance(values: np.ndarray, centers: np.ndarray, bands: list[float]) -> np.ndarray:
    """Media del valor absoluto de SHAP en cada rango de frecuencias.

    Args:
        values: Valores SHAP de forma (lote, bandas mel, columnas).
        centers: Frecuencia central de cada banda mel, en Hz.
        bands: Límites de los rangos en Hz, de menor a mayor.

    Returns:
        Importancia de cada rango, de forma (lote, rangos).
    """
    which = np.digitize(centers, bands[1:-1])
    absolute = np.abs(values).mean(axis=2)
    return np.stack([absolute[:, which == k].mean(axis=1) for k in range(len(bands) - 1)], axis=1)
