"""Data augmentation de E5 con recortes aleatorios, SpecAugment y mixup.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Las tres técnicas solo se aplican en entrenamiento. Validación y test ven siempre los mismos
trozos, sin cambios, para que las métricas sigan siendo comparables entre experimentos.

- Recorte aleatorio. Cada vez que se pide un trozo, empieza en una columna al azar del
  fragmento en lugar de en su posición fija. La red ve en cada época trozos algo distintos.
- SpecAugment (Park et al., 2019). Tapa franjas de tiempo y de bandas mel del trozo. Obliga a
  la red a reconocer el género aunque falte parte del sonido.
- Mixup (Zhang et al., 2018). Mezcla cada lote con una permutación de sí mismo, y la pérdida
  mezcla las dos etiquetas en la misma proporción.

Los parámetros de cada técnica están en la sección augmentation de la configuración. Todo el
azar sale de PyTorch, que en cada proceso del DataLoader y en el bucle de entrenamiento queda
fijado por la semilla de la ejecución.
"""

from typing import Any

import torch
from torch import Tensor


def augmentation_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Lee la sección augmentation de la configuración, con todo desactivado por defecto.

    Las configuraciones sin la sección (E1 a E4) entrenan sin data augmentation, y sus pesos
    entrenados no cuentan como desfasados.

    Args:
        config: Configuración completa.

    Returns:
        random_crop (bool), spec_augment (dict con time_masks, time_width, freq_masks y
        freq_width, o None) y mixup_alpha (float o None).
    """
    section = config.get("augmentation") or {}
    return {
        "random_crop": bool(section.get("random_crop", False)),
        "spec_augment": section.get("spec_augment"),
        "mixup_alpha": section.get("mixup_alpha"),
    }


def random_start(n_frames: int, size: int) -> int:
    """Columna inicial al azar de un trozo completo dentro del espectrograma.

    Args:
        n_frames: Columnas del espectrograma del fragmento.
        size: Columnas del trozo.

    Returns:
        Columna entre 0 y n_frames - size, ambas incluidas.
    """
    return int(torch.randint(0, n_frames - size + 1, (1,)).item())


def spec_augment(
    chunk: Tensor, time_masks: int, time_width: int, freq_masks: int, freq_width: int
) -> Tensor:
    """Tapa franjas de tiempo y de frecuencia con el valor medio del trozo.

    En el original las franjas se ponen a cero después de normalizar cada banda, que equivale
    a su valor medio. Aquí se aplica antes de la red, sobre dB absolutos en CNN14, así que se
    rellena con la media del trozo para no meter un valor que el audio nunca tiene.

    Args:
        chunk: Trozo de forma (1, bandas mel, columnas). No se modifica.
        time_masks: Número de franjas de tiempo.
        time_width: Anchura máxima de cada franja de tiempo, en columnas.
        freq_masks: Número de franjas de frecuencia.
        freq_width: Anchura máxima de cada franja de frecuencia, en bandas mel.

    Returns:
        Copia del trozo con las franjas tapadas. Como en el original, cada franja tiene una
        anchura al azar entre 0 y la máxima menos uno, así que alguna puede no tapar nada.
    """
    out = chunk.clone()
    fill = chunk.mean()
    bands, frames = chunk.shape[-2:]
    masks = ((-1, time_masks, time_width, frames), (-2, freq_masks, freq_width, bands))
    for axis, count, width, length in masks:
        for _ in range(count):
            span = min(int(torch.randint(0, width, (1,)).item()), length)
            begin = int(torch.randint(0, length - span + 1, (1,)).item())
            out.narrow(axis, begin, span).fill_(fill)
    return out


def mixup(x: Tensor, y: Tensor, alpha: float) -> tuple[Tensor, Tensor, Tensor, float]:
    """Mezcla un lote con una permutación de sí mismo.

    Args:
        x: Lote de entradas.
        y: Etiquetas del lote.
        alpha: Parámetro de la distribución Beta de la que sale la proporción.

    Returns:
        Entradas mezcladas, etiquetas originales, etiquetas de la permutación y proporción
        lam de las originales. La pérdida es lam por la de y más (1 - lam) por la de y_mixed.
    """
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    order = torch.randperm(len(x)).to(x.device)
    return lam * x + (1 - lam) * x[order], y, y[order], lam
