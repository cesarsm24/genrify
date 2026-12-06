"""Detección del entorno de ejecución y elección del dispositivo.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

En Colab, la primera celda del notebook instala el paquete y después llama a setup(), que
monta Drive, apunta GENRIFY_STORAGE a la carpeta genrify y deja las descargas temporales en el
disco local. En local no hace falta llamar a
setup(). El resto del código solo usa select_device() y paths.
"""

import importlib.util
import logging
import os
import platform

import torch

logger = logging.getLogger(__name__)

DRIVE_STORAGE = "/content/drive/MyDrive/genrify"
# Disco local de la máquina de Colab, más rápido que Drive para el comprimido temporal.
LOCAL_DOWNLOADS = "/content/descargas"


def in_colab() -> bool:
    """Indica si el código se ejecuta en Google Colab."""
    # find_spec falla si ni siquiera existe el paquete google, por eso se captura el error.
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


def setup(storage: str = DRIVE_STORAGE) -> None:
    """Prepara Colab: monta Drive y guarda allí datos, modelos, resultados y figuras.

    Las descargas temporales van al disco local de la máquina, que se borra al cerrar la
    sesión.

    Args:
        storage: Carpeta de Drive donde quedan datos/, modelos/, resultados/ y figuras/.
    """
    if not in_colab():
        logger.info("Ejecución local, no hay nada que preparar")
        return
    from google.colab import drive

    drive.mount("/content/drive")
    os.makedirs(storage, exist_ok=True)
    os.environ["GENRIFY_STORAGE"] = storage
    os.environ["GENRIFY_DOWNLOADS"] = LOCAL_DOWNLOADS
    logger.info("Datos, modelos, resultados y figuras en %s", storage)


def select_device(preference: str = "auto") -> torch.device:
    """Elige el dispositivo de cálculo.

    Args:
        preference: auto (CUDA, MPS o CPU, en ese orden), cuda, mps o cpu.

    Returns:
        Dispositivo de PyTorch.

    Raises:
        ValueError: Si la preferencia no es válida.
        RuntimeError: Si se pide un dispositivo que no está disponible.
    """
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if preference == "auto":
        preference = next(name for name, ok in available.items() if ok)
    elif preference not in available:
        raise ValueError(f"Dispositivo no válido: {preference}")
    elif not available[preference]:
        raise RuntimeError(f"El dispositivo {preference} no está disponible")
    return torch.device(preference)


def describe(device: torch.device) -> dict[str, str]:
    """Resume el entorno para guardarlo junto a los resultados.

    Args:
        device: Dispositivo elegido.

    Returns:
        Sistema, versiones de Python y PyTorch, dispositivo y nombre de la GPU si la hay.
    """
    info = {
        "platform": "colab" if in_colab() else platform.system().lower(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device.type,
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info
