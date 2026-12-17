"""Detección del entorno de ejecución y elección del dispositivo.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

En Colab, la primera celda del notebook instala el paquete y después llama a setup(), que
monta Drive, apunta GENRIFY_STORAGE a la carpeta genrify y deja las descargas temporales en el
disco local. Cuando la caché de espectrogramas ya está en Drive, use_local_cache() la copia al
disco local para entrenar desde allí, y flush_drive() termina de subir a Drive lo pendiente al
final del notebook. En local ninguna de las tres hace nada. El resto del código solo usa
select_device(), check_training_device() y paths.
"""

import importlib.util
import logging
import os
import platform
import shutil

import torch

from genrify import paths

logger = logging.getLogger(__name__)

DRIVE_STORAGE = "/content/drive/MyDrive/genrify"
# Disco local de la máquina de Colab, más rápido que Drive para el comprimido temporal y para
# leer los espectrogramas durante el entrenamiento.
LOCAL_DOWNLOADS = "/content/descargas"
LOCAL_CACHE = "/content/cache"


def in_colab() -> bool:
    """Indica si el código se ejecuta en Google Colab."""
    # find_spec falla si ni siquiera existe el paquete google, por eso se captura el error.
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


def setup(storage: str = DRIVE_STORAGE) -> None:
    """Prepara Colab. Monta Drive y guarda allí datos, modelos, resultados y figuras.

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


def use_local_cache(local: str = LOCAL_CACHE, folders: list[str] | None = None) -> None:
    """En Colab, copia la caché de espectrogramas de Drive al disco local y la usa desde allí.

    Cada época lee miles de trozos pequeños. Leídos desde Drive, el entrenamiento va más lento
    y puede quedarse parado. La copia de Drive se conserva entre sesiones y la local se borra
    al cerrar la sesión. Se llama después de prepare_spectrograms, cuando la caché ya está
    completa en Drive.

    Args:
        local: Carpeta del disco local de la máquina donde se copia la caché.
        folders: Subcarpetas de la caché que se copian, una por configuración de espectrograma
            (el nombre de dataset.cache_dir). Si es None se copia la caché entera. Copiar solo
            las que usa el notebook ahorra varios minutos al empezar cada sesión.
    """
    if not in_colab():
        logger.info("Ejecución local, la caché se lee de su carpeta")
        return
    source = paths.data_dir() / "cache"
    for folder in folders if folders is not None else [""]:
        shutil.copytree(source / folder, os.path.join(local, folder), dirs_exist_ok=True)
    os.environ["GENRIFY_CACHE"] = local
    logger.info("Caché de espectrogramas copiada de %s a %s", source, local)


def check_training_device(device: torch.device) -> None:
    """Impide entrenar en la CPU de Colab, donde una semilla de CNN14 tardaría horas.

    Colab da una máquina sin GPU cuando se agota el cupo o no se elige el tipo de entorno. El
    entrenamiento empezaría igual y avanzaría muy despacio sin dar ningún aviso. Fuera de Colab
    no se comprueba nada, porque en local la CPU o MPS son una elección.

    Args:
        device: Dispositivo elegido para entrenar.

    Raises:
        RuntimeError: Si el código se ejecuta en Colab y el dispositivo es la CPU.
    """
    if in_colab() and device.type == "cpu":
        raise RuntimeError(
            "Colab no tiene GPU en esta sesión. Hace falta elegir una GPU en Entorno de ejecución, "
            "Cambiar tipo de entorno de ejecución, o esperar a que se renueve el cupo."
        )


def flush_drive() -> None:
    """En Colab, termina de escribir en Drive lo pendiente y lo desmonta.

    Drive sube los archivos a la nube poco a poco. Si la sesión se cierra justo después de
    entrenar, los pesos o la última fila de resumen.csv pueden no llegar. Se llama en la última
    celda del notebook. Después hay que volver a ejecutar la celda de Colab para usar Drive.
    """
    if not in_colab():
        logger.info("Ejecución local, no hay nada que sincronizar")
        return
    from google.colab import drive

    drive.flush_and_unmount()
    logger.info("Drive sincronizado y desmontado. Ya se puede cerrar la sesión")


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
