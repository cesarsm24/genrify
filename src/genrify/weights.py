"""Archivos de pesos entrenados, su versión reducida para publicar y su descarga.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Una red congelada solo cambia las capas que se entrenan. El resto son los pesos preentrenados
tal cual, que ya se descargan de su fuente oficial con su huella comprobada. La versión
reducida guarda solo los tensores que difieren de esos pesos, así que el archivo de CNN14
congelada pasa de unos 300 MB a unos 100 KB y no redistribuye pesos de terceros. Al cargarla
se completa con los preentrenados y queda idéntica al archivo original.

Las versiones reducidas se publican en una release de GitHub. Sus direcciones y huellas están
en configs/models.yaml y se descargan con uv run poe download-models.
"""

import inspect
import logging
from pathlib import Path
from typing import Any

import torch
import yaml

from genrify import paths
from genrify.data.download import download, sha256_of
from genrify.data.gtzan import GENRES
from genrify.models import MODELS, create_model

logger = logging.getLogger(__name__)

# Clave que marca un archivo reducido. Sus pesos se completan con los preentrenados al cargarlo.
PARTIAL = "partial"


def pretrained_state(config: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Pesos de la red recién creada con los preentrenados de su fuente, sin entrenar.

    Raises:
        ValueError: Si el modelo de la configuración no parte de pesos preentrenados.
    """
    if "pretrained" not in inspect.signature(MODELS[config["model"]]).parameters:
        raise ValueError(f"El modelo {config['model']} no parte de pesos preentrenados")
    params = {**config.get("model_params", {}), "pretrained": True}
    model = create_model({**config, "model_params": params}, n_classes=len(GENRES))
    return model.state_dict()


def reduce(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Versión reducida de un archivo de pesos, con solo los tensores que se han entrenado.

    Args:
        checkpoint: Contenido del archivo guardado por cli.train.

    Returns:
        El mismo contenido con state_dict limitado a lo que difiere de los preentrenados.
    """
    reference = pretrained_state(checkpoint["config"])
    trained = {
        key: value
        for key, value in checkpoint["state_dict"].items()
        if key not in reference or not torch.equal(value, reference[key])
    }
    return {**checkpoint, "state_dict": trained, PARTIAL: True}


def complete(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Archivo de pesos completo, tanto si se guardó entero como reducido.

    Raises:
        ValueError: Si el archivo reducido tiene tensores que la red no conoce.
    """
    if not checkpoint.get(PARTIAL):
        return checkpoint
    state = pretrained_state(checkpoint["config"])
    unknown = set(checkpoint["state_dict"]) - set(state)
    if unknown:
        raise ValueError(f"Tensores que la red no tiene: {sorted(unknown)}")
    state.update(checkpoint["state_dict"])
    full = {key: value for key, value in checkpoint.items() if key != PARTIAL}
    return {**full, "state_dict": state}


def load(path: str | Path) -> dict[str, Any]:
    """Lee un archivo de pesos de modelos/ y lo devuelve completo."""
    return complete(torch.load(path, map_location="cpu", weights_only=True))


def export_reduced(name: str, target: Path) -> Path:
    """Guarda la versión reducida de unos pesos de modelos/ para publicarla.

    Comprueba antes de guardarla que, una vez completada, tiene exactamente los mismos
    tensores que el original.

    Args:
        name: Nombre de la ejecución (e5_frozen_all_s42).
        target: Carpeta donde se guarda, con el mismo nombre de archivo.

    Returns:
        Ruta del archivo reducido.

    Raises:
        ValueError: Si la versión completada no coincide con el original.
    """
    original = torch.load(paths.models_dir() / f"{name}.pt", map_location="cpu", weights_only=True)
    reduced = reduce(original)
    rebuilt = complete(reduced)["state_dict"]
    if rebuilt.keys() != original["state_dict"].keys() or not all(
        torch.equal(rebuilt[key], value) for key, value in original["state_dict"].items()
    ):
        raise ValueError(f"La versión reducida de {name} no reproduce los pesos originales")
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{name}.pt"
    torch.save(reduced, path)
    logger.info(
        "%s reducido a %d tensores de %d (%.0f KB), SHA-256 %s",
        name,
        len(reduced["state_dict"]),
        len(original["state_dict"]),
        path.stat().st_size / 1024,
        sha256_of(path),
    )
    return path


def download_models(listing: Path = paths.CONFIGS_DIR / "models.yaml") -> list[Path]:
    """Descarga los pesos publicados que falten en modelos/ y comprueba su SHA-256.

    Un archivo que ya está en modelos/ no se descarga ni se sustituye, porque puede ser el
    original completo de quien entrenó el modelo. También se descargan los pesos
    preentrenados que necesitan, para que después todo funcione sin conexión.

    Args:
        listing: YAML con la dirección de la release y la huella de cada archivo.

    Returns:
        Rutas de los archivos en modelos/.

    Raises:
        ValueError: Si un archivo descargado no tiene la huella publicada. Se borra para que
            la siguiente llamada lo descargue de nuevo.
    """
    settings = yaml.safe_load(listing.read_text(encoding="utf-8"))
    targets = []
    for filename, sha256 in settings["files"].items():
        target = paths.models_dir() / filename
        if target.exists():
            logger.info("%s ya está en %s", filename, target.parent)
        else:
            logger.info("Descargando %s", filename)
            download(f"{settings['release']}/{filename}", target)
            found = sha256_of(target)
            if found != sha256:
                target.unlink()
                raise ValueError(f"SHA-256 inesperado en {filename}: {found}")
        # Cargarlo descarga y comprueba los preentrenados si aún no están.
        load(target)
        targets.append(target)
    return targets


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_models()
