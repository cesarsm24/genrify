"""Descarga reproducible de GTZAN desde la copia de Hugging Face.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

El enlace original de GTZAN (Universidad de Victoria) ya no funciona. Se usa la copia del
repositorio marsyas/gtzan de Hugging Face, fijada a una revisión concreta y comprobada con su
SHA-256, para que cualquiera obtenga exactamente los mismos archivos.
Uso: uv run poe download-data
"""

import hashlib
import logging
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

from genrify import paths
from genrify.data.gtzan import CLIPS_PER_GENRE, GENRES

logger = logging.getLogger(__name__)

# Revisión del repositorio de Hugging Face y huella del archivo, tomadas de su API.
HF_REVISION = "d2146561ecc7df707d9e6b8318885fe6a39668a2"
ARCHIVE_URL = (
    f"https://huggingface.co/datasets/marsyas/gtzan/resolve/{HF_REVISION}/data/genres.tar.gz"
)
ARCHIVE_SHA256 = "b28cc067ff6199bd826f5d1a6931458586d64acae7f44b2e882b7a97af057531"
ARCHIVE_SIZE = 1_226_192_050

CHUNK_BYTES = 1 << 20


@dataclass
class VerificationReport:
    """Resultado de comprobar la carpeta de GTZAN."""

    counts: dict[str, int] = field(default_factory=dict)
    unreadable: list[str] = field(default_factory=list)
    sample_rates: set[int] = field(default_factory=set)

    @property
    def complete(self) -> bool:
        """Indica si cada género tiene todos sus fragmentos."""
        return all(self.counts.get(g, 0) == CLIPS_PER_GENRE for g in GENRES)


def sha256_of(path: Path) -> str:
    """Calcula el SHA-256 de un archivo leyéndolo por bloques."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    """Descarga un archivo con barra de progreso, primero a un .part y luego lo renombra.

    Args:
        url: Dirección del archivo.
        destination: Ruta final del archivo descargado.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=destination.name) as bar:
            while block := response.read(CHUNK_BYTES):
                out.write(block)
                bar.update(len(block))
    partial.replace(destination)


def check_archive(path: Path, sha256: str = ARCHIVE_SHA256) -> None:
    """Comprueba que el archivo descargado tiene la huella esperada.

    Raises:
        ValueError: Si la huella no coincide.
    """
    found = sha256_of(path)
    if found != sha256:
        raise ValueError(f"SHA-256 inesperado en {path.name}: {found}")


def extract(archive: Path, destination: Path) -> None:
    """Descomprime el archivo y borra los metadatos de macOS que trae dentro (._*).

    Args:
        archive: Archivo .tar.gz de GTZAN.
        destination: Carpeta donde queda la carpeta genres/.
    """
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        # El filtro «data» impide que el archivo escriba fuera de la carpeta de destino.
        tar.extractall(destination, filter="data")
    for leftover in destination.rglob("._*"):
        leftover.unlink()


def verify(folder: Path) -> VerificationReport:
    """Cuenta los fragmentos por género y comprueba que cada uno se puede leer.

    Args:
        folder: Carpeta con una subcarpeta por género.

    Returns:
        Recuento por género, archivos ilegibles y frecuencias de muestreo encontradas.
    """
    report = VerificationReport()
    for genre in GENRES:
        files = sorted((folder / genre).glob("*.wav"))
        report.counts[genre] = len(files)
        for path in files:
            try:
                report.sample_rates.add(sf.info(path).samplerate)
            except (RuntimeError, sf.LibsndfileError):
                report.unreadable.append(path.name)
    return report


def prepare_gtzan(keep_archive: bool = False) -> VerificationReport:
    """Descarga, comprueba y descomprime GTZAN si no está ya en su sitio.

    Args:
        keep_archive: Conserva el .tar.gz después de descomprimirlo.

    Returns:
        Informe de la verificación final.
    """
    target = paths.gtzan_dir()
    if target.exists() and verify(target).complete:
        logger.info("GTZAN ya está en %s", target)
    else:
        archive = paths.data_dir() / "descargas" / "genres.tar.gz"
        if not archive.exists():
            logger.info("Descargando GTZAN (%.2f GB) desde Hugging Face", ARCHIVE_SIZE / 1e9)
            download(ARCHIVE_URL, archive)
        logger.info("Comprobando el SHA-256")
        check_archive(archive)
        logger.info("Descomprimiendo en %s", target.parent)
        extract(archive, target.parent)
        if not keep_archive:
            shutil.rmtree(archive.parent)
    report = verify(target)
    logger.info("Fragmentos por género: %s", report.counts)
    logger.info("Frecuencias de muestreo: %s", sorted(report.sample_rates))
    if report.unreadable:
        logger.warning("Archivos que no se pueden leer: %s", report.unreadable)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prepare_gtzan()
