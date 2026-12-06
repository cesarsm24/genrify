"""Pruebas de la descarga y verificación de GTZAN con un archivo sintético pequeño.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from genrify import figures
from genrify.data import download
from genrify.data.gtzan import GENRES

SAMPLE_RATE = 22050


def _make_archive(tmp_path: Path) -> Path:
    """Crea un genres.tar.gz con dos audios válidos, uno dañado y un metadato de macOS."""
    source = tmp_path / "fuente" / "genres"
    for genre in ("blues", "rock"):
        (source / genre).mkdir(parents=True)
        sf.write(source / genre / f"{genre}.00000.wav", np.zeros(SAMPLE_RATE), SAMPLE_RATE)
    (source / "rock" / "rock.00001.wav").write_bytes(b"no es audio")
    (source / "blues" / "._blues.00000.wav").write_bytes(b"metadatos")
    archive = tmp_path / "genres.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="genres")
    return archive


def test_genres_match_figure_colors() -> None:
    """Los géneros de GTZAN siguen el mismo orden que los colores de las figuras."""
    assert list(figures.GENRE_COLORS) == GENRES


def test_download_from_local_url(tmp_path: Path) -> None:
    """download copia el archivo completo y no deja el .part."""
    archive = _make_archive(tmp_path)
    destination = tmp_path / "descargas" / "genres.tar.gz"
    download.download(archive.as_uri(), destination)
    assert destination.read_bytes() == archive.read_bytes()
    assert not destination.with_suffix(".gz.part").exists()


def test_check_archive_rejects_wrong_hash(tmp_path: Path) -> None:
    """check_archive acepta la huella correcta y rechaza cualquier otra."""
    archive = _make_archive(tmp_path)
    download.check_archive(archive, download.sha256_of(archive))
    with pytest.raises(ValueError):
        download.check_archive(archive, "0" * 64)


def test_extract_and_verify(tmp_path: Path) -> None:
    """extract quita los metadatos de macOS y verify cuenta e identifica los dañados."""
    archive = _make_archive(tmp_path)
    destination = tmp_path / "gtzan"
    download.extract(archive, destination)
    assert not list(destination.rglob("._*"))
    report = download.verify(destination / "genres")
    assert report.counts["blues"] == 1
    assert report.counts["rock"] == 2
    assert report.unreadable == ["rock.00001.wav"]
    assert report.sample_rates == {SAMPLE_RATE}
    assert not report.complete
