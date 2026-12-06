"""Rutas del proyecto a datos, modelos y resultados.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Por defecto, datos/ y modelos/ están dentro del repositorio. La variable de entorno
GENRIFY_STORAGE apunta a otra carpeta que contiene las dos, por ejemplo la carpeta genrify de
Google Drive en Colab, sin tocar el resto del código.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT / "configs"
SPLITS_DIR = CONFIGS_DIR / "particiones"
RESULTS_DIR = ROOT / "resultados"
FIGURES_DIR = ROOT / "figuras"


def storage_dir() -> Path:
    """Devuelve la carpeta que contiene datos/ y modelos/."""
    return Path(os.environ.get("GENRIFY_STORAGE", ROOT))


def data_dir() -> Path:
    """Devuelve la carpeta de datos, fuera de git."""
    return storage_dir() / "datos"


def models_dir() -> Path:
    """Devuelve la carpeta de pesos entrenados, fuera de git."""
    return storage_dir() / "modelos"


def gtzan_dir() -> Path:
    """Devuelve la carpeta con los audios de GTZAN, una subcarpeta por género."""
    return data_dir() / "gtzan" / "genres"
