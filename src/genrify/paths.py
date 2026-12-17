"""Rutas del proyecto a datos, modelos y resultados.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Por defecto, datos/, modelos/, resultados/ y figuras/ están dentro del repositorio. La
variable de entorno GENRIFY_STORAGE apunta a otra carpeta que las contiene, por ejemplo la
carpeta genrify de Google Drive en Colab, donde el clon del repositorio se borra al cerrar la
sesión. GENRIFY_DOWNLOADS separa la carpeta de descargas temporales, que en Colab va al disco
local porque escribir el comprimido de GTZAN en Drive es lento. GENRIFY_CACHE separa la caché
de espectrogramas, que en Colab se copia al disco local porque leer miles de trozos pequeños
desde Drive durante el entrenamiento es lento y puede bloquearse. Las rutas son funciones y no
constantes para que respeten estas variables aunque se fijen después de importar el módulo.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT / "configs"
SPLITS_DIR = CONFIGS_DIR / "particiones"


def storage_dir() -> Path:
    """Devuelve la carpeta que contiene datos/, modelos/, resultados/ y figuras/."""
    return Path(os.environ.get("GENRIFY_STORAGE", ROOT))


def data_dir() -> Path:
    """Devuelve la carpeta de datos, fuera de git."""
    return storage_dir() / "datos"


def models_dir() -> Path:
    """Devuelve la carpeta de pesos entrenados, fuera de git."""
    return storage_dir() / "modelos"


def pretrained_dir() -> Path:
    """Devuelve la carpeta de pesos preentrenados descargados de su fuente, fuera de git."""
    return models_dir() / "preentrenados"


def results_dir() -> Path:
    """Devuelve la carpeta de métricas en CSV, versionada en git."""
    return storage_dir() / "resultados"


def figures_dir() -> Path:
    """Devuelve la carpeta de figuras para la memoria y las diapositivas, versionada en git."""
    return storage_dir() / "figuras"


def downloads_dir() -> Path:
    """Devuelve la carpeta de descargas temporales, que se vacía al terminar cada descarga."""
    return Path(os.environ.get("GENRIFY_DOWNLOADS", data_dir() / "descargas"))


def cache_root() -> Path:
    """Devuelve la carpeta con la caché de espectrogramas, una subcarpeta por configuración."""
    return Path(os.environ.get("GENRIFY_CACHE", data_dir() / "cache"))


def gtzan_dir() -> Path:
    """Devuelve la carpeta con los audios de GTZAN, una subcarpeta por género."""
    return data_dir() / "gtzan" / "genres"
