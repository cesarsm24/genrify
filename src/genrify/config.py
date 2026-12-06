"""Carga de las configuraciones YAML de configs/, con herencia de base.yaml.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Un experimento escribe base: base.yaml y solo las claves que cambia. Los diccionarios se
combinan clave a clave, de modo que cambiar audio.chunk_seconds conserva el resto de audio.
"""

from pathlib import Path
from typing import Any

import yaml

from genrify import paths


def merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Combina dos configuraciones. Los valores de override ganan y los diccionarios se mezclan.

    Args:
        base: Configuración de partida.
        override: Claves que cambian.

    Returns:
        Configuración nueva, sin modificar las de entrada.
    """
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    """Lee un YAML y aplica su herencia.

    Args:
        path: Ruta al YAML. Si no existe tal cual, se busca desde la raíz del repositorio y
            dentro de configs/, así funciona igual desde un notebook que desde la terminal.

    Returns:
        Configuración completa. La clave name guarda el nombre del archivo sin extensión, que se
        usa para nombrar resultados y pesos.

    Raises:
        FileNotFoundError: Si el archivo no existe.
        ValueError: Si la herencia forma un ciclo.
    """
    return _load(_resolve(Path(path)), seen=())


def _resolve(path: Path) -> Path:
    """Busca el archivo tal cual, desde la raíz del repositorio o dentro de configs/."""
    for candidate in (path, paths.ROOT / path, paths.CONFIGS_DIR / path):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"No existe la configuración {path}")


def _load(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    """Carga un archivo y, antes, el que hereda."""
    if path in seen:
        raise ValueError(f"Herencia circular en {path.name}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    parent = data.pop("base", None)
    if parent is not None:
        data = merge(_load((path.parent / parent).resolve(), (*seen, path)), data)
    data["name"] = path.stem
    return data
