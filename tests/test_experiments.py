"""Pruebas del catálogo de experimentos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from genrify import paths
from genrify.experiments import BASELINES, E4_BASE, E4_FACTORS, E5_FINE_TUNED, E5_FROZEN


def test_every_config_exists() -> None:
    """Cada configuración del catálogo tiene su YAML en configs/."""
    configs = [c for c, _, _ in BASELINES] + [E4_BASE, E5_FINE_TUNED]
    configs += [c for group in (*E4_FACTORS.values(), *E5_FROZEN.values()) for c in group.values()]
    assert all((paths.ROOT / config).is_file() for config in configs)


def test_factors_start_from_base() -> None:
    """Cada factor de E4 y la red congelada de E5 incluyen la configuración de partida."""
    for group in (*E4_FACTORS.values(), *E5_FROZEN.values()):
        assert E4_BASE in group.values()
