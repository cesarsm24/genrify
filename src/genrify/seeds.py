"""Semillas de Python, NumPy y PyTorch para que los entrenamientos se puedan repetir.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

En GPU algunas operaciones no tienen versión determinista. Se pide a PyTorch que use las
deterministas cuando existan y que avise, sin detenerse, cuando no.
"""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fija la semilla de todas las fuentes de azar.

    Args:
        seed: Semilla de la ejecución, una de las de la clave seeds de la configuración.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Necesario para que cuBLAS sea determinista en CUDA.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """Da a cada proceso del DataLoader una semilla derivada de la principal.

    Se pasa como worker_init_fn para que cada proceso tenga su propio estado de NumPy y random,
    distinto del de los demás y fijado por la semilla de la ejecución.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Crea el generador que fija el orden de los lotes del DataLoader."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
