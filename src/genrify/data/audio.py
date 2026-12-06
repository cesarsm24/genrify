"""Carga de audio en mono y a la frecuencia de muestreo de cada modelo.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from pathlib import Path

import librosa
import numpy as np


def load_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    """Carga un archivo de audio en mono y lo remuestrea si hace falta.

    Args:
        path: Ruta al archivo (WAV, MP3, FLAC u otro formato que lea librosa).
        sample_rate: Frecuencia de muestreo de salida en Hz.

    Returns:
        Señal en float32 con valores entre -1 y 1.
    """
    signal, _ = librosa.load(path, sr=sample_rate, mono=True)
    return signal.astype(np.float32)
