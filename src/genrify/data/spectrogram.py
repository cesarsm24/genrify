"""Espectrograma mel en decibelios y corte en trozos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

El espectrograma se calcula una vez por fragmento completo y se corta después en trozos de
columnas. Así todos los trozos de un fragmento comparten la misma referencia de 0 dB y el
cálculo se puede guardar en caché.
"""

from typing import Any

import librosa
import numpy as np


def log_mel(signal: np.ndarray, sample_rate: int, spec: dict[str, Any]) -> np.ndarray:
    """Calcula el espectrograma mel en decibelios.

    Args:
        signal: Señal mono.
        sample_rate: Frecuencia de muestreo de la señal en Hz.
        spec: Sección spectrogram de la configuración.

    Returns:
        Matriz float32 de forma (n_mels, columnas). El máximo del fragmento queda en 0 dB y el
        mínimo en -top_db.
    """
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_fft=spec["n_fft"],
        hop_length=spec["hop_length"],
        n_mels=spec["n_mels"],
        fmin=spec["f_min"],
        fmax=spec["f_max"],
    )
    return librosa.power_to_db(mel, ref=np.max, top_db=spec["top_db"]).astype(np.float32)


def chunk_frames(chunk_seconds: float, sample_rate: int, hop_length: int) -> int:
    """Convierte la duración de un trozo en número de columnas del espectrograma."""
    return round(chunk_seconds * sample_rate / hop_length)


def chunk_starts(n_frames: int, size: int, overlap: float) -> list[int]:
    """Calcula dónde empieza cada trozo completo.

    Los fragmentos de GTZAN no duran todos lo mismo (de 29,9 a 30,6 s), así que el número de
    trozos sale de la longitud real. Lo que sobra al final, menos de un trozo, se descarta.

    Args:
        n_frames: Columnas del espectrograma.
        size: Columnas de cada trozo.
        overlap: Solape entre trozos, como fracción de size.

    Returns:
        Columna inicial de cada trozo. Vacía si el espectrograma es más corto que un trozo.
    """
    hop = max(1, round(size * (1 - overlap)))
    return list(range(0, n_frames - size + 1, hop))


def split_chunks(spectrogram: np.ndarray, size: int, overlap: float) -> np.ndarray:
    """Corta un espectrograma en trozos de size columnas.

    Returns:
        Matriz de forma (trozos, n_mels, size).
    """
    starts = chunk_starts(spectrogram.shape[1], size, overlap)
    if not starts:
        return np.empty((0, spectrogram.shape[0], size), dtype=spectrogram.dtype)
    return np.stack([spectrogram[:, s : s + size] for s in starts])
