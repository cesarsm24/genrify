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

Por defecto el máximo de cada fragmento queda en 0 dB y se recorta a top_db por debajo. CNN14
(E3) se preentrenó con una escala absoluta, sin recorte y con relleno por reflexión en los
bordes, así que su configuración añade las claves opcionales reference y pad_mode para
reproducir el espectrograma de su código original.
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
        Matriz float32 de forma (n_mels, columnas). Sin reference, el máximo del fragmento
        queda en 0 dB. Con reference, 0 dB corresponde a esa potencia fija. Con top_db, el
        mínimo queda top_db por debajo del máximo.
    """
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_fft=spec["n_fft"],
        hop_length=spec["hop_length"],
        n_mels=spec["n_mels"],
        fmin=spec["f_min"],
        fmax=spec["f_max"],
        pad_mode=spec.get("pad_mode", "constant"),
    )
    reference = spec.get("reference", np.max)
    return librosa.power_to_db(mel, ref=reference, top_db=spec["top_db"]).astype(np.float32)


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
