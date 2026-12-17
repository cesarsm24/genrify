"""Comprobaciones de la carga de audio y del espectrograma.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from pathlib import Path

import numpy as np
import soundfile as sf

from genrify.config import load_config
from genrify.data.audio import load_audio
from genrify.data.spectrogram import chunk_frames, chunk_starts, log_mel

SR = 22050


def _tone(seconds: float, sample_rate: int = SR) -> np.ndarray:
    """Tono de 440 Hz."""
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_load_audio_resamples_to_requested_rate(tmp_path: Path) -> None:
    """Un archivo a 22.050 Hz cargado a 32.000 Hz conserva la duración."""
    path = tmp_path / "tono.wav"
    sf.write(path, _tone(2.0), SR)
    signal = load_audio(path, 32000)
    assert signal.dtype == np.float32
    assert abs(len(signal) - 64000) <= 1


def test_log_mel_shape_and_range() -> None:
    """30 s con los parámetros de base.yaml dan 128 bandas, 1.292 columnas y valores en [-80, 0]."""
    spec = load_config("base.yaml")["spectrogram"]
    mel = log_mel(_tone(30.0), SR, spec)
    assert mel.shape == (128, 1292)
    assert mel.max() == 0.0
    assert mel.min() >= -spec["top_db"]


def test_log_mel_with_cnn14_settings() -> None:
    """Con la configuración de E3 hay 64 bandas, 100 columnas por segundo y escala absoluta."""
    config = load_config("e3_cnn14_frozen.yaml")
    sample_rate, spec = config["audio"]["sample_rate"], config["spectrogram"]
    mel = log_mel(_tone(30.0, sample_rate), sample_rate, spec)
    assert mel.shape == (64, 3001)
    # 0 dB es una potencia de 1, así que el máximo no se lleva a 0 y no hay recorte.
    assert mel.max() != 0.0
    assert mel.max() - mel.min() > 80
    assert chunk_frames(3.0, sample_rate, spec["hop_length"]) == 300


def test_chunks_of_gtzan_clip() -> None:
    """Un fragmento de 30 s da 19 trozos de 3 s con la mitad de solape."""
    size = chunk_frames(3.0, SR, 512)
    assert size == 129
    starts = chunk_starts(1292, size, 0.5)
    assert len(starts) == 19
    assert starts[-1] + size <= 1292


def test_chunk_count_follows_real_length() -> None:
    """Un fragmento algo más largo da un trozo más y uno más corto que un trozo, ninguno."""
    assert len(chunk_starts(1292 + 64, 129, 0.5)) == 20
    assert chunk_starts(100, 129, 0.5) == []
