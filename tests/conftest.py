"""Datos sintéticos compartidos por los tests, una GTZAN diminuta de ruido.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from genrify import paths

SR = 22050
CONFIG = {
    "seeds": [42],
    "audio": {"sample_rate": SR, "chunk_seconds": 1.0, "chunk_overlap": 0.5},
    "spectrogram": {
        "n_fft": 1024,
        "hop_length": 512,
        "n_mels": 32,
        "f_min": 0,
        "f_max": 11025,
        "top_db": 80,
    },
    "loader": {"batch_size": 4, "num_workers": 0},
    "training": {
        "epochs": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "label_smoothing": 0.1,
        "patience": None,
    },
    "device": "cpu",
}
SPLIT = {
    "train": ["blues/blues.00000.wav", "rock/rock.00000.wav"],
    "valid": ["blues/blues.00001.wav"],
    "test": ["rock/rock.00001.wav"],
}


@pytest.fixture
def fake_gtzan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Crea una GTZAN diminuta de 3 s por fragmento y la división mini que la usa."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
    monkeypatch.delenv("GENRIFY_CACHE", raising=False)
    monkeypatch.setattr(paths, "SPLITS_DIR", tmp_path / "particiones")
    rng = np.random.default_rng(0)
    for clips in SPLIT.values():
        for clip in clips:
            target = paths.gtzan_dir() / clip
            target.parent.mkdir(parents=True, exist_ok=True)
            sf.write(target, rng.uniform(-0.5, 0.5, 3 * SR).astype(np.float32), SR)
    folder = tmp_path / "particiones" / "mini"
    folder.mkdir(parents=True)
    for partition, clips in SPLIT.items():
        (folder / f"{partition}.txt").write_text("\n".join(clips) + "\n")
    return tmp_path
