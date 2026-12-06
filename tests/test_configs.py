"""Comprobaciones de la configuración común de los experimentos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Claves fijas de configs/base.yaml y el tipo que se espera en cada una.
EXPECTED_KEYS = {
    "seeds": list,
    "audio": {"sample_rate": int, "chunk_seconds": float, "chunk_overlap": float},
    "spectrogram": {
        "n_fft": int,
        "hop_length": int,
        "n_mels": int,
        "f_min": int,
        "f_max": int,
        "top_db": int,
    },
    "loader": {"batch_size": int, "num_workers": int},
    "training": {
        "epochs": int,
        "learning_rate": float,
        "weight_decay": float,
        "label_smoothing": float,
        "patience": (int, type(None)),
    },
    "device": str,
}


def _load_base() -> dict:
    """Lee configs/base.yaml."""
    with open(ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_base_has_expected_keys_and_types() -> None:
    """base.yaml tiene exactamente las claves fijadas y con el tipo esperado."""
    base = _load_base()
    assert set(base) == set(EXPECTED_KEYS)
    for key, expected in EXPECTED_KEYS.items():
        if isinstance(expected, dict):
            assert set(base[key]) == set(expected), key
            for subkey, kind in expected.items():
                assert isinstance(base[key][subkey], kind), f"{key}.{subkey}"
        else:
            assert isinstance(base[key], expected), key


def test_base_values_are_consistent() -> None:
    """Los valores de audio y espectrograma son coherentes entre sí."""
    base = _load_base()
    audio, spec = base["audio"], base["spectrogram"]
    assert spec["f_max"] <= audio["sample_rate"] // 2
    assert 0 <= audio["chunk_overlap"] < 1
    assert spec["hop_length"] < spec["n_fft"]
    assert base["device"] in {"auto", "cuda", "mps", "cpu"}
    assert base["seeds"] and all(isinstance(seed, int) for seed in base["seeds"])
    assert len(set(base["seeds"])) == len(base["seeds"])
