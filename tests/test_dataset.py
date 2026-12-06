"""Comprobaciones del Dataset y los DataLoaders con audio sintético.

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
import torch

from genrify import paths
from genrify.data.dataset import GTZANChunks, cache_dir, make_datasets, make_loaders

SR = 22050
CONFIG = {
    "seed": 42,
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
}
SPLIT = {
    "train": ["blues/blues.00000.wav", "rock/rock.00000.wav"],
    "valid": ["blues/blues.00001.wav"],
    "test": ["rock/rock.00001.wav"],
}


@pytest.fixture
def fake_gtzan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Crea una GTZAN diminuta de tonos de 3 s y una división que la usa."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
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


def test_dataset_items_and_cache(fake_gtzan: Path) -> None:
    """Cada trozo tiene forma (1, bandas, columnas), su etiqueta y queda en caché."""
    dataset = GTZANChunks(SPLIT["train"], CONFIG)
    # 3 s son 130 columnas y un trozo de 1 s son 43, con salto de 22: 4 trozos por fragmento.
    assert len(dataset) == 8
    chunk, label = dataset[0]
    assert chunk.shape == (1, 32, 43)
    assert chunk.dtype == torch.float32
    assert label == 0
    assert set(dataset.labels) == {0, 9}
    assert list(np.bincount(dataset.chunk_clip)) == [4, 4]
    assert (cache_dir(CONFIG) / "blues" / "blues.00000.npy").exists()


def test_normalization_uses_train_statistics(fake_gtzan: Path) -> None:
    """Validación y test se normalizan con la media y la desviación de entrenamiento."""
    datasets, stats = make_datasets(CONFIG, "mini")
    assert {d.mean for d in datasets.values()} == {stats["mean"]}
    train = torch.cat([datasets["train"][i][0].flatten() for i in range(len(datasets["train"]))])
    assert abs(float(train.mean())) < 0.1
    assert abs(float(train.std()) - 1) < 0.1


def test_loaders_shuffle_reproducibly(fake_gtzan: Path) -> None:
    """Con la misma semilla el orden de los lotes de entrenamiento se repite."""
    datasets, _ = make_datasets(CONFIG, "mini")
    first = [y.tolist() for _, y in make_loaders(datasets, CONFIG)["train"]]
    second = [y.tolist() for _, y in make_loaders(datasets, CONFIG)["train"]]
    assert first == second
    batch, _ = next(iter(make_loaders(datasets, CONFIG)["valid"]))
    assert batch.shape[1:] == (1, 32, 43)
