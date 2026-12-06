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
import torch
from conftest import CONFIG, SPLIT

from genrify.data.dataset import GTZANChunks, cache_dir, make_datasets, make_loaders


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
    first = [y.tolist() for _, y in make_loaders(datasets, CONFIG, 42)["train"]]
    second = [y.tolist() for _, y in make_loaders(datasets, CONFIG, 42)["train"]]
    assert first == second
    batch, _ = next(iter(make_loaders(datasets, CONFIG, 42)["valid"]))
    assert batch.shape[1:] == (1, 32, 43)
