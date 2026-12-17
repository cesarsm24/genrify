"""Dataset de PyTorch con los trozos de espectrograma de GTZAN y sus DataLoaders.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Los espectrogramas de cada fragmento se calculan una vez y se guardan en datos/cache/ (o en la
carpeta de GENRIFY_CACHE), en una subcarpeta cuyo nombre recoge los parámetros de audio y
espectrograma. Si cambia un parámetro, se usa otra carpeta y nunca se mezclan cálculos
distintos.

Los espectrogramas no se cargan enteros en memoria. Cada trozo se lee del disco al pedirlo,
con np.load en modo mmap, así que la memoria no crece con el tamaño del conjunto.

La normalización usa la media y la desviación típica de entrenamiento, también para
validación y test, para que ningún dato de evaluación influya en el entrenamiento. CNN14 (E3)
la desactiva con spectrogram.normalize a false, porque normaliza la entrada con su propia
capa de normalización por lotes, aprendida con AudioSet.

El dataset de entrenamiento aplica la data augmentation de E5 (data/augmentation.py) que pida
la configuración. Validación y test se leen siempre sin cambios.

Uso: uv run poe prepare-data
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from genrify import paths
from genrify.data.audio import load_audio
from genrify.data.augmentation import augmentation_settings, random_start, spec_augment
from genrify.data.gtzan import PARTITIONS, label_of, read_split
from genrify.data.spectrogram import chunk_frames, chunk_starts, log_mel
from genrify.seeds import make_generator, seed_worker

logger = logging.getLogger(__name__)


def cache_dir(config: dict[str, Any]) -> Path:
    """Devuelve la carpeta de caché que corresponde a los parámetros de la configuración.

    Las claves opcionales reference y pad_mode solo entran en el nombre si la configuración las
    tiene (CNN14), así que las configuraciones que no las usan conservan su carpeta.
    """
    spec = config["spectrogram"]
    keys = ("n_fft", "hop_length", "n_mels", "f_min", "f_max", "top_db")
    optional = ("reference", "pad_mode")
    values = [
        config["audio"]["sample_rate"],
        *(spec[key] for key in keys),
        *(spec[key] for key in optional if key in spec),
    ]
    return paths.cache_root() / "_".join(["mel", *map(str, values)])


def cached_log_mel(clip: str, config: dict[str, Any]) -> Path:
    """Calcula y guarda el espectrograma de un fragmento si aún no está en caché.

    Args:
        clip: Ruta relativa del fragmento, por ejemplo blues/blues.00029.wav.
        config: Configuración completa.

    Returns:
        Ruta del archivo .npy con el espectrograma, de forma (n_mels, columnas).
    """
    target = cache_dir(config) / Path(clip).with_suffix(".npy")
    if target.exists():
        return target
    sample_rate = config["audio"]["sample_rate"]
    spectrogram = log_mel(
        load_audio(paths.gtzan_dir() / clip, sample_rate), sample_rate, config["spectrogram"]
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, spectrogram)
    return target


class GTZANChunks(Dataset):
    """Trozos de espectrograma de una lista de fragmentos, con su etiqueta.

    Attributes:
        clips: Fragmentos incluidos.
        chunk_clip: Índice en clips del fragmento de cada trozo, para votar por canción.
        labels: Etiqueta de cada trozo.
    """

    def __init__(
        self,
        clips: list[str],
        config: dict[str, Any],
        mean: float = 0.0,
        std: float = 1.0,
        augmentation: dict[str, Any] | None = None,
    ) -> None:
        """Asegura la caché de espectrogramas y prepara el índice de trozos.

        Args:
            clips: Rutas relativas de los fragmentos.
            config: Configuración completa.
            mean: Media para normalizar.
            std: Desviación típica para normalizar.
            augmentation: Ajustes de augmentation_settings. None lee los trozos sin cambios.
        """
        audio, spec = config["audio"], config["spectrogram"]
        self.clips = list(clips)
        self.size = chunk_frames(audio["chunk_seconds"], audio["sample_rate"], spec["hop_length"])
        self.mean, self.std = mean, std
        self.augmentation = augmentation or {}
        self.files = [cached_log_mel(clip, config) for clip in self.clips]
        self.frames = [np.load(file, mmap_mode="r").shape[1] for file in self.files]
        self.index: list[tuple[int, int]] = []
        for i, n_frames in enumerate(self.frames):
            starts = chunk_starts(n_frames, self.size, audio["chunk_overlap"])
            self.index.extend((i, start) for start in starts)
        self.chunk_clip = np.array([i for i, _ in self.index])
        self.labels = np.array([label_of(self.clips[i]) for i in self.chunk_clip])

    def __len__(self) -> int:
        """Número de trozos."""
        return len(self.index)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        """Devuelve un trozo normalizado de forma (1, n_mels, size) y su etiqueta.

        Con recorte aleatorio el trozo empieza en una columna al azar de su fragmento, y con
        SpecAugment se tapan algunas franjas. El número de trozos por época no cambia.
        """
        clip, start = self.index[item]
        if self.augmentation.get("random_crop"):
            start = random_start(self.frames[clip], self.size)
        spectrogram = np.load(self.files[clip], mmap_mode="r")
        chunk = (np.array(spectrogram[:, start : start + self.size]) - self.mean) / self.std
        tensor = torch.from_numpy(chunk).unsqueeze(0)
        if self.augmentation.get("spec_augment"):
            tensor = spec_augment(tensor, **self.augmentation["spec_augment"])
        return tensor, int(self.labels[item])

    def statistics(self) -> tuple[float, float]:
        """Media y desviación típica de todos los valores, leyendo un fragmento cada vez."""
        total, total_sq, count = 0.0, 0.0, 0
        for file in self.files:
            values = np.load(file).astype(np.float64)
            total += values.sum()
            total_sq += np.square(values).sum()
            count += values.size
        mean = total / count
        return float(mean), float(np.sqrt(total_sq / count - mean**2))


def make_datasets(
    config: dict[str, Any], split: str | None = None
) -> tuple[dict[str, GTZANChunks], dict[str, float]]:
    """Crea los datasets de las tres particiones, normalizados con la estadística de train.

    Args:
        config: Configuración completa.
        split: Nombre de la división. Por defecto, la clave split de la configuración o, si no
            está, la filtrada.

    Returns:
        Datasets por partición y estadística de normalización, que se guarda con el modelo.
        Solo el de entrenamiento lleva la data augmentation de la configuración.
        Con spectrogram.normalize a false, la media es 0 y la desviación 1, y los valores
        llegan a la red sin cambios.
    """
    split = split or config.get("split")
    clips = read_split(split) if split else read_split()
    train = GTZANChunks(clips["train"], config, augmentation=augmentation_settings(config))
    mean, std = train.statistics() if config["spectrogram"].get("normalize", True) else (0.0, 1.0)
    train.mean, train.std = mean, std
    datasets = {"train": train}
    for partition in PARTITIONS[1:]:
        datasets[partition] = GTZANChunks(clips[partition], config, mean, std)
    return datasets, {"mean": mean, "std": std}


def make_loaders(
    datasets: dict[str, GTZANChunks], config: dict[str, Any], seed: int
) -> dict[str, DataLoader]:
    """Crea los DataLoaders. Solo entrenamiento baraja, con un orden fijado por la semilla."""
    loader = config["loader"]
    workers = loader["num_workers"]
    return {
        partition: DataLoader(
            dataset,
            batch_size=loader["batch_size"],
            shuffle=partition == "train",
            num_workers=workers,
            persistent_workers=workers > 0,
            worker_init_fn=seed_worker,
            generator=make_generator(seed),
        )
        for partition, dataset in datasets.items()
    }


def prepare_spectrograms(config: dict[str, Any], split: str | None = None) -> None:
    """Calcula y guarda en caché los espectrogramas de todos los fragmentos de la división."""
    clips = read_split(split) if split else read_split()
    every_clip = [clip for partition in PARTITIONS for clip in clips[partition]]
    for clip in tqdm(every_clip, desc="Espectrogramas"):
        cached_log_mel(clip, config)
    logger.info("Espectrogramas en %s", cache_dir(config))


if __name__ == "__main__":
    from genrify.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prepare_spectrograms(load_config("base.yaml"))
