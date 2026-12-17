"""Del archivo de audio al género de cada trozo y de la canción.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Repite el camino del entrenamiento con un audio cualquiera. El audio se pasa a mono y a la
frecuencia del modelo, se calcula su espectrograma mel completo y se corta en trozos con la
duración y el solape de la configuración. La red da las probabilidades de cada trozo y la
canción se decide con su media, igual que el voto por canción de la evaluación.

La configuración y la estadística de normalización se leen del propio archivo de pesos, así
que cambiar de modelo solo exige cambiar de archivo. Sirve tanto el archivo completo del
entrenamiento como la versión reducida que se publica (genrify.weights).
"""

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from genrify.data.audio import load_audio
from genrify.data.gtzan import GENRES
from genrify.data.spectrogram import chunk_frames, chunk_starts, log_mel
from genrify.models import MODELS, create_model
from genrify.weights import load


@dataclass(frozen=True)
class Prediction:
    """Resultado de clasificar un audio.

    Attributes:
        spectrogram: Espectrograma mel del audio analizado, de forma (n_mels, columnas).
        starts: Columna inicial de cada trozo.
        size: Columnas de cada trozo.
        seconds_per_frame: Duración de una columna en segundos.
        offset: Segundo del audio original en el que empieza el análisis.
        chunk_probabilities: Probabilidades de cada trozo, de forma (trozos, géneros).
    """

    spectrogram: np.ndarray
    starts: list[int]
    size: int
    seconds_per_frame: float
    offset: float
    chunk_probabilities: np.ndarray

    @property
    def probabilities(self) -> np.ndarray:
        """Probabilidades de la canción, media de las de sus trozos."""
        return self.chunk_probabilities.mean(axis=0)

    @property
    def genre(self) -> str:
        """Género más probable de la canción."""
        return GENRES[int(self.probabilities.argmax())]

    @property
    def chunk_genres(self) -> list[str]:
        """Género más probable de cada trozo."""
        return [GENRES[int(i)] for i in self.chunk_probabilities.argmax(axis=1)]

    def chunk_seconds(self, chunk: int) -> tuple[float, float]:
        """Segundos de inicio y fin de un trozo, contados desde el principio del audio."""
        start = self.offset + self.starts[chunk] * self.seconds_per_frame
        return start, start + self.size * self.seconds_per_frame


def central_excerpt(signal: np.ndarray, sample_rate: int, max_seconds: float) -> tuple[int, int]:
    """Muestras de inicio y fin de los max_seconds centrales de la señal.

    El centro de una canción suele ser más representativo que la introducción. Si la señal es
    más corta, se usa entera.
    """
    length = min(len(signal), round(max_seconds * sample_rate))
    begin = (len(signal) - length) // 2
    return begin, begin + length


class GenreClassifier:
    """Modelo entrenado listo para clasificar audios.

    Attributes:
        config: Configuración con la que se entrenó.
        normalization: Media y desviación típica de entrenamiento.
        model: Red en modo de evaluación.
        device: Dispositivo donde se calcula.
    """

    def __init__(self, checkpoint: dict[str, Any], device: torch.device) -> None:
        """Reconstruye la red a partir de un archivo de pesos ya cargado.

        Args:
            checkpoint: Diccionario guardado por cli.train, con state_dict, config y
                normalization.
            device: Dispositivo donde se calcula.
        """
        self.config = checkpoint["config"]
        self.normalization = checkpoint["normalization"]
        self.device = device
        self.model = build_model(self.config)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(device).eval()

    @classmethod
    def from_file(cls, path: str | Path, device: torch.device) -> "GenreClassifier":
        """Carga el clasificador desde un archivo .pt de modelos/, completo o reducido."""
        return cls(load(path), device)

    @property
    def sample_rate(self) -> int:
        """Frecuencia de muestreo con la que trabaja el modelo."""
        return self.config["audio"]["sample_rate"]

    def predict_file(self, path: str | Path, max_seconds: float) -> Prediction:
        """Clasifica los max_seconds centrales de un archivo de audio."""
        signal = load_audio(path, self.sample_rate)
        begin, end = central_excerpt(signal, self.sample_rate, max_seconds)
        return self.predict_signal(signal[begin:end], offset=begin / self.sample_rate)

    def predict_signal(self, signal: np.ndarray, offset: float = 0.0) -> Prediction:
        """Clasifica una señal mono que ya está a la frecuencia del modelo.

        Args:
            signal: Señal mono en float32.
            offset: Segundo del audio original en el que empieza la señal.

        Returns:
            Espectrograma, trozos y probabilidades.

        Raises:
            ValueError: Si la señal es más corta que un trozo.
        """
        audio, spec = self.config["audio"], self.config["spectrogram"]
        spectrogram = log_mel(signal, self.sample_rate, spec)
        size = chunk_frames(audio["chunk_seconds"], self.sample_rate, spec["hop_length"])
        starts = chunk_starts(spectrogram.shape[1], size, audio["chunk_overlap"])
        if not starts:
            raise ValueError(f"El audio dura menos que un trozo de {audio['chunk_seconds']:g} s")
        return Prediction(
            spectrogram=spectrogram,
            starts=starts,
            size=size,
            seconds_per_frame=spec["hop_length"] / self.sample_rate,
            offset=offset,
            chunk_probabilities=self.chunk_probabilities(spectrogram, starts, size),
        )

    @torch.inference_mode()
    def chunk_probabilities(
        self, spectrogram: np.ndarray, starts: list[int], size: int
    ) -> np.ndarray:
        """Probabilidades de cada trozo, calculadas por lotes del tamaño de la configuración."""
        tensor = self.inputs(spectrogram, starts, size)
        batch = self.config["loader"]["batch_size"]
        outputs = [
            torch.softmax(self.model(part.to(self.device)), dim=1).cpu()
            for part in tensor.split(batch)
        ]
        return torch.cat(outputs).numpy()

    def inputs(self, spectrogram: np.ndarray, starts: list[int], size: int) -> torch.Tensor:
        """Trozos normalizados como los ve la red, de forma (trozos, 1, bandas mel, columnas).

        Se quedan en la CPU, y cada uso los lleva al dispositivo por lotes.
        """
        mean, std = self.normalization["mean"], self.normalization["std"]
        chunks = np.stack([spectrogram[:, start : start + size] for start in starts])
        return torch.from_numpy((chunks - mean) / std).float().unsqueeze(1)


def build_model(config: dict[str, Any]) -> nn.Module:
    """Crea la red de la configuración sin descargar pesos preentrenados.

    Los pesos de ImageNet o AudioSet sobran, porque los sustituyen los entrenados.
    """
    params = dict(config.get("model_params", {}))
    if "pretrained" in inspect.signature(MODELS[config["model"]]).parameters:
        params["pretrained"] = False
    return create_model({**config, "model_params": params}, n_classes=len(GENRES))


def parameter_counts(config: dict[str, Any]) -> tuple[int, int]:
    """Parámetros totales y entrenables de la red de una configuración, sin descargar pesos."""
    model = build_model(config)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
