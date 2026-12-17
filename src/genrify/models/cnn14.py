"""CNN14 preentrenada con AudioSet para E3, congelada o con ajuste fino.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

La arquitectura reproduce la clase Cnn14 de PANNs (Kong et al., 2020), del repositorio
qiuqiangkong/audioset_tagging_cnn con licencia MIT. Los pesos son los de Cnn14_mAP=0.431.pth,
publicados en Zenodo con licencia CC BY 4.0. Las capas llevan los mismos nombres que en el
original, así que el archivo se carga sin traducir claves.

El original recibe la onda y calcula dentro el espectrograma con torchlibrosa. Aquí ese paso lo
hace data/spectrogram.py con los mismos parámetros (configs/e3_*.yaml), que quedan en la caché
como el resto, y la red empieza en su normalización por lotes sobre las 64 bandas mel. Se
quitan también SpecAugment y mixup, que el original solo usa al entrenar con AudioSet, para que
el entrenamiento sea el mismo que en E1 y E2. La data augmentation se estudia aparte en E5.

La capa de 527 clases de AudioSet se sustituye por una lineal con una salida por género, sobre
el embedding de 2.048 valores, como en la plantilla de ajuste fino del repositorio original.
"""

import hashlib
import logging
from pathlib import Path

import torch
from torch import Tensor, nn

from genrify import paths

logger = logging.getLogger(__name__)

WEIGHTS_URL = "https://zenodo.org/records/3987831/files/Cnn14_mAP=0.431.pth?download=1"
WEIGHTS_FILE = "Cnn14_mAP=0.431.pth"
# MD5 que publica Zenodo para el archivo (registro 3987831).
WEIGHTS_MD5 = "541141fa2ee191a88f24a3219fff024e"
# Bandas mel con las que se preentrenó la red. Su primera capa no admite otro número.
MEL_BINS = 64
# Canales de salida de cada bloque convolucional.
CHANNELS = (64, 128, 256, 512, 1024, 2048)
# Dropout del código original. El de los bloques y el del pooling solo actúan con ajuste fino.
# El del embedding es el valor por defecto del parámetro dropout, que estudia E4.
BLOCK_DROPOUT = 0.2
EMBEDDING_DROPOUT = 0.5


class ConvBlock(nn.Module):
    """Dos convoluciones 3 x 3 con normalización por lotes y ReLU, y un pooling medio."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Construye el bloque con los nombres de capa del original (conv1, bn1, conv2, bn2)."""
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor, pool_size: tuple[int, int]) -> Tensor:
        """Aplica las dos convoluciones y reduce con un pooling medio de tamaño pool_size."""
        x = nn.functional.relu(self.bn1(self.conv1(x)))
        x = nn.functional.relu(self.bn2(self.conv2(x)))
        return nn.functional.avg_pool2d(x, kernel_size=pool_size)


class CNN14(nn.Module):
    """CNN14 de AudioSet con un clasificador nuevo para los géneros."""

    # Los mapas de activación tienen el tiempo antes que la frecuencia, como en el original.
    # Grad-CAM lo necesita para volver a dibujarlos sobre el espectrograma.
    time_major = True

    def __init__(
        self,
        n_classes: int,
        freeze: bool = False,
        pretrained: bool = True,
        dropout: float = EMBEDDING_DROPOUT,
    ) -> None:
        """Construye la red.

        Args:
            n_classes: Número de géneros.
            freeze: Si es True, solo se entrena el clasificador nuevo.
            dropout: Probabilidad de dropout sobre el embedding, antes del clasificador nuevo.
                Actúa también con la red congelada.
            pretrained: Si es True, carga los pesos de AudioSet. Los tests usan False para
                no descargar nada.
        """
        super().__init__()
        self.freeze = freeze
        self.dropout = dropout
        self.bn0 = nn.BatchNorm2d(MEL_BINS)
        inputs = (1, *CHANNELS[:-1])
        for i, (in_channels, out_channels) in enumerate(zip(inputs, CHANNELS, strict=True), 1):
            self.add_module(f"conv_block{i}", ConvBlock(in_channels, out_channels))
        self.fc1 = nn.Linear(CHANNELS[-1], CHANNELS[-1])
        if pretrained:
            self.load_state_dict(load_audioset_weights())
        self.classifier = nn.Linear(CHANNELS[-1], n_classes)
        if freeze:
            for module in self.backbone_modules():
                module.requires_grad_(False)

    def backbone_modules(self) -> list[nn.Module]:
        """Capas preentrenadas, todas menos el clasificador nuevo."""
        return [module for name, module in self.named_children() if name != "classifier"]

    def train(self, mode: bool = True) -> "CNN14":
        """Cambia el modo de entrenamiento, manteniendo en evaluación la parte congelada.

        Así la normalización por lotes congelada conserva la estadística de AudioSet.
        """
        super().train(mode)
        if self.freeze:
            for module in self.backbone_modules():
                module.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Devuelve las puntuaciones sin normalizar (logits) de forma (lote, géneros).

        Args:
            x: Espectrogramas de forma (lote, 1, bandas mel, columnas).
        """
        # El dropout interno solo actúa si esas capas se entrenan. El del embedding hace de
        # dropout del clasificador nuevo y actúa en las dos variantes.
        inner = self.training and not self.freeze
        # El original trabaja con (lote, 1, columnas, bandas mel) y normaliza cada banda.
        x = x.transpose(2, 3)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(1, len(CHANNELS) + 1):
            pool = (2, 2) if i < len(CHANNELS) else (1, 1)
            x = getattr(self, f"conv_block{i}")(x, pool)
            x = nn.functional.dropout(x, p=BLOCK_DROPOUT, training=inner)
        # Media en frecuencia y, en el tiempo, suma del máximo y la media.
        x = torch.mean(x, dim=3)
        x = torch.amax(x, dim=2) + torch.mean(x, dim=2)
        x = nn.functional.dropout(x, p=EMBEDDING_DROPOUT, training=inner)
        embedding = nn.functional.dropout(
            nn.functional.relu(self.fc1(x)), p=self.dropout, training=self.training
        )
        return self.classifier(embedding)


def md5(path: Path) -> str:
    """MD5 de un archivo, leído por bloques para no cargarlo entero en memoria."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_weights() -> Path:
    """Descarga de Zenodo, si aún no están, los pesos de AudioSet y comprueba su MD5.

    Se guardan en modelos/preentrenados/, que sigue a GENRIFY_STORAGE como el resto de pesos.

    Raises:
        ValueError: Si el archivo descargado no tiene el MD5 publicado. Se borra para que la
            siguiente llamada lo descargue de nuevo.
    """
    target = paths.pretrained_dir() / WEIGHTS_FILE
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Descargando los pesos de CNN14 (327 MB) en %s", target)
        torch.hub.download_url_to_file(WEIGHTS_URL, str(target), progress=False)
    checksum = md5(target)
    if checksum != WEIGHTS_MD5:
        target.unlink()
        raise ValueError(f"MD5 de {WEIGHTS_FILE} incorrecto: {checksum}, se esperaba {WEIGHTS_MD5}")
    return target


def load_audioset_weights() -> dict[str, Tensor]:
    """Pesos de AudioSet de las capas que conserva el modelo.

    Se descartan el cálculo del espectrograma (spectrogram_extractor y logmel_extractor), que
    aquí hace data/spectrogram.py, y la capa de 527 clases de AudioSet (fc_audioset).
    """
    checkpoint = torch.load(download_weights(), map_location="cpu", weights_only=True)
    dropped = ("spectrogram_extractor.", "logmel_extractor.", "fc_audioset.")
    return {key: value for key, value in checkpoint["model"].items() if not key.startswith(dropped)}
