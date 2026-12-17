"""CNN propia entrenada desde cero sobre espectrogramas mel (E1).

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Bloques convolucionales clásicos (convolución 3x3, normalización por lotes, ReLU y max
pooling) que duplican los canales mientras reducen a la mitad el tamaño. Un pooling global
deja un vector por imagen, independiente de la duración del trozo, y una capa lineal con
dropout da la puntuación de cada género.
"""

from torch import Tensor, nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Convolución 3x3, normalización por lotes, ReLU y max pooling 2x2."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """CNN de bloques convolucionales con pooling global y clasificador lineal."""

    def __init__(
        self,
        n_classes: int,
        channels: tuple[int, ...] | list[int] = (32, 64, 128, 256),
        dropout: float = 0.3,
    ) -> None:
        """Construye la red.

        Args:
            n_classes: Número de géneros.
            channels: Canales de salida de cada bloque convolucional.
            dropout: Probabilidad de dropout antes de la capa lineal.
        """
        super().__init__()
        widths = [1, *channels]
        self.features = nn.Sequential(
            *(conv_block(a, b) for a, b in zip(widths[:-1], widths[1:], strict=True))
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(widths[-1], n_classes))

    def forward(self, x: Tensor) -> Tensor:
        """Devuelve las puntuaciones sin normalizar (logits) de forma (lote, géneros)."""
        return self.classifier(self.pool(self.features(x)).flatten(1))
