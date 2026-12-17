"""ResNet-18 preentrenada con ImageNet para E2, congelada o con ajuste fino.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Se parte de la ResNet-18 de torchvision con los pesos IMAGENET1K_V1 y se sustituye su última
capa, de 1.000 clases de ImageNet, por una con dropout y una salida por género. El
espectrograma tiene un canal y la red espera tres, así que se repite en los tres. El trozo de
128 x 129 entra sin reescalar, porque la red termina en un pooling global.

Congelada, solo se entrena la capa nueva y el resto actúa como extractor de características
fijo. Con ajuste fino se entrenan todas las capas.
"""

from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

from genrify import paths


class ResNet18(nn.Module):
    """ResNet-18 de ImageNet con un clasificador nuevo para los géneros."""

    def __init__(
        self,
        n_classes: int,
        freeze: bool = False,
        dropout: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        """Construye la red.

        Args:
            n_classes: Número de géneros.
            freeze: Si es True, solo se entrena el clasificador nuevo.
            dropout: Probabilidad de dropout antes de la capa lineal.
            pretrained: Si es True, carga los pesos de ImageNet. Los tests usan False para
                no descargar nada.
        """
        super().__init__()
        self.freeze = freeze
        self.backbone = resnet18()
        if pretrained:
            self.backbone.load_state_dict(load_imagenet_weights())
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, n_classes))
        if freeze:
            self.backbone.requires_grad_(False)

    def train(self, mode: bool = True) -> "ResNet18":
        """Cambia el modo de entrenamiento, manteniendo en evaluación la parte congelada.

        Si la red congelada pasara a modo de entrenamiento, la normalización por lotes seguiría
        actualizando sus medias con los espectrogramas aunque sus pesos no cambien.
        """
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Devuelve las puntuaciones sin normalizar (logits) de forma (lote, géneros)."""
        return self.classifier(self.backbone(x.expand(-1, 3, -1, -1)))


def load_imagenet_weights() -> dict[str, Tensor]:
    """Descarga, o lee si ya están, los pesos de ImageNet y comprueba su hash.

    Se guardan en modelos/preentrenados/, que sigue a GENRIFY_STORAGE como el resto de pesos.
    """
    return ResNet18_Weights.IMAGENET1K_V1.get_state_dict(
        progress=False, model_dir=str(paths.pretrained_dir()), check_hash=True
    )
