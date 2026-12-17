"""Comprobaciones de los modelos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import pytest
import torch

from genrify.models import cnn14, create_model
from genrify.models.cnn14 import CNN14
from genrify.models.resnet import ResNet18
from genrify.models.simple_cnn import SimpleCNN


def test_simple_cnn_output_shape() -> None:
    """Un lote de trozos de 128 x 129 da una puntuación por género."""
    model = SimpleCNN(n_classes=10)
    assert model(torch.zeros(2, 1, 128, 129)).shape == (2, 10)


def test_simple_cnn_accepts_other_chunk_lengths() -> None:
    """El pooling global admite trozos de otra duración, como los que estudia E4."""
    assert SimpleCNN(n_classes=10)(torch.zeros(1, 1, 128, 216)).shape == (1, 10)


def test_create_model_from_config() -> None:
    """create_model usa model y model_params de la configuración."""
    config = {"model": "simple_cnn", "model_params": {"channels": [8, 16], "dropout": 0.1}}
    model = create_model(config, n_classes=10)
    assert isinstance(model, SimpleCNN)
    assert model.classifier[1].in_features == 16


def test_unknown_model_fails() -> None:
    """Un nombre de modelo desconocido da ValueError."""
    with pytest.raises(ValueError, match="desconocido"):
        create_model({"model": "no_existe"}, n_classes=10)


def test_resnet_accepts_one_channel_spectrograms() -> None:
    """El espectrograma de un canal se repite en tres y da una puntuación por género."""
    model = ResNet18(n_classes=10, pretrained=False)
    assert model(torch.zeros(2, 1, 128, 129)).shape == (2, 10)


def test_frozen_resnet_only_trains_the_classifier() -> None:
    """Congelada, solo el clasificador nuevo tiene pesos entrenables."""
    model = ResNet18(n_classes=10, freeze=True, pretrained=False)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"classifier.1.weight", "classifier.1.bias"}
    tuned = ResNet18(n_classes=10, freeze=False, pretrained=False)
    assert all(p.requires_grad for p in tuned.parameters())


def test_frozen_resnet_keeps_batch_norm_statistics() -> None:
    """En modo de entrenamiento, la parte congelada sigue en evaluación y no cambia sus medias."""
    model = ResNet18(n_classes=10, freeze=True, pretrained=False).train()
    assert not model.backbone.training
    assert model.classifier.training
    before = model.backbone.bn1.running_mean.clone()
    model(torch.randn(4, 1, 128, 129))
    assert torch.equal(model.backbone.bn1.running_mean, before)


def test_e2_configs_create_both_variants() -> None:
    """Las configuraciones de E2 crean la variante congelada y la de ajuste fino."""
    from genrify.config import load_config

    for name, frozen in (("e2_resnet_frozen.yaml", True), ("e2_resnet_fine_tuned.yaml", False)):
        config = load_config(name)
        config["model_params"]["pretrained"] = False
        model = create_model(config, n_classes=10)
        assert isinstance(model, ResNet18)
        assert model.freeze is frozen
    assert load_config("e2_resnet_fine_tuned.yaml")["training"]["learning_rate"] == 0.0001


def test_cnn14_output_shape() -> None:
    """Un trozo de 3 s con 64 bandas da una puntuación por género."""
    model = CNN14(n_classes=10, pretrained=False).eval()
    assert model(torch.zeros(2, 1, 64, 300)).shape == (2, 10)


def test_frozen_cnn14_only_trains_the_classifier() -> None:
    """Congelada, solo el clasificador nuevo tiene pesos entrenables."""
    model = CNN14(n_classes=10, freeze=True, pretrained=False)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"classifier.weight", "classifier.bias"}
    tuned = CNN14(n_classes=10, freeze=False, pretrained=False)
    assert all(p.requires_grad for p in tuned.parameters())


def test_cnn14_dropout_is_configurable() -> None:
    """El dropout del embedding sale de model_params y vale 0,5 por defecto, como en el original."""
    assert CNN14(n_classes=10, pretrained=False).dropout == cnn14.EMBEDDING_DROPOUT == 0.5
    model = CNN14(n_classes=10, freeze=True, pretrained=False, dropout=0.0).train()
    x = torch.randn(2, 1, cnn14.MEL_BINS, 100)
    # Sin dropout y con la red congelada, el modo entrenamiento da la misma salida que evaluación.
    with torch.no_grad():
        assert torch.allclose(model(x), model.eval()(x))


def test_frozen_cnn14_keeps_batch_norm_statistics() -> None:
    """En modo de entrenamiento, la parte congelada sigue en evaluación y no cambia sus medias."""
    model = CNN14(n_classes=10, freeze=True, pretrained=False).train()
    assert not model.bn0.training
    assert not model.conv_block1.training
    assert model.classifier.training
    before = model.bn0.running_mean.clone()
    model(torch.randn(4, 1, 64, 300))
    assert torch.equal(model.bn0.running_mean, before)


def test_cnn14_loads_weights_with_the_original_layer_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Un archivo con las claves del original se carga sin el espectrograma ni fc_audioset."""
    original = CNN14(n_classes=10, pretrained=False).state_dict()
    original = {key: value for key, value in original.items() if not key.startswith("classifier")}
    extra = {
        "spectrogram_extractor.stft.conv_real.weight": torch.zeros(1),
        "logmel_extractor.melW": torch.zeros(1),
        "fc_audioset.weight": torch.zeros(527, 2048),
        "fc_audioset.bias": torch.zeros(527),
    }
    weights = tmp_path / "cnn14.pth"
    torch.save({"model": {**original, **extra}, "iteration": 0}, weights)
    monkeypatch.setattr(cnn14, "download_weights", lambda: weights)
    model = CNN14(n_classes=10)
    assert torch.equal(model.fc1.weight, original["fc1.weight"])


def test_e3_configs_create_both_variants() -> None:
    """Las configuraciones de E3 crean la variante congelada y la de ajuste fino."""
    from genrify.config import load_config

    for name, frozen in (("e3_cnn14_frozen.yaml", True), ("e3_cnn14_fine_tuned.yaml", False)):
        config = load_config(name)
        config["model_params"]["pretrained"] = False
        model = create_model(config, n_classes=10)
        assert isinstance(model, CNN14)
        assert model.freeze is frozen
        assert config["spectrogram"]["n_mels"] == cnn14.MEL_BINS
    assert load_config("e3_cnn14_fine_tuned.yaml")["training"]["learning_rate"] == 0.0001
