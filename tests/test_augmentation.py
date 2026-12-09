"""Comprobaciones de la data augmentation de E5.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import copy
from pathlib import Path

import pytest
import torch
import yaml
from conftest import CONFIG

from genrify import cli
from genrify.data.augmentation import augmentation_settings, mixup, random_start, spec_augment
from genrify.data.dataset import make_datasets
from genrify.training import mixed_loss

SPEC = {"time_masks": 2, "time_width": 10, "freq_masks": 2, "freq_width": 4}


def test_settings_are_off_without_section() -> None:
    """Sin sección augmentation no se aplica nada, como en E1 a E4."""
    assert augmentation_settings(CONFIG) == {
        "random_crop": False,
        "spec_augment": None,
        "mixup_alpha": None,
    }


def test_settings_read_the_section() -> None:
    """Los valores de la sección pasan tal cual."""
    config = {**CONFIG, "augmentation": {"random_crop": True, "spec_augment": SPEC}}
    settings = augmentation_settings(config)
    assert settings["random_crop"] is True
    assert settings["spec_augment"] == SPEC
    assert settings["mixup_alpha"] is None


def test_random_start_stays_inside() -> None:
    """El recorte siempre cabe entero en el espectrograma y llega a los dos extremos."""
    torch.manual_seed(0)
    starts = {random_start(50, 43) for _ in range(500)}
    assert starts == set(range(8))


def test_spec_augment_masks_with_the_mean() -> None:
    """Las franjas tapadas valen la media del trozo, el resto no cambia y el original tampoco."""
    torch.manual_seed(0)
    chunk = torch.randn(1, 32, 100)
    original = chunk.clone()
    out = spec_augment(chunk, time_masks=1, time_width=20, freq_masks=1, freq_width=6)
    assert torch.equal(chunk, original)
    changed = out != chunk
    assert changed.any()
    assert torch.allclose(out[changed], chunk.mean())
    # Una franja de tiempo ocupa columnas enteras y una de frecuencia, bandas enteras.
    columns = changed.all(dim=1).squeeze(0)
    bands = changed.all(dim=2).squeeze(0)
    assert columns.sum() <= 20
    assert bands.sum() <= 6
    assert torch.equal(changed[0], columns.unsqueeze(0) | bands.unsqueeze(1))


def test_spec_augment_without_masks_changes_nothing() -> None:
    """Con cero franjas el trozo sale igual."""
    chunk = torch.randn(1, 32, 100)
    assert torch.equal(spec_augment(chunk, 0, 20, 0, 6), chunk)


def test_mixup_combines_pairs_of_the_batch() -> None:
    """Cada entrada mezclada es lam por la suya más 1 - lam por otra del mismo lote."""
    torch.manual_seed(0)
    x = torch.arange(4.0).reshape(4, 1)
    y = torch.tensor([0, 1, 2, 3])
    mixed_x, y_a, y_b, lam = mixup(x, y, alpha=1.0)
    assert 0.0 <= lam <= 1.0
    assert torch.equal(y_a, y)
    assert sorted(y_b.tolist()) == [0, 1, 2, 3]
    assert torch.allclose(mixed_x.squeeze(1), lam * y.float() + (1 - lam) * y_b.float())


def test_mixed_loss_without_mixup_is_the_plain_loss() -> None:
    """Sin mixup la pérdida es exactamente la de siempre, así que E1 a E4 no cambian."""
    logits = torch.randn(4, 10)
    y = torch.tensor([0, 1, 2, 3])
    loss = torch.nn.functional.cross_entropy
    assert torch.equal(mixed_loss(loss, logits, y, None), loss(logits, y))


def test_mixed_loss_weights_both_labels() -> None:
    """Con mixup la pérdida pondera las dos etiquetas con lam."""
    logits = torch.randn(4, 10)
    y = torch.tensor([0, 1, 2, 3])
    y_b = torch.tensor([3, 2, 1, 0])
    loss = torch.nn.functional.cross_entropy
    expected = 0.3 * loss(logits, y) + 0.7 * loss(logits, y_b)
    assert torch.allclose(mixed_loss(loss, logits, y, (logits, y, y_b, 0.3)), expected)


def test_only_train_is_augmented(fake_gtzan: Path) -> None:
    """Entrenamiento cambia en cada lectura y validación y test se leen siempre igual."""
    config = copy.deepcopy(CONFIG)
    config["augmentation"] = {"random_crop": True, "spec_augment": SPEC}
    datasets, _ = make_datasets(config, "mini")
    torch.manual_seed(0)
    assert not torch.equal(datasets["train"][0][0], datasets["train"][0][0])
    for partition in ("valid", "test"):
        assert torch.equal(datasets[partition][0][0], datasets[partition][0][0])


def test_augmentation_is_reproducible(fake_gtzan: Path) -> None:
    """Con la misma semilla de PyTorch salen los mismos trozos aumentados."""
    config = copy.deepcopy(CONFIG)
    config["augmentation"] = {"random_crop": True, "spec_augment": SPEC}
    train = make_datasets(config, "mini")[0]["train"]
    torch.manual_seed(1)
    first = [train[i][0] for i in range(len(train))]
    torch.manual_seed(1)
    second = [train[i][0] for i in range(len(train))]
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


@pytest.mark.parametrize("augmentation", [{"mixup_alpha": 0.4}, {"random_crop": True}])
def test_training_runs_with_augmentation(
    fake_gtzan: Path, tmp_path: Path, augmentation: dict
) -> None:
    """Un entrenamiento corto termina y guarda resultados con cada técnica."""
    config = copy.deepcopy(CONFIG)
    config.update(
        experiment="e5",
        model="simple_cnn",
        model_params={"channels": [4, 8]},
        split="mini",
        augmentation=augmentation,
    )
    config["training"]["epochs"] = 1
    path = tmp_path / "e5_prueba.yaml"
    path.write_text(yaml.safe_dump(config))
    metrics = cli.train(str(path), seed=1)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert cli.is_trained(str(path), 1)
