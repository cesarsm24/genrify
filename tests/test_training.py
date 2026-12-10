"""Bucle de entrenamiento, órdenes train y evaluate, resumen e historial, con datos sintéticos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import copy
import logging
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from conftest import CONFIG, SPLIT

from genrify import cli, paths
from genrify.data.dataset import make_datasets, make_loaders
from genrify.data.gtzan import GENRES
from genrify.models.simple_cnn import SimpleCNN
from genrify.training import fit, train_one_epoch


def test_fit_runs_and_records_history(fake_gtzan: Path) -> None:
    """Dos épocas dejan dos filas de historial con las métricas de validación."""
    datasets, _ = make_datasets(CONFIG, "mini")
    loaders = make_loaders(datasets, CONFIG, 42)
    model = SimpleCNN(n_classes=10, channels=[4, 8])
    _, history = fit(model, loaders, datasets, CONFIG["training"], torch.device("cpu"))
    assert [row["epoch"] for row in history] == [1, 2]
    assert {"train_loss", "valid_loss", "valid_song_accuracy"} <= set(history[0])


def test_patience_stops_early_only_when_set(fake_gtzan: Path) -> None:
    """Sin patience se entrenan todas las épocas y con patience 1 se para antes.

    Con tasa de aprendizaje cero y la estadística de la normalización por lotes fija, el modelo
    no cambia y la validación no mejora nunca después de la primera época.
    """
    datasets, _ = make_datasets(CONFIG, "mini")
    loaders = make_loaders(datasets, CONFIG, 42)
    lengths = {}
    for patience in (None, 1):
        training = {**CONFIG["training"], "epochs": 6, "patience": patience, "learning_rate": 0.0}
        model = SimpleCNN(n_classes=10, channels=[4, 8], dropout=0.0)
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.momentum = 0.0
        _, history = fit(model, loaders, datasets, training, torch.device("cpu"))
        lengths[patience] = len(history)
    assert lengths[None] == 6
    assert lengths[1] == 2


def test_train_loss_is_recorded_without_label_smoothing(fake_gtzan: Path) -> None:
    """La pérdida de entrenamiento registrada es la entropía cruzada sin suavizar.

    Sin dropout, con tasa de aprendizaje cero y un loader sin barajar, la época no cambia el
    modelo, así que su pérdida se puede recalcular y comparar con las dos versiones.
    """
    datasets, _ = make_datasets(CONFIG, "mini")
    loader = make_loaders(datasets, CONFIG, 42)["valid"]
    model = SimpleCNN(n_classes=10, channels=[4, 8], dropout=0.0)
    smoothed = torch.nn.CrossEntropyLoss(label_smoothing=0.5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    loss, _ = train_one_epoch(model, loader, smoothed, optimizer, torch.device("cpu"))
    with torch.no_grad():
        batches = [(model(x), y) for x, y in loader]
    seen = sum(len(y) for _, y in batches)
    plain = sum(torch.nn.functional.cross_entropy(o, y).item() * len(y) for o, y in batches)
    optimized = sum(smoothed(o, y).item() * len(y) for o, y in batches)
    assert loss == pytest.approx(plain / seen)
    assert loss != pytest.approx(optimized / seen)


def test_update_summary_replaces_same_config_and_seed(tmp_path: Path) -> None:
    """Volver a entrenar una semilla sustituye su fila y otra semilla añade una fila nueva."""
    summary = tmp_path / "resumen.csv"
    row = {"config": "configs/e1.yaml", "split": "valid", "seed": 42, "accuracy": 0.5}
    cli.update_summary([row], summary)
    cli.update_summary([{**row, "accuracy": 0.6}], summary)
    cli.update_summary([{**row, "seed": 43, "accuracy": 0.7}], summary)
    df = pd.read_csv(summary)
    assert df["seed"].tolist() == [42, 43]
    assert df["accuracy"].tolist() == [0.6, 0.7]


def test_train_command_writes_results(
    fake_gtzan: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """genrify train entrena cada semilla y guarda sus pesos, su historial y su fila."""
    config = copy.deepcopy(CONFIG)
    config.update(
        experiment="e1",
        model="simple_cnn",
        model_params={"channels": [4, 8]},
        split="mini",
        seeds=[1, 2],
    )
    path = tmp_path / "e1_prueba.yaml"
    path.write_text(yaml.safe_dump(config))
    with caplog.at_level(logging.INFO):
        cli.main(["train", str(path), "--epochs", "1"])
    assert "e1_prueba, semilla 1" in caplog.text
    for seed in (1, 2):
        assert (paths.models_dir() / f"e1_prueba_s{seed}.pt").exists()
        assert len(pd.read_csv(paths.results_dir() / f"e1_prueba_s{seed}.csv")) == 1
    summary = pd.read_csv(paths.results_dir() / "resumen.csv")
    assert summary["seed"].tolist() == [1, 2]
    assert set(summary["config"]) == {"configs/e1_prueba.yaml"}
    assert set(summary["split"]) == {"valid"}
    cli.main(["train", str(path), "--epochs", "1", "--seed", "3"])
    assert pd.read_csv(paths.results_dir() / "resumen.csv")["seed"].tolist() == [1, 2, 3]


def test_evaluate_writes_row_and_predictions(fake_gtzan: Path, tmp_path: Path) -> None:
    """genrify evaluate añade la fila de la partición y guarda las probabilidades por canción."""
    config = copy.deepcopy(CONFIG)
    config.update(
        experiment="e1",
        model="simple_cnn",
        model_params={"channels": [4, 8]},
        split="mini",
        seeds=[1],
    )
    config["training"]["epochs"] = 1
    path = tmp_path / "e1_prueba.yaml"
    path.write_text(yaml.safe_dump(config))
    cli.train(str(path), seed=1)
    cli.main(["evaluate", str(path)])
    cli.main(["evaluate", str(path)])
    summary = pd.read_csv(paths.results_dir() / "resumen.csv")
    assert sorted(summary["split"]) == ["test", "valid"]
    predictions = pd.read_csv(paths.results_dir() / "e1_prueba_s1_test.csv")
    assert len(predictions) == len(SPLIT["test"])
    assert predictions[list(GENRES)].sum(axis=1).round(3).eq(1).all()
    result = cli.evaluate(str(path), 1, "valid")
    assert result["confusion"].sum() == len(SPLIT["valid"])


def test_evaluate_rejects_outdated_weights(fake_gtzan: Path, tmp_path: Path) -> None:
    """No se evalúan pesos entrenados con otra configuración ni semillas sin entrenar."""
    config = copy.deepcopy(CONFIG)
    config.update(
        experiment="e1", model="simple_cnn", model_params={"channels": [4, 8]}, split="mini"
    )
    config["training"]["epochs"] = 1
    path = tmp_path / "e1_prueba.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(FileNotFoundError):
        cli.evaluate(str(path), 1)
    cli.train(str(path), seed=1)
    config["model_params"]["dropout"] = 0.5
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="otra configuración"):
        cli.evaluate(str(path), 1)


def test_is_trained_detects_config_changes(fake_gtzan: Path, tmp_path: Path) -> None:
    """Los pesos solo cuentan como actuales si se entrenaron con la configuración del YAML."""
    config = copy.deepcopy(CONFIG)
    config.update(
        experiment="e1",
        model="simple_cnn",
        model_params={"channels": [4, 8]},
        split="mini",
        seeds=[1, 2],
    )
    config["training"]["epochs"] = 1
    path = tmp_path / "e1_prueba.yaml"
    path.write_text(yaml.safe_dump(config))
    assert cli.pending_seeds(str(path)) == [1, 2]
    cli.train(str(path), seed=1)
    assert cli.is_trained(str(path), 1)
    assert cli.pending_seeds(str(path)) == [2]
    config["model_params"]["dropout"] = 0.5
    path.write_text(yaml.safe_dump(config))
    assert cli.pending_seeds(str(path)) == [1, 2]


def test_git_commit_ignores_output_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cambiar resultados/ no marca el commit como -dirty y cambiar el código sí."""
    monkeypatch.setattr(paths, "ROOT", tmp_path)

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    for name in ("codigo.py", "resultados/resumen.csv"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("a\n", encoding="utf-8")
    git("add", ".")
    git("-c", "user.name=Prueba", "-c", "user.email=prueba@example.com", "commit", "-m", "x")
    assert not cli.git_commit().endswith("-dirty")
    (tmp_path / "resultados" / "resumen.csv").write_text("b\n", encoding="utf-8")
    assert not cli.git_commit().endswith("-dirty")
    (tmp_path / "codigo.py").write_text("b\n", encoding="utf-8")
    assert cli.git_commit().endswith("-dirty")


def test_history_keeps_small_learning_rates(tmp_path: Path) -> None:
    """La tasa de aprendizaje conserva sus cifras y las métricas se quedan en cuatro decimales."""
    path = tmp_path / "historial.csv"
    cli.save_history(
        [
            {"epoch": 1, "learning_rate": 0.0001, "train_loss": 1.234567},
            {"epoch": 2, "learning_rate": 0.0000123456, "train_loss": 0.5},
        ],
        path,
    )
    df = pd.read_csv(path)
    assert df["learning_rate"].tolist() == pytest.approx([0.0001, 0.00001235])
    assert df["train_loss"].tolist() == [1.2346, 0.5]
