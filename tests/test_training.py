"""Comprobaciones del bucle de entrenamiento y la orden train con datos sintéticos.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import copy
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from conftest import CONFIG

from genrify import cli, paths
from genrify.data.dataset import make_datasets, make_loaders
from genrify.models.simple_cnn import SimpleCNN
from genrify.training import fit


def test_fit_runs_and_records_history(fake_gtzan: Path) -> None:
    """Dos épocas dejan dos filas de historial con las métricas de validación."""
    datasets, _ = make_datasets(CONFIG, "mini")
    loaders = make_loaders(datasets, CONFIG)
    model = SimpleCNN(n_classes=10, channels=[4, 8])
    _, history = fit(model, loaders, datasets, CONFIG["training"], torch.device("cpu"))
    assert [row["epoch"] for row in history] == [1, 2]
    assert {"train_loss", "valid_loss", "valid_song_accuracy"} <= set(history[0])


def test_update_summary_replaces_same_config(tmp_path: Path) -> None:
    """Volver a entrenar un config sustituye su fila en lugar de duplicarla."""
    summary = tmp_path / "resumen.csv"
    row = {"config": "configs/e1.yaml", "split": "valid", "accuracy": 0.5}
    cli.update_summary([row], summary)
    cli.update_summary([{**row, "accuracy": 0.6}], summary)
    df = pd.read_csv(summary)
    assert len(df) == 1
    assert df.loc[0, "accuracy"] == 0.6


def test_train_command_writes_results(
    fake_gtzan: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """genrify train guarda los pesos, el historial y la fila de resumen.csv."""
    config = copy.deepcopy(CONFIG)
    config.update(
        experiment="e1", model="simple_cnn", model_params={"channels": [4, 8]}, split="mini"
    )
    path = tmp_path / "e1_prueba.yaml"
    path.write_text(yaml.safe_dump(config))
    cli.main(["train", str(path), "--epochs", "1"])
    assert (paths.models_dir() / "e1_prueba.pt").exists()
    assert len(pd.read_csv(paths.results_dir() / "e1_prueba.csv")) == 1
    summary = pd.read_csv(paths.results_dir() / "resumen.csv")
    assert summary.loc[0, "config"] == "configs/e1_prueba.yaml"
    assert summary.loc[0, "split"] == "valid"


def test_is_trained_detects_config_changes(fake_gtzan: Path, tmp_path: Path) -> None:
    """Los pesos solo cuentan como actuales si se entrenaron con la configuración del YAML."""
    config = copy.deepcopy(CONFIG)
    config.update(
        experiment="e1", model="simple_cnn", model_params={"channels": [4, 8]}, split="mini"
    )
    config["training"]["epochs"] = 1
    path = tmp_path / "e1_prueba.yaml"
    path.write_text(yaml.safe_dump(config))
    assert not cli.is_trained(str(path))
    cli.train(str(path))
    assert cli.is_trained(str(path))
    config["model_params"]["dropout"] = 0.5
    path.write_text(yaml.safe_dump(config))
    assert not cli.is_trained(str(path))
