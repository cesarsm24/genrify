"""Comandos de línea para entrenar un experimento a partir de su configuración.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Uso: uv run genrify train configs/e1_simple_cnn.yaml [--seed 42]

Cada configuración se entrena una vez por semilla de la clave seeds. Cada ejecución deja sus
pesos en modelos/ y su historial por época en resultados/, con la semilla en el nombre
(e1_simple_cnn_s42), y una fila en resultados/resumen.csv con el config y el commit usados.
"""

import argparse
import logging
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from genrify import paths
from genrify.config import load_config
from genrify.data.augmentation import augmentation_settings
from genrify.data.dataset import make_datasets, make_loaders
from genrify.data.gtzan import GENRES
from genrify.environment import check_training_device, describe, select_device
from genrify.evaluation import classification_metrics, predict, song_vote
from genrify.models import create_model
from genrify.seeds import set_seed
from genrify.tables import SUMMARY_COLUMNS
from genrify.training import fit

logger = logging.getLogger(__name__)


# Carpetas de salida. Sus cambios no cuentan como código sin guardar, porque el propio
# entrenamiento las escribe y una semilla dejaría marcadas como -dirty a las siguientes.
OUTPUT_FOLDERS = ("resultados", "figuras")


def git_commit() -> str:
    """Commit actual, con -dirty si hay cambios sin guardar fuera de las carpetas de salida.

    Returns:
        Hash corto del commit, con -dirty si hay cambios, o unknown si no hay git.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=paths.ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ".",
                *(f":(exclude){folder}" for folder in OUTPUT_FOLDERS),
            ],
            cwd=paths.ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if status.strip() else commit


def update_summary(rows: list[dict[str, Any]], summary: Path) -> None:
    """Añade filas a resumen.csv, sustituyendo las del mismo config, partición y semilla."""
    key = ["config", "split", "seed"]
    new = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if summary.exists():
        old = pd.read_csv(summary)
        keep = ~old.set_index(key).index.isin(new.set_index(key).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    summary.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(summary, index=False, float_format="%.4f")


def run_name(config: dict[str, Any], seed: int) -> str:
    """Nombre de una ejecución, el del YAML con la semilla detrás (e1_simple_cnn_s42)."""
    return f"{config['name']}_s{seed}"


def is_trained(config_path: str, seed: int) -> bool:
    """Indica si hay pesos entrenados con esa semilla y exactamente la configuración del YAML.

    Compara la configuración guardada en el .pt con la del archivo. Un cambio en cualquier
    clave, como el dropout o la tasa de aprendizaje, deja los resultados desfasados. Un cambio
    en el código sin tocar el YAML no se detecta, para eso queda el commit en resumen.csv.

    Args:
        config_path: Ruta al YAML del experimento.
        seed: Semilla de la ejecución.

    Returns:
        True si los pesos existen y se entrenaron con esa configuración.
    """
    config = load_config(config_path)
    weights = paths.models_dir() / f"{run_name(config, seed)}.pt"
    if not weights.exists():
        return False
    return torch.load(weights, map_location="cpu")["config"] == config


def pending_seeds(config_path: str) -> list[int]:
    """Semillas de la configuración que aún no tienen pesos entrenados con ella."""
    return [seed for seed in load_config(config_path)["seeds"] if not is_trained(config_path, seed)]


def save_history(history: list[dict[str, float]], path: Path) -> None:
    """Guarda el historial por época con cuatro decimales.

    La tasa de aprendizaje se guarda con cuatro cifras significativas, porque con cuatro
    decimales las de 0,0001 o menos se verían como 0.0000.

    Args:
        history: Una fila por época, como la devuelve training.fit.
        path: Archivo CSV de salida.
    """
    df = pd.DataFrame(history)
    if "learning_rate" in df:
        df["learning_rate"] = df["learning_rate"].map(lambda value: f"{value:.4g}")
    df.to_csv(path, index=False, float_format="%.4f")


def train(config_path: str, seed: int, epochs: int | None = None) -> dict[str, Any]:
    """Entrena el experimento descrito en una configuración con una semilla y guarda el resultado.

    Args:
        config_path: Ruta al YAML del experimento.
        seed: Semilla de la ejecución.
        epochs: Sustituye training.epochs, para pruebas cortas.

    Returns:
        Métricas por canción en validación.
    """
    config = load_config(config_path)
    if epochs is not None:
        config["training"]["epochs"] = epochs
    set_seed(seed)
    device = select_device(config["device"])
    check_training_device(device)
    logger.info("%s, semilla %d. Entorno: %s", config["name"], seed, describe(device))
    datasets, stats = make_datasets(config)
    datasets.pop("test")
    loaders = make_loaders(datasets, config, seed)
    model = create_model(config, n_classes=len(GENRES))
    mixup_alpha = augmentation_settings(config)["mixup_alpha"]
    model, history = fit(model, loaders, datasets, config["training"], device, mixup_alpha)

    probabilities = predict(model, loaders["valid"], device)
    valid = datasets["valid"]
    song_probs, song_labels = song_vote(probabilities, valid.chunk_clip, valid.labels)
    metrics = classification_metrics(song_labels, song_probs)

    name = run_name(config, seed)
    paths.models_dir().mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "config": config, "seed": seed, "normalization": stats},
        paths.models_dir() / f"{name}.pt",
    )
    paths.results_dir().mkdir(parents=True, exist_ok=True)
    save_history(history, paths.results_dir() / f"{name}.csv")
    update_summary(
        [
            {
                "experiment": config["experiment"],
                "model": config["model"],
                "variant": config.get("variant", "base"),
                "split": "valid",
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "epochs": len(history),
                "seed": seed,
                "config": f"configs/{config['name']}.yaml",
                "commit": git_commit(),
            }
        ],
        paths.results_dir() / "resumen.csv",
    )
    logger.info(
        "Validación por canción con la semilla %d: accuracy %.4f, F1 macro %.4f",
        seed,
        metrics["accuracy"],
        metrics["f1_macro"],
    )
    return metrics


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada de la orden genrify."""
    parser = argparse.ArgumentParser(prog="genrify", description="Genrify")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Entrena un experimento")
    train_parser.add_argument("config", help="Ruta al YAML del experimento")
    train_parser.add_argument(
        "--seed", type=int, help="Entrena solo esta semilla en lugar de todas las de seeds"
    )
    train_parser.add_argument("--epochs", type=int, help="Sustituye training.epochs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "train":
        seeds = [args.seed] if args.seed is not None else load_config(args.config)["seeds"]
        for seed in seeds:
            train(args.config, seed, args.epochs)


if __name__ == "__main__":
    main()
