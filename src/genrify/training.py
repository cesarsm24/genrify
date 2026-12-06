"""Bucle de entrenamiento con validación, planificador y selección de la mejor época.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Optimizador AdamW, pérdida de entropía cruzada con label smoothing y tasa de aprendizaje
con decaimiento coseno. Tras cada época se mide la accuracy por canción en validación, se
guardan los pesos de la mejor época y, si patience tiene un valor, se para cuando no mejora en
ese número de épocas seguidas. Con 197 canciones en validación hay muchos empates, que se
deshacen con la pérdida.
"""

import copy
import logging
import time
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from genrify.data.dataset import GTZANChunks
from genrify.evaluation import classification_metrics, predict, song_vote

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Recorre una vez el conjunto de entrenamiento.

    Returns:
        Pérdida media sin label smoothing, comparable con la de validación, y accuracy por
        trozo. Las dos se miden durante la propia época, con dropout activo.
    """
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += nn.functional.cross_entropy(logits.detach(), y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += len(y)
    return total_loss / seen, correct / seen


def validate(
    model: nn.Module,
    loader: DataLoader,
    dataset: GTZANChunks,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Mide pérdida y accuracy por trozo y por canción en un conjunto de evaluación."""
    probabilities = predict(model, loader, device)
    labels = torch.as_tensor(dataset.labels)
    loss = criterion(torch.log(torch.as_tensor(probabilities).clamp_min(1e-8)), labels).item()
    chunks = classification_metrics(dataset.labels, probabilities)
    song_probs, song_labels = song_vote(probabilities, dataset.chunk_clip, dataset.labels)
    songs = classification_metrics(song_labels, song_probs)
    return {
        "loss": loss,
        "chunk_accuracy": chunks["accuracy"],
        "song_accuracy": songs["accuracy"],
        "song_f1_macro": songs["f1_macro"],
    }


def fit(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    datasets: dict[str, GTZANChunks],
    training: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Entrena el modelo y devuelve el de la mejor época en validación.

    Args:
        model: Modelo sin entrenar.
        loaders: DataLoaders de train y valid.
        datasets: Datasets de train y valid, para el voto por canción.
        training: Sección training de la configuración.
        device: Dispositivo de cálculo.

    Returns:
        Modelo con los pesos de la mejor época e historial con una fila por época.
    """
    model.to(device)
    # Se optimiza la pérdida con label smoothing, pero en entrenamiento y en validación se
    # registra sin suavizar, para que las dos curvas midan lo mismo.
    criterion = nn.CrossEntropyLoss(label_smoothing=training["label_smoothing"])
    nll = nn.NLLLoss()
    # Solo se optimizan los pesos que se entrenan, para que en una red congelada AdamW no
    # reserve memoria ni aplique decaimiento a los que no cambian.
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training["epochs"])
    best_score: tuple[float, float] = (-1.0, 0.0)
    best_state, best_epoch, history = None, 0, []
    for epoch in range(1, training["epochs"] + 1):
        start = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device
        )
        valid = validate(model, loaders["valid"], datasets["valid"], nll, device)
        history.append(
            {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                **{f"valid_{key}": value for key, value in valid.items()},
                "seconds": time.perf_counter() - start,
            }
        )
        scheduler.step()
        logger.info(
            "Época %d: pérdida %.4f, validación %.4f por trozo y %.4f por canción (%.0f s)",
            epoch,
            train_loss,
            valid["chunk_accuracy"],
            valid["song_accuracy"],
            history[-1]["seconds"],
        )
        score = (valid["song_accuracy"], -valid["loss"])
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif training["patience"] is not None and epoch - best_epoch >= training["patience"]:
            logger.info("Parada temprana. Mejor época %d", best_epoch)
            break
    model.load_state_dict(best_state)
    return model, history
