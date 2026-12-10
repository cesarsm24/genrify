"""Comprobaciones de los pesos reducidos y de su descarga.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import hashlib
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from test_prediction import PREDICTION_CONFIG, tone

from genrify import paths, weights
from genrify.prediction import GenreClassifier, build_model

NORMALIZATION = {"mean": -40.0, "std": 20.0}


@pytest.fixture
def pretrained(monkeypatch: pytest.MonkeyPatch) -> dict[str, torch.Tensor]:
    """Pesos fijos que hacen de preentrenados, sin descargar nada."""
    torch.manual_seed(0)
    state = build_model(PREDICTION_CONFIG).state_dict()
    monkeypatch.setattr(weights, "pretrained_state", lambda config: dict(state))
    return state


def trained_checkpoint(pretrained: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Archivo de pesos en el que solo ha cambiado la última capa, como en una red congelada."""
    state = {key: value.clone() for key, value in pretrained.items()}
    last = [key for key in state if key.endswith("weight")][-1]
    state[last] += 1.0
    return {
        "state_dict": state,
        "config": PREDICTION_CONFIG,
        "seed": 42,
        "normalization": NORMALIZATION,
    }


def test_reduced_keeps_only_trained_tensors(pretrained: dict[str, torch.Tensor]) -> None:
    """La versión reducida guarda solo lo que cambió y al completarla vuelve a ser la original."""
    original = trained_checkpoint(pretrained)
    reduced = weights.reduce(original)
    assert len(reduced["state_dict"]) == 1 and reduced[weights.PARTIAL]
    rebuilt = weights.complete(reduced)
    assert weights.PARTIAL not in rebuilt
    assert rebuilt["config"] == original["config"]
    assert rebuilt["state_dict"].keys() == original["state_dict"].keys()
    assert all(torch.equal(rebuilt["state_dict"][k], v) for k, v in original["state_dict"].items())


def test_full_checkpoint_is_left_as_is(pretrained: dict[str, torch.Tensor]) -> None:
    """Un archivo completo no se toca al cargarlo."""
    original = trained_checkpoint(pretrained)
    assert weights.complete(original) is original


def test_unknown_tensor_is_rejected(pretrained: dict[str, torch.Tensor]) -> None:
    """Un archivo reducido con tensores que la red no tiene da error en lugar de ignorarlos."""
    reduced = weights.reduce(trained_checkpoint(pretrained))
    reduced["state_dict"]["capa_inventada"] = torch.zeros(1)
    with pytest.raises(ValueError, match="capa_inventada"):
        weights.complete(reduced)


def test_model_without_pretrained_weights_cannot_be_reduced() -> None:
    """La CNN propia no parte de pesos preentrenados, así que no tiene versión reducida."""
    with pytest.raises(ValueError, match="preentrenados"):
        weights.pretrained_state(PREDICTION_CONFIG)


def test_export_and_classify_with_reduced_file(
    pretrained: dict[str, torch.Tensor], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """El archivo exportado es pequeño y clasifica igual que el original."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
    paths.models_dir().mkdir(parents=True)
    torch.save(trained_checkpoint(pretrained), paths.models_dir() / "red_s42.pt")
    exported = weights.export_reduced("red_s42", tmp_path / "publicar")
    assert exported.stat().st_size < (paths.models_dir() / "red_s42.pt").stat().st_size
    device = torch.device("cpu")
    full = GenreClassifier.from_file(paths.models_dir() / "red_s42.pt", device)
    reduced = GenreClassifier.from_file(exported, device)
    signal = tone(4.0)
    expected = full.predict_signal(signal).probabilities
    assert (reduced.predict_signal(signal).probabilities == expected).all()


def published(tmp_path: Path, files: dict[str, str]) -> Path:
    """YAML de la release con los archivos y huellas dados."""
    listing = tmp_path / "models.yaml"
    listing.write_text(
        yaml.safe_dump({"release": "https://example.org/release", "files": files}),
        encoding="utf-8",
    )
    return listing


@pytest.fixture
def release(pretrained: dict[str, torch.Tensor], tmp_path: Path) -> Path:
    """Archivo reducido tal como estaría en la release, fuera de modelos/."""
    source = tmp_path / "release" / "red_s42.pt"
    source.parent.mkdir()
    torch.save(weights.reduce(trained_checkpoint(pretrained)), source)
    return source


def fake_download(release: Path, calls: list[str]):  # noqa: ANN201
    """Sustituye la descarga por una copia del archivo de la release."""

    def download(url: str, destination: Path) -> None:
        calls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(release.read_bytes())

    return download


def test_download_checks_sha256(
    release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Se descarga lo que falta, se comprueba su huella y no se vuelve a descargar."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path / "almacen"))
    calls: list[str] = []
    monkeypatch.setattr(weights, "download", fake_download(release, calls))
    sha256 = hashlib.sha256(release.read_bytes()).hexdigest()
    listing = published(tmp_path, {"red_s42.pt": sha256})
    assert weights.download_models(listing) == [paths.models_dir() / "red_s42.pt"]
    assert calls == ["https://example.org/release/red_s42.pt"]
    weights.download_models(listing)
    assert len(calls) == 1


def test_download_with_wrong_sha256_is_deleted(
    release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un archivo con otra huella da error y se borra para descargarlo de nuevo."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path / "almacen"))
    monkeypatch.setattr(weights, "download", fake_download(release, []))
    with pytest.raises(ValueError, match="SHA-256"):
        weights.download_models(published(tmp_path, {"red_s42.pt": "0" * 64}))
    assert not (paths.models_dir() / "red_s42.pt").exists()


def test_published_listing_matches_demo_and_explanation() -> None:
    """La release tiene las tres semillas de la configuración que usan la demo y E7."""
    listing = yaml.safe_load((paths.CONFIGS_DIR / "models.yaml").read_text(encoding="utf-8"))
    demo = yaml.safe_load((paths.CONFIGS_DIR / "demo.yaml").read_text(encoding="utf-8"))
    assert demo["weights"] in listing["files"]
    assert all(len(sha256) == 64 for sha256 in listing["files"].values())
    assert sorted(listing["files"]) == [f"e5_frozen_all_s{seed}.pt" for seed in (42, 43, 44)]
