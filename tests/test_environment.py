"""Comprobaciones de la elección de dispositivo.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import os
import sys
import types
from pathlib import Path

import pytest
import torch

from genrify import environment, paths
from genrify.environment import (
    check_training_device,
    describe,
    flush_drive,
    in_colab,
    select_device,
    use_local_cache,
)


def test_cpu_is_always_available() -> None:
    """La CPU se puede pedir siempre."""
    assert select_device("cpu") == torch.device("cpu")


def test_auto_returns_a_known_device() -> None:
    """auto elige uno de los tres dispositivos admitidos."""
    assert select_device("auto").type in {"cuda", "mps", "cpu"}


def test_invalid_preference_fails() -> None:
    """Un nombre de dispositivo desconocido da ValueError."""
    with pytest.raises(ValueError):
        select_device("tpu")


def test_describe_outside_colab() -> None:
    """Fuera de Colab el resumen indica el sistema operativo."""
    assert not in_colab()
    info = describe(torch.device("cpu"))
    assert info["device"] == "cpu"
    assert info["platform"] != "colab"


def test_local_cache_does_nothing_outside_colab(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fuera de Colab la caché se sigue leyendo de su carpeta y no se copia nada."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path))
    monkeypatch.delenv("GENRIFY_CACHE", raising=False)
    use_local_cache(str(tmp_path / "local"))
    assert not (tmp_path / "local").exists()
    assert paths.cache_root() == tmp_path / "datos" / "cache"


def test_local_cache_copies_and_switches_in_colab(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """En Colab la caché se copia al disco local y las lecturas pasan a hacerse desde allí."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path / "drive"))
    # setenv antes de delenv hace que monkeypatch borre al final la variable que fija la función.
    monkeypatch.setenv("GENRIFY_CACHE", "")
    monkeypatch.delenv("GENRIFY_CACHE")
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    spectrogram = paths.data_dir() / "cache" / "mel_prueba" / "blues" / "blues.00000.npy"
    spectrogram.parent.mkdir(parents=True)
    spectrogram.write_bytes(b"datos")
    local = tmp_path / "local"
    use_local_cache(str(local))
    assert os.environ["GENRIFY_CACHE"] == str(local)
    assert paths.cache_root() == local
    assert (local / "mel_prueba" / "blues" / "blues.00000.npy").read_bytes() == b"datos"


def test_local_cache_copies_only_the_requested_folders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Con folders solo se copian esas subcarpetas de la caché."""
    monkeypatch.setenv("GENRIFY_STORAGE", str(tmp_path / "drive"))
    monkeypatch.setenv("GENRIFY_CACHE", "")
    monkeypatch.delenv("GENRIFY_CACHE")
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    for folder in ("mel_usada", "mel_otra"):
        spectrogram = paths.data_dir() / "cache" / folder / "blues" / "blues.00000.npy"
        spectrogram.parent.mkdir(parents=True)
        spectrogram.write_bytes(b"datos")
    local = tmp_path / "local"
    use_local_cache(str(local), folders=["mel_usada"])
    assert (local / "mel_usada" / "blues" / "blues.00000.npy").exists()
    assert not (local / "mel_otra").exists()
    assert paths.cache_root() == local


def test_training_device_allows_cpu_outside_colab() -> None:
    """En local se puede entrenar en la CPU."""
    check_training_device(torch.device("cpu"))


def test_training_device_rejects_cpu_in_colab(monkeypatch: pytest.MonkeyPatch) -> None:
    """En Colab sin GPU el entrenamiento se para con un mensaje claro en lugar de ir lento."""
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    with pytest.raises(RuntimeError, match="GPU"):
        check_training_device(torch.device("cpu"))
    check_training_device(torch.device("cuda"))


def test_flush_drive_does_nothing_outside_colab() -> None:
    """Fuera de Colab no hay Drive que sincronizar."""
    flush_drive()


def test_flush_drive_unmounts_in_colab(monkeypatch: pytest.MonkeyPatch) -> None:
    """En Colab se llama a flush_and_unmount para que Drive suba lo pendiente."""
    calls = []
    drive = types.SimpleNamespace(flush_and_unmount=lambda: calls.append("flush"))
    colab = types.ModuleType("google.colab")
    colab.drive = drive
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr(environment, "in_colab", lambda: True)
    flush_drive()
    assert calls == ["flush"]
