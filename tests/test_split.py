"""Comprobaciones de la división filtrada de GTZAN.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

import re

from genrify.data.gtzan import CORRUPT_CLIPS, GENRES, PARTITIONS, genre_of, label_of, read_split

# Tamaños publicados por Kereliuk, Sturm y Larsen (2015).
EXPECTED_SIZES = {"train": 443, "valid": 197, "test": 290}
CLIP_PATTERN = re.compile(r"([a-z]+)/\1\.\d{5}\.wav")


def test_original_split_has_published_sizes() -> None:
    """Las listas guardadas tienen el número de fragmentos del artículo."""
    split = read_split(skip_corrupt=False)
    assert {p: len(split[p]) for p in PARTITIONS} == EXPECTED_SIZES


def test_corrupt_clips_are_skipped_by_default() -> None:
    """Por defecto se quita jazz.00054 y entrenamiento se queda con 442 fragmentos."""
    split = read_split()
    assert {p: len(split[p]) for p in PARTITIONS} == {"train": 442, "valid": 197, "test": 290}
    assert not CORRUPT_CLIPS & {clip for clips in split.values() for clip in clips}


def test_partitions_do_not_overlap() -> None:
    """Ningún fragmento aparece dos veces, ni dentro de una partición ni entre particiones."""
    clips = [clip for partition in read_split().values() for clip in partition]
    assert len(clips) == len(set(clips))


def test_clips_are_well_formed_and_cover_all_genres() -> None:
    """Las rutas tienen la forma genero/genero.NNNNN.wav y hay diez géneros por partición."""
    for clips in read_split().values():
        assert all(CLIP_PATTERN.fullmatch(clip) for clip in clips)
        assert {genre_of(clip) for clip in clips} == set(GENRES)


def test_label_follows_genre_order() -> None:
    """El índice de clase sale del orden alfabético de GENRES."""
    assert label_of("blues/blues.00000.wav") == 0
    assert label_of("rock/rock.00099.wav") == len(GENRES) - 1
