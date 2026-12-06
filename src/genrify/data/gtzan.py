"""Géneros y estructura del conjunto de datos GTZAN.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

from genrify import paths

# Claves internas de los diez géneros, en orden alfabético. El orden fija el índice de cada
# clase en la salida de la red y coincide con el de figures.GENRE_COLORS.
GENRES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]

CLIPS_PER_GENRE = 100

# Particiones en el orden en que se usan.
PARTITIONS = ("train", "valid", "test")

# División filtrada por defecto (Kereliuk, Sturm y Larsen, 2015).
DEFAULT_SPLIT = "gtzan_filtrada"

# Fragmentos que no se pueden leer en ninguna copia conocida de GTZAN. Se quitan al leer la
# división, sin tocar las listas originales de configs/particiones/.
CORRUPT_CLIPS = frozenset({"jazz/jazz.00054.wav"})


def read_split(name: str = DEFAULT_SPLIT, skip_corrupt: bool = True) -> dict[str, list[str]]:
    """Lee una división guardada en configs/particiones/.

    Cada archivo de texto tiene una línea por fragmento con su ruta relativa a la carpeta de
    GTZAN, por ejemplo blues/blues.00029.wav.

    Args:
        name: Nombre de la carpeta de la división.
        skip_corrupt: Quita los fragmentos de CORRUPT_CLIPS. Con False se obtienen las listas
            tal cual se publicaron.

    Returns:
        Rutas relativas de los fragmentos de cada partición.
    """
    folder = paths.SPLITS_DIR / name
    split = {}
    for partition in PARTITIONS:
        lines = (folder / f"{partition}.txt").read_text(encoding="utf-8").splitlines()
        clips = [line.strip() for line in lines if line.strip()]
        if skip_corrupt:
            clips = [clip for clip in clips if clip not in CORRUPT_CLIPS]
        split[partition] = clips
    return split


def genre_of(clip: str) -> str:
    """Devuelve el género de un fragmento a partir de su ruta relativa."""
    return clip.split("/")[0]


def label_of(clip: str) -> int:
    """Devuelve el índice de clase de un fragmento, según el orden de GENRES."""
    return GENRES.index(genre_of(clip))
