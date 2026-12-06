"""Géneros y estructura del conjunto de datos GTZAN.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT
"""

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
