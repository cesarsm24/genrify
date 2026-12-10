# 2. Datos

Genrify trabaja con GTZAN, el conjunto de referencia en clasificación de géneros musicales. Es pequeño y tiene defectos conocidos, así que la forma de dividirlo pesa tanto como el modelo. Este capítulo describe el conjunto, la división usada y cómo se pasa del audio a la entrada de la red.

## 2.1. GTZAN

GTZAN lo publicaron Tzanetakis y Cook en 2002. Tiene 1.000 fragmentos de 30 s, 100 por cada uno de sus diez géneros, en WAV mono a 22.050 Hz. Se descarga con `uv run poe download-data` desde la copia de Hugging Face (`marsyas/gtzan`), con la revisión y la huella SHA-256 del archivo fijadas en el código.

| Dato | Valor |
|---|---|
| Fragmentos | 1.000 de 30 s, 999 legibles |
| Géneros | Blues, clásica, country, disco, hip-hop, jazz, metal, pop, reggae y rock |
| Formato | WAV mono, PCM de 16 bits a 22.050 Hz |
| Licencia | Sin licencia explícita en ninguna copia. Uso académico habitual |

Al descargarlo se comprueba que cada género tiene 100 archivos y que todos están a 22.050 Hz. El único que no se puede leer es `jazz.00054.wav`, dañado en todas las copias revisadas, de modo que el código lo deja fuera y jazz se queda con 99 fragmentos.

## 2.2. Defectos conocidos y división filtrada

Sturm analizó GTZAN en 2013 y documentó fragmentos repetidos, etiquetas dudosas, muchos fragmentos del mismo artista dentro de un género y algunas grabaciones distorsionadas. Con una división aleatoria, fragmentos casi iguales o del mismo artista caen a la vez en entrenamiento y en test, y la accuracy sale inflada.

Por eso se usa la división filtrada de Kereliuk, Sturm y Larsen (2015). Quita 70 fragmentos (réplicas exactas, réplicas de la misma grabación y fragmentos distorsionados) y reparte el resto de forma que ningún artista aparece en dos particiones. Las listas están en `configs/particiones/gtzan_filtrada/`, copiadas sin cambios del repositorio de los autores.

<!-- tabla:particiones -->

| Género | Entrenamiento | Validación | Test |
|---|---:|---:|---:|
| Blues | 46 | 23 | 31 |
| Clásica | 48 | 20 | 31 |
| Country | 45 | 23 | 30 |
| Disco | 42 | 22 | 29 |
| Hip-hop | 47 | 18 | 27 |
| Jazz | 42 | 17 | 27 |
| Metal | 44 | 20 | 27 |
| Pop | 41 | 13 | 30 |
| Reggae | 43 | 17 | 26 |
| Rock | 44 | 24 | 32 |
| **Total** | **442** | **197** | **290** |

<!-- /tabla:particiones -->

<p align="center"><em>Tabla 2.1. Fragmentos de cada género en cada partición, sin el archivo dañado.</em></p>

<p align="center">
  <img src="../figuras/datos_particiones.png" alt="Fragmentos por género y partición" width="860">
</p>
<p align="center"><em>Figura 2.1. Reparto de los géneros en las tres particiones de la división filtrada.</em></p>

Como la división se hizo por artista, los géneros no están equilibrados dentro de cada partición. En validación, pop tiene 13 fragmentos y rock 24. Por eso, además de la accuracy, se da el F1 macro, que pesa igual cada género.

El conjunto es pequeño para una red profunda. Con 442 canciones de entrenamiento una red grande puede memorizarlas, y con 197 de validación cada canción vale medio punto de accuracy. Las dos cosas condicionan el método del [capítulo 3](03_metodo.md).

## 2.3. Del audio al espectrograma

La red no recibe la onda sino un espectrograma mel en decibelios. Es una imagen con el tiempo en horizontal y la frecuencia en vertical, en escala mel, más fina en graves que en agudos, como el oído.

<p align="center">
  <img src="../figuras/datos_espectrogramas.png" alt="Espectrograma mel de un fragmento de cada género" width="860">
</p>
<p align="center"><em>Figura 2.2. Espectrograma mel de los primeros 10 s de un fragmento de entrenamiento de cada género.</em></p>

Cada fragmento se procesa así:

1. Se carga en mono y se remuestrea a la frecuencia del modelo.
2. Se calcula el espectrograma mel del fragmento completo y se pasa a decibelios.
3. Se corta en trozos de unos 3 s que empiezan cada uno a mitad del anterior. Un fragmento de 30 s da 19 trozos, y lo que sobra al final se descarta.
4. Todos los trozos de un fragmento van a la misma partición, para que no haya fugas entre entrenamiento y evaluación.

Hay dos entradas distintas, porque CNN14 exige la de su preentrenamiento.

| Parámetro | CNN propia y ResNet-18 | CNN14 |
|---|---|---|
| Frecuencia de muestreo | 22.050 Hz | 32.000 Hz |
| Ventana y salto | 2.048 y 512 muestras | 1.024 y 320 muestras |
| Bandas mel | 128, de 0 a 11.025 Hz | 64, de 50 a 14.000 Hz |
| Escala en dB | Máximo del fragmento en 0 dB y 80 dB de rango | Escala absoluta, sin recorte |
| Normalización | Media y desviación de entrenamiento | La de la primera capa de CNN14, aprendida en AudioSet |
| Trozo de 3 s | 128 x 129 | 64 x 300 |

<p align="center"><em>Tabla 2.2. Parámetros del espectrograma de cada modelo, tomados de <code>configs/base.yaml</code> y <code>configs/e3_cnn14_frozen.yaml</code>.</em></p>

Los espectrogramas se calculan una vez con `uv run poe prepare-data` y se guardan en `datos/cache/`. Durante el entrenamiento cada trozo se lee del disco al pedirlo, así que el conjunto completo nunca está en memoria. Con 8 GB de RAM es lo que permite entrenar en el portátil.

| Partición | Fragmentos | Trozos |
|---|---:|---:|
| Entrenamiento | 442 | 8.398 |
| Validación | 197 | 3.743 |
| Test | 290 | 5.510 |

<p align="center"><em>Tabla 2.3. Trozos de 3 s de cada partición.</em></p>

## 2.4. Límites del conjunto

- Solo hay diez géneros occidentales. Reggaetón, electrónica, trap o flamenco no existen para el modelo.
- Las grabaciones son de una época concreta, y la producción actual puede sonar distinta.
- Con tan pocos ejemplos, las diferencias pequeñas entre modelos pueden deberse al azar. El protocolo del [capítulo 3](03_metodo.md) tiene esto en cuenta.

La ficha completa del conjunto está en [`docs/ficha_datos.md`](../docs/ficha_datos.md) y el código que lo explora en [`notebooks/01_datos.ipynb`](../notebooks/01_datos.ipynb).

---

<p align="center">
  <a href="01_introduccion.md">← 1. Introducción</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="../README.md#memoria">Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="03_metodo.md">3. Método →</a>
</p>
