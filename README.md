<p align="center">
  <img src="docs/logo/genrify_horizontal_claro.svg" alt="Genrify" width="420">
</p>

<p align="center">
  Clasificación de géneros musicales con redes convolucionales y transfer learning sobre espectrogramas
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13-16182d" alt="Python 3.12 y 3.13">
  <img src="https://img.shields.io/badge/licencia-MIT-16182d" alt="Licencia MIT">
</p>

Proyecto final de la segunda parte de *Aprendizaje Automático y Aprendizaje Profundo* (Máster Universitario en Ingeniería Informática, Universidad de Extremadura, curso 2026/2027). Se centra en el Tema 4, con redes convolucionales, arquitecturas conocidas, transfer learning y ajuste fino.

## Contenido

- [Qué hace](#qué-hace)
- [Cómo funciona](#cómo-funciona)
- [Datos](#datos)
- [Experimentos](#experimentos)
- [Resultados](#resultados)
- [Demo](#demo)
- [Instalación y uso](#instalación-y-uso)
- [Estructura](#estructura)
- [Documentación](#documentación)
- [Referencias](#referencias)
- [Versiones](#versiones)

---

## Qué hace

A partir de una canción, Genrify dice su género musical trozo a trozo y enseña en qué partes del sonido se ha fijado para decidirlo.

---

## Cómo funciona

```
canción
   │
   ├─► espectrograma mel (una imagen del sonido)
   │
   ├─► trozos de pocos segundos
   │
   ├─► red convolucional ─► probabilidad de cada género por trozo
   │
   ├─► media de los trozos ─► género de la canción
   │
   └─► Grad-CAM y SHAP ─► qué ha mirado la red
```

1. **Del sonido a una imagen.** Cada canción se convierte en un espectrograma mel, con el tiempo en horizontal, los graves abajo y los agudos arriba.
2. **Una red aprende a reconocer esas imágenes.** Se compara una red convolucional sencilla entrenada desde cero con redes conocidas ya entrenadas.
3. **Transfer learning.** Como el conjunto de datos es pequeño, se adaptan redes preentrenadas con fotos (ImageNet) y con sonidos (AudioSet) en lugar de empezar de cero.

---

## Datos

**GTZAN**, el conjunto de referencia en clasificación de géneros musicales.

| Dato | Valor |
|---|---|
| Fragmentos | 1.000 de 30 segundos |
| Géneros | 10 (blues, clásica, country, disco, hip-hop, jazz, metal, pop, reggae y rock) |
| Por género | 100 fragmentos |
| Formato | WAV mono a 22.050 Hz |

GTZAN tiene defectos conocidos, como fragmentos repetidos, etiquetas dudosas y artistas que se repiten. Por eso se usa una división filtrada y por canción, de modo que ningún artista ni fragmento aparece a la vez en entrenamiento y en test. Los datos no se incluyen en el repositorio.

---

## Experimentos

| N.º | Experimento | Pregunta que responde |
|---|---|---|
| E1 | Red convolucional sencilla desde cero | ¿Cuánto se acierta sin ayuda? |
| E2 | ResNet-18 preentrenada con ImageNet, congelada y con ajuste fino | ¿Sirve lo aprendido con fotos? ¿Cuánto hay que reentrenar? |
| E3 | CNN14 preentrenada con AudioSet | ¿Es mejor transferir desde sonidos que desde fotos? |
| E4 | Hiperparámetros (tasa de aprendizaje, duración del trozo, dropout) | ¿Qué configuración funciona mejor? |
| E5 | Con y sin data augmentation (SpecAugment, mixup, recortes) | ¿Cuánto ayuda inventar variantes de los datos? |
| E6 | Matriz de confusión y análisis de errores | ¿Qué géneros confunde y por qué? |
| E7 | Grad-CAM y SHAP | ¿En qué se fija la red? |

Cada configuración se entrena con tres semillas y se da la media y la desviación típica, porque con 197 canciones en validación una sola ejecución no distingue una mejora real del ruido. Las comparaciones se hacen siempre sobre el conjunto de validación. El conjunto de test se usa una sola vez al final, con los modelos de las tres semillas de la configuración elegida. El detalle de cada experimento está en [`SPEC.md`](SPEC.md).

---

## Resultados

La tabla de esta sección se genera desde `resultados/resumen.csv` con `genrify.tables` a medida que terminan los experimentos. El formato de figuras, tablas y CSV está en [`docs/identidad_visual.md`](docs/identidad_visual.md), con un ejemplo completo en [`docs/ejemplos/`](docs/ejemplos/).

Resultados en validación, como media ± desviación típica de las semillas. El test se usa una sola vez al final, con la configuración elegida.

| Experimento | Modelo | Semillas | Accuracy por canción | F1 macro |
|---|---|---|---:|---:|
| E1 | CNN propia desde cero | 3 | 68,5 ± 2,2 % | 67,3 ± 2,3 % |
| E2 | ResNet-18 de ImageNet, congelada | 3 | 66,5 ± 1,3 % | 64,9 ± 1,3 % |
| E2 | ResNet-18 de ImageNet, ajuste fino | 3 | 68,9 ± 1,6 % | 67,9 ± 1,8 % |
| E3 | CNN14 de AudioSet, congelada | 3 | 77,8 ± 0,8 % | 77,4 ± 0,8 % |
| E3 | CNN14 de AudioSet, ajuste fino | 3 | 76,1 ± 1,0 % | 75,7 ± 0,8 % |
| E4 | CNN14 congelada, tasa de aprendizaje 0,0001 | 3 | 75,0 ± 0,3 % | 74,5 ± 0,4 % |
| E4 | CNN14 congelada, tasa de aprendizaje 0,01 | 3 | 78,5 ± 0,8 % | 77,8 ± 0,9 % |
| E4 | CNN14 congelada, trozos de 5 s | 3 | 78,5 ± 0,8 % | 78,0 ± 0,9 % |
| E4 | CNN14 congelada, trozos de 10 s | 3 | 77,5 ± 0,6 % | 77,1 ± 0,6 % |
| E4 | CNN14 congelada, dropout 0,2 | 3 | **78,9 ± 0,8 %** | **78,2 ± 0,9 %** |
| E4 | CNN14 congelada, dropout 0,7 | 3 | 77,3 ± 0,8 % | 76,8 ± 0,7 % |
| E5 | CNN14 congelada, recorte aleatorio | 3 | 78,3 ± 0,6 % | 78,0 ± 0,6 % |
| E5 | CNN14 congelada, SpecAugment | 3 | 78,5 ± 0,3 % | 77,9 ± 0,4 % |
| E5 | CNN14 congelada, mixup | 3 | 77,7 ± 0,5 % | 77,0 ± 0,5 % |
| E5 | CNN14 congelada, las tres técnicas | 3 | 78,7 ± 0,0 % | 77,9 ± 0,4 % |
| E5 | CNN14 con ajuste fino, las tres técnicas | 3 | 76,7 ± 0,9 % | 75,9 ± 1,1 % |

Cada variante de E4 cambia un solo valor de E3 congelada, que usa una tasa de aprendizaje de 0,001, trozos de 3 s y un dropout de 0,5. La configuración elegida sigue siendo la de E3 congelada, porque ninguna variante supera su media por más de la desviación típica combinada de las dos.

E5 aplica la data augmentation solo a los trozos de entrenamiento y sigue la misma regla. Solo la pasan las tres técnicas juntas sobre CNN14 congelada, con 0,85 puntos más y un umbral de 0,77. Es la configuración que se evalúa en test.

Resultado en test (E6) de la configuración elegida, CNN14 congelada con las tres técnicas de data augmentation.

| Partición | Canciones | Semillas | Accuracy por canción | F1 macro |
|---|---:|---|---:|---:|
| Validación | 197 | 3 | 78,7 ± 0,0 % | 77,9 ± 0,4 % |
| Test | 290 | 3 | **80,7 ± 0,7 %** | **80,2 ± 0,8 %** |

El test sale dos puntos por encima de validación, menos que el error de muestreo de una accuracy con 290 canciones (unos 2,3 puntos). Clásica, jazz, metal y hip-hop superan el 85 % de F1. Rock es el género que más falla, con un 43,8 % de recall, y se confunde sobre todo con blues (22,9 % de sus canciones) y metal (11,5 %). El pop acaba en disco en un 18,9 % de los casos. De las 49 canciones que fallan las tres semillas, 41 reciben de las tres el mismo género equivocado, porque las tres comparten el embedding de CNN14 congelada.

E7 explica el modelo de la primera semilla con Grad-CAM y SHAP. Grad-CAM muestra que la red se fija en momentos concretos de cada trozo, como golpes y ataques de notas. Según SHAP, el rango de 50 a 250 Hz es el de más importancia en los diez géneros, con entre el 28 y el 45 % del total, sobre todo en hip-hop, disco y clásica. La demo dibuja el mapa Grad-CAM de cualquier trozo.

---

## Demo

App en Gradio para subir una canción y ver el género detectado a lo largo del tiempo, junto con el mapa de calor de lo que ha mirado la red. Incluye un modo de juego para votar el género antes de ver la respuesta de la red.

Para probarla basta con clonar el repositorio y bajar los pesos del modelo final, sin entrenar nada:

```bash
git clone https://github.com/cesarsm24/genrify.git
```

```bash
cd genrify
```

```bash
uv sync
```

```bash
uv run poe download-models
```

```bash
uv run poe demo
```

`download-models` baja el clasificador entrenado de la [release `modelos-v1`](https://github.com/cesarsm24/genrify/releases/tag/modelos-v1) (unos 80 KB por semilla) y los pesos de CNN14 de AudioSet desde Zenodo (327 MB), y comprueba la huella de cada archivo. La app se abre en http://127.0.0.1:7860 y analiza audios propios. Con GTZAN descargado (`uv run poe download-data`, 1,23 GB) aparecen además los diez ejemplos y el juego, y los notebooks 05 y 06 se pueden volver a ejecutar para obtener las mismas cifras de test, Grad-CAM y SHAP.

---

## Instalación y uso

Requiere [uv](https://docs.astral.sh/uv/). Funciona en macOS, Linux, Windows y Google Colab.

```bash
uv run poe install
```

```bash
uv run poe check
```

La instalación detallada de cada sistema está en [`docs/instalacion.md`](docs/instalacion.md) y los comandos en [`docs/uso.md`](docs/uso.md).

---

## Estructura

```
genrify/
├── src/genrify/       código (datos, modelos, entrenamiento, explicabilidad)
├── tests/             pruebas automáticas con pytest
├── notebooks/         experimentos numerados
├── configs/           un archivo por experimento y la división fija de GTZAN
├── resultados/        métricas en CSV
├── figuras/           gráficas para la memoria y la presentación
├── demo/              app de Gradio
├── memoria/           memoria en LaTeX
├── presentacion/      diapositivas
└── docs/              instalación, uso, identidad visual, glosario y créditos
```

Los datos de audio, los espectrogramas y los pesos entrenados quedan fuera del repositorio. Cada carpeta tiene su propio `README.md`.

---

## Documentación

| Documento | Contenido |
|---|---|
| [`SPEC.md`](SPEC.md) | Requisitos, experimentos y cuándo se da por terminada cada pieza |
| [`CHANGELOG.md`](CHANGELOG.md) | Avances y decisiones tomadas |
| [`docs/`](docs/) | Instalación, uso, identidad visual, fichas de datos y de modelo, glosario y créditos |
| [`AGENTS.md`](AGENTS.md) | Normas de trabajo para agentes de IA |
| [`LICENSE`](LICENSE) | Licencia MIT del código |

---

## Referencias

- G. Tzanetakis y P. Cook. *Musical genre classification of audio signals*. IEEE Transactions on Speech and Audio Processing, 2002.
- B. L. Sturm. *The GTZAN dataset: its contents, its faults, their effects on evaluation, and the future use*. 2013.
- Q. Kong et al. *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2020.
- K. He et al. *Deep Residual Learning for Image Recognition*. CVPR, 2016.

Los créditos y licencias de datos, modelos y librerías están en [`docs/creditos.md`](docs/creditos.md).

---

## Versiones

| Versión | Fecha | Cambios principales |
|---|---|---|
| Sin publicar | | Documentación, CI en tres sistemas, multiplataforma, identidad visual y plantilla de la memoria |
| 0.1.0 | 6 de diciembre de 2026 | Estructura inicial y entorno con uv |

El detalle de cada versión está en el [`CHANGELOG.md`](CHANGELOG.md).

---

<p align="center">
  César Sánchez Montes, Universidad de Extremadura, 2026/2027
</p>
