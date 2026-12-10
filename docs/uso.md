# Uso

Todas las órdenes se lanzan desde la raíz del repositorio y funcionan igual en macOS, Linux y Windows.

- [Tareas de desarrollo](#tareas-de-desarrollo)
- [Experimentos](#experimentos)
- [Notebooks](#notebooks)
- [Configuración](#configuración)
- [Pesos publicados](#pesos-publicados)
- [Tablas de la memoria](#tablas-de-la-memoria)
- [Demo](#demo)

## Tareas de desarrollo

| Orden | Qué hace |
|---|---|
| `uv run poe install` | Instala el entorno y los hooks de pre-commit |
| `uv run poe check` | Formato, estilo y tests, como en la CI |
| `uv run poe format` | Formatea el código y corrige lo automático |
| `uv run poe download-data` | Descarga y comprueba GTZAN en `datos/gtzan/` |
| `uv run poe prepare-data` | Calcula los espectrogramas y los guarda en `datos/cache/` (unos 30 s y 590 MB) |
| `uv run poe download-models` | Descarga y comprueba los pesos publicados del modelo final en `modelos/` |
| `uv run poe demo` | Abre la demo de Gradio en local |
| `uv run poe docs` | Rellena las tablas de la memoria y del README desde `resultados/` |
| `uv run poe lint` | Solo errores y estilo |
| `uv run poe test` | Solo los tests |

`uv run poe` sin argumentos muestra la lista.

## Experimentos

Cada experimento se describe en un archivo de `configs/` y se lanza sin tocar el código.

```bash
uv run genrify train configs/e1_simple_cnn.yaml
```

La orden entrena la configuración una vez por cada semilla de la clave `seeds` (42, 43 y 44 en `base.yaml`), aunque ya estuviera entrenada. Cada ejecución deja sus pesos en `modelos/` (fuera de git), su historial por época en `resultados/<config>_s<semilla>.csv` y una fila con la accuracy y el F1 macro por canción en validación en `resultados/resumen.csv`, junto con el config, la semilla y el commit usados. Los notebooks leen esos resultados y generan las tablas y figuras, con la media y la desviación típica de las semillas.

Para entrenar una sola semilla o hacer una prueba rápida con pocas épocas:

```bash
uv run genrify train configs/e1_simple_cnn.yaml --seed 42
```

```bash
uv run genrify train configs/e1_simple_cnn.yaml --seed 42 --epochs 2
```

Para evaluar en test los pesos ya entrenados de una configuración, con cada una de sus semillas:

```bash
uv run genrify evaluate configs/e5_frozen_all.yaml
```

Comprueba que los pesos se entrenaron con el YAML actual, añade la fila de la partición a `resultados/resumen.csv` y guarda la probabilidad de cada género para cada canción en `resultados/<config>_s<semilla>_test.csv`. Con `--split valid` evalúa validación y con `--seed` una sola semilla. El test se pasa una sola vez, a la configuración elegida en validación.

## Notebooks

Los experimentos están en `notebooks/`, numerados en el orden en que se ejecutan y guardados con sus salidas, así que los resultados se ven sin volver a entrenar.

El número indica el orden de ejecución y, detrás, los experimentos de la [memoria](../memoria/03_metodo.md) que recoge cada notebook (`02_e1_...` es E1). `01_datos` prepara y explora los datos y no corresponde a ningún experimento. E2 y E3, y E4 y E5, comparten notebook porque se comparan en la misma tabla.

| Notebook | Experimento | Produce |
|---|---|---|
| [`01_datos`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/01_datos.ipynb) | Exploración de GTZAN, división y espectrogramas | `datos_particiones` y `datos_espectrogramas` |
| [`02_e1_cnn_cero`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/02_e1_cnn_cero.ipynb) | E1 | Curvas de aprendizaje, variación entre semillas, recall por género y matriz de confusión |
| [`03_e2_e3_transfer`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/03_e2_e3_transfer.ipynb) | E2 y E3 | Tabla comparativa, curvas de aprendizaje, recall por género y matriz de confusión |
| [`04_e4_e5_ajustes`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/04_e4_e5_ajustes.ipynb) | E4 y E5 | Tabla y figura de hiperparámetros, curvas de aprendizaje y configuración elegida. Data augmentation de E5 con figura de ejemplos aumentados, tabla, curvas y configuración final |
| [`05_e6_evaluacion`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/05_e6_evaluacion.ipynb) | E6 | Accuracy y F1 en test frente a validación, métricas por género, matriz de confusión, curvas ROC y canciones que fallan las tres semillas |
| [`06_e7_explicabilidad`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/06_e7_explicabilidad.ipynb) | E7 | Mapas Grad-CAM de un trozo de cada género y de los errores de rock que van a blues, reparto de la importancia SHAP por frecuencia y comparación de los dos métodos |

### Entrenar o leer

Cada configuración se entrena con las tres semillas de `configs/base.yaml`. Los notebooks de experimentos solo entrenan las semillas que no tienen pesos entrenados con la configuración actual del YAML (`genrify.cli.pending_seeds`). Si el YAML cambia, vuelven a entrenar todas. Un cambio en el código sin tocar el YAML no se detecta y obliga a entrenar a mano con `uv run genrify train`.

### Local y Colab

Cada notebook empieza con la misma celda de preparación. En local no hace nada, porque los datos se preparan antes con `uv run poe download-data` y `uv run poe prepare-data`, y los pesos del modelo final con `uv run poe download-models`. En Colab hace lo siguiente:

1. Clona el repositorio en `/content/genrify` e instala el paquete.
2. Monta Google Drive y fija `GENRIFY_STORAGE` en `MyDrive/genrify`.
3. Descarga GTZAN y calcula los espectrogramas si aún no están en Drive. El comprimido se descarga en el disco local de Colab, más rápido que Drive, y se borra al descomprimirlo.
4. En los notebooks 05 y 06, descarga los pesos publicados del modelo final si aún no están en Drive (`genrify.weights.download_models`). Así se pueden ejecutar sin haber entrenado nada.
5. Copia la caché de espectrogramas de Drive al disco local de Colab (`environment.use_local_cache`) y entrena leyendo de allí. Leídos desde Drive, los miles de trozos de cada época hacen que el entrenamiento vaya lento y llegue a quedarse parado.

La última celda de los notebooks 04, 05 y 06 llama a `environment.flush_drive`, que termina de subir a Drive los pesos y resultados y lo desmonta. Conviene esperar a que acabe antes de cerrar la sesión. El entrenamiento se para con un error si Colab no tiene GPU, pero leer resultados y generar figuras funciona también en CPU.

Datos, caché, pesos, resultados y figuras quedan en `MyDrive/genrify`, así que se conservan entre sesiones.

Un mismo notebook puede entrenar unas configuraciones en local y otras en Colab. Como cada lado solo ve sus propias carpetas, los archivos se copian a mano entre la copia local y `MyDrive/genrify`.

- Antes de abrir en Colab un notebook con configuraciones ya entrenadas en local, se suben a Drive sus pesos de `modelos/` y la carpeta `resultados/`. Así `pending_seeds` las da por entrenadas y no se repiten en otra GPU.
- Lo que se entrena en Colab se incorpora al repositorio bajando de Drive sus pesos, su historial por época de `resultados/` y sus figuras. Las filas nuevas de `resultados/resumen.csv` se añaden al archivo local, sin sustituirlo entero, para no perder las de las configuraciones entrenadas en local. Después el notebook se ejecuta en local de principio a fin, ya sin nada pendiente, y se hace commit.

El nombre de cada notebook en la tabla abre su versión de la rama `develop` en Colab.

## Configuración

Cada experimento tiene un archivo YAML en `configs/` con todos sus parámetros. Para lanzar una variante se copia y se cambia un único valor, sin tocar el código.

### base.yaml

Valores comunes a todos los experimentos. Las claves van en inglés y están fijadas por `tests/test_configs.py`, así que añadir o quitar una clave obliga a actualizar el test.

| Clave | Valor | Qué controla |
|---|---|---|
| `seeds` | [42, 43, 44] | Semillas de Python, NumPy y PyTorch. Cada configuración se entrena una vez por semilla |
| `audio.sample_rate` | 22050 | Frecuencia de muestreo en Hz |
| `audio.chunk_seconds` | 3.0 | Duración de cada trozo que ve la red |
| `audio.chunk_overlap` | 0.5 | Solape entre trozos, como fracción de su duración |
| `spectrogram.n_fft` | 2048 | Tamaño de la ventana en muestras |
| `spectrogram.hop_length` | 512 | Salto entre ventanas en muestras |
| `spectrogram.n_mels` | 128 | Número de bandas mel |
| `spectrogram.f_min`, `f_max` | 0 y 11025 | Rango de frecuencias en Hz |
| `spectrogram.top_db` | 80 | Rango dinámico máximo en dB |
| `loader.batch_size` | 32 | Trozos por lote |
| `loader.num_workers` | 2 | Procesos que preparan los lotes |
| `training.epochs` | 30 | Épocas máximas, en las que se reparte el decaimiento coseno |
| `training.learning_rate` | 0.001 | Tasa inicial de AdamW, con decaimiento coseno |
| `training.weight_decay` | 0.0001 | Penalización de los pesos |
| `training.label_smoothing` | 0.1 | Suavizado de las etiquetas |
| `training.patience` | null | Épocas sin mejorar antes de parar. Vacío entrena todas las épocas y se queda con la mejor |
| `device` | auto | CUDA, MPS o CPU, elegido por `environment.py` |

### Archivos de cada experimento

Cada experimento hereda de `base.yaml` y solo escribe lo que cambia. El nombre del archivo empieza por el identificador del experimento.

| Archivo | Experimento | Qué cambia respecto a `base.yaml` |
|---|---|---|
| `e1_simple_cnn.yaml` | E1 | CNN propia desde cero |
| `e2_resnet_frozen.yaml` | E2 | ResNet-18 de ImageNet congelada, solo se entrena la capa final |
| `e2_resnet_fine_tuned.yaml` | E2 | ResNet-18 de ImageNet con ajuste fino de todas las capas y tasa de aprendizaje 0,0001 |
| `e3_cnn14_frozen.yaml` | E3 | CNN14 de AudioSet congelada, con su propia entrada (32 kHz, 64 bandas y escala absoluta en dB) |
| `e3_cnn14_fine_tuned.yaml` | E3 | CNN14 de AudioSet con ajuste fino de todas las capas, su propia entrada y tasa de aprendizaje 0,0001 |

Los archivos de E4 heredan de `e3_cnn14_frozen.yaml`, la mejor configuración de E3, y cada uno cambia un solo valor.

| Archivo | Qué cambia respecto a `e3_cnn14_frozen.yaml` |
|---|---|
| `e4_lr_00001.yaml` | Tasa de aprendizaje 0,0001 en lugar de 0,001 |
| `e4_lr_001.yaml` | Tasa de aprendizaje 0,01 |
| `e4_chunk_5s.yaml` | Trozos de 5 s en lugar de 3 s |
| `e4_chunk_10s.yaml` | Trozos de 10 s, la duración de los clips de AudioSet |
| `e4_dropout_02.yaml` | Dropout del embedding 0,2 en lugar de 0,5 |
| `e4_dropout_07.yaml` | Dropout del embedding 0,7 |

E4 mantiene `e3_cnn14_frozen.yaml`. Los archivos de E5 heredan de ella o del ajuste fino de E3 y añaden la sección `augmentation`, que solo afecta a los trozos de entrenamiento.

| Archivo | Hereda de | Qué añade |
|---|---|---|
| `e5_frozen_crop.yaml` | `e3_cnn14_frozen.yaml` | Recortes aleatorios |
| `e5_frozen_spec_augment.yaml` | `e3_cnn14_frozen.yaml` | SpecAugment |
| `e5_frozen_mixup.yaml` | `e3_cnn14_frozen.yaml` | Mixup |
| `e5_frozen_all.yaml` | `e3_cnn14_frozen.yaml` | Las tres técnicas |
| `e5_fine_tuned_all.yaml` | `e3_cnn14_fine_tuned.yaml` | Las tres técnicas |

La sección `augmentation` es opcional. Sin ella no se aplica nada, así que las configuraciones de E1 a E4 no cambian ni cuentan como desfasadas. Los valores de SpecAugment y mixup son los del código original de PANNs.

| Clave | Valor en E5 | Qué controla |
|---|---|---|
| `augmentation.random_crop` | true | Cada trozo empieza en una columna al azar de su fragmento |
| `augmentation.spec_augment.time_masks`, `time_width` | 2 y 64 | Franjas de tiempo tapadas y su anchura máxima en columnas |
| `augmentation.spec_augment.freq_masks`, `freq_width` | 2 y 8 | Franjas de bandas mel tapadas y su anchura máxima |
| `augmentation.mixup_alpha` | 1.0 | Parámetro de la Beta de la que sale la proporción de mezcla |

E3 cambia también el espectrograma, porque la primera capa de CNN14 normaliza exactamente 64 bandas con la estadística de AudioSet. Sus valores son los del código original de PANNs y usan tres claves opcionales que `base.yaml` no tiene.

| Clave opcional | Valor en E3 | Qué controla |
|---|---|---|
| `spectrogram.reference` | 1.0 | Potencia que corresponde a 0 dB. Sin ella, el máximo de cada fragmento queda en 0 dB |
| `spectrogram.pad_mode` | reflect | Relleno de los bordes antes de la STFT. Sin ella, ceros |
| `spectrogram.normalize` | false | Si es false, no se normaliza con la estadística de entrenamiento |

```yaml
base: base.yaml
experiment: e1
model: simple_cnn
```

### demo.yaml

Parámetros de la app de `demo/`. No hereda de `base.yaml`, porque la configuración del modelo viaja dentro de su archivo de pesos.

| Clave | Valor | Qué controla |
|---|---|---|
| `weights` | e5_frozen_all_s42.pt | Pesos de `modelos/` que usa la demo, los de la primera semilla de la configuración elegida |
| `max_seconds` | 30 | Segundos que se analizan. De un audio más largo se toman los centrales |
| `examples.partition` | test | Partición de la que salen los ejemplos |
| `examples.per_genre` | 1 | Ejemplos por género |
| `examples.seed` | 42 | Semilla que fija qué ejemplos salen y en qué orden |
| `device` | auto | CUDA, MPS o CPU, elegido por `environment.py` |
| `cache_seconds` | 3600 | Tiempo tras el que se borran las copias temporales de los audios. Al cerrar la demo se borran todas |
| `server_port` | 7860 | Puerto local de la app |

### models.yaml

Pesos publicados en la release `modelos-v1` de GitHub, que descarga `uv run poe download-models`. No hereda de `base.yaml`.

| Clave | Qué contiene |
|---|---|
| `release` | Dirección de los archivos de la release |
| `files` | Nombre de cada archivo y su SHA-256. Son las tres semillas de `e5_frozen_all` en su versión reducida, solo con el clasificador entrenado |

### particiones/

Divisiones fijas de GTZAN en entrenamiento, validación y test. Se usa la filtrada de Kereliuk, Sturm y Larsen (2015), descrita en el [capítulo 2 de la memoria](../memoria/02_datos.md). Las listas están en `configs/particiones/gtzan_filtrada/`, copiadas sin cambios del repositorio de los autores.

### Carga

```python
from genrify.config import load_config

config = load_config("base.yaml")
```

`load_config` busca el archivo tal cual, desde la raíz del repositorio o dentro de `configs/`, aplica la herencia y añade la clave `name` con el nombre del archivo.

## Pesos publicados

Los pesos del modelo final no hace falta entrenarlos. Se descargan con:

```bash
uv run poe download-models
```

La tarea lee `configs/models.yaml`, baja a `modelos/` los archivos de la release `modelos-v1` de GitHub que falten y comprueba su SHA-256. Un archivo que ya esté en `modelos/` no se descarga ni se sustituye. Son las tres semillas de `e5_frozen_all`, en su versión reducida. En CNN14 congelada solo se entrena el clasificador final, así que el archivo guarda solo esa capa, unos 80 KB en lugar de 300 MB, y al cargarlo se completa con los pesos de AudioSet, que la tarea baja también de Zenodo. Con ellos funcionan la demo y los notebooks 05 y 06.

La versión reducida se genera desde los pesos completos con:

```bash
uv run genrify export configs/e5_frozen_all.yaml
```

Guarda un archivo por semilla en `modelos/publicar/` y escribe su SHA-256 en el registro. Antes de guardarlo comprueba que, completado, tiene exactamente los mismos tensores que el original.

## Tablas de la memoria

```bash
uv run poe docs
```

Rellena las tablas de `memoria/` y del README desde `resultados/`, entre las marcas `<!-- tabla:... -->` de cada archivo. Con `--check` solo comprueba que están al día.

## Demo

```bash
uv run poe demo
```

Abre la app de Gradio en http://127.0.0.1:7860. Funciona sin conexión, porque lee los pesos de `modelos/` y los ejemplos de `datos/gtzan`. El modelo y los ejemplos se eligen en `configs/demo.yaml`. Sin GTZAN en el disco la app solo analiza audios propios, sin ejemplos ni juego.

La pestaña **Analizar una canción** clasifica un ejemplo, que se analiza al elegirlo, o un audio propio, con el botón Analizar. De un audio largo se toman los 30 s centrales. Se ve el género de la canción, la probabilidad de cada género, el espectrograma con el género de cada trozo debajo y el detalle del trozo que se elija con el deslizador, con el mapa Grad-CAM del género que la red le asigna. En claro aparecen las zonas del espectrograma que más pesan en esa decisión.

La pestaña **Adivinar el género** hace sonar 3 s de un ejemplo al azar. El público elige un género y la demo muestra su respuesta, la del modelo y el género real, con un marcador de aciertos.
