# configs

Un archivo YAML por experimento con todos sus parámetros. Para lanzar una variante se copia y se cambia un único valor, sin tocar el código.

## base.yaml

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

## Experimentos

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

## demo.yaml

Parámetros de la app de `demo/`. No hereda de `base.yaml`, porque la configuración del modelo viaja dentro de su archivo de pesos.

| Clave | Valor | Qué controla |
|---|---|---|
| `weights` | e5_frozen_all_s42.pt | Pesos de `modelos/` que usa la demo, los de la primera semilla de la configuración elegida |
| `max_seconds` | 30 | Segundos que se analizan. De un audio más largo se toman los centrales |
| `examples.partition` | test | Partición de la que salen los ejemplos |
| `examples.per_genre` | 1 | Ejemplos por género |
| `examples.seed` | 42 | Semilla que fija qué ejemplos salen y en qué orden |
| `device` | auto | CUDA, MPS o CPU, elegido por `environment.py` |
| `server_port` | 7860 | Puerto local de la app |

## models.yaml

Pesos publicados en la release `modelos-v1` de GitHub, que descarga `uv run poe download-models`. No hereda de `base.yaml`.

| Clave | Qué contiene |
|---|---|
| `release` | Dirección de los archivos de la release |
| `files` | Nombre de cada archivo y su SHA-256. Son las tres semillas de `e5_frozen_all` en su versión reducida, solo con el clasificador entrenado |

## slides.yaml

Parámetros de la presentación (`presentacion/slides.py`). No hereda de `base.yaml`.

| Clave | Valor | Qué controla |
|---|---|---|
| `weights` | e1_simple_cnn_s42.pt | Pesos con los que se calcula el ejemplo de la diapositiva del proceso |
| `example` | metal/metal.00016.wav | Canción de validación del ejemplo, en la que E1 acierta todos los trozos |
| `chosen` | configs/e5_frozen_all.yaml | Configuración elegida en validación al cerrar E5, que se destaca en su gráfica |
| `max_seconds` | 30 | Segundos que se analizan del ejemplo |
| `vote_top` | 3 | Géneros que se muestran en la votación del ejemplo |
| `output` | presentacion/presentacion.html | Archivo que se genera |

## particiones/

Divisiones fijas de GTZAN en entrenamiento, validación y test. Se usa la filtrada de Kereliuk, Sturm y Larsen (2015), descrita en [`particiones/README.md`](particiones/README.md).

## Carga

```python
from genrify.config import load_config

config = load_config("base.yaml")
```

`load_config` busca el archivo tal cual, desde la raíz del repositorio o dentro de `configs/`, aplica la herencia y añade la clave `name` con el nombre del archivo.
