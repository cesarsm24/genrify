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

```yaml
base: base.yaml
experiment: e1
model: simple_cnn
```

## particiones/

Divisiones fijas de GTZAN en entrenamiento, validación y test. Se usa la filtrada de Kereliuk, Sturm y Larsen (2015), descrita en [`particiones/README.md`](particiones/README.md).

## Carga

```python
from genrify.config import load_config

config = load_config("base.yaml")
```

`load_config` busca el archivo tal cual, desde la raíz del repositorio o dentro de `configs/`, aplica la herencia y añade la clave `name` con el nombre del archivo.
