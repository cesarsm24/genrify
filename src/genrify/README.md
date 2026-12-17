# src/genrify

Código del proyecto. Toda la lógica vive aquí para poder probarla y reutilizarla. Los notebooks leen resultados y generan tablas y figuras, y la demo llama a `prediction.py`.

Los nombres de módulos, funciones y variables van en inglés. Los comentarios, docstrings y mensajes van en español.

## Estructura

```
genrify/
├── config.py            carga los YAML de configs/ y aplica la herencia de base.yaml
├── seeds.py             fija todas las semillas de una ejecución
├── paths.py             dónde están datos, modelos y resultados (local o Colab)
├── environment.py       detecta local o Colab, prepara Colab y elige el dispositivo (CUDA, MPS o CPU)
├── data/
│   ├── download.py      descarga reproducible de GTZAN y verificación de los archivos
│   ├── gtzan.py         géneros, lectura de la división y etiqueta de cada fragmento
│   ├── audio.py         carga en mono y remuestreo
│   ├── spectrogram.py   mel en decibelios y corte en trozos de columnas
│   ├── augmentation.py  recortes aleatorios, SpecAugment y mixup (E5)
│   └── dataset.py       caché de espectrogramas, Dataset, normalización y DataLoaders
├── models/
│   ├── __init__.py      create_model(name)
│   ├── simple_cnn.py    CNN propia (E1)
│   ├── resnet.py        ResNet-18 de ImageNet, congelada o con ajuste fino (E2)
│   └── cnn14.py         CNN14 de PANNs con pesos de AudioSet, congelada o con ajuste fino (E3)
├── training.py          bucle de entrenamiento, validación y mejor época
├── evaluation.py        métricas, matriz de confusión y voto por canción
├── explainability.py    Grad-CAM y SHAP
├── prediction.py        de un archivo de audio al género por trozos
├── weights.py           pesos reducidos para publicar y su descarga desde la release
├── figures.py           identidad visual de las gráficas
├── tables.py            tablas Markdown desde los CSV
├── experiments.py       nombre visible de cada configuración y orden de los experimentos
└── cli.py               órdenes genrify train, evaluate y export, una ejecución por semilla, y semillas pendientes
```

## Local y Colab

El mismo código funciona en los dos sitios sin cambios.

| | Local (macOS, Linux o Windows) | Colab |
|---|---|---|
| Datos, modelos, resultados y figuras | Carpetas del repositorio | Carpeta `genrify` de Google Drive, indicada con `GENRIFY_STORAGE` |
| Descargas temporales | `datos/descargas/` | Disco local de la máquina (`/content/descargas`), indicado con `GENRIFY_DOWNLOADS` |
| Caché de espectrogramas al entrenar | `datos/cache/` | Copia en el disco local de la máquina (`/content/cache`), indicada con `GENRIFY_CACHE`. La caché de Drive se conserva entre sesiones |
| Dispositivo | CUDA, MPS o CPU, en ese orden | GPU de Colab (CUDA) |
| Preparación | `uv run poe install` | Primera celda del notebook, descrita en `notebooks/README.md` |

Los pesos preentrenados (ImageNet y AudioSet) se descargan de su fuente oficial la primera vez y se guardan en `modelos/preentrenados/`, que sigue a `GENRIFY_STORAGE`. Los entrenados del modelo final se descargan de la release de GitHub con `uv run poe download-models`.

`paths.py` y `environment.py` deciden todo esto solos. Ninguna otra parte del código sabe dónde se ejecuta.

## Flujo

```
configs/e2_resnet_fine_tuned.yaml
        │
        ▼
uv run genrify train configs/e2_resnet_fine_tuned.yaml
        │
        ├─ seeds → data (con augmentation) → create_model → training   (una vez por semilla)
        │
        ├─► modelos/e2_resnet_fine_tuned_s42.pt       pesos (fuera de git)
        └─► resultados/e2_resnet_fine_tuned_s42.csv   métricas por época
                │
                ▼
        notebook → tablas y figuras → figuras/
```

Cada entrenamiento añade una fila a `resultados/resumen.csv` con el config usado y el commit, para saber siempre de dónde sale cada cifra.

## Orden de creación

Cada módulo se crea cuando lo necesita un experimento, con sus tests en `tests/`.

1. Base: `config`, `seeds`, `environment`, `paths`, `figures` y `tables`. Hechos.
2. Datos: `data/` y notebook 01. Hechos.
3. E1: `models/simple_cnn`, `training`, `evaluation` y `cli`. Hechos.
4. E2: `models/resnet`. Hecho.
5. E3: `models/cnn14`. Hecho.
6. E5: `data/augmentation`. Hecho.
7. E7: `explainability`. Hecho.
8. Demo: `prediction`. Hecho, con la app en `demo/`.

Este archivo se actualiza al crear cada módulo.
