# src/genrify

Código del proyecto. Toda la lógica vive aquí para poder probarla y reutilizarla. Los notebooks leen resultados y generan tablas y figuras, y la demo llama a `prediction.py`.

Los nombres de módulos, funciones y variables van en inglés. Los comentarios, docstrings y mensajes van en español.

## Estructura

```
genrify/
├── config.py            carga y valida los YAML de configs/ (con herencia de base.yaml)
├── seeds.py             fija todas las semillas
├── paths.py             dónde están datos, modelos y resultados (local o Colab)
├── environment.py       detecta local o Colab, prepara Colab y elige el dispositivo (CUDA, MPS o CPU)
├── data/
│   ├── download.py      descarga reproducible de GTZAN y verificación de los archivos
│   ├── gtzan.py         géneros, lectura de la división y etiqueta de cada fragmento
│   ├── audio.py         carga, remuestreo y corte en trozos
│   ├── spectrogram.py   cálculo del mel y normalización
│   └── dataset.py       Dataset de PyTorch y DataLoaders
├── augmentation.py      SpecAugment, mixup y recortes aleatorios
├── models/
│   ├── __init__.py      create_model(name)
│   ├── simple_cnn.py    CNN propia (E1)
│   ├── resnet.py        ResNet-18 de ImageNet adaptada (E2)
│   └── cnn14.py         CNN14 de PANNs adaptada (E3)
├── training.py          bucle de entrenamiento, validación y parada temprana
├── evaluation.py        métricas, matriz de confusión, curvas ROC y voto por canción
├── explainability.py    Grad-CAM y SHAP
├── prediction.py        de un archivo de audio al género por tramos
├── figures.py           identidad visual de las gráficas
├── tables.py            tablas Markdown y LaTeX desde los CSV
└── cli.py               comandos para preparar datos, entrenar y evaluar
```

## Local y Colab

El mismo código funciona en los dos sitios sin cambios.

| | Local (macOS, Linux o Windows) | Colab |
|---|---|---|
| Datos y modelos | `datos/` y `modelos/` del repositorio | Carpeta `genrify` de Google Drive, indicada con `GENRIFY_STORAGE` |
| Dispositivo | CUDA, MPS o CPU, en ese orden | GPU de Colab (CUDA) |
| Preparación | `uv run poe install` | Primera celda del notebook: instala el paquete con pip y llama a `environment.setup()`, que monta Drive y fija `GENRIFY_STORAGE` |

`paths.py` y `environment.py` deciden todo esto solos. Ninguna otra parte del código sabe dónde se ejecuta.

## Flujo

```
configs/e2_resnet.yaml
        │
        ▼
uv run genrify train configs/e2_resnet.yaml
        │
        ├─ seeds → data → augmentation → create_model → training
        │
        ├─► modelos/e2_resnet.pt       pesos (fuera de git)
        └─► resultados/e2_resnet.csv   métricas por época
                │
                ▼
        notebook → tablas y figuras → figuras/
```

Cada entrenamiento añade una fila a `resultados/resumen.csv` con el config usado y el commit, para saber siempre de dónde sale cada cifra.

## Orden de creación

Cada módulo se crea cuando lo necesita un experimento, con sus tests en `tests/`.

1. Base: `config`, `seeds`, `environment`, `paths`, `figures` y `tables`. Hechos.
2. Datos: `data/download` y `data/gtzan` hechos. Faltan `data/audio`, `data/spectrogram` y `data/dataset`, junto con el notebook 01.
3. E1: `models/simple_cnn`, `training`, `evaluation` y `cli`.
4. E2 y E3: `models/resnet` y `models/cnn14`.
5. E5: `augmentation`.
6. E7: `explainability`.
7. Demo: `prediction`.

Este archivo se actualiza al crear cada módulo.
