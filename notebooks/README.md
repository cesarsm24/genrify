# notebooks

Experimentos numerados. Se ejecutan en orden y se guardan con sus salidas, para que los resultados se vean sin volver a entrenar. Los que entrenan se ejecutan en Google Colab.

| Notebook | Experimento (ver `SPEC.md`) | Produce |
|---|---|---|
| [`01_datos`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/01_datos.ipynb) | Exploración de GTZAN, división y espectrogramas | `datos_particiones` y `datos_espectrogramas` |
| `02_cnn_cero` | E1 | Curvas de aprendizaje |
| `03_transfer` | E2 y E3 | Tabla comparativa |
| `04_ajustes` | E4 y E5 | Tablas de hiperparámetros y data augmentation |
| `05_evaluacion` | E6, y E8 si da tiempo | Matriz de confusión, curvas ROC y, opcionalmente, ensemble |
| `06_explicabilidad` | E7 | Mapas Grad-CAM y SHAP |

## Local y Colab

Cada notebook empieza con la misma celda de preparación. En local no hace nada, porque los datos se preparan antes con `uv run poe download-data` y `uv run poe prepare-data`. En Colab hace lo siguiente:

1. Clona el repositorio en `/content/genrify` e instala el paquete.
2. Monta Google Drive y fija `GENRIFY_STORAGE` en `MyDrive/genrify`.
3. Descarga GTZAN y calcula los espectrogramas si aún no están en Drive. El comprimido se descarga en el disco local de Colab, más rápido que Drive, y se borra al descomprimirlo.

Datos, caché, pesos, resultados y figuras quedan en `MyDrive/genrify`, así que se conservan entre sesiones. Lo que se entrena en Colab se incorpora al repositorio copiando `resultados/` y `figuras/` de Drive a la copia local y haciendo commit.

El nombre de cada notebook en la tabla abre su versión de la rama `develop` en Colab.
