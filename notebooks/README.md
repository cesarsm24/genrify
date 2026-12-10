# notebooks

Experimentos numerados. Se ejecutan en orden y se guardan con sus salidas, para que los resultados se vean sin volver a entrenar.

El número indica el orden de ejecución y, detrás, los experimentos de `SPEC.md` que recoge cada notebook (`02_e1_...` es E1). `01_datos` prepara y explora los datos y no corresponde a ningún experimento. E2 y E3, y E4 y E5, comparten notebook porque se comparan en la misma tabla.

| Notebook | Experimento (ver `SPEC.md`) | Produce |
|---|---|---|
| [`01_datos`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/01_datos.ipynb) | Exploración de GTZAN, división y espectrogramas | `datos_particiones` y `datos_espectrogramas` |
| [`02_e1_cnn_cero`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/02_e1_cnn_cero.ipynb) | E1 | Curvas de aprendizaje, variación entre semillas, recall por género y matriz de confusión |
| [`03_e2_e3_transfer`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/03_e2_e3_transfer.ipynb) | E2 y E3 | Tabla comparativa, curvas de aprendizaje, recall por género y matriz de confusión |
| [`04_e4_e5_ajustes`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/04_e4_e5_ajustes.ipynb) | E4 y E5 | Tabla y figura de hiperparámetros, curvas de aprendizaje y configuración elegida. Data augmentation de E5 con figura de ejemplos aumentados, tabla, curvas y configuración final |
| [`05_e6_evaluacion`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/05_e6_evaluacion.ipynb) | E6 | Accuracy y F1 en test frente a validación, métricas por género, matriz de confusión, curvas ROC y canciones que fallan las tres semillas |
| [`06_e7_explicabilidad`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/06_e7_explicabilidad.ipynb) | E7 | Mapas Grad-CAM de un trozo de cada género y de los errores de rock que van a blues, reparto de la importancia SHAP por frecuencia y comparación de los dos métodos |

## Entrenar o leer

Cada configuración se entrena con las tres semillas de `base.yaml`. Los notebooks de experimentos solo entrenan las semillas que no tienen pesos entrenados con la configuración actual del YAML (`genrify.cli.pending_seeds`). Si el YAML cambia, vuelven a entrenar todas. Un cambio en el código sin tocar el YAML no se detecta y obliga a entrenar a mano con `uv run genrify train`.

## Local y Colab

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
