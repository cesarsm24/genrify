# Uso

Todas las órdenes se lanzan desde la raíz del repositorio y funcionan igual en macOS, Linux y Windows.

## Tareas de desarrollo

| Orden | Qué hace |
|---|---|
| `uv run poe install` | Instala el entorno y los hooks de pre-commit |
| `uv run poe check` | Formato, estilo y tests, como en la CI |
| `uv run poe format` | Formatea el código y corrige lo automático |
| `uv run poe download-data` | Descarga y comprueba GTZAN en `datos/gtzan/` |
| `uv run poe prepare-data` | Calcula los espectrogramas y los guarda en `datos/cache/` (unos 30 s y 590 MB) |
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

## Presentación

```bash
uv run poe slides
```

Genera `presentacion/presentacion.html` con las cifras de `resultados/resumen.csv`. Se abre con cualquier navegador y funciona sin conexión. Las flechas, la barra espaciadora y los mandos de presentación avanzan paso a paso, `Inicio` y `Fin` van a la primera y a la última diapositiva y `F` pone la pantalla completa.

## Demo

```bash
uv run python demo/app.py
```

Abre la app de Gradio en http://127.0.0.1:7860. Funciona sin conexión, porque lee los pesos de `modelos/` y los ejemplos de `datos/gtzan`. El modelo y los ejemplos se eligen en `configs/demo.yaml`.

La pestaña **Analizar una canción** clasifica un ejemplo, que se analiza al elegirlo, o un audio propio, con el botón Analizar. De un audio largo se toman los 30 s centrales. Se ve el género de la canción, la probabilidad de cada género, el espectrograma con el género de cada trozo debajo y el detalle del trozo que se elija con el deslizador, con el mapa Grad-CAM del género que la red le asigna. En claro aparecen las zonas del espectrograma que más pesan en esa decisión.

La pestaña **Adivinar el género** hace sonar 3 s de un ejemplo al azar. El público elige un género y la demo muestra su respuesta, la del modelo y el género real, con un marcador de aciertos.
