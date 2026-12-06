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

El entrenamiento deja los pesos en `modelos/` (fuera de git) y las métricas en `resultados/`. Los notebooks leen esos resultados y generan las tablas y figuras.

## Demo

```bash
uv run python demo/app.py
```

Abre la app de Gradio en el navegador. Funciona sin conexión con los ejemplos incluidos.

Las órdenes `genrify train` y la demo se documentan aquí a medida que se crean los módulos.
