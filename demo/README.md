# demo

App de Gradio para usar Genrify en directo. Permite subir una canción o elegir un ejemplo y muestra el género global, el género por tramos y el mapa Grad-CAM. Tiene además una pestaña de juego para el público.

Funciona sin conexión con los ejemplos incluidos y se publica en Hugging Face Spaces. Los requisitos están en el apartado 7 del `SPEC.md`.

## Uso

```bash
uv run python demo/app.py
```

La app se abre en http://127.0.0.1:7860. Al arrancar clasifica un ejemplo de prueba para que el primer análisis en directo no tarde.

## Archivos

| Archivo | Qué hace |
|---|---|
| `app.py` | Monta la interfaz, conecta los eventos y abre la app |
| `views.py` | HTML de resultados, figuras y estilo, sin estado y con tests en `tests/test_demo.py` |

La clasificación está en `genrify.prediction` y los parámetros en `configs/demo.yaml`. Para cambiar de modelo basta con cambiar `weights` en ese archivo.

## Flujo

1. Se elige un ejemplo, que se analiza solo, o se sube un audio y se pulsa Analizar.
2. El audio se pasa a mono y a la frecuencia del modelo, y si dura más de 30 s se toman los centrales.
3. Se calcula el espectrograma mel y se corta en tramos de 3 s que se solapan a la mitad.
4. La red da las probabilidades de cada tramo y la canción se decide con su media.
5. La página enseña el género, las probabilidades, el espectrograma con la franja del género de cada tramo y el detalle del tramo elegido. Con un ejemplo, también el género real.

La interfaz se fuerza en modo claro, porque el modo oscuro se ve peor en un proyector. Falta el mapa Grad-CAM sobre el tramo elegido, que llega con E7.
